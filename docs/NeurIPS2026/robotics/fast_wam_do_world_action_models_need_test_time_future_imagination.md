---
title: >-
  [Paper Note] Fast-WAM: Do World Action Models Need Test-Time Future Imagination?
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Others][World Action Models] Fast-WAM retains video co-training but omits future video generation at inference. It encodes the current observation once, then iteratively denoises actions; the reported action-chunk latency is 190 ms.
tags:
  - NeurIPS 2026
  - Others
  - World Action Models
  - Embodied AI
  - Diffusion Transformer
date: 2026-10-30
content_hash: 08703f032b183212
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/fast_wam_do_world_action_models_need_test_time_future_imagination/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/fast_wam_do_world_action_models_need_test_time_future_imagination/) for clean math rendering, diagrams, and cross-venue search.

# Fast-WAM: Do World Action Models Need Test-Time Future Imagination?

**Conference**: NeurIPS 2026  
**arXiv**: [2603.16666](https://arxiv.org/abs/2603.16666)  
**Code**: [https://yuantianyuan01.github.io/FastWAM/](https://yuantianyuan01.github.io/FastWAM/)  
**Area**: Robotics  
**Keywords**: World Action Models, Embodied AI, Video Diffusion Transformer, Test-Time Compute, Flow Matching  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/fast_wam_do_world_action_models_need_test_time_future_imagination/](https://en.papernotes.org/NeurIPS2026/robotics/fast_wam_do_world_action_models_need_test_time_future_imagination/)  

## TL;DR
Fast-WAM trains on both action and future-video prediction. At inference it encodes the current observation once, then iteratively denoises actions without generating future video. In the reported tasks, removing video co-training lowered success rates more than omitting future video generation at inference.

## Background & Motivation
Building general-purpose embodied agents requires policies that not only map visual observations to executable actions, but also reason about how the physical environment dynamically evolves under robotic interactions. Standard Vision-Language-Action (VLA) models inherit strong semantic representations from large-scale static image-text pretraining, yet they lack explicit priors regarding physical dynamics and temporal transitions. World Action Models (WAMs) have emerged as a compelling paradigm by jointly modeling future visual observations and robotic actions in a unified framework, grounding action prediction in physical world dynamics.

However, prevailing WAMs universally adopt an imagine-then-execute paradigm: during inference, the policy first synthesizes future visual observations via iterative video diffusion denoising and subsequently conditions action prediction on the generated future representations. While conceptually appealing, this multi-step generative process incurs severe test-time latency (typically exceeding 800ms), which substantially impedes high-frequency closed-loop control in real-world robotic systems. More fundamentally, an essential foundational question has remained unresolved: do the empirical gains of WAMs genuinely stem from explicit future imagination providing foresight at test time, or are they primarily driven by the video prediction objective during training instilling rich physical priors into the representation space? Existing works tightly entangle these two factors.

This paper tackles this question by strictly decoupling training-time co-supervision from test-time generation: if the dominant value of world modeling lies in shaping structured latent representations during training, the heavy computational burden of explicit future video synthesis can be entirely removed at inference time. **Core idea: disentangle training-time video co-training from test-time explicit future imagination by introducing Fast-WAM, which retains future video latent flow matching during training to inject physical dynamics priors, but strips the future video branch during inference to predict action chunks directly from single-pass world latent features, delivering 190ms real-time control.**

## Method

### Overall Architecture
Fast-WAM preserves the representational benefits of world modeling while eliminating the inference cost of explicit future video generation. The model builds upon the pretrained Wan2.2-5B video Diffusion Transformer (DiT) backbone, leveraging its built-in T5 text encoder and 3D causal video VAE, and couples it with a lightweight 1B action expert DiT in a Mixture-of-Transformer (MoT) architecture with shared self-attention.

During training, the framework consumes the clean latent tokens of the first observation frame, noisy latent tokens of future video frames, and action chunk tokens under a unified flow matching objective; a structured attention mask ensures action tokens attend to current visual context while strictly prohibiting them from peeking into future video tokens. At inference time, Fast-WAM discards the future video branch entirely: the clean first-frame latent tokens are encoded by the video DiT in a single forward pass to produce compact world latent representations, from which the action expert directly denoises continuous action chunks in 10 flow matching steps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: First observation frame + Task language instruction"] --> B["Pretrained Video VAE and T5 Text Encoder"]
    B --> C["Shared-Attention MoT Backbone<br/>Wan2.2-5B Video DiT + 1B Action Expert"]
    C --> D["Unidirectional Information Isolation Mask: Action cannot peek into future video"]
    D --> E["Dual-Branch Co-Training via Flow Matching<br/>Action velocity field + Future video latent velocity field"]
    D --> F["Test-time inference<br/>Encode current frame once, then denoise actions"]
    F --> G["Output: Real-Time Continuous Action Chunk"]
```

### Key Designs

**1. Shared-Attention Mixture-of-Transformer (MoT) Architecture: unifying generative world priors with lightweight action decoders**

To inherit large-scale video generative priors without burdening the action head with excessive parameter bloat, Fast-WAM uses the 5B-parameter Wan2.2 video DiT as the foundation world model and integrates a dedicated action expert DiT with a reduced hidden dimension of $d_a = 1024$ (1B parameters). Modalities interact across shared self-attention layers: the initial observation frame is mapped into clean latent visual tokens via the VAE, and task instructions are injected across all tokens via cross-attention. By separating the visual video DiT parameters from the action expert projections while sharing core attention layers, the architecture allows rich physical interaction priors from video pretraining to seamlessly ground action chunk generation without representational redundancy.

**2. Structured Unidirectional Information Isolation Mask: strictly decoupling co-training and preventing future leakage**

During joint multi-task training, input tokens are divided into three distinct groups: clean latent tokens of the initial frame, noisy future video latent tokens, and noisy action tokens. To prevent causal inversion or temporal leakage into the action space, a structured attention mask governs cross-group interactions:
- Noisy future video tokens attend bidirectionally within the video branch and can attend to the clean initial observation anchor;
- Action tokens attend bidirectionally within the action expert branch and can attend to the clean initial observation anchor;
- Crucially, action tokens are strictly blocked from attending to any future video tokens, and the initial frame anchor does not attend back to future video or action tokens.
The mask blocks direct and indirect paths from future video tokens to actions, so the future-video computation can be omitted at fixed weights. It does not guarantee that training and inference inputs have the same distribution.

**3. Joint Flow Matching Objective and Test-Time Future Pruning: replacing test-time synthesis with training-time dynamics**

Fast-WAM adopts an optimal transport flow matching formulation for both future video latents and action chunks. For target variable $y$ (action chunk $a_{1:H}$ or future video latents $z_{1:T}$) and Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, interpolated states are sampled at timestep $t \in (0, 1)$ via $y_t = (1-t)y + t\epsilon$. The network parameterizes a velocity field $f_\theta$ optimized with the standard regression loss:

$$\mathcal{L}_{\mathrm{FM}}(y) = \mathbb{E}_{y, \epsilon, t} \left[ \| f_\theta(y_t, t, o, l) - (\epsilon - y) \|_2^2 \right]$$

The composite training loss balances action learning and video co-training:

$$\mathcal{L} = \mathcal{L}_{\mathrm{act}} + \lambda \mathcal{L}_{\mathrm{vid}} = \mathcal{L}_{\mathrm{FM}}(a_{1:H}) + \lambda \mathcal{L}_{\mathrm{FM}}(z_{1:T})$$

Minimizing $\mathcal{L}_{\mathrm{vid}}$ forces the video DiT backbone to internalize physical motion dynamics and temporal transitions. During test-time deployment, because dynamic modeling capabilities are already compiled into the shared backbone weights, Fast-WAM bypasses future video denoising entirely, executing only 10 flow matching steps in the action expert to generate actions with minimal computational overhead.

### Loss & Training
The entire network is optimized using AdamW with an initial learning rate of $1 \times 10^{-4}$, weight decay of 0.01, cosine learning rate scheduling, and gradient clipping at 1.0 in mixed precision. The action chunk horizon is set to $H = 32$, and video frames are temporally downsampled by $4\times$ (yielding 9 video latent frames per chunk). During training and inference, noise levels follow a logit-normal distribution, with inference steps fixed at 10 and classifier-free guidance (CFG) scale set to 1.0.

## Key Experimental Results

### Main Results
The authors evaluate Fast-WAM across simulation suites on RoboTwin 2.0 (50+ dual-arm manipulation tasks under clean and heavy domain randomization) and LIBERO (40 tasks across 4 suites), as well as real-world robotic towel folding. Critically, Fast-WAM uses no embodied pretraining (Embodied PT), directly fine-tuning from video foundation models.

| Benchmark & Setting | Metric | Fast-WAM (Ours, No Embodied PT) | Prev. SOTA (With Embodied PT) | Comparison & Analysis |
|---|---|---|---|---|
| RoboTwin 2.0 (Clean) | Success Rate (%) | 91.88 | 92.90 (LingBot-VA) | Narrow -1.02% gap; surpasses Motus (88.66%) |
| RoboTwin 2.0 (Rand.) | Randomized Success (%) | 91.78 | 91.50 (LingBot-VA) | Outperforms LingBot-VA (+0.28%) and Motus (87.02%) |
| RoboTwin 2.0 (Average) | Overall Average (%) | 91.8 | 92.2 (LingBot-VA) | Significantly beats un-pretrained LingBot-VA (80.6%) & Motus (77.3%) |
| LIBERO-Spatial | Suite Success Rate (%) | 98.2 | 98.5 (LingBot-VA) | Competitive with top WAM; exceeds OpenVLA (84.7%) |
| LIBERO-Object | Suite Success Rate (%) | 100.0 | 99.8 (Motus) / 99.6 (LingBot) | Achieves perfect 100% success rate |
| LIBERO-Goal | Suite Success Rate (%) | 97.0 | 97.2 (LingBot-VA) / 98.0 ($\pi_{0.5}$) | Maintains top-tier performance |
| LIBERO-Long | Long-Horizon Success (%) | 95.2 | 98.5 (LingBot-VA) / 97.6 (Motus) | Substantially outperforms OpenVLA (53.7%) & $\pi_0$ (85.2%) |
| LIBERO (Overall) | 4-Suite Average (%) | 97.6 | 98.5 (LingBot-VA) | Surpasses $\pi_{0.5}$ (96.9%) and OpenVLA (76.5%) |

### Ablation Study
To isolate the respective contributions of test-time future generation and training-time video co-training, controlled variants were benchmarked under an identical architectural backbone:
- **Fast-WAM**: Video co-training enabled during training; no future video generation at test time;
- **Fast-WAM-Joint**: Joint-generation paradigm; video latents and action tokens iteratively denoised together;
- **Fast-WAM-IDM**: Causal inverse dynamics paradigm; future video fully generated before action prediction;
- **Fast-WAM w/o video co-train**: Standard policy learning without the video modeling loss $\mathcal{L}_{\mathrm{vid}}$.

| Configuration Variant | RoboTwin Average (%) | LIBERO Average (%) | Real-World Towel Success (%) | Inference Latency (ms) | Note |
|---|---|---|---|---|---|
| Fast-WAM (full model) | 91.8 | 97.6 | — | 190 | No future video generation at inference |
| Fast-WAM-Joint | 90.6 | 98.5 | — | — | Jointly denoises future video and actions |
| Fast-WAM-IDM | 91.3 | 98.0 | — | 810 | Generates future video latents before predicting actions |
| Fast-WAM without video co-training | 83.8 | 93.5 | 10.0 | — | Removes only the training video objective |

The table lists values stated explicitly in §4.3. In Figure 4’s towel-folding experiment, pretrained $\pi_{0.5}$ has the highest success rate and shortest mean completion time. Within the Fast-WAM family, IDM has the highest success rate, while Fast-WAM completes the task faster.

### Key Findings
- **Removing video co-training has the larger effect in these comparisons**: On RoboTwin, dropping the video co-training objective causes success rates to plunge from 91.8% to 83.8% (a drop of 8.0 percentage points). The variant without video co-training succeeds in 10.0% of real-world towel-folding trials. In stark contrast, Fast-WAM without test-time video generation performs on par with the imagine-then-execute variants (RoboTwin 91.8% vs 90.6%/91.3%; LIBERO 97.6% vs 98.5%/98.0%). The video objective mattered more in these tasks and variants. This comparison does not establish which representations caused the gains or whether other tasks would benefit from future generation.
- **Lower action-chunk inference latency**: On one RTX 5090D V2, Fast-WAM takes 190 ms versus 810 ms for Fast-WAM-IDM, a roughly 4.3-fold difference (Figure 4). Model latency is not a closed-loop cycle time that includes sensing, communication, and execution.
- **High data efficiency without embodied pretraining**: Without requiring thousands of hours of embodied robot pretraining, Fast-WAM reaches competitive performance with large-scale pretrained models ($\pi_{0.5}$, Motus, LingBot-VA), highlighting the value of grounding policies in pretrained video diffusion representations.

## Highlights & Insights
- **Challenging prevailing assumptions in WAM research**: Prior literature assumed that physical foresight requires explicitly synthesizing future frames at runtime. This work demonstrates that future video modeling functions effectively as an auxiliary representation objective during training, rendering test-time future synthesis unnecessary.
- **Skipping future video does not remove the video encoder**: The action expert still uses current-frame visual features, and the video prediction objective still contributes during training.
- **Generalization potential**: The paradigm of using heavy generative supervision during training while retaining lightweight single-pass decoders during inference offers valuable design principles for 3D physics reasoning, autonomous driving trajectory forecasting, and real-time robotic manipulation.

## Limitations & Future Work
- **Authors' stated limitations**: The empirical study focuses primarily on single action chunk generation, omitting potential compounding errors in long-horizon autoregressive visual rollouts; investigations are scoped to 6B-scale backbones.
- **Real-world evidence covers one task**: The towel-folding comparison uses one platform and 60 hours of teleoperated demonstrations. IDM has the highest success rate within the Fast-WAM family, but this does not isolate the role of future visual information or establish that the result generalizes.
- **Future directions**: Scaling up to larger multi-embodiment pretraining datasets and exploring latent dynamics rollouts that model temporal state transitions without pixel-level decoding.

## Related Work & Insights
- **vs Motus / Unified World Models**: Joint WAMs couple future video and action generation into a shared iterative diffusion loop, multiplying test-time latency; Fast-WAM demonstrates that action generation can proceed independently from future video synthesis during inference.
- **Compared with video-then-action variants**: Fast-WAM-IDM generates future video latents before predicting actions. Fast-WAM keeps the current-frame encoder and iterative action denoising but skips future video generation. The 810 ms figure refers to Fast-WAM-IDM in this comparison, not to causal WAMs generally.
- **vs OpenVLA / $\pi_{0.5}$**: While standard VLA models depend on static web-scale vision-language models, Fast-WAM incorporates video diffusion co-training to instill rich spatio-temporal and dynamic priors, outperforming standard fine-tuning under identical training budgets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decisively challenges the imagine-then-execute paradigm with elegant disentangled empirical analysis.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous controlled comparisons spanning simulation suites (RoboTwin, LIBERO) and demanding real-world non-rigid manipulation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, clean mathematical formulation, and compelling narrative flow.
- Value: ⭐⭐⭐⭐⭐ Delivers an impactful, practical blueprint for deploying world action models in high-frequency, real-time robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Efficient Test-Time Adaptation For Robot Policies](https://en.papernotes.org/NeurIPS2026/robotics/efficient_test_time_adaptation_for_robot_policies/)
- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](point_tracking_improves_world_action_models.md)
- [\[ICLR 2026\] Test-Time Mixture of World Models for Embodied Agents in Dynamic Environments](../../ICLR2026/robotics/test-time_mixture_of_world_models_for_embodied_agents_in_dynamic_environments.md)
- [\[NeurIPS 2026\] Learning from Trials and Errors: Reflective Test-Time Planning for Embodied LLMs](learning_from_trials_and_errors_reflective_test_time_planning_for_embodied_.md)
- [\[ICLR 2026\] Verifier-Free Test-Time Sampling for Vision-Language-Action Models](../../ICLR2026/robotics/verifier-free_test-time_sampling_for_vision-language-action_models.md)

</div>

<!-- RELATED:END -->
