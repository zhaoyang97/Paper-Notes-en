---
title: >-
  [Paper Note] VISD: Enhancing Video Reasoning via Structured Self-Distillation
description: >-
  [NeurIPS 2026][VLM Reasoning][Video Reasoning] Decoupling direction and magnitude via video-aware judge feedback for stable and sample-efficient video reasoning reinforcement learning.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Video Reasoning
  - Structured Self-Distillation
  - Reinforcement Learning
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visd_enhancing_video_reasoning_via_structured_self-distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visd_enhancing_video_reasoning_via_structured_self-distillation/) for clean math rendering, diagrams, and cross-venue search.

# VISD: Enhancing Video Reasoning via Structured Self-Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06094](https://arxiv.org/abs/2605.06094)  
**OpenReview**: [https://openreview.net/forum?id=DjpDYAkt81](https://openreview.net/forum?id=DjpDYAkt81)  
**Code**: [https://github.com/Koreyoshi01/VISD](https://github.com/Koreyoshi01/VISD)  
**Area**: VLM Reasoning  
**Keywords**: video reasoning, structured self-distillation, reinforcement learning, spatio-temporal grounding, credit assignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visd_enhancing_video_reasoning_via_structured_self-distillation/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/visd_enhancing_video_reasoning_via_structured_self-distillation/)  

## TL;DR
To tackle sparse sequence rewards and lack of token-level credit assignment in long-horizon video reasoning, VISD introduces a video-aware judge guided self-distillation framework with direction–magnitude decoupling, where verifiable rewards determine update directions while structured privileged signals modulate token-level magnitudes, achieving higher accuracy, stronger grounding, and nearly $2\times$ faster convergence.

## Background & Motivation
The extension of large language and multimodal models to dynamic video contexts has spurred the rapid development of Video Large Language Models (VideoLLMs). However, when handling complex multi-hop temporal reasoning and fine-grained spatio-temporal grounding, existing models frequently suffer from severe hallucinations and reasoning drift. The fundamental challenge of video reasoning lies in strictly aligning long-horizon reasoning trajectories with continuously evolving visual evidence. Yet, standard VideoLLM training predominantly relies on static supervised fine-tuning (SFT), reducing multi-step procedural reasoning to one-shot imitation. When models output superficially plausible answers backed by flawed temporal references or visual misattributions, SFT provides no diagnostic mechanism to locate which step caused the logical failure.

To improve reasoning reliability, reinforcement learning with verifiable rewards (RLVR, such as GRPO) has gained significant traction. While RLVR establishes sound optimization targets via ground-truth answers or external verifiers, its supervision remains coarse and sequence-level. For long, heterogeneous video reasoning chains, scalar sequence rewards cannot perform fine-grained token-level credit assignment. This creates counter-productive learning dynamics: a logically sound deduction that slips on a single formatting token is penalized entirely, while an answer guessed correctly through temporal hallucinations is mistakenly reinforced. Conversely, standard self-distillation provides dense token-level signals, but existing methods treat privileged information as flat, modality-agnostic probability distributions that fail to diagnose why reasoning failed—whether due to logical inconsistency, temporal window drift, or spatial bounding-box misalignment. Furthermore, naively mixing auxiliary distillation losses with reinforcement learning gradients frequently destabilizes policy optimization.

This paper's core insight is that because reasoning failures in video tasks exhibit structured compositionality, self-distillation must elevate privileged information into an explicit diagnostic space rather than a generic probability prior. **Core idea: build a structured self-distillation framework guided by a video-aware judge that decomposes reasoning quality across answer correctness, logical consistency, and spatio-temporal grounding, integrating dense token supervision into reinforcement learning via direction–magnitude decoupling where scalar advantages dictate update direction while structured discrepancies modulate token-level magnitude.**

## Method

### Overall Architecture
The VISD framework comprises three cooperative components: a video-aware judge model ($J$), a feedback-conditioned teacher replay mechanism, and a direction–magnitude decoupled policy gradient optimizer. Given a video-question pair $x = (v, q)$, the student policy $\pi_\theta$ autoregressively samples a reasoning trajectory $y = (y_1, \dots, y_T)$ encompassing intermediate reasoning steps, temporal tags `<t>`, bounding box coordinates `<box>`, and final predictions.

The optimization loop proceeds through a structured pipeline: first, an external verifier evaluates the trajectory against verified ground-truth answers $a^\star$ and spatio-temporal grounding evidence $e$, calculating rollout-level scalar rewards and group-relative advantages to establish the policy update direction. Concurrently, a video-aware judge analyzes the full rollout and produces multi-dimensional diagnostic feedback detailing logical consistency, temporal alignment, and spatial precision. Next, the teacher policy incorporates this privileged diagnostic context to replay the student's completion, deriving token-level discrepancy ratios over a compact local Top-$K$ candidate support. Finally, the optimizer applies the sequence advantage sign to govern the update direction while utilizing the bounded privileged discrepancy as a multiplicative weight to modulate token-wise gradient magnitudes, supported by curriculum annealing and exponential moving average (EMA) teacher parameter smoothing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Video-Question Pair (v, q)"] --> Rollout["Student Policy Rollout y<br/>Chain-of-thought, temporal/spatial tags, answer"]
    Rollout --> Judge["Video-Aware Judge Feedback<br/>Evaluates correctness, consistency & spatio-temporal grounding"]
    Rollout --> Verifier["Ground-Truth Verifier Scalar Reward<br/>Computes group-relative advantage A for update direction"]
    Judge --> Teacher["Privileged Context Teacher Replay<br/>Evaluates token discrepancies Δt over local Top-K support"]
    Verifier --> Decouple["Direction–Magnitude Decoupled Credit Assignment<br/>Advantage A sets direction, discrepancy Δt scales magnitude mt"]
    Teacher --> Decouple
    Decouple --> StableOpt["Curriculum Annealing & EMA Teacher Stabilization<br/>Anneals distillation weight λ to pure RL, stabilizes teacher gradients"]
    StableOpt --> Out["Update Student Policy Parameters θ"]
```

### Key Designs

**1. Multi-Dimensional Structured Privileged Feedback from Video-Aware Judge: Beyond Modality-Agnostic Guidance**
Conventional self-distillation typically exposes only raw ground-truth answers or unconstrained latent tokens to the teacher, offering minimal diagnostic specificity when addressing dynamic visual evidence. VISD addresses this by deploying a dedicated video-aware judge model $J$. Given input $x$, sampled rollout $y$, verified answer $a^\star$, and visual evidence $e$, the judge outputs structured feedback $f = J(x, y, a^\star, e)$. This feedback explicitly decomposes evaluation across three complementary dimensions: (i) final answer correctness, (ii) internal consistency between reasoning steps and the concluding answer, and (iii) video-specific spatio-temporal grounding faithfulness—specifically flagging misidentified temporal windows, inaccurate bounding box localizations, or cited visual evidence absent from the corresponding video frames. The teacher policy conditions on the structured privileged context $r = (a^\star, e, f)$ to rescore the student's exact completion via on-policy replay:
$$P_T(y_t \mid x, r, y_{<t}) = \pi_{\bar{\theta}}(y_t \mid x, r, y_{<t})$$
This ensures the teacher does not generate an unconstrained alternative trajectory, but rather inspects the student's trajectory with omniscient diagnostic hindsight to identify precisely which tokens introduce hallucinations or logical ruptures.

**2. Direction–Magnitude Decoupled Local Top-$K$ Self-Distillation: Preserving Stability While Refining Credit**
Directly optimizing auxiliary distillation objectives alongside reinforcement learning frequently causes gradient interference and optimization collapse. VISD circumvents this by decoupling update direction from token magnitude redistribution. To avoid full-vocabulary computational overhead and probability dispersion, VISD constructs a teacher-centered local candidate support $\mathcal{U}_t = \operatorname{TopK}_{P_T(\cdot\mid x, r, y_{<t})}(K) \cup \{y_t\}$, renormalizing teacher and student distributions over $\mathcal{U}_t$ into $\widetilde{P}_T$ and $\widetilde{P}_S$. The token discrepancy is computed via stop-gradient log-ratios:
$$\Delta_t = \mathrm{sg}\left(\log \widetilde{P}_T(y_t \mid x, r, y_{<t}) - \log \widetilde{P}_S(y_t \mid x, y_{<t})\right)$$
The sequence-level advantage $A$, computed from verifier rewards across group rollouts, strictly dictates whether the trajectory is reinforced or suppressed via $\mathrm{sign}(A)$. The token discrepancy is then converted into a positive reweighting factor bounded by clipping parameter $\epsilon_w$:
$$w_t = \exp\big(\mathrm{sign}(A) \cdot \Delta_t\big), \qquad m_t = \mathrm{clip}(w_t, 1 - \epsilon_w, 1 + \epsilon_w)$$
Under this formulation, when a trajectory earns a positive advantage ($A > 0$), tokens endorsed by the structured teacher receive boosted gradient magnitudes while flawed intermediate steps are muted. Conversely, in penalized rollouts ($A < 0$), tokens directly responsible for temporal drift or logical collapse ($\Delta_t < 0$) absorb proportionally stronger downward suppression, achieving semantically faithful credit assignment without distorting the RL objective.

**3. Curriculum Annealing and EMA Teacher Stabilization: Ensuring Robust Long-Sequence Optimization**
Optimizing VideoLLMs across multi-thousand-token reasoning chains involves severe variance due to heterogeneous reward scales. VISD introduces two stabilization mechanisms. First, a curriculum annealing schedule dynamically balances dense distillation and environment rewards: early in training, a high mixing factor $\lambda \in [0, 1]$ allows structured teacher feedback to rapidly instill grounded reasoning patterns; as training matures, $\lambda$ smoothly anneals to zero, transitioning optimization entirely to autonomous task-reward exploration:
$$\hat{A}_t^{(i)} = A^{(i)} \cdot \big((1 - \lambda) + \lambda \cdot m_t^{(i)}\big)$$
Second, to prevent high-frequency gradient variance from destabilizing the teacher, VISD maintains teacher parameters $\bar{\theta}$ via exponential moving average (EMA) updates with decay factor $\tau \approx 1$: $\bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\theta$. This filters out policy update jitter and ensures the teacher provides smooth, dependable reference distributions throughout training.

### Loss & Training
VISD optimizes policy parameters directly through a GRPO-style clipped surrogate objective, eliminating the need for reference-model KL penalties or auxiliary distillation losses:
$$\mathcal{J}_{\mathrm{VISD}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y^{(i)}|}\sum_{t=1}^{|y^{(i)}|}\min\left(\rho^{(i)}_{t}(\theta)\hat{A}^{(i)}_{t},\operatorname{clip}(\rho^{(i)}_{t}(\theta), 1 - \epsilon_{\mathrm{pg}}, 1 + \epsilon_{\mathrm{pg}})\hat{A}^{(i)}_{t}\right)\right]$$
where $\rho_t^{(i)}(\theta) = \frac{\pi_\theta(y_t^{(i)} \mid x, y_{<t}^{(i)})}{\pi_{\theta_{\mathrm{old}}}(y_t^{(i)} \mid x, y_{<t}^{(i)})}$ denotes the token importance ratio, and $\epsilon_{\mathrm{pg}}$ is the clipping threshold. The student is initialized from the Open-o3-Video SFT checkpoint and trained on STGR-RL prompts, reaching peak performance at optimization step 1200.

## Key Experimental Results

### Main Results
VISD was evaluated across the demanding V-STAR video spatio-temporal reasoning benchmark and multiple long-video understanding benchmarks. V-STAR measures multi-hop grounded reasoning across two dual chains (Chain1: What–When–Where; Chain2: What–Where–When), evaluating answering accuracy (What Acc), temporal localization IoU (When), spatial localization IoU (Where), and aggregated macro scores (mAM and mLGM).

| Model | Category | What Acc (%) | When Chain1 (tIoU) | When Chain2 (tIoU) | Where Chain1 (sIoU) | Where Chain2 (sIoU) | Overall mAM | Overall mLGM |
|---|---|---|---|---|---|---|---|---|
| Gemini-2-Flash | Proprietary | 53.0 | 24.5 | 23.8 | 4.6 | 2.2 | 26.9 | 35.6 |
| GPT-4o | Proprietary | 60.8 | 16.7 | 12.8 | 6.5 | 3.0 | 26.8 | 38.2 |
| Qwen2.5-VL-7B | Open Base | 33.5 | 15.4 | 13.8 | 17.0 | 2.5 | 19.3 | 22.4 |
| Video-LLaMA3 | Open Baseline | 41.9 | 23.0 | 23.1 | 0.9 | 0.2 | 21.7 | 27.0 |
| LLaVA-Video | Open Baseline | 49.5 | 10.5 | 12.2 | 1.9 | 1.3 | 20.8 | 27.3 |
| Open-o3-Video-7B | Strong RL | 60.1 | 25.0 | 23.6 | 25.6 | 5.6 | 33.4 | 45.8 |
| VisionCoach-7B | Strong RL | 61.2 | 25.4 | 25.4 | 27.1 | 5.3 | 34.3 | 47.5 |
| **VISD (Ours)** | Distilled RL | **61.9** | **26.8** | **27.2** | **26.7** | **6.3** | **35.1** | **48.9** |
| Gain vs. Qwen2.5-VL | - | +28.4 | +11.4 | +13.4 | +9.7 | +3.8 | +15.8 | +26.5 |

On general video understanding benchmarks spanning WorldSense, VideoMMMU, LongVideo-Reason-eval (LRR), and TVGBench, VISD attains an average score of 48.0, substantially outperforming Open-o3-Video-7B (44.9) and VisionCoach-7B (46.2). In Video-MME-v2 (64 frames without subtitles), VISD achieves a non-linear score of 9.4 and an average accuracy of 23.8%, leading all open-source 7B-scale models.

### Ablation Study
The ablation experiments isolate the impact of structured judge feedback, teacher parameter synchronization strategies, and candidate support configurations, recording final training metrics (averaged across the final 100 steps) and downstream benchmark performances.

| Configuration Variant | Structured Feedback | Teacher Strategy | Credit Support | Final Reward | Final Ans. Acc | Grad Norm | V-STAR mAM | V-STAR mLGM | General Avg. Score |
|---|---|---|---|---|---|---|---|---|---|
| **VISD Full Configuration (Ours)** | **Yes** | **EMA** | **Top-$K$** | **2.318** | **0.571** | **3.58** | **35.1** | **48.9** | **48.0** |
| w/o Structured Feedback (Answers only) | No | EMA | Top-$K$ | 2.280 | 0.565 | 2.63 | 33.1 | 45.3 | 46.8 |
| Current-Policy Teacher | Yes | Current | Top-$K$ | 2.228 | 0.557 | 3.49 | 32.5 | 44.8 | 46.3 |
| Periodic Sync Teacher (Sync-10) | Yes | Sync-10 | Top-$K$ | 2.253 | 0.558 | 11.63 | 31.2 | 42.8 | 44.1 |
| Sampled-Token Credit | Yes | EMA | Single Token | - | - | - | 34.0 | 47.0 | 47.7 |

### Key Findings
- **Structured Feedback Delivers Core Diagnostic Utility**: Removing judge feedback while retaining ground-truth answer conditioning causes V-STAR mAM to drop by 2.0 points (35.1 to 33.1) and general video reasoning average by 1.2 points. This confirms that structured spatial-temporal failure diagnosis provides qualitative guidance that raw answer conditioning cannot replicate.
- **EMA Teacher Is Crucial for Gradient Stability**: A periodically synchronized teacher (Sync-10) causes severe gradient instability once teacher weight annealing completes, with gradient norms spiking to 11.63 (compared to 3.58 for EMA) and grounding performance collapsing. EMA effectively smooths high-frequency policy fluctuations.
- **Nearly $2\times$ Acceleration in Convergence**: Baseline models Open-o3-Video and VisionCoach require over 2300 optimization steps to reach full convergence. In contrast, VISD achieves superior accuracy and grounding at step 1200 (~50% optimization steps), demonstrating the sample efficiency of structured token-level supervision.

## Highlights & Insights
- **Decoupled Optimization Retains RL Unbiasedness**: By restricting teacher privileged guidance purely to the magnitude multiplier of the policy gradient while binding the update direction to verifier rewards, VISD enjoys dense supervision without gradient conflict or policy collapse.
- **Explicit Multimodal Decomposition**: Rather than treating reasoning as an opaque textual stream, VISD explicitly decomposes video evaluation into answer correctness, logical progression, and physical bounding box/interval alignment, bridging symbolic reasoning with vision grounding.
- **Zero Inference Overhead**: All judge diagnostic evaluations and teacher replay passes are strictly restricted to the offline credit assignment phase during training; test-time deployment remains a clean, standard autoregressive inference model.

## Limitations & Future Work
- **Reliance on External Judge Inference**: Generating structured process feedback during training relies on capable judge models (e.g., GPT-5.4), introducing non-trivial rollout evaluation costs despite halving optimization steps. Future work could investigate self-judging or distilling lightweight verifiers.
- **Extension to Unconstrained Real-World Video QA**: Present benchmarks focus on standardized multiple-choice questions with explicit bounding boxes or timestamps; scaling VISD to open-ended, noisy video conversations warrants deeper exploration.
- **Dynamic Action Transition Modeling**: The feedback evaluates discrete keyframes and temporal spans; extending feedback to continuous motion dynamics and physical causal transitions represents a compelling future direction.

## Related Work & Insights
- **vs Open-o3-Video / VisionCoach**: While these methods establish grounded video reasoning via sequence-level RLVR, their scalar rewards struggle with token credit attribution in long trajectories. VISD introduces structured self-distillation to achieve superior grounding with half the training steps.
- **vs RLSD (Self-Distilled RLVR)**: RLSD established direction–magnitude decoupling for scientific text reasoning. VISD generalizes this paradigm to multimodal video reasoning, introducing video-aware judge feedback that explicitly captures spatio-temporal grounding errors.
- **vs Conventional Knowledge Distillation**: Traditional KD optimizes distribution matching via KL divergence against a separate static teacher, often restricting model capacity. VISD utilizes on-policy replay with an EMA teacher and no KL penalty, preserving RL exploration while boosting sample efficiency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of structured spatio-temporal diagnosis with direction–magnitude decoupled reinforcement learning]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across V-STAR, Video-MME-v2, Charades-STA, and general video benchmarks with meticulous ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural narrative, rigorous mathematical formulation, and thorough analysis]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical and principled training blueprint for sample-efficient reasoning in multimodal foundation models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Self-Critical Distillation Network for Video-based Commonsense Captioning](../../CVPR2026/vlm_reasoning/self-critical_distillation_network_for_video-based_commonsense_captioning.md)
- [\[NeurIPS 2026\] CoLVR: Enhancing Exploratory Latent Visual Reasoning via Contrastive Optimization](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/colvr_enhancing_exploratory_latent_visual_reasoning_via_contrastive_optimization/)
- [\[NeurIPS 2026\] Reason in the Words You Speak: Idiolectal Paraphrasing Off-Policy Traces for Reasoning Distillation in VideoLLMs](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/reason_in_the_words_you_speak_idiolectal_paraphrasing_off-policy_traces_for_reas/)
- [\[NeurIPS 2026\] Think, Then Score: Decoupled Reasoning and Scoring for Video Reward Modeling](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/think_then_score_decoupled_reasoning_and_scoring_for_video_reward_modeling/)
- [\[CVPR 2026\] Reinforcing Structured Chain-of-Thought for Video Understanding](../../CVPR2026/vlm_reasoning/reinforcing_structured_chain-of-thought_for_video_understanding.md)

</div>

<!-- RELATED:END -->
