---
title: >-
  [Paper Note] RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO
description: >-
  [NeurIPS 2026][Video Generation][Autoregressive Video Extrapolation] RAVEN repacks self rollouts into interleaved clean endpoints and noisy states for end-to-end history supervision, paired with CM-GRPO for consistent few-step RL alignment.
tags:
  - NeurIPS 2026
  - Video Generation
  - Autoregressive Video Diffusion
  - Consistency Model
  - GRPO
date: 2026-10-30
content_hash: 7d4a2c1e8b9f0a3e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo/) for clean math rendering, diagrams, and cross-venue search.

# RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15190](https://arxiv.org/abs/2605.15190)  
**Paper**: [https://arxiv.org/abs/2605.15190](https://arxiv.org/abs/2605.15190)  
**Code**: [https://yanzuo.lu/raven](https://yanzuo.lu/raven)  
**Area**: Video Generation  
**Keywords**: Autoregressive Video Generation, Video Diffusion Models, Consistency Models, GRPO, Training-Time Test  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo/](https://en.papernotes.org/NeurIPS2026/video_generation/raven_real-time_autoregressive_video_extrapolation_with_consistency-model_grpo/)  

## TL;DR
Addressing the train-test history discrepancy and the lack of end-to-end history supervision in causal autoregressive video diffusion distillation, RAVEN repacks self-rollouts into an interleaved sequence to supervise cached history representations and introduces CM-GRPO to apply online RL directly on the consistency Gaussian transition kernel, achieving leading real-time streaming video generation.

## Background & Motivation
Bidirectional video diffusion models have established dominance in visual fidelity by attending across full spatio-temporal contexts over dozens of denoising steps. However, their reliance on bidirectional attention and high sampling latency fundamentally impedes real-time interactive generation, where video must be synthesized as a continuous causal stream. This limitation has motivated causal autoregressive architectures that extrapolate future video chunks from past frames. To bridge the capability gap between compact causal students and high-capacity bidirectional teachers, asymmetric distillation transfers bidirectional generative priors into few-step causal generators, enabling real-time inference while preserving visual fidelity.

A critical vulnerability in causal video distillation lies in how historical chunks are represented and reused across the autoregressive horizon. At inference time, every generated chunk enters the key-value cache and becomes the conditioning context for all subsequent predictions. Existing training paradigms fail to reconcile this dependency: Teacher Forcing conditions on ground-truth video chunks, leaving the generator blind to its own compounding rollout errors; Diffusion Forcing perturbs historical prefixes with independently sampled noise levels, creating an artificial context distribution that deviates from test-time inference; and Self Forcing generates historical context through student rollouts but detaches the cached representations with a stop-gradient operator, withholding downstream supervision from the early history representations.

The angle of attack in this work is to establish genuine training-time inference alignment without unrolling full backpropagation through time. Autoregressive distillation already generates self-rollout trajectories during critic training, providing the exact context encountered at inference. By reorganizing these sampled states, downstream chunk losses can directly backpropagate into the history construction used for subsequent predictions. Furthermore, for post-training alignment, existing flow-based RL methods rely on Euler-Maruyama discretization of an auxiliary SDE, introducing an artificial discrepancy with the deterministic ODE or consistency sampler used at inference. **Core idea: repack self-rollout states into an interleaved sequence of clean historical endpoints and noisy denoising states to supervise history representations end-to-end under causal attention, and formulate CM-GRPO directly on the conditional Gaussian transition kernel inherent to consistency sampling, eliminating auxiliary stochastic sampling processes.**

## Method

### Overall Architecture
RAVEN builds upon an asymmetric distillation framework alternating between critic optimization and generator updates. In the fake-score stage, the frozen causal student performs autoregressive self-rollouts using a few-step consistency sampler to produce full denoising trajectories and clean endpoints, which are noised to train a bidirectional fake-score critic. In the generator stage, rather than discarding these rollout states or detaching them, RAVEN repacks them into an interleaved sequence where clean endpoints serve as causal context and noisy states serve as supervised targets. The student processes this sequence in a single forward pass, receiving reverse-KL score gradients evaluated by the bidirectional teacher and fake-score critic. Subsequently, CM-GRPO applies online reinforcement learning directly to the consistency transition kernel to refine dynamics and visual appeal.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text Prompt + Causal KV Cache"] --> B["Self-Rollout Stage<br/>Causal generator produces chunk trajectories and clean endpoints"]
    B --> C["Interleaved Sequence Repacking and Causal Attention<br/>Clean historical endpoints interleaved with noisy denoising states"]
    C --> D["Chunk-wise Loss Scaling and Reverse-KL Distillation<br/>Gradient reweighting via future participation scores"]
    D --> E["Consistency Transition Kernel RL via CM-GRPO<br/>Policy updates on Gaussian transition kernel with group advantages"]
    E --> F["Real-Time Streaming Autoregressive Video Extrapolation"]
```

### Key Designs

**1. Interleaved Sequence Repacking and Causal Attention: end-to-end history representation learning without full BPTT**

Prior methods either optimize under perturbed training distributions or treat student history as a detached, fixed cache. RAVEN observes that the self-rollout states generated during critic updates already capture the test-time distribution. For sampling timesteps $\tau_1 > \dots > \tau_K = 0$, the student yields intermediate noisy states $\{\hat{z}_t^{(\tau_k)}\}_{k=1}^K$ and clean endpoints $\hat{x}_t = \hat{z}_t^{(0)}$. For a sampled denoising level $u \in \{\tau_1, \dots, \tau_{K-1}\}$, RAVEN assembles an interleaved sequence:
$$\mathcal{I}_u = \bigl(\hat{z}_1^{(u)}, \hat{x}_1, \hat{z}_2^{(u)}, \hat{x}_2, \ldots, \hat{z}_{T-1}^{(u)}, \hat{x}_{T-1}, \hat{z}_T^{(u)}\bigr)$$
Here, the clean endpoints $\hat{x}_{<t}$ constitute the causal history $h_t^{\mathrm{RAVEN}} = \mathcal{H}(\hat{x}_{<t})$ for subsequent chunks, while the noisy states $\hat{z}_t^{(u)}$ act as supervised denoising targets. Because both context and targets pass through the model within a single forward pass under a causal attention mask, gradients from later chunk losses propagate directly through the cached representations of earlier clean endpoints. This teaches the network to construct historical features that actively benefit long-range extrapolation while avoiding the memory footprint of backpropagating through iterative ODE steps.

**2. Chunk-wise Loss Scaling: balancing asymmetric temporal roles along the autoregressive horizon**

In an autoregressive sequence, earlier chunks condition on limited context and serve as the structural anchor for all subsequent frames, whereas later chunks condition on rich accumulated history but are vulnerable to compounding drift. Uniform loss averaging fails to accommodate this temporal asymmetry. RAVEN defines a future participation score for chunk $j$ across a sequence of $J$ chunks as the fraction of remaining supervised elements:
$$p_j = \frac{\sum_{k=j}^J m_k}{\sum_{k=1}^J m_k}$$
This score monotonically decreases from chunk $1$ to chunk $J$. Passing this profile through a weighting function $g_\eta$ produces raw weights $\tilde{w}_{1:J} = g_\eta(\mathcal{P})$. RAVEN employs a shifted schedule $\pi_\alpha(p) = \alpha p / [1 + (\alpha - 1) p]$ evaluated on the inverted coordinates $p_J / p_j$ with $\alpha = -1$. Normalized per-chunk weights preserve the mean element-wise loss scale while shifting gradient emphasis toward later chunks where drift accumulates, significantly boosting visual stability over long extrapolations.

**3. Consistency Transition Kernel RL via CM-GRPO: aligning policy optimization with the inference sampler**

Prior diffusion RL frameworks such as Flow-GRPO convert deterministic flow ODEs into reverse SDEs and apply Euler-Maruyama discretization to obtain a tractable Gaussian policy kernel. However, this auxiliary stochasticity does not exist in the deterministic or consistency sampler used at inference, creating a training-test discrepancy. In contrast, a consistency sampling step from noise level $u$ to a lower level $s$ draws $\tilde{z}^{(s)} = \alpha_s \hat{x}_\theta + \sigma_s \epsilon$ from the predicted clean endpoint $\hat{x}_\theta = f_\theta(\tilde{z}^{(u)}, u, c)$. This transition naturally defines an isotropic Gaussian policy kernel:
$$\pi_\theta\bigl(\tilde{z}^{(s)} \mid \tilde{z}^{(u)}, c\bigr) = \mathcal{N}\bigl(\tilde{z}^{(s)}; \alpha_s \hat{x}_\theta, \sigma_s^2 I\bigr)$$
CM-GRPO leverages this native kernel directly. For a group of $G$ rollouts evaluated by composite rewards with group-relative advantage $\hat{A}_i$, the advantage-weighted policy gradient with respect to $\hat{x}_\theta$ is implemented via a stop-gradient regression loss:
$$\mathcal{L}_{\mathrm{CM\text{-}GRPO}} = \mathbb{E}_{i,u,s}\left[\left\|\hat{x}_\theta - \operatorname{sg}\!\left(\hat{x}_\theta + \frac{\hat{A}_i \alpha_s}{2\sigma_s^2} \bigl(\tilde{z}_i^{(s)} - \alpha_s \hat{x}_\theta\bigr)\right)\right\|^2\right]$$
The gradient of this regression objective identically recovers the consistency policy gradient, eliminating auxiliary diffusion noise parameters and perfectly matching the inference sampling mechanics.

### Loss & Training
During the RAVEN distillation phase, the causal generator processes the interleaved sequence $\mathcal{I}_u$ and computes student endpoints $\hat{x}_\theta$. A perturbation step produces $\hat{z}^{(s)}$, which is evaluated by the frozen bidirectional teacher $f_\psi$ and the fake-score critic $f_\phi$ to compute the Distribution Matching Distillation (DMD) loss:
$$\ell = \left\|\hat{x}_\theta - \operatorname{sg}\!\left(\hat{x}_\theta + \frac{\hat{x}_\psi - \hat{x}_\phi}{\|\hat{x}_\theta - \hat{x}_\psi\|_1}\right)\right\|^2$$
The total distillation loss combines chunk losses weighted by future participation scores: $\mathcal{L}_{\mathrm{DMD}} = \sum_t w_t \ell_t / \sum_t w_t m_t$. Training alternates with a TTUR ratio of 2 (critic updated twice per generator update). In the CM-GRPO stage, low-rank adaptation (LoRA rank 256) is applied to all linear layers using AdamW with learning rate $5 \times 10^{-6}$. The reward function balances motion dynamics (RAFT optical flow, AMT motion smoothness), perceptual appeal (LAION aesthetics, MUSIQ image quality), and prompt alignment (VideoReward based on Qwen2-VL), normalized via group Z-scoring.

## Key Experimental Results

### Main Results
Quantitative comparisons on the full VBench suite (6,220 prompts) with Wan2.1-T2V-1.3B base model (3 latent frames per chunk) and UnifiedReward-32B for dynamic degree:

| Method | Total Score | Qual. Score | Sem. Score | Dyn. Deg. |
|---|---|---|---|---|
| CausVid (CVPR 2025) | 83.01 | 84.18 | 78.34 | 2.340 |
| LongLive (ICLR 2026) | 83.05 | 83.70 | 80.46 | 2.277 |
| Rolling Forcing (ICLR 2026) | 83.25 | 84.00 | 80.25 | 2.536 |
| Self Forcing (NeurIPS 2025) | 84.27 | 85.10 | 80.97 | 2.543 |
| Reward Forcing (CVPR 2026) | 84.39 | 85.27 | 80.87 | 2.508 |
| Causal Forcing (ICML 2026) | 84.96 | 86.00 | 80.76 | 2.669 |
| Causal Forcing + CM-GRPO | 85.08 | 86.12 | 80.96 | 2.829 |
| **RAVEN (Ours)** | 85.15 | 86.18 | 81.04 | 2.951 |
| **RAVEN + CM-GRPO (Ours)** | **85.46** | **86.54** | **81.17** | **2.962** |

### Ablation Study

**Effect of Training-time Test history formulations (identical initialization and loss scaling):**

| Config / History Formulation | Total Score | Qual. Score | Sem. Score | Dyn. Deg. | Note |
|---|---|---|---|---|---|
| Teacher Forcing (TF) | 82.64 | 83.11 | 80.73 | 3.000 | Ground truth history; severe train-test mismatch |
| Diffusion Forcing (DF) | 84.09 | 84.75 | 81.45 | 2.743 | Perturbed prefixes; artificial noise distribution |
| Self Forcing (SF) | 84.06 | 84.68 | 81.56 | 2.347 | Detached self rollout; zero history gradient |
| DF w/ Self Rollout | 83.30 | 83.96 | 80.65 | 2.979 | Self rollout without end-to-end supervision |
| **RAVEN (Interleaved)** | **85.15** | **86.18** | **81.04** | **2.951** | End-to-end gradient flowing through cached history |

**Ablation on Consistency Policy vs Euler-Maruyama discretization (same RAVEN checkpoint):**

| Policy Interface | Total Score | Qual. Score | Sem. Score | Dyn. Deg. | Note |
|---|---|---|---|---|---|
| RAVEN baseline | 85.15 | 86.18 | 81.04 | 2.951 | Checkpoint before online RL fine-tuning |
| + EM ($\sigma=0.1, \beta=0$) | 85.06 | 86.10 | 80.92 | 2.949 | Discretized auxiliary SDE mismatch |
| + EM ($\sigma=0.4, \beta=0$) | 85.15 | 86.20 | 80.95 | 2.949 | Marginal gain on quality, stagnant motion |
| + EM ($\sigma=0.8, \beta=0$) | 85.22 | 86.31 | 80.84 | 2.951 | Larger noise slightly aids quality |
| + EM ($\sigma=0.8, \beta=0.004$) | 85.27 | 86.26 | 81.29 | 2.950 | Added reference policy KL regularization |
| **+ CM-GRPO (Native Kernel)** | **85.46** | **86.54** | **81.17** | **2.962** | Native consistency policy kernel, superior across all metrics |

### Key Findings
- **End-to-end history supervision unlocks natural motion**: Comparing Self Forcing and RAVEN reveals that while both condition on self-rollout contexts, detaching the history cache in Self Forcing severely suppresses dynamic range (2.347 vs 2.951), producing frozen artifacts. Propagating downstream DMD gradients back into clean historical endpoints allows the model to retain strong dynamics while establishing structural stability.
- **Native consistency policy avoids auxiliary noise tuning**: Adapting Flow-GRPO's Euler-Maruyama SDE to consistency models yields negligible gains and requires sensitive co-tuning of diffusion noise $\sigma$ and KL weight $\beta$. In contrast, CM-GRPO operates on the model's native conditional Gaussian transition, outperforming all EM variants without auxiliary hyper-parameter overhead.
- **Positional loss weighting counters cumulative error**: Chunk-wise loss scaling using the shifted schedule with $\alpha = -1$ concentrates supervision toward later sequence chunks, lifting the overall VBench score by ~1.3 points over early-biased profiles and preventing visual degradation over long extrapolations.

## Highlights & Insights
- **Zero-overhead BPTT approximation**: Repacking self-rollout states into an interleaved sequence converts multi-step autoregressive history supervision into a single forward pass, granting the benefits of recurrent backpropagation without its prohibitive computational cost.
- **Exact equivalence between consistency step and policy kernel**: The mathematical formulation reveals that a consistency step parameterized by a predicted clean endpoint is inherently an isotropic Gaussian policy, enabling closed-form advantage-weighted regression for online RL.
- **Balanced multi-reward Z-scoring**: Group-wise normalization across optical flow, temporal smoothness, aesthetics, and VLM preference successfully prevents high-magnitude motion metrics from dominating visual quality during RL fine-tuning.

## Limitations & Future Work
- **Context representations limited to clean latents**: The current formulation interleaves fully denoised latents as history; extending the differentiable cache to incorporate intermediate noisy latents or compressed memory tokens remains unexplored.
- **Absence of reference consistency model for KL bounds**: Because the bidirectional teacher lacks a causal consistency interface, the closed-form reference KL term cannot be actively enforced during CM-GRPO, leaving potential risk of policy drift during extensive training.
- **Evaluation restricted to open-loop video generation**: While RAVEN excels at autonomous extrapolation, testing interactive low-latency responsiveness under closed-loop control (such as real-time gaming or robotics simulation) warrants further validation.

## Related Work & Insights
- **vs CausVid / Diffusion Forcing**: CausVid injects noise into ground-truth frames, causing distribution drift during long rollouts; RAVEN trains directly on student-generated rollouts with end-to-end backpropagation.
- **vs Self Forcing**: Self Forcing stops gradients at historical chunks, crippling dynamic expressiveness; RAVEN preserves gradient paths through clean rollout endpoints.
- **vs Flow-GRPO**: Flow-GRPO relies on Euler-Maruyama discretization of an auxiliary SDE; CM-GRPO aligns policy updates directly with the native consistency transition kernel used during inference.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant interleaved repacking for gradient-flowing history context, plus native consistency kernel GRPO formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across VBench, UnifiedReward-32B, qualitative video comparisons, and meticulous ablation grids.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity in problem formulation, crisp mathematical derivations, and coherent narrative structure.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, high-performance blueprint for real-time streaming video generation and post-training RL alignment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Real-Time Motion-Controllable Autoregressive Video Diffusion](../../ICLR2026/video_generation/real-time_motion-controllable_autoregressive_video_diffusion.md)
- [\[NeurIPS 2026\] CausalCine: Real-Time Autoregressive Generation for Multi-Shot Video Narratives](causalcine_real_time_autoregressive_generation_for_multi_shot_video_narratives.md)
- [\[NeurIPS 2026\] TriTD: Tri-Partite Trajectory–Distribution Distillation for Real-Time Autoregressive Video Generation](https://en.papernotes.org/NeurIPS2026/video_generation/tritd_tri-partite_trajectorydistribution_distillation_f/)
- [\[NeurIPS 2026\] Ultra Flash: Scaling Real-Time Streaming Video Generation to High Resolutions](ultra_flash_scaling_real-time_streaming_video_generatio.md)
- [\[NeurIPS 2026\] FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization](fashionchameleon_towards_real-time_and_interactive_human-garment_video_customiza.md)

</div>

<!-- RELATED:END -->
