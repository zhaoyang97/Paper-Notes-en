---
title: >-
  [Paper Note] Parallel Decoding Distillation for Fast Image and Video Generation
description: >-
  [ICLR 2027][Video Generation][Parallel Decoding Distillation] Distills image and video flow models into 4-8 NFE generators via multi-head parallel velocity prediction, on-policy Runge-Kutta regression, and inference-time layer fusion without VSD, GANs, or JVPs.
tags:
  - ICLR 2027
  - Video Generation
  - Parallel Decoding Distillation
  - Flow Matching
  - Few-Step Generation
date: 2026-12-18
content_hash: 3abba69a085d23fa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# Parallel Decoding Distillation for Fast Image and Video Generation

**Conference**: ICLR 2027  
**arXiv**: [2607.26004](https://arxiv.org/abs/2607.26004)  
**OpenReview**: [https://openreview.net/forum?id=mkncGn42Ir](https://openreview.net/forum?id=mkncGn42Ir)  
**Paper**: [Project Page](https://research.nvidia.com/labs/genair/pdd)  
**Area**: Video Generation  
**Keywords**: parallel decoding distillation, flow matching, few-step video generation, trajectory distillation, data-free distillation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/](https://en.papernotes.org/ICLR2027/video_generation/parallel_decoding_distillation_for_fast_image_and_video_generation/)  

## TL;DR
This paper introduces Parallel Decoding Distillation (PDD), a pure trajectory-based distillation method that augments a pretrained flow backbone with multiple linear heads to predict consecutive sub-interval mean velocities in a single pass, trained via an on-policy MSE regression against teacher Runge-Kutta steps without VSD, GAN losses, or JVPs, achieving SOTA 4-8 NFE generation with substantially higher diversity across Wan2.1, LTX-2.3, and Qwen-Image.

## Background & Motivation
Large-scale diffusion and flow matching models now power frontier text-to-image (e.g., Qwen-Image), text-to-video (e.g., Wan2.1), and joint audio-video generation (e.g., LTX-2.3). However, deterministic ODE sampling still requires tens to hundreds of network evaluations per sample, making latency and compute the primary obstacle for real-time video synthesis, interactive editing, and world modeling. Existing distillation approaches split into two families: trajectory-based methods that compress sequential solver steps, and distribution-based methods that align marginal distributions directly.

While trajectory-based methods such as progressive distillation, consistency models, and continuous-time flow maps have progressed on images, scaling them to large video generators has remained difficult due to quality degradation, multi-stage training, or reliance on expensive Jacobian-vector products (JVPs) and brittle finite-difference approximations. Consequently, large-scale video distillation has been dominated by distribution-based approaches like DMD2, rCM, and AnyFlow that rely on variational score distillation (VSD) or adversarial losses. Yet these methods require alternating optimization across extra networks, heavy memory footprints, and delicate hyperparameter tuning, and they suffer from mode collapse that shrinks output diversity and dampens motion.

Rather than collapsing many steps into a single jump via derivative regression or attaching an expressive policy head as in Pi-Flow, this work reframes few-step distillation on a fixed discrete time grid as parallel multi-interval prediction. **Core idea: discretize the flow time domain into blocks of sub-intervals, replicate only the final linear projection of a pretrained backbone to predict all intra-block mean velocities in one forward pass, supervise them with an on-policy MSE loss against teacher Runge-Kutta steps (supporting data-free training without JVPs or VSD), and fuse the block's linear heads into a single zero-overhead layer at inference to support variable NFEs.**

## Method

### Overall Architecture
PDD discretizes the deterministic flow ODE interval $[0, 1]$ into a fixed grid of $N$ sub-intervals and groups consecutive sub-intervals into blocks of size $L$. The student keeps the exact pretrained teacher backbone and replicates only the final linear layer $N$ times, once per grid interval. During training, a single student evaluation produces the mean velocities for every sub-interval in the block, rolls out the intra-block states, and matches a randomly sampled sub-interval against a teacher Euler or Midpoint step via MSE. At inference time, the $L$ linear heads spanning each block are fused offline into a single weighted linear layer, advancing the state by $L$ intervals per forward pass to sample in $N/L$ NFEs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial noise or path state"] --> B["Multi-Head Parallel Architecture<br/>Shared backbone + N linear heads"]
    B --> C["Block-Wise Parallel Decoding<br/>Single pass predicts L sub-interval velocities"]
    C -->|Training| D["On-Policy Regression & Data-Free Rollout<br/>Simulate block states and match teacher RK target"]
    C -->|Inference| E["Inference-Time Layer Fusion<br/>Merge block weights for zero-overhead jump"]
    E --> F["N/L-step image or video sample"]
```

### Key Designs

**1. Multi-Head Parallel Architecture: enabling variable-NFE distillation without dual time conditioning**

Continuous-time flow maps must condition the network on a second time coordinate to support arbitrary step sizes, which alters the pretrained interface, whereas Pi-Flow attaches a Gaussian mixture policy head restricted to a fixed NFE budget. PDD preserves the teacher backbone verbatim and expands only the final linear layer into $N$ parallel linear projections—one for each interval on the discrete time grid—initialized by copying the teacher's pretrained output weights.

Because each head is tied to a specific grid interval, one backbone forward pass at starting time $t_n$ yields the predictions for any subsequent block size $L$. By configuring a minimum block size $L_{\min}$ and maximum block size $L_{\max}$ during training—sampling block starts at multiples of $L_{\min}$ and supervising random intra-block indices up to $n + L_{\max} - 1$—a single distilled checkpoint natively supports multiple inference budgets (e.g., 1/2/4/8 or 2/4/8 NFE) without introducing extra time embeddings or auxiliary networks.

**2. Block-Wise Parallel Decoding: decomposing long-horizon mean velocities into parallel sub-interval steps**

Directly regressing a single velocity over a long horizon requires either multi-stage progressive schedules or JVP-based derivative constraints to capture trajectory curvature. PDD exploits the fact that for a deterministic flow ODE, the entire trajectory over $[t_n, t_{n+L}]$ is uniquely determined by the initial state $X_n$. Instead of collapsing the interval prematurely, the parallel decoder predicts the mean velocity of each fine-grained sub-interval inside the block simultaneously from $X_n$.

Accumulating these parallel predictions weighted by each sub-interval's step size traces the intra-block parallelized process and directly gives the block-step update rule:

$$\bar{X}_{n+L} = X_n + \sum_{k=n}^{n+L-1} (t_{k+1} - t_k)\,\bar{u}_n^\theta(k \mid X_n)$$

This decomposition allows the model to represent curved, non-trivial trajectories within each block—confirmed empirically by intra-block curvature comparisons against the Wan2.1 14B teacher—without forcing straight-line approximations or computing higher-order derivatives.

**3. On-Policy Regression & Data-Free Rollout: scalable JVP-free and VSD-free training**

Precomputing full teacher trajectories for high-resolution video is prohibitively expensive, while distribution-matching objectives suffer from unstable alternating updates and mode collapse. PDD uses a single on-policy regression objective: starting from $X_n$, the student predicts all intra-block velocities in one pass, advances to a randomly chosen intra-block state $\bar{X}_k$, applies stop-gradient to $\bar{X}_k$, and regresses the $k$-th predicted velocity onto a single teacher Runge-Kutta step (Euler or Midpoint):

$$\mathcal{L}_{\text{PD}}(\theta) = \mathbb{E}\left[\left\|\bar{u}_n^\theta(k \mid X_n) - u_k\left(\text{sg}(\bar{X}_k)\right)\right\|^2\right]$$

The authors prove (Proposition 1) that the global minimizer of this objective recovers the exact teacher trajectory across every grid point up to the controllable Runge-Kutta discretization error, requiring only one student evaluation and 1-2 teacher evaluations per step. Moreover, because curated high-resolution image and video datasets are often unavailable, PDD introduces an online data-free variant: starting from Gaussian noise, each iteration reuses the student's parallel output both to compute the PD loss and to advance the carried state by $L_{\min}$ intervals under stop-gradient until reaching the end of the grid, eliminating the need for real data entirely.

**4. Inference-Time Layer Fusion: zero extra compute and equivalence to flow maps**

Although training evaluates individual linear heads to construct intermediate states $\bar{X}_k$, sampling only needs the net displacement across the full block $[t_n, t_{n+L}]$. Because all $L$ heads act linearly on the same shared backbone hidden state, their step-size weighted sum collapses into a single fused linear layer prior to inference:

$$W_{n:n+L}^\theta = \sum_{k=n}^{n+L-1} \frac{t_{k+1} - t_k}{t_{n+L} - t_n}\, W_k^\theta$$

Consequently, PDD incurs zero additional FLOPs compared to the base model during generation and stores only one fused output layer per block. Theoretically, this fused projection predicts the full-interval mean velocity, showing that the shared backbone learns a flow-map representation in expectation while avoiding JVPs and finite differences.

### Loss & Training
All models are trained with AdamW and zero weight decay, folding teacher guidance—standard CFG as well as LTX-2.3's cross-modal and spatiotemporal skip guidance—directly into the teacher target velocity $u_k$ so the student requires no extra unconditional passes at inference. On ImageNet-256, PDD uses a uniform time grid ($N=128$ for Euler, $N=64$ for Midpoint), learning rate $5\times 10^{-5}$, batch size 2048, EMA 0.99995, and 300k iterations on real data. On Qwen-Image, Wan2.1, and LTX-2.3, PDD runs data-free training with shifted time grids $t_n = \text{shift}_s(n/N)$ ($N=256$ for Euler, $N=128$ for Midpoint) and learning rate $1\times 10^{-5}$: Qwen-Image uses $s=5$, $w=4$, batch size 2048; Wan2.1 uses $s=6$, $w=5$, batch size 256, with unconditional single-layer skipping (layer 10 for 1.3B, layer 12 for 14B); LTX-2.3 uses $s=10$, batch size 2048, averages separate audio and video PD losses, and trains for just 250 iterations.

## Key Experimental Results

### Main Results
On text-to-video generation with Wan2.1 (1.3B and 14B), PDD is evaluated on VBench and on diversity measured by mean pairwise cosine and L2 distances across 5 generated videos per prompt in V-JEPA 2 and VideoMAE V2 feature spaces. Despite using no distribution-matching loss, PDD achieves top video quality and substantially stronger diversity than VSD-based baselines.

| Model / Method | NFE | VBench Overall↑ | VBench Quality↑ | VBench Semantic↑ | V-JEPA 2 Cos↑ | VideoMAE V2 Cos↑ |
|----------------|-----|-----------------|-----------------|------------------|---------------|------------------|
| Wan 1.3B Teacher (UniPC) | 50×2 | 83.77 | 84.90 | 79.22 | 0.1254 | 0.02681 |
| Wan 1.3B rCM† | 4 | 84.43 | 85.38 | 80.63 | - | - |
| Wan 1.3B AnyFlow | 4 | 84.45 | 85.22 | 81.34 | 0.0704 | 0.01029 |
| Wan 1.3B DMD2 (FastGen) | 4 | 84.69 | 86.14 | 78.87 | 0.0833 | 0.01646 |
| **Wan 1.3B PDD - Midpoint (Ours)** | 4 | **84.94** | **86.45** | 78.91 | **0.1032** | **0.02054** |
| Wan 14B Teacher (UniPC) | 50×2 | 83.90 | 84.56 | 81.24 | 0.1263 | 0.02497 |
| Wan 14B AnyFlow | 4 | **84.95** | 85.70 | **81.92** | 0.0786 | **0.01297** |
| Wan 14B DMD2 (FastGen) | 4 | 84.40 | 85.16 | 81.34 | 0.0568 | 0.00945 |
| **Wan 14B PDD-short - Midpoint (Ours)** | 4 | 84.92 | **85.71** | 81.77 | 0.0791 | 0.01247 |
| **Wan 14B PDD-long - Midpoint (Ours)** | 4 | 84.69 | 85.69 | 80.71 | **0.0846** | 0.01264 |
| Wan 14B AnyFlow | 8 | **85.08** | 85.78 | **82.28** | 0.0765 | 0.01278 |
| **Wan 14B PDD-short - Midpoint (Ours)** | 8 | 84.96 | **85.83** | 81.44 | 0.0816 | 0.01276 |
| **Wan 14B PDD-long - Midpoint (Ours)** | 8 | 84.70 | 85.77 | 80.41 | **0.0868** | **0.01314** |

On text-to-image generation with Qwen-Image (20B), PDD achieves the highest overall scores across OneIG-EN, DPG-Bench, and GenEval at 2, 4, and 8 NFE while avoiding the severe diversity collapse exhibited by DMD2 (Lightning-v2).

| Method (Qwen-Image 20B) | NFE | OneIG-EN↑ | DPG-Bench↑ | GenEval↑ | HPSv2↑ | PickScore↑ | OneIG Diversity↑ |
|-------------------------|-----|-----------|------------|----------|--------|------------|------------------|
| Teacher (Euler) | 50×2 | 0.537 | 88.30 | 0.86 | 30.83 | 22.78 | 0.200 |
| TwinFlow | 2 | 0.493 | 86.67 | 0.82 | 29.86 | 22.26 | 0.131 |
| **PDD - Midpoint (Ours)** | 2 | **0.516** | **88.10** | **0.86** | **30.15** | **22.66** | 0.177 |
| DMD2 (Lightning-v2) | 4 | 0.524 | 88.25 | 0.85 | **32.34** | **22.98** | 0.095 |
| Pi-Flow | 4 | 0.533 | 88.11 | 0.85 | 30.94 | 22.67 | 0.182 |
| **PDD - Euler (Ours)** | 4 | 0.535 | 88.45 | **0.86** | 31.05 | 22.72 | **0.192** |
| **PDD - Midpoint (Ours)** | 4 | **0.538** | **88.66** | **0.86** | 31.33 | 22.86 | 0.174 |
| DMD2 (Lightning-v2) | 8 | 0.526 | 88.20 | 0.84 | **32.35** | **22.95** | 0.109 |
| Pi-Flow | 8 | 0.536 | 87.90 | 0.84 | 31.09 | 22.55 | 0.186 |
| **PDD - Midpoint (Ours)** | 8 | **0.541** | 88.46 | 0.85 | 31.56 | 22.86 | 0.181 |

On class-conditional ImageNet-256 (SiT-XL+REPA, $w=2.9$, 1 NFE), PDD-Midpoint reaches 2.69 FID, outperforming Pi-Flow (2.85) while trailing FreeFlow (1.45), which relies on an auxiliary network and does not share PDD's multi-NFE simplicity. On the 22B joint audio-video LTX-2.3 model (704×1280, 10s at 24 FPS), data-free PDD trained for only 250 iterations outperforms the official 8-step distilled checkpoint in a 300-pair Gemini 3.1 Pro Preview evaluation across four axes (142 wins, 35 ties, 123 losses; mean score 2.62 vs. 2.59).

### Ablation Study
The paper analyzes teacher solver order (Euler vs. Midpoint under matched teacher evaluation budgets), training duration (short 200 iterations vs. long 3k iterations), and variable-NFE scaling from a single checkpoint:

| Config | Task & Budget | Metric | Note |
|--------|---------------|--------|------|
| Solver: PDD - Euler | ImageNet-256 (1 NFE) | FID 2.73 | 1st-order target, accumulated over 2 sub-intervals |
| Solver: PDD - Midpoint | ImageNet-256 (1 NFE) | FID **2.69** | 2nd-order target gives cleaner mean-velocity supervision |
| Solver: PDD - Euler | Wan 1.3B (4 NFE) | VBench 84.44 / V-JEPA2 0.1018 | slightly lower quality and diversity than Midpoint |
| Solver: PDD - Midpoint | Wan 1.3B (4 NFE) | VBench **84.94** / V-JEPA2 **0.1032** | consistently outperforms Euler across image and video |
| Horizon: PDD-short (200 iter) | Wan 14B (4 NFE) | VBench **84.92** / V-JEPA2 0.0791 | fast convergence with highest VBench overall score |
| Horizon: PDD-long (3k iter) | Wan 14B (4 NFE) | VBench 84.69 / V-JEPA2 **0.0846** | higher diversity and stronger motion dynamic degree |
| Variable NFE: 2 → 4 → 8 NFE | Qwen-Image (Midpoint) | OneIG 0.516 → 0.538 → **0.541** | smooth quality scaling from a single distilled model |

### Key Findings
- **Higher-order teacher targets consistently help**: Under matched teacher compute, Midpoint supervision outperforms Euler across ImageNet-256, Qwen-Image, and Wan2.1, though Euler retains slightly higher OneIG diversity on Qwen-Image (0.192 vs. 0.174 at 4 NFE).
- **Time reparameterization and batch size matter most**: PDD converges stably across hyperparameters without alternating-loss oscillations, with the shift scale $s$ and large batch sizes (256-2048) being the primary levers for final quality.
- **Preserved diversity and motion**: Although DMD2 scores higher on human-preference proxies like HPSv2 (32.34 vs. 31.33 at 4 NFE), it collapses OneIG diversity by nearly half (0.095 vs. 0.174-0.192) and produces more static videos; PDD closely tracks the teacher's curved trajectories and yields richer motion and higher V-JEPA 2 / VideoMAE V2 diversity.
- **Guidance trade-off across NFEs**: On ImageNet-256 at $w=2.9$, FID rises slightly at 8 NFE compared to 4 NFE; lowering the guidance scale removes the 8-NFE degradation at the expense of slightly higher FID at 1-2 NFE.

## Highlights & Insights
- **Replacing derivative regression with parallel linear heads**: Decomposing a block's mean velocity into parallel sub-interval predictions removes JVPs and finite differences entirely, while inference-time layer fusion collapses the enlarged head back to zero extra runtime cost.
- **First pure trajectory-based few-step distillation for large video models**: Conventional wisdom held that VSD or GAN losses were indispensable for 4-8 step video generation; PDD demonstrates that pure on-policy MSE regression against Runge-Kutta targets suffices even at 14B-22B scale and converges in a few hundred data-free iterations.
- **Pathway to adaptive inference-time block sizing**: Because one backbone pass exposes predictions for multiple upcoming intervals, a verifier or confidence criterion could dynamically choose larger blocks along smooth trajectory segments and smaller blocks where curvature is high—a principle that may also generalize to discrete autoregressive or diffusion language models.

## Limitations & Future Work
- **Large-scale evaluation is exclusively data-free**: Beyond ImageNet-256, all large text-to-image and video experiments rely on data-free rollouts; evaluating PDD in data-dependent regimes and measuring how much additional quality real data unlocks remain open.
- **Single-step (1 NFE) gap**: On ImageNet-256 at 1 NFE, PDD-Midpoint (FID 2.69) trails specialized single-step distillation such as FreeFlow (1.45), indicating room for improvement in the extreme one-step regime.
- **Fixed grid design and large-batch compute**: The discrete grid size $N$ and shift schedule $s$ must be chosen up front, and strong results rely on large batch sizes (256-2048); additionally, LTX-2.3 evaluation relies primarily on VLM judging rather than standardized automated audio-visual benchmarks.

## Related Work & Insights
- **vs Pi-Flow**: Both methods leverage the determinism of intra-block trajectories given the initial state, but Pi-Flow fits continuous-time instantaneous velocities with a Gaussian mixture policy head restricted to a fixed NFE; PDD discretizes the grid with linear heads to regress numerical mean velocities, achieving simpler training, zero inference overhead via layer fusion, and variable NFE support.
- **vs Flow Map / MeanFlow / Align Your Flow**: Continuous-time flow map methods condition on two time coordinates $(t, s)$ and rely on costly JVPs or unstable finite differences; PDD learns an equivalent interval mean-velocity representation through $N$ grid-indexed linear heads without dual time conditioning or higher-order derivatives.
- **vs DMD2 / rCM / AnyFlow**: Distribution-matching and hybrid score-regularized distillers dominate prior video acceleration but suffer from alternating multi-network optimization, high memory usage, and mode collapse; PDD drops VSD and adversarial losses altogether, matching or beating video quality while substantially improving diversity and motion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing flow-map distillation as multi-head parallel sub-interval decoding with inference-time layer fusion is clean, original, and theoretically well-grounded.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers ImageNet-256, 20B text-to-image, 1.3B/14B text-to-video, and 22B audio-video generation, though data-dependent large-scale ablations and automated LTX-2.3 metrics are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, restrained notation, clear PyTorch pseudocode, and a lucid connection to Lagrangian flow maps.
- Value: ⭐⭐⭐⭐⭐ A simple, memory-efficient, data-free, and plug-and-play distillation recipe with immediate practical impact on large-scale video and multimodal generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)
- [\[CVPR 2026\] Transition Matching Distillation for Fast Video Generation](../../CVPR2026/video_generation/transition_matching_distillation_for_fast_video_generation.md)
- [\[NeurIPS 2026\] CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](../../NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation.md)
- [\[ICCV 2025\] Generating, Fast and Slow: Scalable Parallel Video Generation with Video Interface Networks](../../ICCV2025/video_generation/generating_fast_and_slow_scalable_parallel_video_generation_with_video_interface.md)
- [\[ICLR 2027\] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation](enhancing_autoregressive_video_generation_via_representation_adversarial_distill.md)

</div>

<!-- RELATED:END -->
