---
title: >-
  [Paper Note] GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction
description: >-
  [NeurIPS 2026][3D Vision][KV Cache Eviction] A training-free geometry-hierarchical online token eviction framework for streaming 3D reconstruction, cutting KV cache by nearly half while maintaining quality and achieving 1.75x speedup.
tags:
  - 3D Reconstruction & Rendering
  - 3D Vision
  - 3D Reconstruction
  - KV Cache Compression
  - Streaming Inference
date: 2026-10-27
content_hash: 9961957c1f0e150b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec/) for clean math rendering, diagrams, and cross-venue search.

# GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15852](https://arxiv.org/abs/2605.15852)  
**OpenReview**: [https://openreview.net/forum?id=qhHNkQs6l0](https://openreview.net/forum?id=qhHNkQs6l0)  
**Code**: [https://github.com/lokiniuniu/GHOST](https://github.com/lokiniuniu/GHOST)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: Streaming 3D Reconstruction, KV Cache Compression, Geometry-Hierarchical Scoring, Token Eviction, Layer-Wise Budget Allocation  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec/)  

## TL;DR
Addressing the linear KV cache expansion bottleneck in long-sequence monocular streaming 3D reconstruction, GHOST introduces a training-free geometry-hierarchical online token eviction framework that leverages the model's own pose, depth, and point confidence predictions for dual-level pruning, combined with special-token privilege protection and cosine-similarity-guided layer-wise budgeting to reduce memory by nearly half and deliver 1.75× speedup without reconstruction degradation.

## Background & Motivation
Feed-forward transformer models for monocular 3D reconstruction (such as DUSt3R and VGGT) predict dense depth maps, 3D point maps, and camera poses in a single forward pass. However, when scaled to long video sequences, joint cross-frame attention exhibits quadratic computational and memory complexity with respect to sequence length, causing out-of-memory (OOM) failures. To enable continuous streaming reconstruction, StreamVGGT introduces an incremental causal processing paradigm that maintains a growing key-value (KV) cache, while InfiniteVGGT introduces token eviction by discarding tokens whose keys are least similar to the current query frame once a fixed cache budget is exceeded.

Nevertheless, relying solely on key similarity or attention scores has fundamental limitations for 3D geometric tasks. Attention weights computed against the current query frame cannot reflect the long-term geometric utility of historical observations in global scene reconstruction. Empirical analysis shows that the Spearman correlation between key-similarity scores and camera pose change is merely -0.07, and that with depth gradient variance is only -0.31. Consequently, key frames capturing distinctive camera trajectories or rich structural boundaries are frequently discarded simply because they lack visual overlap with the current viewpoint, inducing structural drift and scene voids. Furthermore, existing pipelines uniformly partition the KV cache budget across all transformer layers, ignoring the significant heterogeneity in layer-wise transformation strengths.

This paper's key insight is that monocular 3D reconstruction models natively output rich multi-modal geometric signals—including camera poses, depth maps, and point confidence—at every forward step. These predictions can serve as reliable groundings for evaluating token importance online without requiring extra network passes or heuristics. **The core idea is to establish a geometry-hierarchical dual-level importance scoring scheme decomposing importance into viewpoint-level and patch-level components, combine it with deterministic privilege protection for camera and register tokens, and guide layer-wise budget allocation via offline cosine similarity profiling, realizing efficient training-free streaming 3D reconstruction.**

## Method

### Overall Architecture
GHOST operates on top of a streaming 3D reconstruction foundation model (e.g., StreamVGGT). For each incoming video frame, the model takes $N_p$ visual patch tokens prepended with $p_0 = 1 + R$ special tokens (1 camera token $\mathbf{c}_t$ and $R$ register tokens $\mathbf{r}_t^i$), maintaining per-layer KV caches with a total capacity of $B_{\text{total}}$. GHOST operates in two stages: an offline profiling stage and an online streaming eviction stage. In the offline stage, forward hooks measure input-output cosine similarities across transformer layers to determine non-uniform per-layer KV cache budgets. In the online stage, as new frames arrive and cause the cache to exceed the layer budget, GHOST evaluates token importance by combining viewpoint-level geometric informativeness (pose displacement, depth variance, and temporal recency) with patch-level reconstruction confidence (feature saliency, depth confidence, and point confidence). Deterministic privilege bonuses are applied to special tokens, and low-importance tokens are dynamically evicted.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming Video Frames<br/>Incremental causal arrival"] --> B["Offline Layer-Wise Profiling<br/>Assess transformation strength"]
    B --> C["Geometry-Hierarchical Scoring<br/>Integrate viewpoint and patch signals"]
    C --> D["Special-Token Privilege<br/>Deterministic protection for pose"]
    D --> E["Dynamic KV Cache Eviction<br/>Prune redundant tokens per layer"]
    E --> F["High-Fidelity 3D Geometry<br/>Predict dense points, depth, and poses"]
```

### Key Designs

**1. Geometry-Hierarchical Dual-Level Importance Scoring: Decoupled Viewpoint Priors and Patch Confidences**
Standard attention-based token selection relies entirely on localized query-key matches and fails to assess long-term geometric contributions. GHOST decomposes token importance into a viewpoint-level geometric prior and a patch-level reconstruction quality metric using signals derived entirely from the model's own outputs.
At the frame level, the score $s_{\text{frame}}(t)$ integrates camera motion, depth gradient variance, and temporal recency. Camera motion is quantified as $s_{\text{cam}}(t) = \|\mathbf{T}_t - \mathbf{T}_{t-1}\|_2 + 1 - |\frac{\mathbf{q}}{\|\mathbf{q}\|}_t \cdot \frac{\mathbf{q}}{\|\mathbf{q}\|}_{t-1}|$, penalizing translational and rotational proximity to prioritize novel viewpoints. Structural complexity is captured by the depth gradient variance $s_{\text{geo}}(t) = \operatorname{Var}(\|\nabla d_t\|)$, retaining frames with rich geometric edges over featureless surfaces. Temporal recency is modeled as $s_{\text{temp}}(t) = t / T_{\text{cur}}$. Each raw component is mapped through a sigmoid $\sigma(\cdot)$ and normalized by the maximum across all currently cached frames $\mathcal{T}$:
$$s_{\text{frame}}(t) = \frac{w_{\text{cam}}\sigma(s_{\text{cam}}(t)) + w_{\text{geo}}\sigma(s_{\text{geo}}(t)) + w_{\text{temp}}\sigma(s_{\text{temp}}(t))}{\max_{t'\in\mathcal{T}}\left(w_{\text{cam}}\sigma(s_{\text{cam}}(t')) + w_{\text{geo}}\sigma(s_{\text{geo}}(t')) + w_{\text{temp}}\sigma(s_{\text{temp}}(t'))\right) + \epsilon}$$
At the token level, the score $s_{\text{token}}(t, p)$ integrates visual feature saliency $s_{\text{sal}}(t, p) = \sqrt{\|\delta_x \mathbf{F}_t(p)\|^2 + \|\delta_y \mathbf{F}_t(p)\|^2}$ alongside model-predicted depth confidence $c_t^d(p)$ and point confidence $c_t^p(p)$. The two levels are aggregated into a composite score:
$$\phi(t, p) = w_f s_{\text{frame}}(t) + w_k s_{\text{token}}(t, p)$$
This formulation guarantees that retained tokens originate from geometrically indispensable viewpoints while capturing reliable structural patches within those views.

**2. Special-Token Privilege Mechanism: Deterministic Safeguarding Against Global Pose Collapse**
In vision-transformer-based streaming reconstruction, special tokens (the camera token $\mathbf{c}_t$ and register tokens $\mathbf{r}_t^i$) encode global scene coordinates and structural priors. Because special tokens do not represent local image patches, their feature gradient saliency is negligible. Under unconstrained token eviction, they are vulnerable to premature eviction, leading to camera tracking failure and coordinate collapse.
To preserve global context, GHOST establishes a deterministic privilege boost for special tokens:
$$\phi(t, p_{\mathrm{sp}}) = s_{\text{frame}}(t) + \Delta_{\text{boost}} + \epsilon_{\text{tb}} \cdot r_{p_{\mathrm{sp}}}$$
With $\Delta_{\text{boost}} = 0.3$, since the normalized score $\phi(t, p) \in [0, 1]$ for visual patches, all special tokens are mathematically guaranteed to rank above every visual patch token. An infinitesimal tiebreaker $\epsilon_{\text{tb}} = 10^{-6}$ indexed by the token rank $r_{p_{\mathrm{sp}}} \in \{0, 1, \dots, p_0 - 1\}$ (0 for camera, $1 \dots R$ for registers) enforces a reproducible, deterministic eviction sequence within the special-token group.

**3. Cosine-Similarity-Guided Layer-Wise Budget Allocation: Exploiting Transformation Heterogeneity**
Prior long-sequence vision transformers enforce uniform KV cache budgets across layers ($B_\ell = B_{\text{total}} / L$), ignoring transformation heterogeneity. Certain transformer blocks produce output representations nearly identical to their inputs, allowing aggressive token compression without degrading downstream representations. Conversely, bottleneck layers carrying cross-frame feature fusion require larger token budgets.
GHOST profiles layer transformation strengths offline on representative sequences by computing the mean cosine similarity between block inputs $\mathbf{x}_\ell$ and outputs $\mathbf{y}_\ell$: $\bar{\rho}_\ell = \frac{1}{|S|}\sum_{s\in S}\frac{\langle\mathbf{x}_\ell^{(s)}, \mathbf{y}_\ell^{(s)}\rangle}{\|\mathbf{x}_\ell^{(s)}\|\|\mathbf{y}_\ell^{(s)}\|}$. Using transformation strength $a_\ell = 1 - \bar{\rho}_\ell$ as the importance metric, layer budgets are distributed using temperature parameter $\tau$:
$$\pi_\ell = \frac{\exp(a_\ell / \tau)}{\sum_{\ell'} \exp(a_{\ell'} / \tau)}, \qquad B_\ell = \lfloor \pi_\ell \cdot B_{\text{total}} \rfloor$$
Across a 24-layer backbone, early layers (1–9) exhibit near-identity transformations ($\bar{\rho} \approx 0.95 \sim 1.00$) and receive restricted budgets, whereas layer 15 has the lowest similarity ($\bar{\rho} \approx 0.61$) and receives the largest budget (86,000 tokens). This redistribution incurs zero runtime overhead and significantly boosts memory efficiency.

## Key Experimental Results

### Main Results
GHOST is evaluated on Bonn, 7-Scenes, NRGBD, and the long-sequence benchmark Long3D (ranging up to 9,545 frames). Quantitative results on 7-Scenes and NRGBD across varying sequence lengths demonstrate clear advantages in reconstruction Accuracy, Completeness, and Normal Consistency (NC):

| Benchmark & Length | Metric | GHOST (Ours) | InfiniteVGGT | TTT3R | Point3R | CUT3R |
|--------------------|--------|--------------|--------------|-------|---------|-------|
| 7-Scenes (300 frames) | Acc Mean ↓ / Med ↓ | **0.023 / 0.006** | 0.040 / 0.015 | 0.041 / 0.025 | 0.047 / 0.027 | 0.135 / 0.091 |
| 7-Scenes (300 frames) | Comp Mean ↓ / Med ↓ | **0.022 / 0.004** | 0.025 / 0.005 | 0.024 / 0.005 | 0.029 / 0.011 | 0.071 / 0.032 |
| 7-Scenes (300 frames) | NC Mean ↑ / Med ↑ | **0.573 / 0.612** | 0.570 / 0.607 | 0.565 / 0.599 | 0.563 / 0.596 | 0.543 / 0.562 |
| NRGBD (300 frames) | Acc Mean ↓ / Med ↓ | **0.046 / 0.020** | 0.051 / 0.032 | 0.103 / 0.045 | 0.076 / 0.043 | 0.224 / 0.126 |
| NRGBD (300 frames) | Comp Mean ↓ / Med ↓ | **0.025 / 0.003** | 0.022 / 0.005 | 0.025 / 0.005 | 0.014 / 0.005 | 0.074 / 0.012 |
| NRGBD (300 frames) | NC Mean ↑ / Med ↑ | **0.690 / 0.835** | 0.649 / 0.756 | 0.608 / 0.673 | 0.618 / 0.695 | 0.579 / 0.624 |
| 7-Scenes (500 frames) | Acc Mean ↓ / Med ↓ | **0.027 / 0.006** | 0.043 / 0.018 | 0.062 / 0.036 | 0.063 / 0.026 | 0.183 / 0.130 |
| 7-Scenes (500 frames) | NC Mean ↑ / Med ↑ | **0.565 / 0.595** | 0.561 / 0.593 | 0.552 / 0.577 | 0.555 / 0.583 | 0.530 / 0.543 |
| NRGBD (500 frames) | Acc Mean ↓ / Med ↓ | **0.045 / 0.021** | 0.080 / 0.054 | 0.165 / 0.084 | 0.113 / 0.048 | 0.326 / 0.243 |
| NRGBD (500 frames) | NC Mean ↑ / Med ↑ | **0.672 / 0.781** | 0.643 / 0.746 | 0.594 / 0.648 | 0.613 / 0.684 | 0.556 / 0.582 |

On the Long3D benchmark across thousands of frames, GHOST consistently achieves superior geometric accuracy and normal consistency:

| Scene (Frame Count) | Metric | GHOST (Ours) | InfiniteVGGT | TTT3R | CUT3R |
|---------------------|--------|--------------|--------------|-------|-------|
| Classroom (2128) | Acc Mean ↓ / NC Mean ↑ / CD ↓ | **0.332 / 0.592 / 0.197** | 0.357 / 0.576 / 0.207 | 0.396 / 0.530 / 0.239 | 0.496 / 0.520 / 0.291 |
| Dormitory (4208) | Acc Mean ↓ / NC Mean ↑ / CD ↓ | **1.135 / 0.541 / 0.996** | 1.438 / 0.526 / 1.007 | 1.965 / 0.515 / 1.147 | 1.800 / 0.501 / 1.102 |
| Library (4726) | Acc Mean ↓ / NC Mean ↑ / CD ↓ | **0.745 / 0.514 / 0.834** | 1.121 / 0.508 / 0.846 | 2.175 / 0.494 / 1.303 | 1.907 / 0.504 / 1.050 |
| Badminton Court (6067) | Acc Mean ↓ / NC Mean ↑ / CD ↓ | **1.312 / 0.531 / 1.612** | 1.843 / 0.510 / 1.848 | 2.791 / 0.509 / 2.975 | 2.489 / 0.495 / 4.146 |
| Academic Building (9545) | Acc Mean ↓ / NC Mean ↑ / CD ↓ | **4.325 / 0.511 / 3.251** | 5.733 / 0.495 / 3.470 | 7.710 / 0.513 / 6.951 | 8.062 / 0.496 / 4.638 |

On Bonn, GHOST reduces Abs Rel depth errors across 200–500 frames to 0.054 / 0.062 / 0.064 / 0.061, while offline VGGT and unconstrained StreamVGGT suffer out-of-memory errors on all sequences.

### Ablation Study
Ablations on 7-Scenes (300 frames) dissect layer budget allocation strategies and special-token boosting:

| Configuration / Strategy | Acc ↓ | Comp ↓ | NC ↑ | NC Med ↑ | Computational Note |
|--------------------------|-------|--------|------|----------|-------------------|
| Uniform allocation | 0.027 | 0.023 | 0.565 | 0.608 | Equal per-layer budget |
| Fisher information | 0.033 | 0.024 | 0.570 | 0.610 | Requires backward pass |
| Gradient magnitude | 0.028 | 0.023 | 0.568 | 0.611 | First-order gradient |
| Hessian saliency | 0.026 | 0.022 | 0.566 | 0.608 | Second-order curvature |
| Magnitude pruning | 0.025 | 0.023 | 0.571 | 0.606 | Weight magnitude heuristic |
| **Cosine similarity (GHOST Default)** | **0.023** | **0.022** | **0.573** | **0.612** | Forward profiling, no gradients |
| w/o special-token boost ($\Delta_{\text{boost}} = 0$) | 0.026 | 0.025 | 0.566 | 0.599 | Special tokens compete with patches |
| GHOST default ($\Delta_{\text{boost}} = 0.3$) | **0.023** | **0.022** | **0.573** | **0.612** | Guaranteed special-token retention |

Budget scaling sensitivity on 7-Scenes (300 frames):

| Method & Budget ($B_{\text{total}}$) | Acc ↓ | Comp ↓ | NC ↑ | KV Cache (GB) | Speedup |
|-------------------------------------|-------|--------|------|---------------|---------|
| InfiniteVGGT (1,200,000) | 0.040 | 0.025 | 0.570 | 6.94 GB | 1.00× |
| GHOST (1,000,000) | 0.023 | 0.022 | 0.573 | 5.80 GB | 1.38× |
| GHOST (800,000) | 0.024 | 0.022 | 0.573 | 4.65 GB | 1.53× |
| GHOST (600,000) | 0.041 | 0.029 | 0.568 | **3.51 GB (-49%)** | **1.75×** |

### Key Findings
- **Geometry Grounding Prevents Degradation**: On NRGBD, as sequences expand from 300 to 500 frames, InfiniteVGGT degrades sharply (Acc Mean increases from 0.051 to 0.080, a 56.9% drop) due to attention-based eviction discarding critical past viewpoints. In contrast, GHOST retains stable performance (Acc Mean 0.046 to 0.045) across all sequence lengths.
- **Layer Heterogeneity Governs Budget Utility**: Profiling reveals that layer 15 undergoes substantial transformation ($\bar{\rho} \approx 0.61$), requiring up to 86,000 tokens, whereas layers 1–9 have near-identity similarity ($\bar{\rho} \approx 0.95 \sim 1.00$). Allocating budgets by cosine similarity outperforms Fisher and gradient criteria while requiring no backward passes.
- **Superior Trade-off at Half Budget**: At $B = 600,000$ (a 50% budget cut), GHOST matches the accuracy of InfiniteVGGT operating at full $B = 1,200,000$ budget (0.041 vs. 0.040), while reducing KV cache memory from 6.94 GB to 3.51 GB and accelerating inference by 1.75×.

## Highlights & Insights
- **Repurposing 3D Geometry Outputs for Context Pruning**: Rather than restricting cache eviction to internal attention heuristics, GHOST uses native model outputs—poses, depth variance, and confidence—as direct physical indicators of token utility.
- **Deterministic Boost Eliminates Trajectory Drift**: Applying a simple constant offset $\Delta_{\text{boost}}$ guarantees that non-spatial special tokens are never evicted, resolving global coordinate drift without architectural modifications or retraining.
- **Gradient-Free Layer Profiling**: Demonstrates that simple offline cosine similarity profiling effectively pinpoints representational bottlenecks across transformer layers, providing an efficient alternative to gradient-based pruning methods.

## Limitations & Future Work
- **Reliance on Base Model Confidence Calibration**: The eviction criteria depend on the accuracy of the model's depth and point confidence maps. In catastrophic failure modes (e.g., severe motion blur or extreme underexposure), miscalibrated high-confidence predictions could lead to suboptimal token retention.
- **Static Layer Budget Partitioning**: The offline cosine similarity profile is static across sequences, which may not dynamically adapt to dramatic shifts in scene complexity.
- **Future Directions**: Exploring real-time cross-layer token budget shifting and extending geometry-guided token eviction to streaming 3D Gaussian Splatting (3DGS) or neural radiance fields (NeRF).

## Related Work & Insights
- **vs StreamVGGT & VGGT**: VGGT uses joint cross-frame attention that triggers OOM errors on long sequences; StreamVGGT implements causal streaming but lacks cache pruning, resulting in linear memory growth. GHOST provides memory-bounded streaming with bounded KV caches.
- **vs InfiniteVGGT**: InfiniteVGGT ranks historical tokens by key-space cosine similarity to the current query, which is uncorrelated with camera trajectory changes ($\rho = -0.07$). GHOST leverages multi-modal 3D geometric signals and non-uniform layer budgeting, outperforming InfiniteVGGT across benchmarks.
- **vs LLM KV Cache Eviction (StreamingLLM, H2O, SnapKV)**: Existing language model methods rely on attention sinks and heavy-hitter heuristics that lack 3D spatial grounding. GHOST establishes physical geometry as a superior eviction guide for vision transformers.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering the use of multi-modal 3D geometry predictions for training-free KV cache eviction and layer-wise budgeting]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across 7-Scenes, NRGBD, Bonn, and the 9k+ frame Long3D benchmark with extensive ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation supported by statistical correlation analyses and well-structured mathematical formulations]
- Value: ⭐⭐⭐⭐⭐ [High practical impact for robotics, embodied AI, and edge-device streaming 3D vision]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction](horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction.md)
- [\[ECCV 2026\] OVGGT: O(1) Constant-Cost Streaming Visual Geometry Transformer](https://en.papernotes.org/ECCV2026/3d_reconstruction/ovggt_o1_constant-cost_streaming_visual_geometry_transformer/)
- [\[NeurIPS 2026\] PLANING: A Loosely Coupled Triangle-Gaussian Framework for Streaming 3D Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/planing_a_loosely_coupled_triangle-gaussian_framework_for_streaming_3d_reconstru/)
- [\[ICLR 2026\] ARTDECO: High-Fidelity Online 3D Reconstruction with Hierarchical Gaussian Structure + Feed-forward Priors](https://en.papernotes.org/ICLR2026/3d_reconstruction/artdeco_toward_high-fidelity_on-the-fly_reconstruction_with_hierarchical_gaussia/)
- [\[ICLR 2026\] Streaming Visual Geometry Transformer](https://en.papernotes.org/ICLR2026/3d_reconstruction/streaming_visual_geometry_transformer/)

</div>

<!-- RELATED:END -->
