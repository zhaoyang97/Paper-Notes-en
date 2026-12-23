---
title: >-
  [Paper Note] Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction
description: >-
  [NeurIPS 2026][3D Vision][Streaming 3D Reconstruction] Factorizes geometric propagation into a spatio-temporal influence kernel with channel-wise linear attention to achieve stable long-horizon streaming reconstruction over 10,000 frames.
tags:
  - 3D Reconstruction & Rendering
  - 3D Vision
  - Streaming 3D Reconstruction
  - Linear Attention
  - Camera Tracking
date: 2026-10-27
content_hash: fc87f3aabcb66ab3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23889](https://arxiv.org/abs/2605.23889)  
**Code**: [https://3dagentworld.github.io/horizonstream/](https://3dagentworld.github.io/horizonstream/)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: streaming 3D reconstruction, geometric attention mechanism, long-horizon generalization, linear attention, metric scale estimation  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction/)  

## TL;DR
Addressing the long-sequence drift and collapse in streaming 3D reconstruction caused by uniform temporal decay of history, HorizonStream factorizes geometric propagation into a spatio-temporal evidence influence kernel, using channel-wise decaying geometric linear attention to sustain an $O(1)$ recurrent state that enables stable generalization up to 10,000+ frames from 48-frame training clips.

## Background & Motivation
Online 3D reconstruction from continuous video streams requires estimating camera poses and scene geometry under strict causal and bounded-memory constraints, serving as an indispensable capability for robotics, embodied AI, and autonomous driving. While traditional visual odometry or SLAM pipelines suffer from computational bottlenecks due to iterative optimization, recent feed-forward visual geometry models (such as DUSt3R and VGGT) excel in offline scenarios but rely heavily on non-causal bidirectional full attention. When existing streaming architectures introduce causal attention to long sequence streams, they invariably encounter severe trajectory drift, high-frequency pose jitter, and even complete geometric collapse.

The root cause behind these failures lies in a fundamental structural flaw: prevailing streaming frameworks manage historical context purely by recency, completely overlooking the intrinsic temporal heterogeneity of 3D geometric evidence. During streaming mapping, distinct types of geometric evidence exhibit radically different lifespans: fine-grained 2D-3D pixel correspondences are transient and quickly become obsolete due to viewpoint motion (short lifetime), whereas global metric scale and rigid structural regularities must remain persistent and stable across the entire sequence (long lifetime). Existing models enforce a uniform propagation rule across all features—sliding windows apply hard cutoffs that discard valuable long-range context, causal softmax attention induces attention sinks and $O(t)$ KV-cache explosion, and ungated recurrent updates suffer from heavy-tailed error accumulation and state contamination.

This work formalizes geometric propagation through a spatio-temporal evidence influence kernel, tracing various long-sequence failure modes to pathological kernel geometries. **Core idea: factorize the geometric influence kernel into a long-range temporal factor and a short-range spatial factor—Geometric Linear Attention with channel-wise exponential decay sustains a bounded $O(1)$ recurrent state across windows, Geometric Local Attention with spatiotemporal RoPE performs robust dense matching within local windows, and Metric Readout Tokens directly recover metric scale and rigid pose from the persistent geometric state.**

## Method

### Overall Architecture
HorizonStream operates strictly causally on streaming video frames. The backbone is built on ViT-L initialized with VGGT and DINOv2 visual features, processing incoming frames within a sliding window of length $W$ (default $W=10$). The architecture alternates intra-frame self-attention and cross-frame interactions, explicitly decomposing the temporal influence mechanism into a spatio-temporal evidence influence kernel:

$$K(t, i) = K_{\mathrm{spatial}}(t, i) \cdot K_{\mathrm{time}}(t, i)$$

Here, $K_{\mathrm{time}}$ uses Geometric Linear Attention with learned channel-wise decay rates to maintain an $O(1)$ recurrent state matrix $\mathbf{S}_t \in \mathbb{R}^{d \times d}$ across windows; $K_{\mathrm{spatial}}$ uses Geometric Local Attention with head-wise reliability gates to perform reliable matching within the local window while suppressing attention sinks; finally, Metric Readout Tokens (MRT) query the persistent state to infer absolute metric scale, allowing the relative pose fusion network to predict globally consistent camera trajectories and dense depth maps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Causal Video Stream<br/>Sliding Window W Frames"] --> B["Geometric Local Attention<br/>Spatiotemporal RoPE + Head Reliability Gating"]
    B --> C["Geometric Linear Attention<br/>Channel-wise Decay Updating O(1) Recurrent State"]
    C --> D["Metric Readout Tokens & Pose Fusion<br/>MRT Scale Recovery + Multi-token Relative Pose Consensus"]
    D --> E["Streaming 3D Output<br/>Camera Trajectory SE(3) + Metric Depth + Point Cloud"]
```

### Key Designs

**1. Geometric Linear Attention: Bounded Multi-Timescale Memory via Discounted State Estimation**
To prevent the linear norm growth and permanent initial-state contamination (zero-forgetting contamination) seen in conventional linear attention and test-time training (TTT) on open-ended streams, this module introduces a discounted geometric state estimation objective:

$$\mathbf{S}_t = \mathrm{diag}(\boldsymbol{\gamma}_t) \mathbf{S}_{t-1} + \phi(\mathbf{k}_t) \tilde{\mathbf{v}}_t^{\top}$$

The retention vector $\boldsymbol{\gamma}_t = \sigma(\mathbf{W}_{\gamma} \mathbf{x}_t + \mathbf{b}_{\gamma}) \in (0, 1)^d$ is predicted dynamically from frame features. Each channel $c$ is assigned an individual half-life and effective memory horizon $\tau^{(c)} = -1 / \log \bar{\gamma}^{(c)}$. This learned spectrum naturally partitions the recurrent state into fast-adapting channels (low $\gamma$, rapidly updating local correspondence and transient motion) and slow-adapting channels (high $\gamma$, preserving global structural context and metric scale). Theoretical analysis confirms that when $\bar{\gamma} < 1$, the Frobenius norm of $\mathbf{S}_t$ is strictly bounded ($\limsup_{t\to\infty} \|\mathbf{S}_t\|_F \le B_k B_v / (1-\bar{\gamma})$), and initial state artifacts decay exponentially to zero without requiring disruptive hard cache resets.

**2. Geometric Local Attention: Spatiotemporal RoPE and Head-Wise Output Gating**
Within local windows, compressed linear memory alone cannot provide the fine-grained visual correspondence required for precise metric tracking. This module computes the spatial factor $K_{\mathrm{spatial}}$ via full attention and enhances it in two ways: first, Rotary Position Embedding (RoPE) is extended across three orthogonal axes (time, height, width), partitioning query and key vectors into thirds and rotating them along each coordinate to inject relative spatiotemporal offsets; second, a head-wise reliability gate $g_h = \sigma(\mathbf{W}_g \bar{\mathbf{x}} + b_g)$ computed from window-pooled features adaptively re-weights the output of each attention head. This gate filters out noisy matches caused by repetitive textures or dynamic motions and suppresses attention sinks, preventing corrupted features from entering the global recurrent memory.

**3. Metric Readout Tokens and Relative Pose Fusion: Scale-Consistent Rigid Pose Decoupling**
Standard autoregressive streaming systems typically chain relative poses sequentially between consecutive keyframes, causing catastrophic scale and rotation drift over long horizons. HorizonStream equips each frame with a learnable Metric Readout Token (MRT) that bypasses spatiotemporal positional encoding ($\pi=(0,0,0)$). The MRT interacts directly with the high-retention channels of the persistent state in Geometric Linear Attention, allowing a lightweight MLP head to predict an absolute scale factor $\hat{s} = \exp(g(\mathbf{z}^{\mathrm{metric}}))$ to rescale translation $\hat{\mathbf{t}} = \hat{s} \cdot \hat{\mathbf{t}}^{\mathrm{raw}}$ and depth $\hat{D} = \hat{s} \cdot \hat{D}^{\mathrm{raw}}$. For camera poses, a multi-token consensus transformer jointly processes all pose tokens in the local window across multiple residual refinement iterations, generating smooth consensus poses relative to the window context rather than relying on noisy single-step extrapolation.

### Loss & Training
The overall model is trained end-to-end using a multi-task geometric supervision objective:

$$\mathcal{L} = \lambda_{\mathrm{pose}} \mathcal{L}_{\mathrm{pose}} + \lambda_{\mathrm{depth}} \mathcal{L}_{\mathrm{depth}} + \lambda_{\mathrm{scale}} \mathcal{L}_{\mathrm{scale}}$$

where translation and depth predictions are normalized by geometric scale factors; the depth loss uses confidence-weighted SmoothL1; and the metric scale loss is applied exclusively to training samples with calibrated real-world scale. The training setup mirrors causal inference: using 24 diverse indoor, outdoor, and synthetic datasets, training proceeds in two stages using 48-frame video clips processed sequentially in 21-frame chunks with sliding states. This confirms that the model learns unbounded long-horizon extrapolation dynamics purely from short-sequence training.

## Key Experimental Results

### Main Results
HorizonStream is evaluated across extensive indoor and outdoor benchmarks under full-length causal video streaming, including KITTI (long-range driving trajectories), VBR (Rome city-scale ultra-long sequences exceeding 10,000 frames), and dense reconstruction benchmarks (ETH3D and Oxford Spires).

**Table 1: Mean Absolute Trajectory Error (ATE, in meters ↓) on KITTI Benchmark**

| Paradigm | Method | Mean ATE (m) ↓ | Memory Complexity | Requires State Reset |
|---|---|---|---|---|
| Optimization-based | COLMAP | 37.79 | $O(N^2)$ | No |
| Optimization-based | DROID-SLAM | 50.71 | $O(W)$ | No |
| Offline Feed-forward | VGGT-Long | 25.94 | $O(N)$ chunked | No |
| Offline Feed-forward | LoGeR* (opt.) | 16.35 | $O(N)$ | Yes |
| Streaming Feed-forward | STream3R | 227.77 | $O(1)$ | No |
| Streaming Feed-forward | StreamVGGT | 226.15 | $O(1)$ | No |
| Streaming Feed-forward | CUT3R (w/o refresh) | 209.78 | $O(1)$ | No |
| Streaming Feed-forward | CUT3R (w/ refresh) | 91.62 | $O(1)$ | Yes |
| Streaming Feed-forward | TTT3R (w/ refresh) | 72.86 | $O(1)$ | Yes |
| Streaming Feed-forward | LongStream | 51.90 | $O(1)$ | Yes |
| Streaming Feed-forward | Lingbot-map | 25.29 | $O(N)$ keyframes | No |
| **Streaming (Ours)** | **HorizonStream** | **19.75** | **$O(1)$** | **No** |
| **Streaming (Ours)** | **HorizonStream w/ LC** | **16.44** | **$O(1)$** | **No** |

**Table 2: Dense Multi-View 3D Reconstruction: Chamfer Distance (CD ↓) and F1-Score (↑)**

| Method | ETH3D (CD ↓) | ETH3D (F1@0.25 ↑) | Oxford (CD ↓) | Oxford (F1@4 ↑) | 7Scenes (CD ↓) | 7Scenes (F1@0.25 ↑) |
|---|---|---|---|---|---|---|
| StreamVGGT | 1.86 | 0.14 | 15.45 | 0.27 | 6.23 | 0.66 |
| STream3R | 1.81 | 0.14 | 15.44 | 0.26 | 6.31 | 0.72 |
| CUT3R | 0.41 | 0.60 | 8.22 | 0.41 | 6.35 | 0.48 |
| TTT3R | 0.43 | 0.59 | 9.95 | 0.30 | 6.63 | 0.48 |
| InfiniteVGGT | 0.46 | 0.61 | 9.65 | 0.43 | 6.43 | 0.69 |
| LongStream | 0.77 | 0.55 | 6.28 | 0.55 | 2.26 | 0.64 |
| Lingbot-map | 0.37 | 0.68 | 8.69 | 0.43 | 6.33 | 0.72 |
| **HorizonStream (Ours)** | **0.32** | **0.74** | **4.97** | **0.89** | **2.98** | **0.93** |

### Ablation Study
The contribution of each component is evaluated across varying sequence lengths (80, 200, and 1000 frames) on the vKITTI2 benchmark.

**Table 3: Ablation Analysis on vKITTI2 Trajectory ATE (m ↓) Across Horizon Lengths**

| Configuration | 80 frames ATE (m) ↓ | 200 frames ATE (m) ↓ | 1000 frames ATE (m) ↓ | Note |
|---|---|---|---|---|
| **Full model** | **0.42** | **0.71** | **1.20** | Full proposed architecture |
| w/o Geometric Linear Attention | 0.83 | 2.06 | 5.38 | Lacks cross-window memory; error increases by 348% |
| w/o channel-wise gating | 0.67 | 1.43 | 3.21 | Single scalar decay ruins multi-timescale retention |
| replace with TTT-like fast weights | 0.58 | 1.56 | 3.96 | Ungated accumulation contaminates state over time |
| w/o Geometric Local Attention | 0.78 | 2.64 | 7.46 | Severe tracking collapse within local windows |
| w/o head-wise output gating | 0.61 | 1.74 | 4.06 | Vulnerable to attention sinks and noisy matching |
| w/o Spatiotemporal RoPE (2D only) | 0.64 | 1.22 | 2.58 | Loses cross-frame space-time geometric inductive bias |
| w/o Metric Readout Tokens (MRT) | 0.55 | 1.32 | 3.34 | Scale drifts severely across extended rollouts |
| single-token pose (no aggregation) | 0.51 | 1.10 | 2.67 | Decreased resilience against local frame jitter |

### Key Findings
- Geometric Linear Attention with channel-wise retention is essential for ultra-long stability: while removing channel gating causes moderate degradation on short 80-frame clips (0.42m to 0.67m), the error surges by nearly 3x at 1000 frames (1.20m to 3.21m), confirming that diverse geometric cues require independent decay horizons.
- Drawbacks of hard cache refreshing: baseline methods like CUT3R and TTT3R without cache refresh diverge completely on long streams (KITTI ATE > 200m). Periodic state resets prevent collapse but break global trajectory continuity; HorizonStream eliminates resets entirely via bounded exponential decay.
- Extreme scaling on 10,000+ frame sequences: on the VBR benchmark spanning up to 18,846 frames per trajectory, HorizonStream achieves an average ATE of 25.30m, outperforming all streaming feed-forward baselines and approaching offline optimization-based LoGeR* (25.24m).

## Highlights & Insights
- **Unifying long-sequence failures via kernel pathology**: Rather than applying ad-hoc heuristics, the paper rigorously formulates streaming geometric propagation through evidence influence kernels and proves why causal softmax attention and ungated recurrence inevitably collapse under the Geometric Attention Dilution theorem and Zero-Forgetting Contamination proposition.
- **Continuous retention spectrum via diagonal linear attention**: By parameterizing decay as a simple diagonal matrix multiplication $\mathrm{diag}(\boldsymbol{\gamma}_t) \mathbf{S}_{t-1}$, multi-timescale geometric retention is achieved with strictly $O(1)$ memory complexity and linear computational cost.
- **Short-to-long extrapolation**: Models trained on sequences of just 48 frames stably generalize to continuous video streams spanning over 10,000 to 18,000 frames without experiencing memory growth or trajectory degradation.

## Limitations & Future Work
- **High-frequency detail capacity under repeated revisits**: The authors note that the fixed-capacity $O(1)$ recurrent state may lose fine-grained local visual details in massive environments with frequent revisits, necessitating external loop closure for global trajectory refinement.
- **Sensitivity to dynamic foregrounds**: The formulation assumes a static physical world; substantial moving objects in streaming video can corrupt local geometric matching and pollute the recurrent state.
- **End-to-end loop closure integration**: Loop closure is currently handled via a decoupled pose graph optimization module; integrating revisit constraints directly into the linear attention recurrence remains an exciting open avenue.

## Related Work & Insights
- **vs LongStream (CVPR 2026)**: While LongStream also identifies attention sinks and state saturation, it relies on periodic cache refresh that discards accumulated geometric history at boundaries. HorizonStream employs smooth, continuous channel-wise decay to retain scale and structure while forgetting transient noise without cache reset.
- **vs CUT3R / TTT3R**: These methods use un-discounted recurrent updates or test-time training ($\gamma \equiv 1$), causing persistent initial-state contamination and unbounded memory drift. HorizonStream equips recurrent updates with discounted state estimation, bridging TTT and gated linear attention.
- **vs Lingbot-map (2026)**: Lingbot-map expands context through keyframe memory, which achieves low overall drift but produces noticeable frame-to-frame pose jitter over long sequences; HorizonStream ensures temporally smooth trajectories via relative pose fusion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates streaming reconstruction as a spatio-temporal influence kernel factorization; channel-wise geometric linear attention provides an elegant theoretical and practical solution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 9 diverse indoor and outdoor benchmarks spanning from short clips to 18,000-frame sequences, backed by rigorous mathematical proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and compelling figures.
- Value: ⭐⭐⭐⭐⭐ Establishes a scalable, constant-memory, linear-time feed-forward foundation for real-time 3D perception in embodied AI and robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] LONG3R: Long Sequence Streaming 3D Reconstruction](https://en.papernotes.org/ICCV2025/3d_reconstruction/long3r_long_sequence_streaming_3d_reconstruction/)
- [\[NeurIPS 2026\] PLANING: A Loosely Coupled Triangle-Gaussian Framework for Streaming 3D Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/planing_a_loosely_coupled_triangle-gaussian_framework_for_streaming_3d_reconstru/)
- [\[NeurIPS 2026\] GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction](ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec.md)
- [\[CVPR 2025\] Horizon-GS: Unified 3D Gaussian Splatting for Large-Scale Aerial-to-Ground Scenes](https://en.papernotes.org/CVPR2025/3d_reconstruction/horizon-gs_unified_3d_gaussian_splatting_for_large-scale_aerial-to-ground_scenes/)
- [\[NeurIPS 2026\] Fast 4D Mesh Generation by Spatio-Temporal Attention Chains](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/fast_4d_mesh_generation_by_spatio-temporal_attention_chains/)

</div>

<!-- RELATED:END -->
