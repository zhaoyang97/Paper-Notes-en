---
title: >-
  [Paper Note] R^3: 3D Reconstruction via Relative Regression
description: >-
  [NeurIPS 2026][3D Vision][3D Reconstruction] R^3 reformulates feed-forward 3D reconstruction as pairwise relative pose regression with decoupled rotation and translation confidences, enabling streaming inference with bounded memory.
tags:
  - 3D Reconstruction & Rendering
  - 3D Vision
  - 3D Reconstruction
  - Relative Pose Regression
  - Streaming Reconstruction
date: 2026-10-27
content_hash: 42915cb6e5af95b7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/r3_3d_reconstruction_via_relative_regression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/r3_3d_reconstruction_via_relative_regression/) for clean math rendering, diagrams, and cross-venue search.

# $R^3$: 3D Reconstruction via Relative Regression

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26519](https://arxiv.org/abs/2605.26519)  
**Paper**: [https://arxiv.org/abs/2605.26519](https://arxiv.org/abs/2605.26519)  
**Code**: [https://kevinxu02.github.io/r3-site](https://kevinxu02.github.io/r3-site)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: 3D reconstruction, relative pose regression, feed-forward geometry models, streaming reconstruction, decoupled confidence  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/r3_3d_reconstruction_via_relative_regression/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/r3_3d_reconstruction_via_relative_regression/)  

## TL;DR
$R^3$ reformulates feed-forward 3D reconstruction as pairwise relative pose regression and downstream confidence-weighted aggregation, predicting decoupled rotation and translation confidences via a lightweight MLP to govern loss weighting, streaming pose fusion, and bounded keyframe management with a compact 372M backbone.

## Background & Motivation
Feed-forward geometry foundation models (such as DUSt3R, VGGT, $\pi^3$, and DA3) have revolutionized 3D vision by predicting dense point maps, depths, and camera poses in a single forward pass. However, existing paradigms are almost uniformly tethered to a global coordinate frame assumption: they either predict point maps in a shared canonical volume or directly regress every camera pose relative to a single temporal origin, typically fixed to the first frame. While effective for short offline video clips, this setup breaks down on long sequences and continuous streaming inputs where translation magnitudes grow unbounded over time, pushing the network far outside its training distribution and accumulating severe trajectory drift.

Recent efforts like $\pi^3$ alleviate bias toward a hard-coded temporal origin by introducing all-pair relative pose supervision during training. Nevertheless, the network output remains constrained to absolute poses within a single model-chosen world frame. This keeps the burdensome coordinate-origin selection problem inside the neural network and forces uniform gradient weighting across all camera pairs, ignoring the vast diversity in baseline, overlap, texture, and visual reliability across views. When processing long video streams, later camera views are heavily biased toward earlier frame representations without a clear signal indicating which pairwise relations to trust.

The key insight of this work is that feed-forward 3D reconstruction should focus exclusively on learning local pairwise geometric relations, treating the assembly of a global trajectory as a downstream aggregation task. Pairwise relative poses scale with the local inter-camera baseline rather than total trajectory length, naturally preserving translation invariance. **Core idea: reformulate feed-forward 3D reconstruction as pairwise relative pose regression and confidence-weighted trajectory aggregation, predicting decoupled rotation and translation confidences via a lightweight MLP as a unified primitive to drive loss weighting, streaming pose fusion, and bounded keyframe bank management.**

## Method

### Overall Architecture
$R^3$ dispenses with direct global pose regression heads, modeling the multi-view camera geometry as a fully connected directed relative pose graph. The system builds on a causal, pretrained geometry backbone (DA3) that extracts a single latent camera token $\mathbf{z}_i$ and a per-frame depth map $D_i$ for each input view. A shared, lightweight pairwise pose head ($\text{MLP}_{\text{rel}}$) processes camera token pairs $(\mathbf{z}_i, \mathbf{z}_j)$ to predict the relative transform from camera $i$ to camera $j$ alongside decoupled scalar confidences for rotation and translation:

$$(\hat{\mathbf{q}}_{i\rightarrow j},\;\hat{\mathbf{t}}_{i\rightarrow j},\;c^{\mathrm{R}}_{i\rightarrow j},\;c^{\mathrm{T}}_{i\rightarrow j})=\mathrm{MLP}_{\mathrm{rel}}([\mathbf{z}_i; \mathbf{z}_j])$$

Here, $\hat{\mathbf{q}}_{i\rightarrow j}$ is a unit quaternion for relative rotation, $\hat{\mathbf{t}}_{i\rightarrow j}$ is the relative translation vector in frame $i$'s coordinate system, and $c^{\mathrm{R}}_{i\rightarrow j}, c^{\mathrm{T}}_{i\rightarrow j} > 0$ are positive scalar confidences enforced via Softplus. The decoupled confidences serve as a unified primitive across the entire architecture: during training, they act as reliability weights in an adaptive Laplace loss; during inference, they weight pose aggregation and manage admission/eviction within an active keyframe bank.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '12px', 'lineColor': '#2B6CB0'}}}%%
flowchart TD
    A["Input Image Stream I_1, ..., I_N"] --> B["Causal Geometry Backbone (DA3)<br/>Extracts Camera Token z_i & Depth D_i"]
    B --> C["Active Context Management (C_t = {1} ∪ B_t)<br/>Feature Novelty Admission & Utility Culling"]
    C --> D["Lightweight Pairwise Pose Head (MLP_rel)<br/>Predicts Relative Pose (q, t) & Decoupled Confidences (c^R, c^T)"]
    D --> E["Confidence Gating & Outlier Filtering<br/>Detects Low-Confidence Distractors & Evicts KV Cache"]
    E --> F["Confidence-Weighted Trajectory Aggregation (Top-K / Softmax)<br/>Fuses Candidate Poses into Global T_j"]
    F --> G["Dense Global Point Cloud Output<br/>Combines Unified Trajectory & Depths"]
```

### Key Designs
**1. Decoupled Rotation and Translation Confidence: Asymmetric Reliability Modeling**  
Relative rotation and translation exhibit fundamentally distinct failure modes under typical camera trajectories. In scenarios featuring small baseline rotation or low texture, relative translation is ill-conditioned and scale-ambiguous, whereas rotation can remain well-constrained by distant scene features; conversely, in large baseline traversals, translation triangulation improves while rotation ambiguity may rise. Tying both components to a single scalar confidence forces the model to either discard reliable rotations or over-trust noisy translations. $R^3$ explicitly decouples the confidence outputs into $c^{\mathrm{R}}_{i\rightarrow j}$ and $c^{\mathrm{T}}_{i\rightarrow j}$. These separate metrics enable downstream modules to evaluate rotation and translation reliability independently during both training loss weighting and multi-view trajectory fusion.

**2. Streaming Trajectory Aggregation via Decoupled Confidences: Drift-Free Closed-Form Fusion**  
To recover global camera coordinates without requiring expensive iterative bundle adjustment, $R^3$ performs confidence-weighted closed-form trajectory aggregation. Fixing frame 1 as the origin ($\mathbf{T}_1 = \mathbf{I}$), each newly registered frame $j$ receives candidate global poses proposed by all active reference frames $i \in \mathcal{C}_t$:

$$\mathbf{q}_j^{(i)}=\mathbf{q}_i\otimes\hat{\mathbf{q}}_{i\rightarrow j},\quad\mathbf{t}_j^{(i)}=\mathbf{t}_i+\mathbf{q}_i(\hat{\mathbf{t}}_{i\rightarrow j})$$

To guard against occlusions and poorly constrained pairs, the system retains the Top-$K$ references ranked by average confidence $\bar{c}_{i\rightarrow j} = \frac{1}{2}(c^{\mathrm{R}}_{i\rightarrow j} + c^{\mathrm{T}}_{i\rightarrow j})$, computing the fused global translation and rotation via Softmax-normalized weights $\tilde{c}^{\mathrm{T}}_{i\rightarrow j}$ and $\tilde{c}^{\mathrm{R}}_{i\rightarrow j}$:

$$\mathbf{t}_j=\sum_{i\in\mathcal{N}_K(j)}\tilde{c}^{\mathrm{T}}_{i\rightarrow j}\mathbf{t}_{j}^{(i)},\quad\mathbf{q}_j=\mathrm{Norm}\!\left(\sum_{i\in\mathcal{N}_K(j)}\tilde{c}^{\mathrm{R}}_{i\rightarrow j}\mathbf{q}_{j}^{(i)}\right)$$

Sign alignment is performed across candidate quaternions before averaging. This mechanism allows any reliably localized historical frame to serve as an anchor, avoiding error compounding along a rigid single-origin chain.

**3. Feature-Novelty Bounded Keyframe Bank & Outlier Gating: Constant-Memory Scalability**  
To guarantee bounded memory across unbounded streams, $R^3$ maintains an active context $\mathcal{C}_t = \{1\} \cup \mathcal{B}_t$, where $\mathcal{B}_t$ has a strict capacity cap $M_{\max}=100$. A new frame $j$ is admitted to the bank only if its encoder feature token is sufficiently distinct from existing bank members: $\max_{i\in\mathcal{B}_t} \cos(\mathbf{tok}_i, \mathbf{tok}_j) < \tau$ (with default $\tau=0.98$). When full, the bank evicts the entry with the lowest utility $u_j = d_j c_j$, balancing geometric distinctiveness $d_j$ against maximum connection confidence $c_j$. Moreover, if the mean confidence of an incoming frame against $\mathcal{C}_t$ drops below a calibrated threshold ($\tau_{\mathrm{out}} \bar{c}^{\mathrm{ref}}$), it is flagged as an outlier (e.g., severe motion blur or scene cuts). The system immediately evicts its entries from the backbone KV cache and skips pose integration, providing single-pass online robustness.

**4. Dual-Mode Inference Switching: Zero-Cost Transition between Streaming and Full Context**  
The underlying architecture provides an elegant attention-mask switch. The exact same checkpoint operates in causal streaming mode by default, yet can seamlessly transition to full-context offline inference at test time by removing the causal attention mask. In full-context mode, global attention runs bidirectionally over all frames, and the aggregated streaming trajectory is polished via a lightweight, confidence-weighted Huber pose-graph optimization (PGO):

$$\min_{\{\mathbf{T}_i\}}\sum_{(i,j)\in\mathcal{E}}\Big(c^{\mathrm{R}}_{i\rightarrow j}\,H_{\delta_{\mathrm{R}}}(e^{\mathrm{R}}_{ij})+c^{\mathrm{T}}_{i\rightarrow j}\,H_{\delta_{\mathrm{T}}}(e^{\mathrm{T}}_{ij})\Big)$$

This optimization is solved via L-BFGS in milliseconds because it optimizes only 6-DoF relative pose residuals and scalar confidences, requiring no bundle adjustment or dense point reprojection.

### Theoretical Analysis & Design Trade-offs
- **Relative vs. Absolute Regression**: Direct absolute pose regression breaks translation invariance, suffering from an $O(N)$ accumulation of extrapolation errors and forcing the network to internalize an arbitrary temporal frame choice. In contrast, pairwise relative pose regression constrains predictions to local physical baselines that remain within the training distribution regardless of stream length. Additionally, an $N$-view sequence yields $O(N^2)$ relative supervisory edges, massively increasing supervision density without extra data.
- **Game-Theoretic Confidence Learning**: The camera loss applies a Laplace residual objective: $\mathcal{L}_{\mathrm{rot}}(i,j)=c^{\mathrm{R}}_{i\rightarrow j}\ell^{L_1}_{\mathrm{rot}}(i,j)-\alpha\log c^{\mathrm{R}}_{i\rightarrow j}$. The optimizer reduces $c$ for inaccurate or ambiguous pairs to minimize the product $c\ell$, while the barrier term $-\alpha\log c$ ($\alpha=0.2$) prevents trivial collapse to zero. This dynamics naturally aligns predicted confidence with true geometric reliability without requiring ground-truth confidence labels.
- **Top-$K$ Truncation vs. Latency**: While all-pair averaging achieves the best closed-form ATE (0.0572), computational overhead scales with keyframe bank size. Truncating to Top-$K$ references ($K=10$ achieves 0.0574 ATE) bounds per-step aggregation overhead to $O(1)$, unlocking 20+ FPS throughput on a single GPU.

## Key Experimental Results

### Main Results
$R^3$ was evaluated across camera trajectory estimation, sparse-view point-map reconstruction, and long-sequence scalability against offline and streaming baselines.

**Table 1: Camera Pose Estimation across Benchmarks (Offline and Online Settings)**  
(Metrics: ATE / RPE-T / RPE-R; lower is better; RPE-R in degrees; † marks offline methods)

| Method | #Params | Sintel (50 frames)<br/>ATE / RPE-T / RPE-R | TUM-dynamics (90 frames)<br/>ATE / RPE-T / RPE-R | ScanNet (90 frames)<br/>ATE / RPE-T / RPE-R |
|:---|:---:|:---:|:---:|:---:|
| VGGT† | 1.26B | 0.172 / 0.061 / 0.471 | 0.012 / 0.010 / 0.309 | 0.035 / 0.015 / 0.376 |
| DA3-Large† | 385M | 0.140 / 0.059 / 0.450 | 0.013 / 0.011 / 0.310 | 0.039 / 0.017 / 0.590 |
| **$R^3$ (full context)†** | **372M** | **0.130** / **0.047** / 0.523 | **0.012** / **0.009** / 0.318 | **0.037** / **0.015** / 0.472 |
| Spann3R | — | 0.329 / 0.110 / 4.471 | 0.056 / 0.021 / 0.591 | 0.096 / 0.023 / 0.661 |
| CUT3R | 793M | 0.213 / 0.066 / 0.621 | 0.046 / 0.015 / 0.473 | 0.099 / 0.022 / 0.600 |
| Point3R | — | 0.351 / 0.128 / 1.822 | 0.075 / 0.029 / 0.642 | 0.106 / 0.035 / 1.946 |
| StreamVGGT | 1.26B | 0.251 / 0.149 / 1.894 | 0.061 / 0.033 / 3.209 | 0.161 / 0.057 / 3.647 |
| STream3R | 1.26B | 0.213 / 0.076 / 0.868 | 0.026 / 0.013 / 0.330 | 0.052 / 0.021 / 0.850 |
| TTT3R | 793M | 0.201 / 0.063 / 0.617 | 0.028 / 0.012 / 0.379 | 0.064 / 0.021 / 0.592 |
| ZipMap-stream | 1.40B | 0.159 / 0.065 / 0.750 | — / — / — | — / — / — |
| **$R^3$ (streaming)** | **372M** | **0.115** / **0.068** / **0.548** | **0.018** / **0.010** / **0.320** | **0.038** / **0.016** / **0.480** |

**Table 2: Sparse-View Point-Map Reconstruction (7-Scenes and NRGBD)**  
(Acc and Comp: lower is better; NC: higher is better; Mean / Med.; † marks offline methods)

| Method | 7-Scenes Acc (Mean/Med) ↓ | 7-Scenes Comp (Mean/Med) ↓ | 7-Scenes NC (Mean/Med) ↑ | NRGBD Acc (Mean/Med) ↓ | NRGBD Comp (Mean/Med) ↓ | NRGBD NC (Mean/Med) ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| VGGT† | 0.087 / 0.039 | 0.091 / 0.039 | 0.787 / 0.890 | 0.073 / 0.018 | 0.077 / 0.021 | 0.910 / 0.990 |
| DA3-Large† | 0.086 / 0.034 | 0.088 / 0.033 | 0.756 / 0.873 | 0.045 / 0.020 | 0.061 / 0.025 | 0.896 / 0.988 |
| **$R^3$ (full context)†** | **0.081** / 0.043 | **0.070** / **0.027** | 0.770 / 0.881 | **0.038** / **0.020** | **0.044** / **0.019** | 0.887 / 0.990 |
| Spann3R | 0.298 / 0.226 | 0.205 / 0.112 | 0.650 / 0.730 | 0.416 / 0.323 | 0.417 / 0.285 | 0.684 / 0.789 |
| CUT3R | 0.126 / 0.047 | 0.154 / 0.031 | 0.727 / 0.834 | 0.099 / 0.031 | 0.076 / 0.026 | 0.837 / 0.971 |
| STream3R | 0.122 / 0.044 | 0.110 / 0.038 | 0.746 / 0.856 | 0.057 / 0.014 | 0.028 / 0.013 | 0.910 / 0.993 |
| StreamVGGT | 0.129 / 0.056 | 0.115 / 0.041 | 0.751 / 0.865 | 0.084 / 0.044 | 0.074 / 0.041 | 0.861 / 0.986 |
| **$R^3$ (streaming)** | **0.092** / **0.038** | **0.093** / **0.040** | **0.755** / **0.868** | **0.047** / **0.022** | **0.050** / **0.020** | **0.883** / **0.991** |

### Ablation Study
The relative formulation was ablated under strictly controlled settings, keeping backbone architecture, training data, and training budgets identical.

**Table 3: Relative Pose Prediction Objective Ablation (Tab. 7)**

| Setting & Variant | Sintel ATE ↓ | Sintel RPE-T ↓ | Sintel RPE-R ↓ | ScanNet ATE ↓ | ScanNet RPE-T ↓ | ScanNet RPE-R ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Full-context (VGGT init, 64k iters)** | | | | | | |
| Backbone direct ($\pi^3$ loss)† | 0.1583 | 0.0841 | 0.9492 | 0.0683 | 0.0195 | 0.5143 |
| Backbone + our rel. target/loss† | **0.1370** | **0.0757** | **0.7282** | **0.0604** | **0.0189** | **0.5039** |
| **Streaming (55k iters, abs-pose-pretrained backbone)** | | | | | | |
| Backbone direct (VGGT abs loss) | **0.141** | 0.079 | 1.56 | 0.063 | 0.026 | 1.33 |
| Backbone + our rel. target/loss | 0.146 | **0.066** | **0.67** | **0.052** | **0.021** | **0.93** |

**Table 4: Long-Sequence Scalability on 7-Scenes (Lengths 200/500/1000 Frames, Tab. 4)**

| Method | Length 200 (Acc/Comp/NC) | Length 500 (Acc/Comp/NC) | Length 1000 (Acc/Comp/NC) |
|:---|:---:|:---:|:---:|
| Spann3R | 0.215 / 0.122 / 0.535 | 0.343 / 0.154 / 0.515 | 0.340 / 0.154 / 0.508 |
| CUT3R | 0.087 / 0.045 / 0.566 | 0.194 / 0.092 / 0.527 | 0.240 / 0.102 / 0.513 |
| Point3R | 0.041 / 0.023 / 0.579 | 0.056 / 0.031 / 0.555 | 0.068 / 0.025 / 0.533 |
| TTT3R | 0.027 / 0.023 / 0.582 | 0.065 / 0.030 / 0.552 | 0.126 / 0.050 / 0.525 |
| StreamVGGT | 0.038 / 0.029 / 0.583 | OOM | OOM |
| InfiniteVGGT | 0.046 / 0.031 / 0.582 | 0.040 / 0.024 / 0.561 | 0.061 / 0.035 / 0.537 |
| **$R^3$ (Ours)** | **0.021** / **0.018** / **0.600** | **0.022** / **0.017** / **0.562** | **0.022** / **0.017** / **0.538** |

### Key Findings
- **Drift-Free Long Streams**: On 7-Scenes up to 1000 frames, streaming baselines exhibit severe degradation (TTT3R Accuracy drops from 0.027 to 0.126; StreamVGGT hits OOM). $R^3$ maintains nearly constant Accuracy (0.021 to 0.022) and Completeness (0.018 to 0.017), showing exceptional trajectory stability under bounded memory.
- **Remarkable Parameter & Training Efficiency**: Operating with only 372M total parameters and trained on 6 $\times$ 48GB GPUs (updating only ~110M parameters), $R^3$ outperforms or matches 1B-class systems (VGGT, STream3R, ZipMap) across Sintel, TUM, and ScanNet while demanding a fraction of the compute resources.
- **Single-Pass Distractor Rejection**: In distractor robustness tests on ETH3D and RobustNeRF, confidence gating achieves 100% and 98.6% success rates in rejecting irrelevant views, lowering ETH3D ATE from 0.998 to 0.244 in a single online pass.

## Highlights & Insights
- **Decoupled Confidence as a Unified Primitive**: Formulating separate rotation and translation confidences bridges training loss weighting, streaming pose aggregation, keyframe utility, and outlier rejection without requiring heuristic information matrices.
- **Decoupling Relative Learning from Coordinate Assignment**: Shifting the regression target from arbitrary global coordinates to translation-invariant local pairs resolves long-standing extrapolation issues in feed-forward 3D modeling.
- **Transferable Design**: The feature-novelty keyframe bank and confidence gating provide a modular, training-free mechanism applicable to embodied mapping, AR/VR odometry, and real-time robotic perception.

## Limitations & Future Work
- **Lack of Explicit Loop Closure**: Because the keyframe bank operates within a bounded active window, the system cannot detect or optimize large-scale geographic loop closures when revisiting regions after extended explorations.
- **Scale Drift in Degraded Regimes**: While median depth alignment mitigates inter-segment scale drift, extensive exploration in textureless or dynamic outdoor environments can still cause gradual scale accumulation.
- **Future Directions**: Integrating lightweight topological retrieval for loop closing and coupling relative pose predictions with feed-forward 3D Gaussian Splatting (3DGS) representations for real-time streaming view synthesis.

## Related Work & Insights
- **vs. VGGT / DA3**: Direct absolute regression models anchor all cameras to the first frame, suffering from extrapolation degradation on long sequences; $R^3$ learns local relative motions and aggregates them downstream, achieving superior scalability.
- **vs. $\pi^3$**: Although $\pi^3$ uses all-pair supervision, it outputs global absolute poses in a single frame and lacks confidence estimation; $R^3$ outputs directed relative edges and decoupled confidences suited for causal streaming.
- **vs. CUT3R / Point3R / TTT3R**: Memory-state and test-time training methods suffer from computational slowdowns or unbounded memory growth; $R^3$ achieves 20+ FPS streaming under bounded memory without recurrent states.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant shift to relative pose regression with decoupled confidences for feed-forward models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across trajectory accuracy, dense point maps, extreme sequence scaling, and distractor robustness.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical rationale, compelling motivations, and transparent trade-off analyses.
- Value: ⭐⭐⭐⭐⭐ Enables robust, constant-memory 3D streaming reconstruction at 20+ FPS on edge-friendly hardware.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] Relative Illumination Fields: Learning Medium and Light Independent Underwater Scenes](https://en.papernotes.org/ICCV2025/3d_reconstruction/relative_illumination_fields_learning_medium_and_light_independent_underwater_sc/)
- [\[NeurIPS 2026\] PLANING: A Loosely Coupled Triangle-Gaussian Framework for Streaming 3D Reconstruction](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/planing_a_loosely_coupled_triangle-gaussian_framework_for_streaming_3d_reconstru/)
- [\[NeurIPS 2026\] GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction](ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec.md)
- [\[NeurIPS 2026\] SAM 3D Animal: Promptable Animal 3D Reconstruction from Images in the Wild](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/sam_3d_animal_promptable_animal_3d_reconstruction_from_images_in_the_wild/)
- [\[NeurIPS 2026\] Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction](horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction.md)

</div>

<!-- RELATED:END -->
