---
title: >-
  [Paper Note] RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer
description: >-
  [NeurIPS 2026][3D Reconstruction & Rendering][3D Reconstruction] Addressing the prohibitive quadratic cross-frame attention in Visual Geometry Grounded Transformer (VGGT), this work identifies a three-regime functional hierarchy across layers via spectral and causal diagnostics, proposing dual-axis U-shaped training-free compression (saliency-guided banded merging and selectively protected K/V downsampling) that achieves up to a 6.7× end-to-end speedup while matching reconstr…
tags:
  - "NeurIPS 2026"
  - "3D Reconstruction & Rendering"
  - "3D Reconstruction"
  - "Feed-Forward Visual Geometry Transformer"
  - "Training-Free Acceleration"
  - "Token Merging"
  - "Key-Value Downsampling"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr/) for clean math rendering, diagrams, and cross-venue search.

# RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18439](https://arxiv.org/abs/2606.18439)  
**OpenReview**: [https://openreview.net/forum?id=1a4VUxz0sm](https://openreview.net/forum?id=1a4VUxz0sm)  
**Area**: 3D Reconstruction & Rendering
**Keywords**: 3D Reconstruction, Feed-Forward Visual Geometry Transformer, Training-Free Acceleration, Token Merging, Key-Value Downsampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr/](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr/)  

## TL;DR

Addressing the prohibitive quadratic cross-frame attention in Visual Geometry Grounded Transformer (VGGT), this work identifies a three-regime functional hierarchy across layers via spectral and causal diagnostics, proposing dual-axis U-shaped training-free compression (saliency-guided banded merging and selectively protected K/V downsampling) that achieves up to a 6.7× end-to-end speedup while matching reconstruction accuracy.

## Background & Motivation

Reconstructing dense 3D scene geometry and camera trajectories from multi-view images in an end-to-end fashion is central to autonomous driving, embodied robotics, and augmented reality. Conventional multi-stage Structure-from-Motion (SfM) and Multi-View Stereo (MVS) pipelines rely on feature matching, triangulation, and bundle adjustment, which are computationally expensive and fragile under untextured surfaces or large baselines. Recent feed-forward architectures pioneered by DUSt3R and extended by VGGT regress dense point clouds and camera poses in a single unified forward pass. However, VGGT’s 24-layer aggregator alternates between within-frame and global cross-frame attention, where every patch token is grounded to 3D surface points. This incurs an $O(S^2 P^2)$ computational complexity that scales quadratically with both the number of frames $S$ and patch tokens per frame $P$, causing out-of-memory crashes on an NVIDIA H800 GPU at around 300 frames and rendering long-sequence inference prohibitively slow even with activation checkpointing (VGGT*).

Existing training-free acceleration methods reduce computation uniformly along single axes: FastVGGT merges tokens uniformly across all 24 layers, S-VGGT partitions frames into subscenes, and AVGGT converts early global attention to frame-wise attention with uniform spatial grid K/V downsampling. Crucially, these approaches overlook the profound layer heterogeneity and geometric alignment structure inherent to VGGT's depth.

Through closed-form ridge probing, key-permutation causal interventions, and spectral rank analysis of attention matrices, this work discovers that VGGT’s global attention partitions into three distinct functional regimes: shallow layers (L1–L10) exhibit diffuse attention lacking cross-view structure and low effective rank ($\le 20$); middle layers (L11–L18) drive primary cross-view geometric alignment where rank peaks ($\approx 90$) and information concentrates heavily on object contours and depth discontinuities; and deep layers (L19–L24) collapse into low-rank refinement that is redundant for dense point clouds yet indispensable for resolving camera pose drift. **Core idea: exploit the layer-wise U-shaped redundancy profile by composing Saliency-Guided Banded Merging along the token-count axis with Selectively Protected K/V Downsampling along the key/value density axis, preserving both geometry-salient boundaries and the cross-frame camera pose path for training-free, lossless acceleration.**

## Method

### Overall Architecture

The quadratic bottleneck in VGGT stems from the global cross-frame attention blocks costing $24 \cdot O(S^2 L^2)$ across $S$ frames and $L=T+5$ tokens per frame ($T$ patches plus camera and register tokens). RegimeVGGT composes two orthogonal compression operators within every global attention block, both governed by the three-regime partition:

1. **Token-Count Axis (Saliency-Guided Banded Merging)**: Applies bipartite merge–unmerge on non-reference frame patch tokens prior to global attention, unmerging back to full resolution afterward so within-frame attention and dense DPT prediction heads receive full spatial fidelity. Merge ratios follow a U-shape ($\rho_s=0.99, \rho_m=0.50, \rho_d=0.99$), with the top $\alpha=10\%$ geometry- and edge-salient tokens protected using frozen DINOv2 [CLS] attention $\Psi$.
2. **K/V-Density Axis (Selectively Protected K/V Downsampling)**: Retains all patch and camera tokens as queries, while non-anchor frame patch keys and values are subsampled on regular grids at U-shaped rates ($\sigma_s=1.5, \sigma_m=1.3, \sigma_d=1.7$). Phase-shifting grid coordinates across frames avoids spatial blind spots, while the Frame 0 anchor and camera/register tokens remain uncompressed at full density to anchor multi-view coordinate alignment.

The flowchart below illustrates the data flow and dual-axis compression within a single global attention block:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    InTokens["Input Multi-View Tokens (S frames × L tokens)"] --> SplitRef{"Distinguish Frame 0 Anchor"}
    
    SplitRef -->|"Reference Frame (Frame 0)"| RefPath["Preserve Full-Density Patches and Cam/Reg Tokens"]
    SplitRef -->|"Non-Reference Frames (f > 0)"| NonRefPath["Extract Patch Token Set"]
    
    NonRefPath --> DINOProtect["DINOv2 Saliency Scoring<br/>Protect Top-α Geometry and Edge Tokens"]
    DINOProtect --> BipartiteMerge["Saliency-Guided Banded Merging (U-shape ρ_b)<br/>L1-L10: 0.99 / L11-L18: 0.50 / L19-L24: 0.99"]
    
    BipartiteMerge --> CombinedQ["Construct Compact Query Set (All Tokens Maintained)"]
    RefPath --> CombinedQ
    
    BipartiteMerge --> PhaseKV["Selectively Protected K/V Downsampling<br/>Sub-grid Rate σ_b + Frame Index Phase Shift"]
    RefPath --> PhaseKV
    
    PhaseKV --> AppendCamReg["Inject Uncompressed Protections<br/>Frame 0 Anchor + Cam/Reg Tokens + Top-α Patches"]
    AppendCamReg --> CompactKV["Construct Sparse Key/Value Set"]
    
    CombinedQ --> ScaledSoftmax["Size-Aware FlashAttention<br/>Absorb Log(group_size) into Q/K Projections"]
    CompactKV --> ScaledSoftmax
    
    ScaledSoftmax --> UnmergeStep["Bipartite Unmerge Restoration<br/>Restore Full Token Resolution for Tap Heads"]
    UnmergeStep --> OutTokens["Output Dense Features to Frame Attention and DPT Heads"]
```

### Key Designs

**1. Saliency-Guided Banded Merging: Compressing Token Count while Guarding 3D Discontinuities**

Uniform token merging severely blurs high-frequency 3D structures. Diagnostic ablations demonstrate that masking the top-10% geometry-residual tokens causes a 2.1× higher depth disruption than random masking. To identify critical tokens without ground-truth depth at inference, RegimeVGGT leverages head-averaged [CLS] attention from the final block of a frozen DINOv2 encoder: $\Psi_p = \frac{1}{H} \sum_{h=1}^H \text{softmax}(q_{\text{CLS}}^{(h)} (k_p^{(h)})^\top / \sqrt{d_h})$. DINOv2 self-distillation naturally concentrates class attention on object contours and physical boundaries. The top-$\alpha$ ($\alpha=0.1$) patches under $\Psi$ and all reference-frame tokens are excluded from bipartite merging. The per-band merge ratio tracks the spectral rank profile:
$$
\rho^{(\ell)} = \begin{cases} 0.99 & \ell \in [1, 10] \quad (\text{shallow: unaligned, aggressive compression}) \\ 0.50 & \ell \in [11, 18] \quad (\text{middle: alignment peak, conservative compression}) \\ 0.99 & \ell \in [19, 24] \quad (\text{deep: rank-collapsed, aggressive compression}) \end{cases}
$$
To minimize pairing overhead, a band-aligned cache computes cosine-similarity matching only at layers 1, 11, and 19, reusing indices within each band while recomputing layer-by-layer during the alignment surge in L11–L14.

**2. Size-Aware Softmax Absorption: Overhead-Free Implementation for FlashAttention**

Merged keys represent $g_k \ge 1$ source tokens, requiring an adjusted softmax with $\log g_k$ bias:
$$
\text{Attn}^\star(\mathbf{Q}, \mathbf{K}, \mathbf{V}; \mathbf{g}) = \text{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d}} + \log \mathbf{g}^\top\right) \mathbf{V}
$$
Materializing an explicit $N \times N$ attention mask disrupts FlashAttention kernel locality. RegimeVGGT absorbs this bias algebraically into $\mathbf{Q}$ and $\mathbf{K}$: appending a column of 1s to $\mathbf{Q}$ and a column of $\sqrt{d} \log \mathbf{g}$ to $\mathbf{K}$ ensures their inner product scaled by $1/\sqrt{d}$ precisely evaluates to $\log g_k$. The head dimension is zero-padded to the nearest hardware-aligned width (e.g., from 64 to 80 for FlashAttention-2) and sliced upon output, preserving full numerical precision with zero mask overhead.

**3. Phase-Shifted and Anchor-Protected K/V Downsampling: Eliminating Blind Spots while Anchoring Camera Pose**

On the K/V axis, keeper density follows an inverted U-shape: $\sigma_s=1.5$ (keeping $\approx 44\%$), $\sigma_m=1.3$ (keeping $\approx 56\%$), and $\sigma_d=1.7$ (keeping $\approx 36\%$). Fixed spatial sub-grids produce systematic multi-view blind spots where all views miss identical coordinates. RegimeVGGT introduces a 2D phase shift parameterized by frame index $f$ and tile size $t$: row offset $(f \text{ div } t) \bmod t$ and column offset $f \bmod t$. As sequence length $S$ grows, the union of kept K/V coordinates converges to full spatial coverage. Furthermore, experiments reveal that skipping or freezing deep global attention collapses long-sequence camera pose (AUC@30 dropping by 0.28). RegimeVGGT preserves camera pose via three strict protections:
- **Frame 0 Anchor**: Maintained at full K/V density across all layers to serve as a consistent world reference frame;
- **Camera & Register Tokens**: Uncompressed across all layers to sustain end-to-end gradient and feature propagation for pose heads;
- **Saliency Patches**: Top-$\alpha$ patches flagged by $\Psi$ remain uncompressed in K/V.

### Loss & Training

RegimeVGGT is entirely **training-free** and requires no parameter tuning, finetuning, or retraining. It operates as an inference-time drop-in accelerator on pre-trained VGGT checkpoints. The theoretical complexity for each global attention block in regime $b$ scales as:
$$
\mathcal{O}_{\text{RegimeVGGT}}^{(b)} = O\left(S^2 \frac{(L'_b)^2}{\sigma_b^2}\right) + O(S L^2)
$$
where $L'_b \approx (1-\rho_b) T + 5$, achieving an overall $\sim 20\times$ theoretical FLOPs reduction in global attention and delivering a 6.7× wall-clock speedup on 1000-frame sequences.

## Key Experimental Results

### Main Results

Evaluations were conducted on a single 80GB NVIDIA H800 GPU at $518 \times 392$ resolution across 7 Scenes, NRGBD, Tanks & Temples, DTU, and ScanNet-50.

**Table 1: Quantitative Point Cloud Reconstruction on 7 Scenes and NRGBD (Strides 3 and 10)**

| Dataset | Method | Stride 3 Acc ↓ | Stride 3 Comp ↓ | Stride 3 NC ↑ | Stride 3 Time (s) ↓ | Stride 10 Acc ↓ | Stride 10 Comp ↓ | Stride 10 NC ↑ | Stride 10 Time (s) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| **7 Scenes** | VGGT (CVPR'25) | OOM | OOM | OOM | - | OOM | OOM | OOM | - |
| 7 Scenes | VGGT* (CVPR'25) | 0.018 | 0.028 | 0.600 | 56.0 | 0.019 | 0.029 | 0.609 | 6.5 |
| 7 Scenes | FastVGGT (ICLR'26) | 0.017 | 0.027 | 0.603 | 18.1 | 0.017 | 0.028 | 0.611 | 3.5 |
| 7 Scenes | S-VGGT (ICME'26) | 0.021 | 0.021 | 0.602 | 17.1 | 0.025 | 0.025 | 0.619 | 4.0 |
| 7 Scenes | **RegimeVGGT (Ours)** | **0.017** | **0.027** | **0.602** | **13.9** | **0.017** | **0.028** | **0.611** | **3.0** |
| **NRGBD** | VGGT (CVPR'25) | OOM | OOM | OOM | - | OOM | OOM | OOM | - |
| NRGBD | VGGT* (CVPR'25) | 0.028 | 0.018 | 0.657 | 107.3 | 0.016 | 0.017 | 0.668 | 10.4 |
| NRGBD | FastVGGT (ICLR'26) | 0.031 | 0.019 | 0.662 | 29.1 | 0.017 | 0.018 | 0.670 | 4.9 |
| NRGBD | S-VGGT (ICME'26) | 0.027 | 0.016 | 0.636 | 28.0 | 0.040 | 0.019 | 0.659 | 4.7 |
| NRGBD | **RegimeVGGT (Ours)** | **0.024** | **0.018** | **0.659** | **21.8** | **0.018** | **0.018** | **0.670** | **4.2** |

**Table 2: Long-Sequence Reconstruction and Camera Pose on ScanNet-50 (1000 and 500 Frames)**

| Frames | Method | Chamfer Dist (CD) ↓ | Trajectory (ATE) ↓ | Rotation (ARE) ↓ | RPE-rot ↓ | RPE-trans ↓ | Wall Time (s) ↓ | Peak VRAM (GB) ↓ |
|---|---|---|---|---|---|---|---|---|
| **1000** | VGGT | OOM | OOM | OOM | OOM | OOM | - | OOM |
| 1000 | VGGT* | 0.463 | 0.117 | 5.127 | 0.962 | 0.034 | 477.3 | 42.5 |
| 1000 | FastVGGT | 0.464 | 0.111 | 4.166 | 0.660 | 0.029 | 113.5 | 60.3 |
| 1000 | S-VGGT | OOM | OOM | OOM | OOM | OOM | - | OOM |
| 1000 | **RegimeVGGT (Ours)** | **0.465** | **0.092** | **3.97** | **0.60** | **0.025** | **71.5** | **49.0** |
| **500** | VGGT* | 0.467 | 0.105 | 4.645 | 0.693 | 0.032 | 130.2 | 23.7 |
| 500 | FastVGGT | 0.453 | 0.093 | 4.016 | 0.642 | 0.031 | 41.4 | 32.9 |
| 500 | S-VGGT | 0.439 | 0.113 | 4.113 | 0.925 | 0.091 | 26.1 | 37.0 |
| 500 | **RegimeVGGT (Ours)** | **0.452** | **0.096** | **4.06** | **0.68** | **0.033** | **25.6** | **26.9** |

### Ablation Study

**Table 3: Dual-Axis Component Ablation on Tanks & Temples Across Sequence Lengths**

| Axis Config | Variant Description | Long (Courthouse, 1106f) AUC@30 ↑ | Long Speedup ↑ | Short (5 scenes) AUC@30 ↑ | Short Speedup ↑ | Mean AUC@30 ↑ | Mean Speedup ↑ |
|---|---|---|---|---|---|---|---|
| Baseline | VGGT* (Full Token Baseline) | 0.8381 | 1.00× | 0.9319 | 1.00× | 0.9162 | 1.00× |
| **Token Merging** | w/o Cache | 0.8409 | 1.83× | 0.9314 | 2.02× | 0.9163 | 1.89× |
| Token Merging | w/o Size Bias | 0.8225 | 2.90× | 0.9311 | 2.57× | 0.9064 | 2.79× |
| Token Merging | Standard Banded Merging Only | 0.8358 | 2.90× | 0.9320 | 2.57× | 0.9159 | 2.78× |
| **K/V Downsampling**| w/o Anchor | 0.8134 | 2.27× | 0.9324 | 2.01× | 0.9126 | 2.18× |
| K/V Downsampling| w/o Phase Shift | 0.8254 | 2.28× | 0.9307 | 2.01× | 0.9132 | 2.18× |
| K/V Downsampling| Standard Protected K/V Only | 0.8329 | 2.28× | 0.9356 | 2.01× | 0.9185 | 2.18× |
| **Full Model** | **RegimeVGGT (Composed)** | **0.8125** | **5.79×** | **0.9281** | **3.93×** | **0.9088** | **5.01×** |

### Key Findings

- **Vulnerability of Deep Camera Paths**: Skipping deep global attention outright drops AUC@30 on Tanks & Temples from 0.9162 to 0.6330. While deep attention is low-rank for dense depth, keeping camera/register cross-frame interactions intact is imperative for trajectory drift suppression.
- **Superior Pose Accuracy on Long Sequences**: On 1000-frame ScanNet-50, RegimeVGGT achieves an ATE of 0.092, surpassing both full-token VGGT* (0.117) and FastVGGT (0.111). Phase-shifted subsampling successfully filters noisy background associations while maintaining robust geometric constraints.
- **Memory and Runtime Scalability**: At 1000 frames, vanilla VGGT and S-VGGT encounter OOM, FastVGGT uses 60.3 GB VRAM taking 113.5s, while RegimeVGGT uses 49.0 GB VRAM taking only 71.5s (a 6.7× speedup over VGGT*).

## Highlights & Insights

- **Rigorous Layer-Wise Functional Dissection**: Unpacks the black-box aggregator using linear probing, causal key permutation, and spectral rank analysis to expose three well-defined regimes: L1–L10 (shallow, low rank), L11–L18 (middle, geometric alignment peak), and L19–L24 (deep, pose-critical low-rank refinement).
- **DINOv2 [CLS] Saliency as a Zero-Cost Geometry Proxy**: Repurposes frozen self-supervised class-attention maps to identify depth boundaries and object silhouettes without requiring ground-truth depth at test time.
- **Phase-Shifted Grid Union**: Elegantly overcomes spatial coverage loss by assigning modular 2D coordinate offsets based on frame index, providing complete collective spatial coverage as view count increases.

## Limitations & Future Work

- **Static Compression Schedule**: Compression ratios $(\rho_b, \sigma_b)$ are currently fixed per regime based on dataset-wide statistics. Dynamic, input-adaptive rate allocation could further optimize speed and quality trade-offs for varying scene complexities.
- **Heuristic Saliency Proxy**: While DINOv2 [CLS] saliency is an effective zero-cost proxy, a lightweight learned geometry selector could offer even tighter boundary preservation under extreme compression.

## Related Work & Insights

- **vs FastVGGT (ICLR'26)**: FastVGGT applies uniform ToMe merging across all 24 layers, ignoring the middle-band alignment surge and deep-band camera sensitivities. RegimeVGGT runs 1.58× faster at 1000 frames with markedly lower trajectory drift (ATE 0.092 vs. 0.111).
- **vs S-VGGT (ICME'26)**: S-VGGT partitions inputs into subscenes and crashes with OOM on 1000-frame sequences. RegimeVGGT performs layer-level token and K/V reduction, supporting arbitrary sequence lengths in a single pass.
- **vs AVGGT**: AVGGT converts early layers to intra-frame attention and applies uniform grid downsampling, but omits phase shifts and fails to preserve deep pose pathways.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [Pioneering layer-wise functional regime analysis and dual-axis orthogonal compression for 3D transformers]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Rigorous evaluations across 7 Scenes, NRGBD, DTU, Tanks & Temples, and 1000-frame ScanNet-50]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, structured causal experiments, and sound theoretical derivations]
- Value: ⭐⭐⭐⭐⭐ [Training-free drop-in acceleration cutting 1000-frame feed-forward 3D reconstruction from 8 minutes to 1 minute]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Streaming Visual Geometry Transformer](https://en.papernotes.org/ICLR2026/3d_reconstruction/streaming_visual_geometry_transformer/)
- [\[ECCV 2026\] OVGGT: O(1) Constant-Cost Streaming Visual Geometry Transformer](https://en.papernotes.org/ECCV2026/3d_reconstruction/ovggt_o1_constant-cost_streaming_visual_geometry_transformer/)
- [\[NeurIPS 2026\] Enhancing Novel View Synthesis via Geometry Grounded Set Diffusion](https://en.papernotes.org/NeurIPS2026/3d_reconstruction/enhancing_novel_view_synthesis_via_geometry_grounded_set_diffusion/)
- [\[CVPR 2026\] LASER: Layer-wise Scale Alignment for Training-Free Streaming 4D Reconstruction](https://en.papernotes.org/CVPR2026/3d_reconstruction/laser_layer-wise_scale_alignment_for_training-free_streaming_4d_reconstruction/)
- [\[CVPR 2026\] FlashVGGT: Efficient and Scalable Visual Geometry Transformers with Compressed Descriptor Attention](https://en.papernotes.org/CVPR2026/3d_reconstruction/flashvggt_efficient_and_scalable_visual_geometry_transformers_with_compressed_descr/)

</div>

<!-- RELATED:END -->
