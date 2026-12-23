---
title: >-
  [Paper Note] ReDT: Resolution-Decoupled Visual Geometry Transformer
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Multi-View 3D Reconstruction] ReDT decouples visual geometry transformer reasoning from input resolution via quadtree adaptive tokenization, quadrature-aware basis projection (DIVA), and latent-space TTT, achieving a 16.17x speedup and 33% lower Chamfer Distance over VGGT-Omega on ETH3D (2K).
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Multi-View 3D Reconstruction
  - Visual Geometry Transformer
  - Discretization-Invariant Attention
  - Test-Time Training
date: 2026-12-19
content_hash: 1b038eb285a6eb2c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/) for clean math rendering, diagrams, and cross-venue search.

# ReDT: Resolution-Decoupled Visual Geometry Transformer

**Conference**: ICLR 2027  
**arXiv**: [2610.25517](https://arxiv.org/abs/2610.25517)  
**OpenReview**: [https://openreview.net/forum?id=JW6zLHoJTp](https://openreview.net/forum?id=JW6zLHoJTp)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Multi-View 3D Reconstruction, Visual Geometry Transformer, High-Resolution Scaling, Discretization-Invariant Attention, Test-Time Training  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/](https://en.papernotes.org/ICLR2027/3d_reconstruction/redt_resolution-decoupled_visual_geometry_transformer/)  

## TL;DR
ReDT decouples internal geometric reasoning from input image resolution through adaptive quadtree tokenization, area-weighted basis projection (DIVA), and latent-space test-time training (TTT), achieving a 16.17x speedup, 34% lower peak GPU memory, and 33% lower Chamfer Distance than VGGT-$\Omega$ on ETH3D (2K).

## Background & Motivation
Feed-forward visual geometry transformers such as DUSt3R, VGGT, $\pi^3$, DepthAnything3, and VGGT-$\Omega$ have transformed multi-view 3D reconstruction by jointly predicting dense point clouds, depth maps, and camera poses in a single forward pass, avoiding the slow iterative optimization of classical SfM and MVS pipelines. Follow-up efficient variants (FastVGGT, FlashVGGT, VGG-T3, ZipMap) further linearize inter-view global attention with respect to view count via token merging or test-time training (TTT). However, these models are almost exclusively trained and evaluated at fixed standard-definition (SD) resolutions; once scaled to high-definition (1K–4K) inputs, their image encoders (DINO ViT) and intra-frame attention blocks still rely on scaled dot-product attention (SDPA), causing compute and memory to grow quadratically with per-view spatial token count.

Even more counterintuitively, feeding higher-resolution images into existing visual geometry transformers degrades rather than improves reconstruction quality. In a controlled experiment on ETH3D where images are downsampled to base resolution and then upsampled to 1K, 2K, and 4K without adding any new visual detail, VGGT-$\Omega$ and ZipMap still degrade almost identically to native HD inputs, while the 1D Wasserstein distance between high-resolution and base-resolution features widens across deeper aggregator layers. This reveals that standard SDPA overfits to the training discretization: as spatial token count grows, attention dilution spreads attention mass over many weak candidate matches, weakening true geometric correspondences.

At the same time, per-view SVD analysis on intermediate VGGT-$\Omega$ features reveals a striking regularity: the effective rank required to explain 99% of feature energy remains nearly constant across datasets, input resolutions, and view counts for DINO, frame-attention, and global-attention layers alike. This points directly to the architectural remedy—spatial token count can grow with resolution to preserve local geometry, while the latent interaction budget per view does not need to scale with resolution. **Core idea: compress spatial redundancy with an entropy-driven quadtree encoder, perform TTT-based correspondence reasoning inside a fixed-size discretization-invariant basis space via area-weighted projection, and map features back to the spatial grid for dense decoding, eliminating both quadratic HD scaling and attention dilution.**

## Method

### Overall Architecture
ReDT builds on the VGGT family (with the primary model ReDT-$\Omega$ on VGGT-$\Omega$ and a companion variant ReDT on vanilla VGGT), taking multi-view 2D images at arbitrary resolution and predicting dense 3D point clouds, depth maps, and camera poses. The pipeline proceeds in three stages: a variable patch size encoder first merges low-entropy image patches in a quadtree to emit variable-size tokens paired with spatial area weights; Discretization-Invariant Visual Attention (DIVA) blocks then replace standard self-attention throughout the image encoder and aggregator, projecting spatial tokens onto $K$ fixed-size basis tokens via quadrature-aware pooling; finally, correspondence reasoning runs in this compact $K$-token latent space using test-time training (TTT), after which outputs are projected back to the spatial tokens, densified via broadcasting and a smoothing convolution, and decoded by the unchanged DPT and camera heads.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View HD Images"] --> B["Variable Patch Size Encoder<br/>Quadtree merging of low-entropy patches"]
    B --> C["Discretization-Invariant Visual Attention (DIVA)<br/>Area-weighted projection to K basis tokens"]
    C --> D["Latent-Space TTT & Dense Feature Recovery<br/>K-token TTT reasoning + broadcast smoothing"]
    D --> E["DPT Dense Head & Camera Head<br/>3D point clouds, depth, and poses"]
```

### Key Designs

**1. Variable Patch Size Encoder: cutting spatial redundancy in HD views by local entropy**

High-resolution images contain large homogeneous regions such as skies, walls, and floors where uniform $16 \times 16$ patching wastes compute on locally redundant pixels. ReDT first extracts features on the encoder's native patch grid and computes an image-space entropy score per patch, then uses a quadtree to recursively merge neighboring low-entropy patches into $2\times$, $4\times$, and $8\times$ regions while preserving native patch resolution around high-entropy boundaries and fine foreground structures.

Patch features are aggregated according to this quadtree partition before entering the ViT encoder, yielding a much shorter variable-length token sequence. Crucially, each token retains its corresponding spatial patch area as a quadrature weight so downstream attention layers properly account for the unequal spatial support of merged tokens.

**2. Discretization-Invariant Visual Attention (DIVA): decoupling resolution from interaction via quadrature-aware basis projection**

To eliminate both the quadratic cost of SDPA and feature drift across sampling densities, ReDT replaces every self-attention block in the image encoder ($K_{\mathrm{enc}}=512$) and backbone aggregator ($K_{\mathrm{agg}}=64$), except register-attention blocks, with DIVA blocks. Motivated by the constant effective rank observation and discretization consistency in neural operators, each attention head predicts soft token-to-basis assignment matrices $A^Q = \operatorname{softmax}_K(f_Q(Q))$ and $A^{KV} = \operatorname{softmax}_K(f_{KV}(K))$, and projects queries, keys, and values into $K$ input-dependent latent basis tokens weighted by each token's spatial area $c_i$:

$$\widetilde{Q}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{Q}_{ik}Q_{i}}{\sum_{i=1}^{N}c_{i}A^{Q}_{ik}+\epsilon},\qquad\widetilde{K}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}K_{i}}{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}+\epsilon},\qquad\widetilde{V}_{k}=\frac{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}V_{i}}{\sum_{i=1}^{N}c_{i}A^{KV}_{ik}+\epsilon}$$

Special tokens (CLS, register, and camera tokens) lack a spatial area measure, so they bypass area-weighted compression and are concatenated directly with the $K$ basis tokens. Once latent interactions finish, DIVA maps the updated basis features back to the original $N$ spatial tokens using the transpose of the assignment operator, which matches pseudo-inverse reconstruction quality at lower cost. Under consistent quadrature weights, these finite sums converge to continuous domain integrals as resolution refines, giving the backbone asymptotic discretization consistency so models trained at lower or mixed resolutions generalize cleanly to 2K/4K without attention dilution.

**3. Latent-Space TTT & Dense Feature Recovery: linear-time cross-view reasoning and local detail restoration**

Inside each DIVA block, correspondence reasoning over the $K$ compressed basis tokens replaces dot-product attention with ZipMap-style test-time training (TTT), running five internal Muon optimization steps per forward pass (TTT learning rate 0.01). Because correspondence updates operate strictly on $K$ basis tokens, per-block complexity drops from $\mathcal{O}(nD^2 + n^2D)$ to $\mathcal{O}(nD^2 + nDk + (\tau+1)kD^2/h)$, making the entire backbone strictly linear in views $N$ and patches per view $P$ ($\mathcal{O}(NP)$, with $\mathcal{O}(NP + N^2)$ for the full model due to the unchanged DPT head).

For decoding, ReDT caches features from layers 5, 12, 18, and 24 for the DPT dense head and routes camera tokens to the camera head, keeping both heads architecturally intact. To bridge the irregular quadtree tokens back to dense prediction, each token is broadcast over its spatial region to reconstruct a dense grid and passed through a convolutional layer that smooths block boundaries and reintroduces local spatial variation for recovering low-amplitude geometric details.

### Loss & Training
Training optimizes a combined geometry objective and soft orthonormal regularizer on the basis assignment matrices:

$$\mathcal{L} = \mathcal{L}_{\mathrm{geometry}} + \lambda_o \mathcal{L}_{\mathrm{orthonormal}}, \qquad \mathcal{L}_{\mathrm{orthonormal}} = \|AA^\top - I_N\|_F^2$$

With predictions and ground truth expressed in the first camera frame and independently scale-normalized, $\mathcal{L}_{\mathrm{geometry}}$ supervises camera-frame 3D points, depth $z$, sign-invariant relative rotation quaternions (minimum error over $q$ and $-q$), scale-normalized relative translation, angular surface normal discrepancy from neighboring 3D points, and multi-scale log-depth gradient matching (strides 1, 2, 4, 8). Up to an additive constant $N-K$, $\mathcal{L}_{\mathrm{orthonormal}}$ equals $\|A^\top A - I_K\|_F^2$, penalizing correlated latent basis columns without requiring strict orthogonality.

Models are fine-tuned for 10 epochs from public pretrained checkpoints across seven synthetic and real datasets (ASE, ParallelDomain4D, UnrealStereo4K, MPSD, BlendedMVS, DL3DV, MegaDepth; 160,250 samples per epoch) using a mixed-resolution, mixed-view schedule where each distributed batch samples either HD inputs (2–4 views) or SD inputs (10–20 views). Optimization uses AdamW (base lr $1\times 10^{-5}$, pretrained encoder lr $5\times 10^{-7}$, weight decay 0.05, 1-epoch linear warmup + cosine decay, 6 micro-batch gradient accumulation, BF16 forward pass with FP32 geometry/loss computation). All baselines are fine-tuned under the same protocol for fair comparison.

## Key Experimental Results

### Main Results
High-definition point-cloud reconstruction across four HD benchmarks (lower CD, runtime, and peak memory are better):

| Method | SAIL-VOS 3D (1K) CD / Time / Mem | ScanNet++ (1K) CD / Time / Mem | UnrealStudios4K (2K) CD / Time / Mem | ETH3D (2K) CD / Time / Mem |
|--------|----------------------------------|--------------------------------|--------------------------------------|----------------------------|
| VGGT | 23.0525 / 59.00s / 47.25 GB | 1.0481 / 58.90s / 43.25 GB | 9.8623 / 116.88s / 101.72 GB | 2.5660 / 118.02s / 102.24 GB |
| VGGT-$\Omega$ | 11.8681 / 28.67s / 36.77 GB | 0.1362 / 28.67s / 38.42 GB | 1.0299 / 102.66s / 93.24 GB | 0.1702 / 102.70s / 98.09 GB |
| $\pi^3$ | 12.7053 / 55.52s / 37.94 GB | 0.3649 / 55.45s / 33.56 GB | 3.5208 / 109.46s / 98.57 GB | 0.7768 / 108.79s / 101.54 GB |
| DepthAnything3 | 14.3069 / 20.90s / 46.77 GB | 0.1081 / 20.89s / 39.44 GB | 2.5909 / 80.91s / 97.82 GB | 0.3158 / 80.88s / 102.80 GB |
| FlashVGGT | 32.0492 / 9.15s / 40.06 GB | 0.9762 / 9.13s / 33.78 GB | 8.4182 / 36.63s / 100.96 GB | 2.7161 / 36.46s / 105.22 GB |
| ZipMap | 13.9967 / 7.83s / 48.93 GB | 0.6663 / 7.84s / 44.18 GB | 9.3427 / 28.84s / 119.82 GB | 1.7539 / 28.83s / 121.56 GB |
| ReDT (Ours) | 12.6891 / 6.27s / 36.38 GB | 0.1388 / 5.59s / 30.68 GB | 1.5524 / 12.21s / 67.20 GB | 0.5476 / 12.49s / 71.07 GB |
| **ReDT-$\Omega$ (Ours)** | **11.0931 / 3.05s / 30.98 GB** | **0.0501 / 3.16s / 25.68 GB** | **0.9575 / 6.84s / 61.63 GB** | **0.1140 / 6.35s / 64.47 GB** |

High-definition camera pose estimation and depth estimation under the fixed-HD protocol:

| Task & Dataset | Metric | ReDT-$\Omega$ (Ours) | Best Baseline | Gain |
|----------------|--------|----------------------|---------------|------|
| MVS-Synth (2K) Pose | AUC@30 $\uparrow$ | **92.72** | 83.46 (VGGT-$\Omega$) | +9.26 |
| ScanNet++ (2K) Pose | AUC@30 $\uparrow$ | **93.65** | 79.22 (DepthAnything3) | +14.43 |
| DynamicReplica (1K) Depth | AbsRel $\downarrow$ / $\delta<1.25 \uparrow$ | **0.0133 / 0.9959** | 0.0246 / 0.9938 (VGGT-$\Omega$) | -45.9% AbsRel |
| Spring (2K) Depth | AbsRel $\downarrow$ / $\delta<1.25 \uparrow$ | **0.0600 / 0.9661** | 0.0692 / 0.9457 (VGGT-$\Omega$) | -13.3% AbsRel |

On standard sub-HD benchmarks (ScanNet 100/300/500 frames and 7-Scenes sparse/dense), ReDT-$\Omega$ maintains top-tier accuracy with fast scaling (ScanNet-100/300/500 CD 0.416 / 0.431 / 0.451 in 1.5s / 4.2s / 6.7s; 7-Scenes sparse/dense CD 0.033 / 0.032), running over 5x faster than VGGT-$\Omega$ on 500 frames and beating ZipMap in both accuracy and speed. For 100 frames at 2K (FHD), ReDT completes inference in 8.2s within 61 GB peak GPU memory.

### Ablation Study
Component ablation on ETH3D across 1K, 2K, and 4K resolutions:

| Config | ETH3D (1K) CD / AbsRel / AUC@30 | ETH3D (2K) CD / AbsRel / AUC@30 | ETH3D (4K) CD / AbsRel / AUC@30 | Note |
|--------|---------------------------------|---------------------------------|---------------------------------|------|
| ReDT-$\Omega$ (Full) | **0.1137 / 0.0356 / 86.09** | **0.1140 / 0.0332 / 86.82** | **0.1249 / 0.0425 / 85.75** | full model, stable across resolutions |
| w/o Adaptive Tokenizer | 0.1239 / 0.0644 / 84.16 | 0.1241 / 0.0627 / 84.74 | 0.1455 / 0.0943 / 83.77 | >2x worse AbsRel at 4K |
| w/o Basis Projection | 0.1344 / 0.0859 / 82.99 | 0.1631 / 0.1236 / 78.87 | OOM / OOM / OOM | largest 1K/2K drop; OOM at 4K |
| w/o Test-Time Training | 0.1195 / 0.0373 / 81.93 | 0.1198 / 0.0348 / 82.30 | 0.1313 / 0.0447 / 81.50 | -4.16 to -4.52 pose AUC@30 |

Basis count ablation (ETH3D 1K): the default $K_{\mathrm{enc}}=512, K_{\mathrm{agg}}=64$ achieves CD 0.1137, AbsRel 0.0356, and AUC@30 86.09. Halving the encoder basis to $K_{\mathrm{enc}}=256$ collapses pose accuracy (CD 0.3737, AUC@30 36.18), while doubling the aggregator basis to $K_{\mathrm{agg}}=128$ degrades all three metrics (CD 0.1420, AbsRel 0.0430, AUC@30 81.79).

### Key Findings
- **Basis projection drives both HD feasibility and geometric accuracy**: removing it causes the steepest CD and AbsRel degradation at 1K/2K and triggers out-of-memory failure at 4K, confirming that fixed-size latent interaction both bounds memory and prevents attention dilution.
- **Adaptive tokenization pays increasing dividends at higher resolutions**: dropping the quadtree tokenizer raises AbsRel from 0.0356 to 0.0644 at 1K but more than doubles it from 0.0425 to 0.0943 at 4K, showing that pruning redundant background tokens improves depth estimation beyond mere speedup.
- **Encoder and aggregator have asymmetric basis-capacity needs**: the image encoder needs sufficient basis capacity ($K_{\mathrm{enc}}=512$) to preserve per-view spatial detail, whereas expanding the aggregator basis ($K_{\mathrm{agg}}=128$) adds redundant degrees of freedom that hurt cross-view correspondence, aligning with the effective rank analysis.
- **Strong recovery of thin structures and dynamic foregrounds**: on dynamic HD Spider-Man sequences, VGGT yields dispersed point clouds and ZipMap loses the thin web strand with trajectory jitter, whereas ReDT cleanly preserves both the character silhouette, thin web strand, and smooth camera trajectory.

## Highlights & Insights
- **Controlled diagnostics pinpointing why HD hurts prior models**: rather than treating HD degradation as a vague capacity issue, the downsample-then-upsample experiment isolates pure sampling-density sensitivity (attention dilution), and the constant SVD effective rank provides direct empirical justification for fixed-size basis compression.
- **Area-weighted quadrature unifies adaptive patching with neural operator theory**: feeding the physical spatial area of quadtree-merged patches directly into DIVA as quadrature weights $c_i$ corrects token-support imbalance while making the attention layer asymptotically discretization-consistent.
- **End-to-end resolution linearization across encoder and aggregator**: unlike ZipMap or VGG-T3, which only linearize inter-view global attention, ReDT applies DIVA + TTT throughout the DINO encoder and frame attention, removing per-view quadratic scaling and transferring cleanly across both VGGT and VGGT-$\Omega$ backbones.
- **Transferable blueprint for dense high-resolution vision**: combining entropy-guided quadtree tokenization, area-weighted low-rank basis projection, and linear-time latent interaction can be adapted to high-resolution video understanding, remote sensing, and whole-slide medical imaging transformers.

## Limitations & Future Work
- **Downstream prediction heads remain coupled and quadratic in view count**: as noted in Appendices §6.4–§6.5, the unchanged DPT head leaves an $\mathcal{O}(N^2)$ term in full-model complexity, and the discretization-consistency analysis does not cover the retained heads or guarantee invariance to adding many new views.
- **Static low-level entropy criterion for quadtree merging**: merging patches solely by pre-encoder image-space entropy may over-coarsen geometrically important low-texture surfaces (such as slanted walls or specular planes); learned geometry-aware adaptive tokenization is a natural follow-up.
- **Fixed basis budgets and mild 4K drift**: basis counts ($K_{\mathrm{enc}}=512, K_{\mathrm{agg}}=64$) and TTT iterations (5 Muon steps) are fixed regardless of scene complexity, and 4K ETH3D CD (0.1249) still ticks up slightly relative to 1K/2K (0.1137/0.1140); adaptive basis allocation and discretization-invariant decoders warrant future work.

## Related Work & Insights
- **vs VGGT / VGGT-$\Omega$**: these foundational visual geometry transformers excel at SD/1K but suffer quadratic HD compute and attention dilution; ReDT replaces their SDPA blocks with adaptive tokenization and DIVA+TTT, running up to 16x faster at 2K while improving reconstruction, pose, and depth accuracy.
- **vs ZipMap / VGG-T3**: both linearize global cross-view attention with TTT, yet retain quadratic SDPA in the image encoder and frame attention, causing heavy memory growth and quality loss on HD inputs; ReDT decouples resolution as well as view count, running up to 4.5x faster than ZipMap at 2K with substantially lower CD.
- **vs HD-VGGT / FastVGGT / FlashVGGT**: these methods reduce token overhead via selective high-res extraction, token merging, or compressed descriptors without addressing discretization sensitivity; ReDT grounds token compression in quadrature-aware basis operators with orthonormal regularization, scaling cleanly across both SD long sequences and HD scenes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly integrates effective-rank diagnostics, quadtree adaptive patching, quadrature-aware basis projection, and latent-space TTT with solid operator-theoretic grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across seven HD and two SD benchmarks under a unified fine-tuning protocol, covering point clouds, poses, depth, and multi-resolution ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from empirical diagnosis (upsampling control, Wasserstein drift, SVD effective rank) to architecture and complexity analysis.
- Value: ⭐⭐⭐⭐⭐ Breaks both the compute and accuracy barriers for 2K/4K feed-forward 3D reconstruction, offering a practical blueprint for resolution-scalable 3D foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer](../../NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr.md)
- [\[ICLR 2027\] T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images](t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f.md)
- [\[NeurIPS 2026\] TurboVGGT: Fast Visual Geometry Reconstruction with Adaptive Alternating Attention](../../NeurIPS2026/3d_reconstruction/turbovggt_fast_visual_geometry_reconstruction_with_adaptive_alternating_attentio.md)
- [\[ICLR 2027\] RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction](rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr.md)
- [\[ICLR 2027\] Light Field Primitive for Novel View Synthesis](light_field_primitive_for_novel_view_synthesis.md)

</div>

<!-- RELATED:END -->
