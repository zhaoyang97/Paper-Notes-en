---
title: >-
  [Paper Note] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Feed-Forward 3D Gaussian Splatting] RLSplat replaces dense-then-prune budget control with a GSPO-trained Gaussian allocation policy and hierarchical local cross-attention decoder, outperforming prior methods across all budgets with up to 4.1x speedup and 9.6x lower peak VRAM.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Feed-Forward 3D Gaussian Splatting
  - Budget-Controllable Reconstruction
  - Policy Optimization
  - Hierarchical Neighbor Attention
date: 2026-12-19
content_hash: 7d4cd4565477c085
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/) for clean math rendering, diagrams, and cross-venue search.

# RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting

**Conference**: ICLR 2027  
**arXiv**: [2610.27712](https://arxiv.org/abs/2610.27712)  
**OpenReview**: [https://openreview.net/forum?id=rXxxRU7bET](https://openreview.net/forum?id=rXxxRU7bET)  
**Code**: [https://github.com/mlvlab/RLSplat](https://github.com/mlvlab/RLSplat)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Feed-Forward 3D Gaussian Splatting, Budget-Controllable Reconstruction, Policy Optimization, Hierarchical Neighbor Attention, Resource-Linear Decoding  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/](https://en.papernotes.org/ICLR2027/3d_reconstruction/rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/)  

## TL;DR
RLSplat reformulates budget-controllable feed-forward 3D Gaussian Splatting (FF3DGS) from dense prediction followed by pruning into direct budget allocation and local refinement, outperforming prior methods at every budget while running up to 4.1x faster with 9.6x less peak VRAM at low budgets.

## Background & Motivation
Feed-forward 3D Gaussian Splatting (FF3DGS) reconstructs 3D scenes from uncalibrated multi-view images in a single forward pass, eliminating the minutes-to-hours per-scene optimization of standard 3DGS and making on-the-fly 3D scene representations practical for AR/VR, robotics, and 3D vision-language models. Early FF3DGS methods (such as pixelSplat, MVSplat, and NoPoSplat) assign a fixed number of Gaussians per pixel or voxel, which creates heavy redundancy in overlapping views and textureless regions while locking the output size to image resolution and view count. Compact query-based alternatives (such as C3G and GlobalSplat) reduce Gaussian count via fixed learnable queries, but cannot adapt the budget at inference without retraining.

Recent budget-controllable FF3DGS methods address output size adaptability: EcoSplat predicts one Gaussian per pixel and retains the top-$B$ by budget-conditioned opacity, while F4Splat predicts multi-scale candidates and selects $B$ Gaussians across regions. However, both control only the size of the final representation and ignore the cost of producing it—regardless of how small $B$ is, they still predict a dense candidate set first, leaving inference latency and peak memory nearly constant across budgets.

Achieving true resource linearity requires deciding where Gaussians belong *before* decoding them, and refining only those $B$ Gaussians without quadratic attention overhead. **Core idea: cast budget-controllable FF3DGS as allocate-then-decode—learn a GSPO-optimized Gaussian allocation policy that distributes exactly $B$ Gaussians across local 3D anchors, and decode them with a resource-linear local cross-attention decoder backed by hierarchical neighbor search at $\mathcal{O}(B K_{\mathrm{gs}})$ complexity.**

## Method

### Overall Architecture
Given $V$ uncalibrated context images and a target Gaussian budget $B$, RLSplat outputs context camera parameters and exactly $B$ 3D Gaussians in one forward pass. A geometry backbone (DVLT) first predicts camera poses and encodes the images into $N$ anchor tokens representing local 3D scene regions. The Gaussian allocation policy then assigns an integer count $k_n$ to each anchor summing strictly to $B$. Next, the resource-linear decoder spawns exactly $k_n$ Gaussian tokens per anchor, predicts initial Gaussians, and refines them via local cross-attention over neighbors retrieved by hierarchical neighbor search; during training, locality regularizers and projection anchoring keep Gaussians spatially aligned with their parent anchors and neighborhoods.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: V uncalibrated images + budget B"] --> B["Geometry Backbone (DVLT)<br/>Predict cameras & extract N local anchors"]
    B --> C["Gaussian Allocation Policy with GSPO<br/>Assign per-anchor counts k_n summing to B"]
    C --> D["Resource-Linear Decoding & Local Refinement<br/>Spawn B tokens, O(B·K_gs) local cross-attention"]
    E["Locality Regularizers & Projection Anchoring<br/>Voronoi / offset / reprojection constraints"] -.->|training constraints| D
    D --> F["Output: exactly B 3D Gaussians + cameras"]
```

### Key Designs

**1. Gaussian Allocation Policy with GSPO: learning discrete budget allocation end to end**

Rather than generating dense candidates and pruning them, RLSplat predicts per-anchor allocation probabilities $\mathbf{p} = \operatorname{softmax}(\mathbf{l})$ directly from anchor tokens. The policy head is conditioned on the target budget through FiLM modulation driven by the log-ratio scalar $u = \log_2(B/N)$, allowing a single model to shift its allocation strategy smoothly from extreme low budgets to large budgets. Discrete allocation is modeled as sampling $\mathbf{k} \sim \operatorname{Mult}(B, \mathbf{p})$.

Because discrete counts are non-differentiable and can only be evaluated by rendering the resulting Gaussians, the policy is trained with Group Sequence Policy Optimization (GSPO). At each step, $C=5$ rollout allocations are sampled from the stop-gradient policy, decoded into 3DGS scenes, and rasterized at novel views without gradient tracking to compute rewards $R_c = -\mathcal{L}_{\mathrm{recon}}^{(c)}$ and group-standardized advantages $\hat{A}_c$. Treating an allocation as a length-$B$ sequence, RLSplat defines a length-normalized importance ratio and maximizes the clipped policy objective:

$$s_c = \left(\frac{\pi_\psi(\mathbf{k}^{(c)})}{\pi_{\mathrm{old}}(\mathbf{k}^{(c)})}\right)^{\frac{1}{B}} = \exp\left(\frac{1}{B}\sum_{n=1}^{N} k_n^{(c)} \log \frac{p_n}{\operatorname{sg}(p_n)}\right)$$

At inference (and for the reconstruction loss pass during policy training), stochastic sampling is replaced by deterministic systematic rounding of $B\mathbf{p}$ with fixed phase $\varphi = \tfrac{1}{2}$: using cumulative probabilities $P_n$ along a fixed anchor order, $k_n^\star = \lceil B P_n - \varphi \rceil - \lceil B P_{n-1} - \varphi \rceil$. This takes $\mathcal{O}(N)$ time with a single prefix sum and no sorting, guarantees an exact sum of $B$, restricts each anchor to $\lfloor B p_n \rfloor$ or $\lceil B p_n \rceil$, and assigns zero Gaussians whenever $p_n = 0$.

**2. Resource-Linear Decoding & Local Refinement: scaling compute and VRAM linearly with $B$**

Given $\mathbf{k}$, the decoder instantiates exactly $B$ Gaussian tokens and packs all tokens across a batch into a single unpadded sequence. To distinguish the $k_n$ slots spawned from the same anchor while generalizing across arbitrary counts, slot $r \in \{0, \dots, k_n - 1\}$ is assigned relative position $\rho_{n,r} = (r + \tfrac{1}{2})/k_n$ and encoded with a mip-NeRF-style integrated positional encoding over bin width $1/k_n$ (suppressing high-frequency aliasing between nearby $k_n$ values), fused into the anchor feature via zero-initialized FiLM. An initial head predicts $\mathbf{g}_b^0$ and initial center $\bm{\mu}_b^0$ for each token.

Per-token prediction alone lacks cross-Gaussian spatial consistency, yet global self-attention over $B$ tokens incurs $\mathcal{O}(B^2)$ cost. RLSplat excludes empty anchors ($k_n = 0$), computes the centroid $\bar{\bm{\mu}}_n$ of each active anchor's initial Gaussians, and runs a two-level hierarchical neighbor search: first finding the $K_{\mathrm{anc}} = 16$ nearest anchors, then finding the $K_{\mathrm{gs}} = 16$ nearest Gaussian tokens only within those local anchors. Neighbor indices are computed once on detached initial centers and shared across all $L = 2$ decoder layers, where each token attends only to its $K_{\mathrm{gs}}$ neighbors via cross-attention and an FFN before a zero-initialized residual head predicts $\Delta \mathbf{g}_b$. Decoding therefore costs $\mathcal{O}(B K_{\mathrm{gs}})$, and $K_{\mathrm{gs}}$ can be adjusted at inference without retraining to trade memory for fidelity.

**3. Locality Regularizers & Projection Anchoring: keeping hierarchical neighborhoods exact**

Hierarchical neighbor search is accurate only if each Gaussian's true spatial neighbors actually reside inside its parent anchor's neighborhood $\mathcal{N}^{\mathrm{anc}}(n_b)$, and budget allocation is meaningful only if each anchor remains tied to its local scene region.

RLSplat enforces this with three spatial constraints. First, a Voronoi loss $\mathcal{L}_{\mathrm{vor}}$ keeps every initial Gaussian center $\bm{\mu}_b^0$ closer to its parent anchor centroid than to any neighboring anchor centroid:

$$\mathcal{L}_{\mathrm{vor}} = \frac{1}{B}\sum_{b=1}^{B}\sum_{m \in \mathcal{N}^{\mathrm{anc}}(n_b)} \max\left(0,\ \|\bm{\mu}_b^0 - \bar{\bm{\mu}}_{n_b}\| - \|\bm{\mu}_b^0 - \bar{\bm{\mu}}_m\|\right)$$

Second, an offset loss $\mathcal{L}_{\mathrm{offset}}$ penalizes refinement displacements $\|\Delta \bm{\mu}_b\|$ exceeding a margin $\delta = 0.5$ relative to the local anchor spacing $d_{n_b}$ (the median distance to the $K_{\mathrm{anc}}$ nearest anchors), preventing Gaussians from drifting out of their initial neighborhoods. Third, a projection loss $\mathcal{L}_{\mathrm{proj}}$ reprojects each anchor's Gaussians back toward its source image patch with a cheirality penalty to prevent Gaussians from landing behind the camera.

### Loss & Training
Training runs in two stages on RealEstate10K with $V \in \{2,3,4,6,8,12,24\}$ uncalibrated views. Context views are bilinearly upsampled from $256\times 256$ to $504\times 504$ for the DVLT backbone (12 inference steps), while target views and evaluation remain at $256\times 256$, with budgets sampled from $[2048, 16384V]$.

- **Base training (40,000 steps)**: Trains the backbone and decoder without a policy head using uniformly random allocations so the decoder handles diverse per-anchor counts. Uses AdamW at lr $10^{-4}$ ($0.1\times$ for the backbone) with reconstruction loss (MSE 1.0 + VGG-LPIPS 0.05), camera loss $\mathcal{L}_{\mathrm{cam}}$, projection loss (reprojection 0.1 + cheirality 0.05), Voronoi loss (1.0), and offset loss (0.01).
- **Policy training (5,000 steps)**: Attaches the zero-initialized policy head (starting strictly uniform, matching base training with no distribution shift) and fine-tunes all parameters with GSPO policy loss (weight 1.0, zero KL/entropy penalty, $\mathcal{L}_{\mathrm{offset}}$ disabled). Learning rate drops to $10^{-5}$ ($30\times$ on the policy head), and budgets are drawn from $\mathrm{Beta}(1, 4)$ to emphasize the low-budget regime where allocation matters most.

## Key Experimental Results

### Main Results
All main evaluations are zero-shot on ACID (249 aerial coastal/natural scenes, $256\times 256$) from the RealEstate10K-trained model; latency and peak VRAM are measured on a single RTX A6000 with batch size 1.

| Views | Budget / View (Total #GS) | Method | LPIPS ↓ | SSIM ↑ | PSNR ↑ |
|-------|---------------------------|--------|---------|--------|--------|
| 8 views | 4K (32K) | EcoSplat | 0.300 | 0.669 | 23.29 |
| 8 views | 4K (32K) | F4Splat | 0.240 | 0.718 | 24.50 |
| 8 views | 4K (32K) | **RLSplat (Ours)** | **0.211** | **0.756** | **25.24** |
| 8 views | 2K (16K) | EcoSplat | 0.357 | 0.621 | 21.63 |
| 8 views | 2K (16K) | F4Splat | 0.269 | 0.694 | 24.12 |
| 8 views | 2K (16K) | **RLSplat (Ours)** | **0.224** | **0.749** | **25.11** |
| 8 views | 1K (8K) | EcoSplat | 0.456 | 0.533 | 18.99 |
| 8 views | 1K (8K) | F4Splat | 0.307 | 0.664 | 23.61 |
| 8 views | 1K (8K) | **RLSplat (Ours)** | **0.254** | **0.734** | **24.82** |
| 16 views | 1K (16K) | F4Splat / **RLSplat** | 0.276 / **0.226** | 0.690 / **0.760** | 24.21 / **25.38** |
| 24 views | 1K (24K) | F4Splat / **RLSplat** | 0.263 / **0.215** | 0.702 / **0.771** | 24.45 / **25.58** |

Against budget-fixed dense FF3DGS methods on ACID (24 views), NoPoSplat (1536K GS) scores 21.78 dB, AnySplat (1259K GS) scores 24.04 dB, and SPFSplat (1536K GS) scores 25.00 dB, whereas RLSplat reaches **25.58 dB** with only 24K Gaussians (64x fewer). At a 2K total Gaussian budget, RLSplat beats F4Splat by 0.9 dB PSNR while using **9.6x less peak VRAM** and running **4.1x faster**.

### Ablation Study
Evaluated on ACID (8 views, total budget $B = 8{,}192$). Architecture/loss ablations use a shortened 5K-step pretraining schedule from scratch; allocation ablations fine-tune for 1K steps from a shared base checkpoint.

| Group | Config | LPIPS ↓ | SSIM ↑ | PSNR ↑ | Note |
|-------|--------|---------|--------|--------|------|
| Architecture & Loss | Full model | **0.353** | **0.643** | **22.84** | full base model (5K steps) |
| Architecture & Loss | w/o $\mathcal{L}_{\mathrm{offset}}$ | 0.394 | 0.630 | 22.31 | -0.53 dB; drift breaks neighborhoods |
| Architecture & Loss | w/o $\mathcal{L}_{\mathrm{offset}}, \mathcal{L}_{\mathrm{vor}}$ | 0.479 | 0.547 | 20.33 | -2.51 dB; Gaussians leave anchor cells |
| Architecture & Loss | w/o $\mathcal{L}_{\mathrm{proj}}$ | 0.731 | 0.007 | 5.80 | reconstruction collapses completely |
| Architecture & Loss | w/o local refinement | 0.425 | 0.607 | 21.88 | -0.96 dB; lacks neighbor consistency |
| Allocation | Base (random) | 0.277 | 0.708 | 24.18 | pretrained base before fine-tuning |
| Allocation | Uniform | 0.271 | 0.720 | 24.53 | uniform split across anchors |
| Allocation | Edge-based (Sobel) | 0.268 | 0.727 | 24.76 | heuristic by image gradient |
| Allocation | **Policy (GSPO)** | **0.253** | **0.734** | **24.83** | best on all three metrics |

### Key Findings
- **Gains widen as the budget tightens**: With 8 views, RLSplat's PSNR margin over F4Splat grows from +0.74 dB at 4K/view to +0.99 dB at 2K/view and +1.21 dB at 1K/view; even at 1K/view (4x fewer Gaussians), RLSplat outperforms F4Splat at 4K/view.
- **Spatial regularizers make hierarchical search nearly exact**: At 65,536 Gaussians, hierarchical neighbor search is **27x faster** than exact search (8.1 ms vs. 220.8 ms), cutting end-to-end latency from 539.2 ms to 328.3 ms. With $\mathcal{L}_{\mathrm{vor}}$, it retrieves the exact same $K_{\mathrm{gs}}$ nearest neighbors for **99.0%** of Gaussians, compared to only **60.2%** without it.
- **Content-aware cross-view and intra-view allocation**: Allocation maps show that the learned policy empties smooth walls, water, and sky while concentrating Gaussians on thin high-frequency geometry (stair balusters, checkerboard floors, facades), and shifts budget away from textureless views toward information-rich views.
- **Robust GSPO hyperparameters and flexible test-time $K_{\mathrm{gs}}$**: Varying group size $C \in \{3,5,7\}$ and temperature $\tau \in \{0.8, 1.0, 1.2\}$ stays within 0.11 dB PSNR ($C=5, \tau=1.0$ is best). Changing $K_{\mathrm{gs}}$ at inference without retraining lets users save memory at high budgets and maximize quality at small budgets.

## Highlights & Insights
- **Exposing the hidden cost of dense-then-prune control**: Prior budget-controllable FF3DGS methods only shrink the output, not the inference footprint; shifting to allocate-then-decode makes latency and VRAM genuinely linear in $B$.
- **Clean adaptation of GSPO to discrete 3D budget allocation**: Viewing $B$ Gaussians as a length-$B$ sequence enables fast, value-free policy optimization using 3DGS rasterization as the reward evaluator, paired with $\mathcal{O}(N)$ deterministic systematic rounding at inference.
- **Co-design of approximate search and geometric regularization**: Combining mip-NeRF-style integrated positional encoding, hierarchical local cross-attention, and Voronoi/offset regularizers yields a 27x search speedup with 99.0% exact-neighbor fidelity—a pattern readily transferable to large-scale point cloud or dynamic 3DGS decoders.

## Limitations & Future Work
- **Fixed image-encoding overhead**: As noted in Appendix A, the DVLT geometry backbone incurs a constant cost independent of $B$, bounding speedups at very small budgets; budget-aware or sparse image encoding is a natural next step.
- **Narrow resolution and benchmark scope**: Evaluation is restricted to $256\times 256$ resolution and a single RE10K-to-ACID cross-dataset transfer; behavior at higher resolutions (e.g., 512p/1080p) and complex indoor or object-centric benchmarks remains untested.
- **Unverified downstream gains**: While RLSplat is motivated by resource-constrained downstream consumers like 3D VLMs and robot learning, end-to-end evaluation on those tasks is left for future work.

## Related Work & Insights
- **vs EcoSplat / F4Splat**: Both predict dense (per-pixel or multi-scale) Gaussian candidates before pruning or selecting $B$ of them, so inference latency and peak memory stay nearly flat; RLSplat allocates first and decodes only $B$ Gaussians, winning on both quality and compute.
- **vs ZipSplat (concurrent)**: ZipSplat controls Gaussian count at inference by clustering visual tokens, whereas RLSplat learns a rendering-reward-driven allocation policy via RL and refines the spawned Gaussians with local cross-attention.
- **vs NoPoSplat / SPFSplat / AnySplat**: These budget-fixed methods emit hundreds of thousands to over a million Gaussians determined by input resolution and view count; RLSplat surpasses their zero-shot quality with up to 64x fewer Gaussians.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing budget-controllable FF3DGS as RL-based allocation plus resource-linear local decoding is sharp and cohesive.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong comparisons, ablations, memory/latency scaling, and allocation visualizations, though limited to one resolution and one zero-shot dataset.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation and unusually thorough appendix details (systematic rounding, IPE, ablation protocol).
- Value: ⭐⭐⭐⭐⭐ Directly impactful for edge deployment, real-time 3D reconstruction, and resource-bounded 3D VLM or robotics pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)
- [\[AAAI 2027\] GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](../../AAAI2027/3d_reconstruction/gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)

</div>

<!-- RELATED:END -->
