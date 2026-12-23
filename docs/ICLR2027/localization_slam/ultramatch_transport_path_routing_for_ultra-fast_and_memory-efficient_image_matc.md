---
title: >-
  [Paper Note] UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching
description: >-
  [ICLR 2027][Geometric Matching & Localization][Image Matching] UltraMatch routes top-R block transport paths with halo expansion and Sparse Global Dual-Softmax to bypass quadratic dense coarse matching, achieving 32.26 ms latency, 0.44 GiB peak memory, and 6K resolution scalability on a single RTX 3090.
tags:
  - ICLR 2027
  - Geometric Matching & Localization
  - Image Matching
  - Semi-Dense Matching
  - Transport Path Routing
date: 2026-12-19
content_hash: c758b2c0c208871c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/localization_slam/ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/localization_slam/ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc/) for clean math rendering, diagrams, and cross-venue search.

# UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching

**Conference**: ICLR 2027  
**arXiv**: [2609.36980](https://arxiv.org/abs/2609.36980)  
**OpenReview**: [https://openreview.net/forum?id=zJtGycZulV](https://openreview.net/forum?id=zJtGycZulV)  
**Code**: [https://github.com/JiajunLe/UltraMatch](https://github.com/JiajunLe/UltraMatch)  
**Area**: Geometric Matching & Localization  
**Keywords**: Image Feature Matching, Semi-Dense Matching, Transport Path Routing, Sparse Global Dual-Softmax, High-Resolution Inference  
**Web**: [https://en.papernotes.org/ICLR2027/localization_slam/ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc/](https://en.papernotes.org/ICLR2027/localization_slam/ultramatch_transport_path_routing_for_ultra-fast_and_memory-efficient_image_matc/)  

## TL;DR
UltraMatch introduces block-level Transport Path Routing and Sparse Global Dual-Softmax to eliminate the quadratic dense token-to-token similarity matrix in semi-dense matchers, delivering competitive geometric accuracy at 32.26 ms latency and 0.44 GiB peak memory on MegaDepth-1500 while scaling up to 6K resolution on a single RTX 3090.

## Background & Motivation
Image feature matching underpins structure from motion (SfM), visual localization, and SLAM. Detector-free semi-dense matchers initiated by LoFTR directly match dense feature grids and refine selected correspondences to subpixel precision, substantially outperforming sparse keypoint pipelines under weak textures and large viewpoint shifts. Recent efficient matchers—such as ELoFTR, JamMa, SLiM, and EDM—have heavily optimized feature extraction, cross-image interaction (via aggregated attention or Mamba state-space models), and subpixel refinement.

Despite these optimizations, coarse matching across existing semi-dense matchers still constructs and normalizes a dense all-pairs token similarity matrix over the $1/8$-resolution grid, incurring $\mathcal{O}(N^2)$ compute and memory complexity in the token count $N$. As input resolution grows, this matrix rapidly exhausts GPU memory, causing official configurations of recent semi-dense methods to run out of memory before reaching 2K on a 24 GB RTX 3090. Simply avoiding matrix materialization through chunked streaming Dual-Softmax cuts peak memory but still exhaustively scans the entire quadratic similarity space with recomputation, multiplying latency. Fundamentally, each source token can have at most one valid correspondence, making exhaustive evaluation over almost entirely irrelevant target tokens severely redundant.

Drawing inspiration from multiscale optimal transport—which progressively prunes candidate transport paths from coarse to fine—the authors view dense token matching as a complete bipartite graph and prune it at the coarse block level before evaluating fine-grid token similarities. **Core idea: use interacted $1/32$ coarse features to route only the top-$R$ target blocks (expanded by a one-token halo) for each source block, perform token matching exclusively over this sparse routed space with a Sparse Global Dual-Softmax that preserves cross-block competition, and pair it with a structurally reparameterized backbone and a shared-parameter tiny fine matching head for ultra-fast, low-memory matching up to 6K.**

## Method

### Overall Architecture
UltraMatch takes an image pair and outputs subpixel-accurate semi-dense correspondences through four tightly integrated stages: a compact backbone with deployment-time structural reparameterization extracts multi-scale features; cross-image feature interaction runs strictly at $1/32$ resolution and propagates context back to $1/8$ via a reparameterized fusion module; Sparse Transport Path Matching routes top-$R$ block candidates at $1/32$ and executes Sparse Global Dual-Softmax on the $1/8$ grid to produce coarse matches; and a shared-parameter tiny fine matching head estimates bidirectional subpixel offsets and uncertainties.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image Pair I0, I1"] --> B["Structural Reparameterization<br/>Multi-branch train / single 3x3 infer"]
    B --> C["1/32 Feature Interaction & RepFuse<br/>Alternating self/cross-attn + fusion"]
    C --> D["Transport Path Routing & Halo<br/>1/32 block Top-R routing + 1-token halo"]
    D --> E["Sparse Global Dual-Softmax<br/>Route-prior sparse global normalization"]
    E --> F["Shared-Parameter Tiny Fine Head<br/>Shared residual encoder + bidirectional offsets"]
    F --> G["Subpixel Semi-Dense Matches"]
```

### Key Designs

**1. Structural Reparameterization for Feature Extraction: enriching a compact backbone without extra inference branches**

To keep front-end latency and memory minimal, UltraMatch uses a highly compact CNN backbone that produces $1/8$ (128-dim), $1/16$ (256-dim), and $1/32$ (256-dim) multi-scale features alongside a dedicated 256-dim $1/8$ fine feature map. Rather than shrinking capacity further at the expense of matching accuracy, the authors exploit structural reparameterization (RepVGG/ACNet style) from the $1/8$ to $1/32$ stages, recognizing that the optimization space need not match the deployed parameter space.

During training, each reparameterizable block sums parallel $3\times 3$, $1\times 1$, $1\times 3$, and $3\times 1$ convolutional branches before applying a shared Batch Normalization layer. At inference, the zero-padded kernels are summed and the shared BN is folded into a single equivalent $3\times 3$ convolution with zero extra runtime branches. Similarly, after $L=2$ alternating self- and cross-attention layers refine the $1/32$ features, propagating context back to $1/16$ and $1/8$ via EDM's Correlation Injection Module also reparameterizes its fusion convolutions (RepFuse), giving training-time representational flexibility at single-branch inference cost.

**2. Transport Path Routing with Halo Expansion: pruning nearly all invalid token pairs at negligible cost**

To break the $\mathcal{O}(N^2)$ coarse-matching bottleneck, UltraMatch leverages the fact that interacted $1/32$ features already encode strong cross-image correspondence cues, and each $1/32$ unit aligns directly with a $B\times B$ ($B=4$) block on the $1/8$ grid. A shared $1\times 1$ Conv-BN projects these $1/32$ features to 64 dimensions followed by $\ell_2$ normalization, yielding scaled cosine affinities $S_{uv}^r$ between source and target blocks. Each source block retains only its top-$R$ target blocks ($R=6$ at inference; cycled over $\{4, 6, 8\}$ during training for robustness).

Because rigid block boundaries can sever valid correspondences sitting near block edges, every routed target block is expanded on the $1/8$ grid by a halo of $h=1$ token, and overlapping candidates are merged into the source block's candidate set $\mathcal{C}_u$. Token-level similarity is then restricted to these routed candidates, reducing similarity complexity from $\mathcal{O}(N^2 C)$ to $\mathcal{O}(N R (B+2h)^2 C)$—approximately linear in $N$ for fixed $R, B, h$. On MegaDepth, the router consumes less than 1% of total runtime (0.32 ms) while preserving 98.8% ground-truth match coverage.

**3. Sparse Global Dual-Softmax: restoring cross-block global competition over the sparse candidate graph**

Restricting similarities to routed blocks is insufficient if normalization is performed independently per source block, as that eliminates global mutual-exclusion competition among different source blocks targeting the same token. UltraMatch first injects the block routing affinity as a structural prior into each evaluated token similarity:

$$S_{ij}^{(u)}=\frac{\left(\widetilde{\bm{F}}_{0,i}^{8}\right)^{\mathsf{T}}\widetilde{\bm{F}}_{1,j}^{8}}{C\tau_{c}}+\omega S_{u,b(j)}^{r},\quad i\in\mathcal{T}_{B}(u),\;j\in\mathcal{C}_{u}$$

where $b(j)$ indexes the target block containing token $j$ and $\omega=\tanh(\widehat{\omega})$ is a learnable scalar initialized to zero. All routed token pairs are then packed into a unified sparse matching space $\mathcal{G}=\bigcup_{u}\mathcal{T}_{B}(u)\times\mathcal{C}_{u}$ without ever materializing the full $N\times N$ matrix, and Dual-Softmax is applied globally across $\mathcal{G}$:

$$P_{ij}=\frac{\exp(S_{ij})}{\sum_{j^{\prime}:(i,j^{\prime})\in\mathcal{G}}\exp(S_{ij^{\prime}})}\cdot\frac{\exp(S_{ij})}{\sum_{i^{\prime}:(i^{\prime},j)\in\mathcal{G}}\exp(S_{i^{\prime}j})},\qquad(i,j)\in\mathcal{G}$$

Row normalization enforces competition among each source token's routed candidates, while column normalization aggregates all cross-block edges arriving at the same target token. This preserves global competition at $\mathcal{O}(|\mathcal{G}|)$ complexity before selecting each source token's best target and applying global Top-$K$ filtering to obtain $\mathcal{M}_c$.

**4. Shared-Parameter Tiny Fine Matching Head: symmetric parameter sharing for lightweight bidirectional refinement**

To keep subpixel refinement fast and compact, UltraMatch indexes the $1/8$ fine feature and interacted $1/8$ feature for each coarse match $(i,j)$, sums them element-wise into query feature $q$ and reference feature $r$, and passes both through the exact same two-layer linear-GELU residual encoder. Rather than maintaining separate query and reference encoders, directional order is preserved by concatenating the encoded features as $[q'; r']$ before fusing them via a compact residual pair encoder.

Two tiny axis-specific heads then predict 17 discrete offset logits uniformly spaced over $[-0.5, 0.5]$ along each axis (yielding $[-4, 4]$-pixel subpixel displacements in the resized image via soft argmax) plus sigmoid-mapped uncertainties $\sigma_x, \sigma_y \in (0,1)$. The identical head is run in both $(q,r)$ and $(r,q)$ directions, retaining the higher-confidence direction scored by $1-(\sigma_x+\sigma_y)/2$ in only 4.17 ms.

### Loss & Training
The router is supervised by three complementary losses computed symmetrically in both source-to-target and target-to-source directions (by transposing $S^r$) and averaged: a multi-positive softmax loss $\mathcal{L}_r$ over positive target blocks $\mathcal{P}_u$, a halo-aware coverage loss $\mathcal{L}_{\mathrm{cov}}$ over the expanded positive set $\widehat{\mathcal{P}}_u$, and a ranking loss ensuring the best covering block score $s_{ij}$ stays above the $R$-th largest routing score $\beta_{ij}$ by margin $\mu=0.5$:

$$\mathcal{L}_{\mathrm{rank}}=\frac{1}{|\mathcal{M}_{c}^{gt}|}\sum_{(i,j)\in\mathcal{M}_{c}^{gt}}\operatorname{softplus}\left(\beta_{ij}-s_{ij}+\mu\right)$$

Combined as $\mathcal{L}_{\mathrm{route}}=\mathcal{L}_{r}+\mathcal{L}_{\mathrm{cov}}+\lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}$ ($\lambda_{\mathrm{rank}}=0.5$), this joins ELoFTR's focal loss $\mathcal{L}_c$ (applied only to ground-truth matches inside $\mathcal{G}$) and EDM's Residual Log-Likelihood Estimation (RLE) loss $\mathcal{L}_f$ to form $\mathcal{L}=\mathcal{L}_c+\lambda_r\mathcal{L}_{\mathrm{route}}+\lambda_f\mathcal{L}_f$ ($\lambda_r=0.1, \lambda_f=0.2$).

UltraMatch is trained exclusively on MegaDepth at $832\times 832$ resolution for 30 epochs using AdamW (initial LR $2\times 10^{-3}$, weight decay 0.1, halved at epochs $\{8,12,16,20,24\}$), batch size 32 across four RTX 3090 GPUs, finishing in under 7 hours. At inference, selective BF16 autocasting is applied only to feature extraction and interaction, while routing, coarse matching, and refinement remain in FP32.

## Key Experimental Results

### Main Results

On relative pose estimation (zero-shot ScanNet-1500 and in-domain MegaDepth-1500), runtime and peak memory are measured per $1152\times 1152$ MegaDepth image pair on a single RTX 3090 (Table 1):

| Category | Method | ScanNet AUC@5° / 10° / 20° (↑) | MegaDepth AUC@5° / 10° / 20° (↑) | Time (ms) (↓) | Peak Mem. (GiB) (↓) |
|----------|--------|--------------------------------|----------------------------------|--------------|---------------------|
| Sparse | SP + SG | 16.2 / 32.8 / 49.7 | 49.7 / 67.1 / 80.6 | 104.83 | 1.02 |
| Sparse | SP + LG | 14.8 / 30.8 / 47.5 | 49.9 / 67.0 / 80.1 | 53.96 | 1.02 |
| Dense | RoMa | 28.9 / 50.4 / 68.3 | 62.6 / 76.7 / 86.3 | 755.44 | 6.79 |
| Semi-Dense | LoFTR | 16.9 / 33.6 / 50.6 | 52.8 / 69.2 / 81.2 | 376.15 | 12.19 |
| Semi-Dense | ELoFTR | 19.2 / 37.0 / 53.6 | 56.4 / 72.2 / 83.5 | 140.49 | 8.64 |
| Semi-Dense | JamMa | 14.5 / 29.8 / 46.2 | 55.4 / 70.8 / 82.1 | 361.42 | 5.49 |
| Semi-Dense | EDM | 19.8 / 37.5 / 54.4 | 57.5 / 73.2 / 84.2 | 83.45 | 8.24 |
| Semi-Dense | SLiM | 18.0 / 34.7 / 50.4 | 57.9 / 72.8 / 83.5 | 157.63 | 5.14 |
| Semi-Dense | **UltraMatch (Ours)** | **21.1 / 39.8 / 56.6** | 57.4 / 72.5 / 83.6 | **32.26** | **0.44** |

On homography estimation (HPatches) and visual localization (Aachen Day-Night v1.1 and InLoc via HLoc), UltraMatch maintains leading or highly competitive accuracy (Table 2):

| Method | HPatches @3px / @5px / @10px (↑) | Aachen Day (↑) | Aachen Night (↑) | InLoc DUC1 (↑) | InLoc DUC2 (↑) |
|--------|----------------------------------|----------------|------------------|----------------|----------------|
| SP + LG | 35.7 / 51.6 / 70.2 | 89.2 / 96.5 / 99.3 | 72.3 / 89.5 / 99.0 | 48.0 / 68.7 / 79.8 | 44.3 / 71.0 / 75.6 |
| ELoFTR | 53.5 / 64.6 / 75.9 | 88.1 / 95.1 / 98.4 | 73.8 / 90.6 / 98.4 | 52.0 / 72.2 / 84.8 | 59.5 / 82.4 / 87.0 |
| EDM | 52.7 / 64.7 / 77.0 | 87.4 / 95.6 / 98.2 | 73.3 / 91.1 / 99.0 | 47.5 / 70.2 / 81.3 | 50.4 / 74.8 / 82.4 |
| **UltraMatch (Ours)** | **54.0 / 65.4 / 77.5** | 87.9 / 95.4 / 99.0 | 75.4 / 91.6 / 99.5 | 50.0 / 74.2 / 85.9 | 55.0 / 76.3 / 81.7 |

Transferring Transport Path Routing directly into the coarse stage of four existing semi-dense matchers (retrained from scratch under official protocols) preserves or slightly improves pose accuracy while cutting end-to-end latency by up to $2\times$ and memory by up to 92.7% (Table 3):

| Method | Pose AUC@5° / 10° | End-to-End (ms) | Coarse Stage (ms) | Peak Mem. (GiB) |
|--------|-------------------|-----------------|-------------------|-----------------|
| ELoFTR → + Routing | 54.9 / 71.2 → 55.1 / 71.9 | 141.61 → 76.41 (1.85×) | 77.88 → 7.46 (10.44×) | 8.64 → 2.02 (-76.6%) |
| JamMa → + Routing | 55.7 / 70.6 → 56.0 / 71.3 | 362.64 → 187.05 (1.94×) | 204.54 → 7.05 (29.02×) | 5.49 → 1.43 (-74.0%) |
| SLiM → + Routing | 55.4 / 69.2 → 54.6 / 68.5 | 193.30 → 147.30 (1.31×) | 59.72 → 14.22 (4.20×) | 5.14 → 4.06 (-21.0%) |
| EDM → + Routing | 55.4 / 71.2 → 56.1 / 72.1 | 83.58 → 41.56 (2.01×) | 47.74 → 4.73 (10.09×) | 8.24 → 0.60 (-92.7%) |

### Ablation Study

All ablation variants are retrained from scratch under the same MegaDepth protocol (Table 4):

| Config | AUC@5° | AUC@10° | Time (ms) | Note |
|--------|--------|---------|-----------|------|
| UltraMatch (full model) | **57.4** | **72.5** | **32.26** | full model |
| (1) w/o All Rep. | 55.6 | 71.7 | 35.12 | removing all reparameterization drops AUC@5° by 1.8 |
| (2) w/o Feature Rep. | 56.1 | 72.4 | 34.68 | removing backbone reparameterization drops AUC@5° by 1.3 |
| (3) Dense $1/8$ Matching | 55.8 | 71.9 | 73.78 | dense matching is 2.29× slower and 1.6 points worse |
| (4) w/o Multi-Size | 56.0 | 71.7 | 32.35 | fixed $R$ during training drops AUC@5° by 1.4 |
| (5) w/o Sparse Global DS | 54.1 | 69.7 | 32.68 | per-block independent DS causes the largest drop (-3.3) |
| (6) w/o Halo | 54.6 | 71.0 | 31.77 | removing the 1-token halo drops AUC@5° by 2.8 |
| (7) Routing on $1/8$ Feat. | 56.4 | 72.1 | 39.56 | routing on $1/8$ features adds latency and lowers AUC |
| (8) w/o Route Score Prior | 55.7 | 71.6 | 33.76 | removing $\omega S^r$ drops AUC@5° by 1.7 |
| (9) w/o Shared Encoder | 55.0 | 71.5 | 35.68 | separate query/ref encoders drop AUC@5° by 2.4 |

### Key Findings
- **Global competition and halo tolerance are essential to routing**: replacing Sparse Global Dual-Softmax with per-block independent normalization causes the steepest accuracy drop (-3.3 AUC@5°), and removing the 1-token halo costs 2.8 points. Notably, routed sparse matching (57.4) outperforms dense $1/8$ matching (55.8) within the same architecture, showing that pruning irrelevant candidates with a routing prior acts as an effective regularizer.
- **All three routing losses contribute monotonically**: without routing supervision, AUC@5° sits at 52.4; adding $\mathcal{L}_r$ raises it to 55.7, adding halo-aware $\mathcal{L}_{\mathrm{cov}}$ reaches 56.6, and adding $\mathcal{L}_{\mathrm{rank}}$ achieves 57.4 (Table 8).
- **Gains come from compute sparsification, not memory tricks or precision alone**: chunked Streaming Dual-Softmax matches the low memory footprint (0.43 GiB) but inflates latency to 289.22 ms versus UltraMatch's 32.26 ms (Table 9). Even in full FP32, UltraMatch runs in 37.85 ms and 0.57 GiB—selective BF16 contributes only a $1.17\times$ incremental speedup—while outputting 3,973 matches per pair on average (more than ELoFTR's 3,288, Table 10).
- **Breakthrough high-resolution scalability**: on ETH3D, ELoFTR and EDM hit OOM before 2K, whereas UltraMatch at $1824\times 1216$ is $16.6\times$ faster than ELoFTR with 96.6% less memory and scales cleanly to 6K ($6048\times 4032$) in 7.82 GiB with routing taking only 1.66% of runtime; pose AUC improves up to 2K–3K and remains stable through 6K.
- **Front-end stages are now the dominant cost**: the stage-wise breakdown (Table 7) shows routing takes 0.32 ms (0.99%), coarse matching 4.27 ms (13.24%), and refinement 4.17 ms (12.93%), leaving feature extraction (10.80 ms, 33.48%) and feature interaction (12.13 ms, 37.60%) as 71.1% of total latency.

## Highlights & Insights
- **Materialization-free Sparse Global Dual-Softmax**: rather than falling back to local per-block softmax or slow streaming dense softmax, assembling routed edges into a sparse bipartite graph $\mathcal{G}$ preserves global row-and-column competition at $\mathcal{O}(|\mathcal{G}|)$ cost, matching or beating dense normalization while slashing memory by ~95%.
- **Counterintuitive yet compelling accuracy gains from sparsity and symmetry**: both sparse routed matching (+1.6 AUC@5° over dense $1/8$ matching) and shared query/reference fine encoders (+2.4 AUC@5° over separate encoders) simultaneously improve speed, memory, and pose accuracy by reducing distractor noise and enforcing symmetric inductive bias.
- **Drop-in transferability across semi-dense matchers**: pooling $1/8$ coarse features into $4\times 4$ blocks and inserting Transport Path Routing yields $10\times$–$29\times$ coarse-stage speedups across ELoFTR, EDM, and JamMa without altering their backbones or refinement heads. The same block-routing + halo + sparse global normalization pattern transfers naturally to optical flow, stereo matching, and 3D point cloud registration.

## Limitations & Future Work
- **Fixed routing budget $R=6$ loses coverage at extreme resolutions**: as the authors note in the appendix, holding $R=6$ fixed over a growing number of blocks gradually reduces ground-truth block coverage at high resolutions (and ScanNet $R=6$ coverage is 88.7% vs. 98.8% on MegaDepth). While camera pose estimation remains stable, tasks demanding maximal spatial coverage would benefit from dynamic routing budgets adapted to resolution or routing uncertainty.
- **Accuracy ceiling vs. dense foundation matchers and new front-end bottleneck**: UltraMatch still trails heavy dense matchers like RoMa in absolute pose accuracy (57.4 vs. 62.6 MegaDepth AUC@5°). Furthermore, with coarse matching compressed to 13.2% of runtime, feature extraction and $1/32$ interaction now dominate 71.1% of latency, making lightweight front-end compression the next major lever.

## Related Work & Insights
- **vs ELoFTR / EDM**: ELoFTR accelerates attention and fine correlation while EDM streamlines the full pipeline with RLE refinement, yet both retain $\mathcal{O}(N^2)$ dense coarse matching and OOM below 2K. UltraMatch builds on EDM's Correlation Injection and RLE supervision while eliminating the dense coarse matrix, running $4.35\times$ faster than ELoFTR and $2.59\times$ faster than EDM with ~95% lower memory.
- **vs JamMa / SLiM**: both replace Transformer attention with Mamba state-space models to accelerate feature interaction, leaving dense coarse matching untouched. UltraMatch keeps compact $1/32$ attention and directly sparsifies coarse matching, achieving much lower latency and memory—and even accelerating JamMa's coarse stage by $29\times$ when plugged in.
- **vs SuperPoint + LightGlue**: sparse keypoint matchers have long defined the real-time frontier. UltraMatch runs $1.67\times$ faster (32.26 ms vs. 53.96 ms) with less than half the peak memory (0.44 GiB vs. 1.02 GiB) while outperforming SP+LG by +7.5 AUC@5° on MegaDepth and +6.3 AUC@5° on ScanNet, pushing semi-dense matching ahead of learned sparse pipelines on both speed and memory.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Translates coarse-to-fine optimal transport pruning cleanly into block-level Transport Path Routing, halo expansion, and Sparse Global Dual-Softmax to eliminate the last quadratic bottleneck in semi-dense matching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across pose estimation, homography, visual localization, 6K scalability, four cross-architecture transfers, streaming dense comparison, FP32 controlled benchmarks, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, concise math and complexity analysis, and transparent implementation and evaluation protocols in the appendices.
- Value: ⭐⭐⭐⭐⭐ First semi-dense matcher to surpass SuperPoint+LightGlue in both speed and memory while scaling to 6K on a single consumer GPU, with a directly transferable routing module.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations](trackeverything_long_horizon_dense_tracking_via_de-duplicating_3d_scene_represen.md)
- [\[ICLR 2027\] UniPose9D: Universal Category-Agnostic Object Pose Estimation](unipose9d_universal_category-agnostic_object_pose_estimation.md)
- [\[ICLR 2027\] Hierarchy-GBP: Accelerating Factor Graph Inference via Abstraction and Recovery](hierarchy-gbp_accelerating_factor_graph_inference_via_abstraction_and_recovery.md)
- [\[AAAI 2027\] RGB SLAM with Deep Flow Priors and Per-Pixel Planar Gaussian Representations](../../AAAI2027/localization_slam/rgb_slam_with_deep_flow_priors_and_per-pixel_planar_gaussian_representations.md)
- [\[AAAI 2027\] StructRecon: Robust Prior-Guided Neural Mapping under Trajectory-Constrained Degraded Geometry](../../AAAI2027/localization_slam/structrecon_robust_prior-guided_neural_mapping_under_trajectory-constrained_degr.md)

</div>

<!-- RELATED:END -->
