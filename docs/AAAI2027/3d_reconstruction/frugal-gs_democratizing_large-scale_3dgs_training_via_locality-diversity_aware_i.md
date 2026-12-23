---
title: >-
  [Paper Note] Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam
description: >-
  [AAAI 2027][3D Vision][3D Gaussian Splatting] View reordering and attribute-wise sparse updates accelerate CPU-offloaded Gaussian scene reconstruction.
tags:
  - AAAI 2027
  - 3D Vision
  - 3D Gaussian Splatting
  - Novel View Synthesis
  - CPU Offloading
content_hash: 8c9007134c2ab575
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i/) for clean math rendering, diagrams, and cross-venue search.

# Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam

**Conference**: AAAI 2027 (acceptance author-reported only)  
**arXiv**: [2612.06914](https://arxiv.org/abs/2612.06914)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: 3D Gaussian Splatting, novel view synthesis, CPU offloading, view reordering, sparse Adam  
**Web**: [https://en.papernotes.org/AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i/](https://en.papernotes.org/AAAI2027/3d_reconstruction/frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i/)  

## TL;DR

Frugal-GS speeds up single-GPU 3D Gaussian Splatting (3DGS) training for large scenes through view reordering that preserves diversity while enabling cache reuse and an Adam variant that updates only selected attributes sparsely. Across six scenes, geometric mean throughput is 1.57× that of CLM and 1.26× that of GS-Scale, with comparable rendering quality overall.

## Background & Motivation

Large-scene 3DGS fits a renderable Gaussian representation to images of a captured scene, such as a city block. Larger scenes typically need more primitives to cover complex regions, and conventional GPU training stores each primitive's parameters, gradients, and optimizer states in GPU memory. Moving parameters and optimizer states to host memory makes single-GPU training feasible, but the GPU must now wait for the host to send visible Gaussians, receive gradients, and finish parameter updates. In profiling on LFLS, GPU forward and backward passes take only 19.9% of step time in GS-Scale and 45.6% in CLM; overlapping the work does not eliminate the remaining cost.

Rendering images that share visible Gaussians consecutively can reduce transfers, but nearby cameras often see the scene from nearly the same direction and supply similar gradients. Skipping Gaussians without a current gradient can reduce host memory traffic, but a zero gradient does not make an Adam step a no-op: historical momentum remains, and pausing updates may harm geometric attributes. A single visibility mask cannot solve both bottlenecks.

**Core Idea: reuse Gaussians within a batch without repeating similar observation directions, and apply sparse updates only to opacity and view-dependent color coefficients.**

## Method

### Overall Architecture

The inputs are multiview images with camera parameters and a sparse point cloud that initializes the Gaussians. Locality-Diversity Aware Image Reordering (LDR) sets the training-view order. On a backend that supports within-batch reuse, the GPU renders one image at a time and back-propagates, then the host updates parameters at the batch boundary with Attribute-wise Sparse Adam (ASA). Training produces a Gaussian scene reconstructed from the observations; inference rasterizes it directly into an RGB image for a new camera, without reordering or optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training images, cameras<br/>and initial point cloud"] --> B["Locality-Diversity Aware<br/>Image Reordering"]
    B --> C["Per-image rendering and back-propagation<br/>Reuse Gaussians within the batch"]
    C -->|Batch gradients| D["Attribute-wise Sparse Adam"]
    D -->|Next batch after update| C
    D -->|End of training| E["Reconstructed Gaussian scene"]
    E -->|Inference with a new camera| F["Novel-view RGB"]
```

### Key Designs

**1. Locality-Diversity Aware Image Reordering: rule out repeated directions before maximizing reuse**

Two cameras being close does not necessarily mean they provide the same observation of the shared region. LDR estimates visible sets by frustum-culling the initial Gaussians, takes the spatial centroid of the shared Gaussian centers, and forms unit directions $d_i$ and $d_j$ from the centroid to the camera centers. It defines viewpoint diversity as $1-d_i^\top d_j$. Smaller values indicate more similar directions relative to that shared region. Appendix D specifies that a pair is checked for diversity only if the candidate shares at least 10% of the reference view's visible Gaussians. When overlap is small, the pair has less opportunity to provide redundant gradients to the same primitives.

Starting from a seed view, the algorithm treats the last $W$ selected images as a sliding window. For pairs that require checking, if the candidate's diversity with any image in the window falls below $\tau$, the candidate is excluded from that greedy selection. Among the eligible views, it picks the one that shares the most Gaussians with the immediately preceding image. If no view passes, it picks a random unvisited view, so selection cannot stall or permanently omit a temporarily excluded view. Checking the whole window prevents a near-duplicate direction from reappearing after just a few images, not merely from appearing twice in a row. Before training, LDR builds full-view orders from 8 evenly spaced seeds and adds the reverse of each. It shuffles and concatenates the 16 orders into a fixed schedule that it reuses throughout training (§4.1, Algorithm 1, Appendix D).

**2. Attribute-wise Sparse Adam: update appearance on observation and retain momentum for geometry**

Ordinary Adam decays historical moment estimates even when the current gradient is zero, and its earlier first moment may continue moving parameters. ASA retains these dense updates for Gaussian means, scales, and rotation quaternions, but updates opacity and spherical harmonics (SH) coefficients only for Gaussians visible in the current optimizer step. The geometric attributes jointly determine position, extent, and orientation; sparsifying any one of them on Rubble lowers rendering quality. The split still avoids considerable memory traffic: opacity and SH account for 49 of 59 parameters per primitive, but 49/59 is a parameter fraction, not an end-to-end time saving.

Opacity and SH benefit for different reasons. If opacity continues moving downward without new observations, the Gaussian may end up contributing almost nothing to rendering. Using final opacity below 1/255 as a diagnostic threshold, Appendix A.2 reports that the share on Rubble falls from 7.1% with dense updates to 2.2% with sparse updates. For SH, $k$ consecutive zero-gradient steps multiply the second moment by $\beta_2^k$. Upon renewed visibility, the smaller estimate can shrink the denominator and make the new observation change parameters more. Skipping inactive steps retains that historical scale. In the LFLS control in Appendix A.1, freezing the second moment on inactive steps yields metrics closer to ASA than removing first-moment momentum does. This supports the proposed explanation empirically rather than establishing a universal causal result.

### A Worked Example

Suppose two views in one batch require primitives 1, 2, 3, 5 and 1, 3, 4, 5, respectively (§3.3, Figure 4). If the latter view passes the diversity checks and has the highest overlap, it follows the former. Both views use parameters from before the same optimizer update, allowing the GPU to retain the parameters for 1, 3, and 5 and accumulate their gradients locally. At the transition, it sends back the gradient for outgoing primitive 2 and uploads parameters for incoming primitive 4. At the batch update, geometry remains dense while appearance is updated only for primitives visible in that step. Updating after each image prevents reuse of the same cache along this path.

### Loss & Training

Training uses a photometric reconstruction objective. Appendix C gives the loss as:

$$
L = 0.8 L_1 + 0.2(1-\mathrm{SSIM}).
$$

SH degree increases after every 1K training images until it reaches degree 3. Each configuration processes 200K training-view presentations, 3DGS-MCMC relocation ends at 25K, and configurations share the same target Gaussian budget for each scene. CLM processes 8 images sequentially before updating, whereas GS-Scale updates after each image. LDR defaults to $W=15$ and $\tau=0.1$; ASA adds no scalar hyperparameters. For Aerial, order construction samples 10% of the initial Gaussians, but training still uses the complete initialization point cloud.

## Key Experimental Results

### Main Results

The six scenes come from Mill-19, GauU-Scene, and MatrixCity, with target Gaussian counts from 6M to 40M. The main experiments use an i9-13900K, one RTX 4090, and 64 GB of host memory. Throughput is normalized to the corresponding unmodified backend and includes LDR preprocessing. The last two columns give three-run means on held-out Aerial views (§5.2, Figure 8, Tables 6–7). Higher PSNR and SSIM and lower LPIPS are better.

| Backend and modification | Six-scene geometric mean throughput | Aerial PSNR (dB) | Aerial SSIM / LPIPS |
|---|---:|---:|---:|
| CLM | 1.00× | 27.95 | 0.878 / 0.081 |
| CLM + LDR | 1.12× | 27.90 | 0.877 / 0.083 |
| CLM + ASA | 1.27× | 28.28 | 0.886 / 0.073 |
| CLM + LDR + ASA | 1.57× | 28.37 | 0.888 / 0.073 |
| GS-Scale | 1.00× | 27.73 | 0.876 / 0.082 |
| GS-Scale + ASA | 1.26× | 28.35 | 0.890 / 0.072 |

On Aerial, with 40M Gaussians, combining both changes on CLM raises held-out-view PSNR from 27.95 to 28.37 dB and lowers LPIPS from 0.081 to 0.073. The two 1.00× entries are separate baselines and do not imply equal absolute throughput.

### Ablation Study

The LFLS reordering comparison isolates adjacency overlap and the recent-window constraint (§4.1, Table 1). The baseline here uses no reordering and is not the unmodified CLM configuration in the main table.

| LFLS reordering scheme | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| No reordering | 24.54 | 0.771 | 0.171 |
| Maximize overlap only | 24.02 | 0.756 | 0.190 |
| Add previous-image constraint ($W=1$) | 24.12 | 0.762 | 0.181 |
| Add recent-window constraint ($W=15$) | 24.50 | 0.771 | 0.171 |

### Key Findings

- Maximizing overlap alone costs 0.52 dB; extending the constraint to the recent window brings PSNR within 0.04 dB of no reordering. The window and threshold sensitivity in Table 8 was measured only on LFLS, so it does not establish optimal settings across scenes.
- In the GS-Scale ablation on Rubble, keeping appearance updates sparse while also sparsifying scale reduces PSNR from 26.36 to 25.22 dB, the largest drop among the three individual geometric changes (Table 3).
- Rendering quality does not improve on every scene: combining the changes on CLM takes Rubble PSNR from 26.44 to 26.24 dB (Table 6). The largest reported increase in peak GPU memory is 0.57 GB (§5.4), so memory usage is not strictly unchanged.

## Highlights & Insights

- Within-batch Gaussian reuse has a clear validity window: forward and backward passes in the same batch share pre-update parameters. That explains why the method can skip parameter and gradient transfers more directly than a measure of adjacent image similarity would.
- ASA ties optimizer-state traffic to what each attribute does instead of treating all invisible primitives alike. Other explicit scene representations trained from local observations could test sparse updates attribute by attribute before deciding which states to freeze.

## Limitations & Future Work

- LDR builds a fixed schedule from initial frustum visibility and cannot adapt to later relocations or changing occlusions. Infrequent online reordering is a possible extension, but it would need evaluation of recomputation cost, GPU memory, and quality.
- LDR's within-batch reuse does not apply to GS-Scale, which updates after every image. Even with subsampling, order construction accounts for 4.79% of end-to-end training time on Aerial (Appendix D).
- The results cover selected static scenes and offloading backends; the hardware sensitivity study in Appendix B.4 reports only Rubble. The six-scene mean speedup should not be assumed under different host memory bandwidths, batch sizes, or visibility rates.

## Related Work & Insights

- **vs CLM / GS-Scale**: The original backends use offloading and overlapping execution to hide costs; Frugal-GS reduces the data moved and state updated. CLM reorders within a batch without changing its membership, whereas LDR sets the order before batching.
- **vs A LoD of Gaussians**: The comparison isolates its camera-proximity ordering policy, not the entire hierarchical representation system. On the shared CLM backend with ASA enabled, LDR is not the fastest policy on Aerial but achieves higher PSNR than the LoD ordering (Table 9).
- **vs AdamW-GS**: AdamW-GS uses state resets and attribute-specific weight decay; ASA changes which attributes are updated when a Gaussian is invisible. On the same GS-Scale backend, ASA achieves higher PSNR and SSIM on five of six scenes, with mixed LPIPS results (Table 10).

## Rating

- Novelty: 4/5. The two changes target transfers and optimizer state separately and exploit the visibility structure of 3DGS.
- Experimental Thoroughness: 4/5. The study covers two backends, attribute-level ablations, and supplementary mechanism controls, but hardware sensitivity covers one scene.
- Writing Quality: 4/5. The algorithm and ablations support the main claims; the baselines differ across tables and need to be read in context.
- Value: 4/5. The gains are directly relevant to reconstruction on a memory-constrained workstation, but depend on within-batch reuse and observation sparsity.
