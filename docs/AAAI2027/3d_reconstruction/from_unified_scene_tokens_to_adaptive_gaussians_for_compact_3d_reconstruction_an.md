---
title: >-
  [Paper Note] From Unified Scene Tokens to Adaptive Gaussians for Compact 3D Reconstruction and Understanding
description: >-
  [AAAI2027][3D Reconstruction][Gaussian Splatting] USTAG consolidates cross-view scene tokens and decodes about 9K Gaussians to reach 27.32 dB novel-view PSNR and 67.38 semantic mIoU on ScanNet.
tags:
  - AAAI2027
  - 3D Reconstruction
  - Gaussian Splatting
  - Scene Tokens
  - Novel-View Synthesis
content_hash: 2427c3554ae99ac8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_reconstruction/from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_reconstruction/from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an/) for clean math rendering, diagrams, and cross-venue search.

# From Unified Scene Tokens to Adaptive Gaussians for Compact 3D Reconstruction and Understanding

**Conference**: AAAI2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.09495](https://arxiv.org/abs/2612.09495)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Gaussian Splatting, scene tokens, novel-view synthesis, depth estimation, instance segmentation  
**Web**: [https://en.papernotes.org/AAAI2027/3d_reconstruction/from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an/](https://en.papernotes.org/AAAI2027/3d_reconstruction/from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an/)  

## TL;DR

USTAG reconstructs a renderable scene from multi-view RGB images without camera parameters, consolidating redundant scene tokens before allocating Gaussians by local complexity to reach 27.32 dB novel-view PSNR and 67.38 semantic mIoU with about 9K Gaussians on ScanNet.

## Background & Motivation

Pixel-wise feed-forward Gaussian reconstruction transfers image detail directly to 3D primitives, but pixel positions do not correspond to unique 3D locations: two views of the same tabletop can each produce a batch of Gaussians for it. Joint models such as SIU3R also carry more redundant instance and semantic information as the primitive count increases. Even within one image, a smooth tabletop and the narrow slats of a chair may not warrant the same Gaussian density.

Compact methods such as C3G use a limited set of queries to aggregate observations, avoiding pixel-wise decoding at the cost of making details across the scene compete for a fixed capacity. USTAG instead keeps local tokens with spatial support; queries distinguish objects rather than limiting the number of local regions that can be modeled. **Core idea**: consolidate repeated observations using spatial and instance agreement, then let each retained region's appearance complexity determine its primitive count and maximum scale.

## Method

### Overall Architecture

The model takes multi-view RGB images without supplied poses or intrinsics. Local scene tokens place visual features in a predicted common coordinate system and associate them with shared instance queries; constrained consolidation merges repeated observations into unified tokens, and adaptive decoding produces a Gaussian set that can render RGB, depth, and segmentation. An optional language referring branch selects a query from existing instances without building another scene; the diagram shows inference data flow only, with training supervision described separately.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Multi-view RGB"] --> T["Local scene tokens"]
    T --> G["Constrained consolidation"] --> D["Adaptive decoding"]
    D --> R["RGB / depth / segmentation"]
    T -->|Shared instance queries| L["Language referring"]
    D -->|Query-associated Gaussians| L
    P["Referring expression"] --> L --> M["Target mask"]
```

### Key Designs

**1. Local scene tokens: align local appearance, geometry, and instances**

A shared encoder processes the views jointly. Depth and camera heads estimate dense depth, extrinsics, and intrinsics, while an adapter builds a three-level feature pyramid. The instance decoder uses 100 learnable queries to cross-attend to multi-view features and exchange information among queries. Local visual features come from the highest-resolution feature map, with $32 \times 32$ tokens per view in the experiments. Each token back-projects the pixels in its region with valid predicted depth into a common world coordinate system and uses their 3D centroid as its anchor. This avoids placing an entire region based on a single depth sample at the center pixel.

The original attention is normalized over spatial positions for a given query. The authors take the final-layer head-averaged responses and normalize each token across retained queries. Under a uniform query prior, reversing the normalization direction turns “where does this query attend?” into “which query does this location belong to?” The highest response supplies the hard instance ID used for consolidation, while the unnormalized vector is retained for fusion. The token also carries appearance complexity: its grayscale region is divided into 32 intensity histogram bins, and entropy is computed from the normalized bin frequencies $p_b$.

$$
h=-\sum_{b=1}^{32}p_b\log_2(p_b+\epsilon).
$$

This statistic measures grayscale variation, not geometric curvature, and cannot distinguish two patches with the same histogram but different spatial arrangements.

**2. Constrained consolidation: give repeated observations a shared budget**

Only local tokens quantized to the same voxel and assigned the same hard instance-query ID are merged. Specifically, GISTC gathers tokens from all views, divides each coordinate by $\delta=0.02$ and rounds it, then pairs the resulting index with the hard query ID as a group key. This is grouping by identical keys, not distance clustering over all neighbors. The instance constraint separates observations in the same cell that were recognized as different objects.

Within a group, each token's maximum raw response over the retained queries acts as its confidence, and a softmax over group members yields fusion weights. The same weights fuse anchors, visual features, grayscale entropy, and raw query responses; only then are the fused query responses renormalized. This retains soft associations for rendering while giving more influence to observations with stronger instance support. Consistent evidence across views is aggregated before Gaussian generation instead of deduplicating primitives at rendering time.

**3. Adaptive decoding: vary both primitive count and scale**

CAGD divides fused appearance complexity using thresholds of 1.0, 2.0, and 3.0 bits. From low to high complexity, the four levels allocate 2, 4, 8, and 16 Gaussians with maximum scales of 0.08, 0.04, 0.02, and 0.01, respectively. More uniform regions can be covered by fewer broad primitives, while high-entropy regions get more primitives with tighter scale bounds so the added capacity does not simply cover detail with broader primitives.

The shared decoder always predicts 16 candidates and their gate scores. It divides them into equal blocks according to the allocated budget, then uses softmax gates to combine each block into one output rather than taking only its highest-scoring candidate. Offsets, rotations, and spherical-harmonic residuals use weighted averaging; scale is fused in log space and opacity in transmittance space. Each center is the unified token anchor plus a relative offset, bounded per coordinate by 0.5 through $\tanh$. Gaussians derived from a token share its hard instance ID and soft query associations. Multiplying the fused query distribution by each query's class probabilities yields query–class evidence for semantic rendering without a separate semantic prediction for each Gaussian.

**4. Language referring: render a target mask using existing queries**

The language branch projects a CLIP text representation into the instance-query space, cross-attends from text to final instance features as keys and values, and scores instance queries by dot product. At inference it selects only the highest-scoring query, then renders the target mask in input and novel views through the soft associations inherited by the Gaussians. Unlike segmenting each view afresh, rendering different views uses the same selected 3D instance query.

### A Worked Example

Suppose two indoor images show the same table. If the anchors of two tabletop tokens fall in the same voxel and their strongest response comes from the same query, they are merged into one unified token; chair tokens in the same voxel remain separate. If the fused tabletop entropy is below 1.0 bit, the 16 candidates form two blocks of 8, yielding two Gaussians with a maximum scale of 0.08. This example illustrates the allocation rule rather than reporting a measurement from a specific scene.

### Loss & Training

Base training starts with a uniform 32K token-decoding baseline, then fine-tunes with constrained consolidation and adaptive decoding enabled. The rendering loss combines MSE, LPIPS, and SSIM losses; instance supervision uses bipartite matching followed by classification, binary cross-entropy, and Dice losses. Geometry supervision uses a frozen teacher for depth and pose encoding and aligns Gaussian-rendered depth with predicted depth.

$$
\mathcal{L}_{\mathrm{base}}=\mathcal{L}_{\mathrm{render}}+0.05\mathcal{L}_{\mathrm{sem}}+\mathcal{L}_{\mathrm{geo}}.
$$

Both stages use AdamW and cosine learning-rate decay, with a global batch size of 16 on 8 GPUs with 48 GB each. Language adaptation is separate: the CLIP encoder and pretrained scene model are frozen, and only the language projection and attention module are trained with query-matching cross-entropy.

## Key Experimental Results

### Main Results

ScanNet is evaluated at $256 \times 256$ using the SIU3R split. The following excerpt is from Table 1; the comparison rows are representative baselines, not the strongest baseline for each metric, and dashes denote unreported results.

| Method | Gaussians | AbsRel ↓ | RMSE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | mIoU ↑ | mAP ↑ | PQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIU3R | 131K | 0.074 | 0.208 | 26.33 | 0.831 | 0.192 | 59.17 | 27.79 | 65.69 |
| C3G | 2K | 0.180 | 0.407 | 21.85 | 0.701 | 0.323 | 28.26 | — | — |
| USTAG (small budget) | about 2K | 0.114 | 0.295 | 26.52 | 0.830 | 0.274 | 65.85 | 30.99 | 69.52 |
| USTAG (default) | about 9K | 0.065 | 0.186 | 27.32 | 0.852 | 0.236 | 67.38 | 33.82 | 70.69 |

On ScanNet, default USTAG reaches 27.32 dB PSNR with about 9K Gaussians, versus 26.33 dB for SIU3R with 131K Gaussians; SIU3R nevertheless has lower LPIPS. The default ties LSM for best AbsRel. At about 2K Gaussians, USTAG beats C3G by 4.67 dB PSNR and 37.59 semantic mIoU points. The authors report 92.9% fewer Gaussians than SIU3R for the default model; the table uses rounded counts.

### Ablation Study

Table 6 compares pixel-wise DPT with Token-to-Gaussian (T2G) decoding on the same backbone, and compares uniform allocation with enabling both modules at similar budgets.

| Config | Gaussians | AbsRel ↓ | PSNR ↑ |
|---|---:|---:|---:|
| Pixel-wise DPT | 131K | 0.096 | 26.35 |
| Uniform T2G | 32K | 0.075 | 27.73 |
| Uniform T2G | 9K | 0.089 | 26.39 |
| T2G + GISTC + CAGD | about 9K | 0.065 | 27.32 |
| Uniform T2G | 2K | 0.133 | 25.47 |
| T2G + GISTC + CAGD | about 2K | 0.114 | 26.52 |

The about 9K and about 2K configurations outperform uniform allocation by 0.93 and 1.05 dB, respectively, but the table tests only the joint benefit of the two modules. Table 8 separately tests the instance constraint in GISTC: compared with geometry-only consolidation, mIoU goes from 65.88 to 67.38 and mAP from 32.25 to 33.82. Table 7 shows that raising the thresholds to the default 1.0, 2.0, and 3.0 bits (from 0.25, 0.5, and 1.0 bits) reduces the count from about 20K to about 9K while PSNR falls from 27.70 to 27.32 dB.

### Key Findings

- Higher rendering throughput after compression does not imply faster scene inference. In the two-view setup of Table 3, USTAG and SIU3R render at 490 and 248 FPS and use 9.6 and 120.0 MB of storage, respectively; their feed-forward inference takes 144 and 113 ms. At eight views, the USTAG primitive count still rises to about 50K rather than staying fixed.
- In zero-shot transfer to ScanNet++, default USTAG records 29.82 dB PSNR, 0.099 AbsRel, and 31.54 mIoU (Table 5). This supports indoor cross-dataset transfer, not outdoor generalization.
- All-render referring mIoU in the ScanRefer setup is 52.45, compared with 49.73 for SIU3R (Table 4). This metric covers both input and novel views; it is not 3D voxel IoU.

## Highlights & Insights

- Redundancy comes from two sources: repeated observations of the same surface and overly dense representation of a simple surface. Aggregating evidence before allocating primitives addresses each source separately; merely reducing every token's fixed budget cannot selectively retain detail.
- Semantics is not a label attached after rendering. It first helps decide which observations can share capacity, then passes to the Gaussians as a soft association, tying geometric compression and instance separation to the same intermediate representation.

## Limitations & Future Work

- Grayscale entropy ignores spatial arrangement and direct geometric cues. Shadows or texture may consume a Gaussian budget, while low-contrast thin structures may not trigger a high budget. An alternative could combine depth edges and instance uncertainty and compare at the same total primitive count.
- Fixed voxel boundaries and hard query IDs can amplify prediction errors: observations of the same object may fail to group when positions drift or queries split. Measuring how these errors change with view count and occlusion would be more informative than mean compression alone.
- The paper primarily validates static indoor scenes, and the language branch selects targets only among reconstructed instances. Dynamic and outdoor scenes and general open-vocabulary understanding remain unvalidated.

## Related Work & Insights

- **vs SIU3R**: Both support instance associations and referring, but USTAG consolidates scene tokens before decoding, reducing storage and improving rendering throughput. It does not lead in two-view feed-forward latency or LPIPS.
- **vs C3G**: C3G produces primitives from compact global queries. USTAG primarily uses queries for instance association and allocates reconstruction capacity to spatially anchored local regions. The difference under similar small budgets shows why the organization of capacity matters.
- **vs SparseSplat**: SparseSplat samples independently in each view using image entropy. USTAG first handles repeated cross-view observations, then uses fused entropy to adjust both primitive count and maximum scale.

## Rating

- Novelty: 4/5. Uses instance agreement for consolidation and allocates both count and scale on unified tokens.
- Experimental Thoroughness: 4/5. Covers budgets, efficiency, and transfer, but the scene domain is narrow and enabling both modules is not an independent ablation.
- Writing Quality: 4/5. The pipeline, losses, and allocation are easy to trace, with language and candidate-aggregation details in the supplement.
- Value: 4/5. Provides a testable design for compact scene representations that must render color, depth, and instances together.
