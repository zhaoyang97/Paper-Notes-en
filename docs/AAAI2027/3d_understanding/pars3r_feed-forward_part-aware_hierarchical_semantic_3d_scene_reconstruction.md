---
title: >-
  [Paper Note] ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction
description: >-
  ParS3R recovers nested object-to-part regions from unposed multiview images and improves multigranularity 3D region overlap on PartScene.
tags:
  - AAAI2027
  - 3D Vision
  - Hierarchical segmentation
  - Part understanding
  - Contrastive learning
content_hash: 95aea8424add8bd3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# ParS3R: Feed-Forward Part-Aware Hierarchical Semantic 3D Scene Reconstruction

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.09524](https://arxiv.org/abs/2612.09524)  
**Paper**: [Project page](https://uan021112.github.io/ParS3R/)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: multiview reconstruction, hierarchical segmentation, part understanding, cross-view consistency, contrastive learning  
**Web**: [https://en.papernotes.org/AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction/](https://en.papernotes.org/AAAI2027/3d_understanding/pars3r_feed-forward_part-aware_hierarchical_semantic_3d_scene_reconstruction/)  

## TL;DR

ParS3R recovers scene point clouds with object-to-part hierarchies from unposed multiview images, using frozen geometry, a trainable appearance branch, and shared 3D hierarchy supervision to improve multigranularity region 3D mIoU on all three PartScene sources.

## Background & Motivation

Visual geometry models can estimate depth and cameras directly from RGB images, but adjacent 3D surfaces need not belong to the same part. A handle should group with the cabinet at a coarse level, yet separate from the door and cabinet body at a fine level. Feed-forward methods such as IGGT provide instance-level semantics, which do not capture this change in nesting with granularity. Other hierarchical methods require per-scene optimization or an existing 3D model.

Image texture can reveal boundaries that geometry features do not emphasize, but variations in texture and lighting can also fragment an object. Supervision presents a related problem: independently generated 2D masks cannot be matched across views by ID, and their parent–child relationships can disagree as well. **Core Idea: use frozen geometry both as a structural prior for semantic features and as a coordinate system for aligning supervision, then let the shared hierarchy determine how far apart part features should be.**

## Method

### Overall Architecture

The input is a set of RGB images with no supplied camera poses. Geometry–Appearance Dual Stream predicts per-view camera parameters, depths, and dense semantic features; 3D Forest Alignment and Hierarchical Prototype Contrast supervise the features only at training time. At inference time, Point Cloud Hierarchical Clustering decodes back-projected features into nested regions without SAM2 masks or scene-specific parameter fitting, but still requires clustering as post-processing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Unposed multiview images"] --> A["Geometry–Appearance<br/>Dual Stream"]
    A -.->|Training: depths and cameras| B["3D Forest Alignment"]
    I -.->|Training: SAM2 masks| B
    B -.->|Training: shared hierarchy| C["Hierarchical<br/>Prototype Contrast"]
    A -.->|Training: semantic features| C
    A -->|Inference: depths, cameras, features| D["Point Cloud<br/>Hierarchical Clustering"]
    D --> O["Point cloud with nested regions"]
```

### Key Designs

**1. Geometry–Appearance Dual Stream: retain local texture alongside structural cues**

Pretrained Depth Anything 3 (DA3) uses within-view and cross-view information to estimate depth, rays, and camera parameters. Neither its encoder nor its geometry head is updated. A convolutional appearance encoder extracts features at four scales; at each matching scale, the model projects geometry and appearance features into a common space, concatenates them, and fuses them through a lightweight convolutional adapter. A Dense Prediction Transformer (DPT) semantic head then decodes from coarse to fine. Geometry anchors object contours and cross-view structure, while the appearance branch supplies local texture and boundary cues for small parts.

The streams do not vote on separately predicted region labels. They fuse before producing a single semantic feature map. Freezing also keeps the cameras and depth maps used to establish correspondences stable, so training the semantic head does not shift the geometry that defines its supervision.

**2. 3D Forest Alignment: do not treat 2D masks as cross-view ground truth**

During training, SAM2 generates masks at multiple granularities for each image. Spatial containment assigns one parent to each non-root mask, associating a covered pixel with a root-to-terminal path. To align views, the frozen branch's depths and cameras back-project a pixel into 3D and reproject it into another image. The pixels count as observations of the same point only when the reprojection is in bounds and passes the relative depth-consistency threshold $\epsilon_d=0.05$, filtering some false matches due to occlusion.

Shared 3D support identifies mask correspondences across views. Nodes merge only when correspondences are mutually compatible and the merge does not collapse an ancestor and descendant from any view. Parent–child edges from individual views vote for candidate edges. Each node keeps only its highest-supported valid parent edge; self-loops, depth violations, and cycles are rejected. Nodes left without a valid parent remain separate roots. The noisy 2D paths thus form a shared training forest without assuming every image provides a complete, consistent object hierarchy.

**3. Hierarchical Prototype Contrast: align observations of the same part and separate other parts by tree distance**

Observations of one terminal node are split into two nonempty, disjoint sets, drawn from different views when possible. The model averages unit-normalized features in each set and normalizes again to obtain an anchor and a positive prototype. The negative prototype comes from all valid observations of another terminal node in the same tree. Region prototypes avoid treating a local texture change at a particular viewing angle as a part difference. The method prioritizes semi-hard negatives while sampling across hierarchical distances.

Let $d_T(u,v)$ be the number of edges between two leaves via their lowest common ancestor, and let $D_T$ be the diameter of that tree. The margin for a triplet is:

$$
m_x=m_0+\alpha\frac{d_T(u,v)}{D_T}.
$$

Training pushes same-leaf cosine similarity above negative similarity, with a larger margin for negatives farther away in the tree. Sibling parts can remain distinguishable without having to be as far apart as distant branches. Trees without valid triplets or with zero diameter do not contribute, and the objective does not directly constrain the relative positions of prototypes from different trees.

**4. Point Cloud Hierarchical Clustering: merge fine clusters from the bottom up**

The model back-projects dense features using predicted depth and cameras, voxelizes them per view to smooth local features, and then applies hierarchical density clustering (HDBSCAN) jointly across views to produce fine clusters. Points detected as noise neither contribute to prototypes nor receive semantic labels, so density filtering can trade off against region coverage.

The point cloud lacks the mesh-face adjacency used by PartField. Instead, a nearest-neighbor graph of fine cluster prototypes constrains average-linkage agglomerative clustering. Cuts of the same dendrogram yield nested regions at different granularities rather than separate segmentations whose relationships must be repaired afterward.

### A Worked Example

Consider a cabinet handle seen from two angles. One view might have a cabinet–door–handle path while the other omits the door level. During training, visible, depth-consistent observations on the handle support a correspondence between handle nodes, but the ancestor constraint prevents merging the handle with the door on that account. The selected parent edges still depend on the support for each valid candidate.

At inference time the method does not read those 2D hierarchies. The handle can first appear as a distinct fine cluster, then merge into a larger cabinet-door region at a coarser cut. This illustrates the decoding mechanism; it is not a reported per-scene result or a guarantee that every handle will be recovered.

### Loss & Training

Only the appearance encoder and semantic head are updated. The objective averages the softplus loss over valid triplets: the input to softplus is negative similarity minus positive similarity plus the margin, all divided by a temperature. Training uses ScanNet and DL3DV, with 8–12 views per scene at $504\times504$ and 16-dimensional semantic features; $m_0=0.1$, $\alpha=0.2$, and $\tau=0.1$.

AdamW runs for 10,000 steps with peak learning rate $2\times10^{-4}$, 5% linear warm-up followed by cosine decay, batch size 1 per GPU, and 16-step gradient accumulation. Post-processing uses voxel size 0.002, HDBSCAN $\epsilon=0.005$, 50 minimum samples, a minimum cluster size of 500, and 10 nearest neighbors per prototype.

## Key Experimental Results

### Main Results

PartScene uses 26 ScanNet++, 17 Replica, and 7 Tanks and Temples (T&T) scenes, with 3,180 annotated nodes and 2,287 leaves in total. The hierarchies are class-agnostic, and the median/maximum depths across these sources are 3/6, 3/6, and 5/7, respectively. A single absolute tree depth would therefore not be comparable across all annotation paths.

Evaluation samples the same number of points per annotated leaf, retains queries visible in at least two input views, and fixes the same visible-view pair across methods. Umeyama similarity alignment (Sim(3)) precedes one-to-one Hungarian matching by voxelized region 3D IoU within normalized depth ranges. Coarse, Medium, and Fine each use one representative region per valid path and range; Overall pools coverage-weighted IoUs for distinct path regions after matching within each range, so it is not the arithmetic mean of the three scores. Unmatched ground-truth regions score zero, and scenes carry equal weight when computing dataset scores.

The table uses the 16-view setting from Table 1. Slash-separated scores are Coarse / Medium / Fine / Overall. The baseline is selected by Overall, not by whether it is strongest in each column.

| Dataset | Metric | Ours | Strongest comparison baseline | Overall Gain |
|---|---|---|---|---|
| ScanNet++ | 3D mIoU (%) | 71.6 / 87.4 / 85.2 / 76.9 | IGGT: 64.4 / 61.8 / 49.7 / 53.7 | 23.2 percentage points |
| Replica | 3D mIoU (%) | 60.7 / 76.5 / 82.7 / 71.0 | IGGT: 54.1 / 43.8 / 25.7 / 45.0 | 26.0 percentage points |
| T&T | 3D mIoU (%) | 46.5 / 59.0 / 46.9 / 54.2 | OmniSeg3D: 18.9 / 20.1 / 30.2 / 24.1 | 30.1 percentage points |

With 16 input views, ParS3R leads the strongest respective baselines in Overall 3D mIoU by 23.2, 26.0, and 30.1 percentage points across the three sources. The paper reports means over three runs with standard deviations below 0.5 points. ScanNet++ uses semantic validation scenes disjoint from DA3's training split, while Replica tests semantics with an in-domain geometry prior. These are not identical tests of generalization.

### Ablation Study

Table 5 uses 16 input views across all 50 scenes. Cross-view consistency (VC) is mean feature cosine similarity at cross-view 3D correspondences: it measures agreement at the same location, not whether different parts are correctly separated. Overall for the full model is 71.1 in Table 5, whereas scene-count weighting of the three 16-view dataset scores in Table 1 gives about 71.7. The main text does not explain the difference, so the results are reported as given in their respective tables.

| Config | 3D mIoU (%): Coarse / Medium / Fine / Overall | VC | Note |
|---|---|---:|---|
| Full model | 59.1 / 76.5 / 79.2 / 71.1 | 0.81 | Dual-stream fusion and shared 3D hierarchy |
| Appearance only | 50.6 / 67.8 / 73.5 / 62.1 | 0.62 | No geometry features in the semantic head |
| Geometry only | 57.2 / 72.6 / 70.8 / 66.3 | 0.72 | No appearance features in the semantic head |
| Flat supervision | 49.8 / 63.7 / 67.0 / 59.0 | 0.55 | No hierarchical relationships |
| Per-view supervision | 52.4 / 67.1 / 68.3 / 61.7 | 0.66 | No shared 3D forest alignment |

### Key Findings

- Geometry alone does better than appearance alone at Coarse granularity (57.2 vs. 50.6), while the reverse holds at Fine granularity (73.5 vs. 70.8). Replacing per-view with shared 3D supervision raises Fine from 68.3 to 79.2 and Overall from 61.7 to 71.1, consistent with the goals of better cross-view alignment and part recovery.
- With DA3 geometry and clustering held fixed, the learned features still exceed DINOv3/LSeg by 19.6–55.6 percentage points in Overall (Table 2, averaged over 8, 16, 32, and 64 views). The main comparison therefore cannot be attributed solely to different geometry or post-processing.
- Global node matching does not use ground-truth ancestry. On a 0.20 m voxel grid at a 3D IoU threshold of 0.25, the model reaches 23.47% Ancestor F1 and 24.61% Node F1 (Table 7; ancestor pairs exclude scene roots and self-pairs). These absolute scores show why high region IoU is not the same as reliable recovery of the full tree.
- At 10 views, the forward pass takes 2.7 seconds and post-processing takes 21.2 seconds (Table 3). Geometry and semantics require no per-scene optimization, but forward-pass time is not total segmentation time.

## Highlights & Insights

- The method uses the same 3D coordinate system for arranging supervision and producing labels, but the training forest comes from masks while the inference tree comes from predicted features. The model can learn multiview hierarchy without deploying a per-scene SAM2 hierarchy fusion pipeline.
- A tree-distance-dependent margin suits hierarchical cuts better than separating all distinct parts by the same margin. The idea could transfer to point-cloud tasks with annotated part trees: shape the embedding by tree distance, then test whether the resulting clusters retain boundaries and ancestry.

## Limitations & Future Work

- Freezing preserves the geometry prior, but errors in pose or depth can affect both training correspondences and inference coordinates. The authors propose tighter coupling of geometry and semantics, open-vocabulary hierarchies, and more efficient decoding. A further test could measure whether confidence-filtered depth correspondences help at occlusion boundaries.
- The current output is a class-agnostic region tree, and density clustering leaves noise points unlabeled. Evaluating by part volume, number of visible views, and unlabeled fraction would clarify whether small, sparsely sampled parts are missed more often than aggregate region scores suggest.
- This note covers only the available main text. The supplementary scene inventory, per-scene statistics, annotation protocol and agreement, additional visuals, and training details were not verified.

## Related Work & Insights

- **vs IGGT**: IGGT recovers 3D structure with instance semantics from multiple views; ParS3R learns object-to-part features that can be cut at several levels. IGGT uses the shared hierarchy decoder in Table 7, so this is not a measurement of its native output.
- **vs PartField**: Both decode part hierarchies with agglomerative clustering. PartField can exploit mesh-face adjacency, while ParS3R builds a nearest-neighbor graph over fine clusters for an unstructured point cloud recovered from images.

## Rating

- Novelty: 4/5. Shared-forest alignment and tree-dependent margins directly address noise in hierarchical supervision.
- Experimental Thoroughness: 4/5. Cross-source comparisons, fixed-geometry controls, and hierarchy evaluation are included, but not all annotation and decoding details can be checked in the main text.
- Writing Quality: 4/5. The architecture, training, and inference are clearly separated; some evaluation details require the supplement.
- Value: 4/5. The benchmark brings together unposed scene reconstruction and multigranularity part recovery while exposing the gap between region recovery and full-tree recovery.
