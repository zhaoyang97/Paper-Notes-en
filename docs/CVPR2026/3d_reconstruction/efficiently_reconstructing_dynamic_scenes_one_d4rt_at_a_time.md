---
title: >-
  [Paper Note] Efficiently Reconstructing Dynamic Scenes One D4RT at a Time
distinctions: [Best Paper, Oral]
description: >-
  [CVPR 2026][3D Reconstruction & Rendering][Dynamic 4D Reconstruction] D4RT uses a unified encoder-decoder Transformer to encode a video once into a fixed global scene representation, then queries the 3D position of any spatio-temporal point independently through a single decoding interface to recover depth, point clouds, 3D point tracks, and camera extrinsics/intrinsics—setting new SOTA across dynamic 4D reconstruction and tracking while reaching 200+ FPS on pose estimation (~9× faster than VGGT, ~100× faster than MegaSaM) and 18–300× higher 3D tracking throughput.
tags:
  - CVPR 2026
  - "3D Reconstruction & Rendering"
  - Dynamic 4D Reconstruction
  - Point Trajectory Tracking
  - Feed-forward Transformer
  - On-demand Query Decoding
  - Camera Pose Estimation
date: 2026-12-19
content_hash: 20106dea5a8283f9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/CVPR2026/3d_reconstruction/efficiently_reconstructing_dynamic_scenes_one_d4rt_at_a_time/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/CVPR2026/3d_reconstruction/efficiently_reconstructing_dynamic_scenes_one_d4rt_at_a_time/) for clean math rendering, diagrams, and cross-venue search.

# Efficiently Reconstructing Dynamic Scenes One D4RT at a Time

**Conference**: CVPR 2026  
**arXiv**: [2512.08924](https://arxiv.org/abs/2512.08924)  
**Paper**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_Efficiently_Reconstructing_Dynamic_Scenes_One_D4RT_at_a_Time_CVPR_2026_paper.html)  
**Code**: [Project Page (d4rt-paper.github.io)](https://d4rt-paper.github.io/)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: Dynamic 4D reconstruction, point trajectory tracking, feed-forward Transformer, on-demand query decoding, camera pose estimation  
**Web**: [https://en.papernotes.org/CVPR2026/3d_reconstruction/efficiently_reconstructing_dynamic_scenes_one_d4rt_at_a_time/](https://en.papernotes.org/CVPR2026/3d_reconstruction/efficiently_reconstructing_dynamic_scenes_one_d4rt_at_a_time/)  

## TL;DR
D4RT uses a unified encoder-decoder Transformer to encode a video once into a fixed global scene representation, then independently queries the 3D position of any spatio-temporal point through a single decoding interface to recover depth, point clouds, 3D point trajectories, and camera intrinsics/extrinsics—setting new SOTA across dynamic 4D reconstruction and tracking while reaching 200+ FPS on pose estimation (~9× faster than VGGT, ~100× faster than MegaSaM) and 18–300× higher 3D tracking throughput.

## Background & Motivation
Jointly recovering 3D geometry and spatio-temporal motion from a single monocular video—commonly known as 4D reconstruction—remains a formidable challenge in computer vision. Recent mainstream approaches have pivoted to end-to-end feed-forward architectures: DUSt3R demonstrated that Transformers can regress 3D geometry directly from unposed, uncalibrated image pairs, and VGGT and $\pi^3$ scaled this paradigm to multi-frame sequences using global self-attention. Yet leading systems still fragment 4D perception into disjoint components. MegaSaM assembles a mosaic of off-the-shelf models for monocular depth, metric depth, and motion segmentation, relying on computationally expensive test-time optimization to reconcile them into geometric consistency. VGGT and $\pi^3$ maintain separate task-specific decoder heads for depth, pose, and point clouds, and neither can establish correspondences across **dynamic regions**, leading to ghosted duplicates or missing geometry on moving objects. Tracking-oriented alternatives face complementary bottlenecks: St4RTrack and DPM inherit DUSt3R's pairwise processing and cannot encode a video holistically; L4P requires distinct heads for sparse versus dense outputs; and SpatialTrackerV2 depends on slow multi-stage iterative refinement while tracking from only a single reference frame, inevitably leaving reconstruction holes wherever regions are occluded in that initial frame.

The underlying tension stems from the rigid assumption of classical 3D reconstruction—trying to decode "the geometry of everything, everywhere, all at once" at every frame and pixel. Exhaustive frame-level dense decoding inflates compute with both resolution and sequence length, while multi-head designs bloat the architecture and struggle to maintain consistency across tasks in scenes full of motion and occlusion. This paper aims to build a single-stage, single-decoder feed-forward model that unifies static and dynamic 4D reconstruction—delivering depth, point clouds, 3D tracks, and full camera parameters with both top accuracy and real-time throughput.

To break this bottleneck, D4RT shifts the decoding paradigm from fragmented frame-level dense prediction to efficient on-demand querying: compress the entire video once into a global latent scene representation, and then probe arbitrary points in space and time only as needed. **Core idea: parameterize every 4D task as a five-tuple query $q = (u, v, t_{\text{src}}, t_{\text{tgt}}, t_{\text{cam}})$ asking for the 3D position of source pixel $(u, v)$ from frame $t_{\text{src}}$ at target timestep $t_{\text{tgt}}$ expressed in camera frame $t_{\text{cam}}$, augment each query with its local RGB patch from the source frame, and decode every query independently via cross-attention into a fixed global scene representation.**

## Method

### Overall Architecture
D4RT adopts a single-stage feed-forward encoder-decoder architecture inspired by the Scene Representation Transformer (SRT). Given an input video $V \in \mathbb{R}^{T \times H \times W \times 3}$, the frames are resized to a fixed square resolution before tokenization, while the original aspect ratio is embedded into a separate token appended to the video tokens so the model handles arbitrary aspect ratios seamlessly. The Vision Transformer encoder $\mathcal{E}$ alternates frame-wise local self-attention with global cross-frame self-attention to compress the entire video once into a **Global Scene Representation** $F = \mathcal{E}(V) \in \mathbb{R}^{N \times C}$, capturing dense cross-frame correspondences, temporal evolution, and scene dynamics.

Once computed, $F$ remains **fixed** throughout the second stage, where a lightweight cross-attention decoder $\mathcal{D}$ probes $F$ on demand. For any target task, queries $q = (u, v, t_{\text{src}}, t_{\text{tgt}}, t_{\text{cam}})$ are constructed and fused **before decoding** with an embedding of the local $9\times 9$ RGB patch centered at $(u, v)$ in source frame $t_{\text{src}}$. Each query independently cross-attends into $F$ without query-to-query self-attention to output its 3D coordinates $\mathbf{P} = \mathcal{D}(q, F) \in \mathbb{R}^3$ alongside auxiliary predictions (2D coordinates, surface normals, visibility, motion displacement, and confidence). Varying the Cartesian product of query indices directly yields depth maps, point clouds, 3D tracks, and camera extrinsics/intrinsics; for holistic all-pixel tracking, Algorithm 1 uses an occupancy grid to skip redundant trajectories and achieve complete 4D reconstruction efficiently:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["Input Video V"] --> Enc["Global Scene Representation Encoder<br/>ViT Local+Global Self-Attention<br/>+ Aspect-Ratio Token → Fixed F"]
    Qry["On-demand Spatio-Temporal Point Query<br/>(u,v,t_src,t_tgt,t_cam)<br/>Fourier Coords + Time Embeddings"] --> Patch["Local RGB Appearance Patch<br/>Crop 9×9 RGB Patch from Frame t_src<br/>Embed & Fuse into Query Token"]
    V -->|Source-Frame Patch Sampling| Patch
    Enc --> Dec["Lightweight Independent Decoder<br/>Cross-Attn F Only, No Query Self-Attn<br/>Output 3D Point P & Visibility"]
    Patch --> Dec
    Dec -->|Query Combinations| Out["Unified 4D Outputs<br/>Depth / Point Cloud / 3D Tracks<br/>Closed-form Intrinsics / Umeyama Pose"]
    Dec -->|All-Pixel Dense Tracking| Grid["Occupancy-Grid Accelerated Dense Tracking<br/>Alg.1 Marks Visibly Traversed Pixels<br/>Adaptive 5–15× Speedup"]
```

### Key Designs

**1. On-demand Spatio-Temporal Point Query: Unifying All 4D Tasks via Query Parameterization**

Conventional 4D frameworks allocate separate decoder heads to depth, point clouds, tracks, and camera poses, inflating model complexity and risking geometric inconsistencies across heads. D4RT collapses task diversity into the parameterization of a single query $q = (u, v, t_{\text{src}}, t_{\text{tgt}}, t_{\text{cam}})$, where $(u, v) \in [0, 1]^2$ denotes continuous normalized 2D coordinates in source frame $t_{\text{src}}$, $t_{\text{tgt}} \in \{1, \dots, T\}$ specifies the target temporal state, and $t_{\text{cam}} \in \{1, \dots, T\}$ specifies the reference camera coordinate frame. Because the three temporal indices are completely decoupled, space and time are cleanly disentangled: fixing $(u, v, t_{\text{src}})$ while sweeping $t_{\text{tgt}} = t_{\text{cam}} \in \{1 \dots T\}$ yields a camera-frame **3D point track** (whereas fixing $t_{\text{cam}}$ while sweeping $t_{\text{tgt}}$ produces a world-coordinate 3D track); sweeping $(u, v)$ over all pixels and $t_{\text{src}} = t_{\text{tgt}} \in \{1 \dots T\}$ with a fixed reference $t_{\text{cam}}$ directly predicts a unified **3D point cloud** in one shared frame, sidestepping error accumulation from explicit pose-based unprojection; constraining $t_{\text{src}} = t_{\text{tgt}} = t_{\text{cam}}$ and retaining only the $Z$-coordinate recovers per-frame **video depth maps**.

Camera extrinsics and intrinsics are likewise derived directly from point queries with zero dedicated pose heads. To compute the relative pose between any two frames $i$ and $j$, D4RT samples source points $\{(u_k, v_k)\}_k$ on a coarse $(h, w)$ grid and issues paired queries $(u_k, v_k, i, i, i)$ and $(u_k, v_k, i, i, j)$—yielding the exact same set of 3D points expressed in the two camera coordinate systems, whose rigid transformation is recovered in closed form via Umeyama's algorithm ($3\times 3$ SVD). To estimate intrinsics for frame $i$, D4RT decodes 3D points $(p_x, p_y, p_z)$ on a coarse $(h, w)$ grid with $t_{\text{src}} = t_{\text{tgt}} = t_{\text{cam}} = i$ and, under a pinhole model with principal point $(0.5, 0.5)$, computes closed-form focal lengths:

$$f_x = p_z (u - 0.5)/p_x, \qquad f_y = p_z (v - 0.5)/p_y$$

Taking the median across all $k$ estimates ensures robustness (and lens-distortion models such as fisheye can be accommodated by appending a nonlinear refinement step). Because camera estimation queries only a sparse coarse grid, inference throughput is remarkably high.

**2. Local RGB Appearance Patch: Injecting Low-Level Cues and Enabling Subpixel High-Res Decoding**

A query token built solely from Fourier positional embeddings of $(u, v)$ and learned discrete timestep embeddings for $t_{\text{src}}, t_{\text{tgt}}, t_{\text{cam}}$ lacks fine spatial grounding near thin structures and object boundaries. Before feeding queries into the decoder, D4RT crops a local $9\times 9$ pixel RGB patch centered at $(u, v)$ from source frame $t_{\text{src}}$, encodes it, and fuses its embedding directly into the query token (Appendix D ablations show patch sizes 9–12 perform best, with $9\times 9$ optimal overall).

This lightweight addition yields substantial gains for two reasons: first, local RGB appearance anchors reliable correspondence between the query and the encoded spatio-temporal tokens in $F$; second, it supplies low-level boundary cues that separate foreground objects from backgrounds without requiring DPT-style multi-scale skip connections. Moreover, because $(u, v) \in [0, 1]^2$ is continuous and decoupled from the encoder's $256\times 256$ input grid, inference can probe at the **original high resolution** using $9\times 9$ RGB patches sampled directly from the **original high-resolution frames** (Appendix C, Table 10, Config 4). This recovers subpixel details such as individual hair strands and crisp depth edges (cutting boundary error $\epsilon^{\text{acc}}_{\text{PDBE}}$ from 3.323 to 2.193) at zero additional encoder compute or memory cost.

**3. Lightweight Independent Decoder: Trading Query Interaction for Linear Scaling and Global Consistency**

The decoder $\mathcal{D}$ is a compact 8-layer cross-attention Transformer (6 layers in ViT-L ablations) where each patch-augmented query cross-attends directly into the fixed representation $F$, followed by simple linear projections to $\mathbf{P} \in \mathbb{R}^3$ and auxiliary targets. Crucially, the authors deliberately **disable self-attention between queries**, enforcing strictly independent decoding for every query.

This constraint delivers three decisive advantages. During training, supervising only a small subset of 2,048 sampled queries per 48-frame clip keeps memory and compute low. At inference, latency scales linearly with the number of queried points and parallelizes trivially across arbitrary query sets. Most importantly, eliminating query interactions prevents overfitting to training query distributions: in early experiments, enabling self-attention among queries caused **major performance drops** at test time due to train-test distribution shift. Rather than relying on heavy coupled decoders (e.g., DPT or CoTracker), D4RT forces the encoder to internalize global spatio-temporal consistency directly within $F$.

**4. Occupancy-Grid Accelerated Dense Tracking: Pruning $O(T^2HW)$ Queries for a 5–15× Adaptive Speedup**

Pure reconstruction methods such as MegaSaM and $\pi^3$ merely accumulate per-frame point clouds and therefore produce duplicated moving objects or missing geometry in dynamic scenes, whereas single-frame trackers such as SpatialTrackerV2 leave holes wherever regions are occluded in the starting frame. Because D4RT supports arbitrary source frames with a sparse, lightweight decoder, it can compute dense correspondences for **every pixel** in the video—both static and dynamic—for complete, hole-free 4D reconstruction. Naively launching a length-$T$ track from every spatio-temporal pixel would still require $O(T^2 H W)$ queries, most of which redundantly trace the same physical trajectories.

Algorithm 1 eliminates this redundancy with a binary occupancy grid $G \in \{0, 1\}^{T \times H \times W}$ initialized to unvisited. In each iteration, D4RT samples a batch $B$ of unvisited source pixels from $G$, decodes their full-video tracks $t_{\text{tgt}} = t_{\text{cam}} = 1 \dots T$ in parallel, and uses the decoder's visibility predictions to mark every spatio-temporal pixel visibly traversed by those tracks as visited in $G$ (`G ← Visible(P)`). Depending on scene motion complexity, this yields an adaptive **5–15× speedup**, making full-video dense 4D reconstruction practical on a single GPU. For very long videos (e.g., 1,000-frame KITTI sequences), Appendix B further partitions sequences into overlapping chunks and stitches them via Sim(3) Umeyama alignment over the top-85% highest-confidence overlap points—surpassing VGGT and matching or outperforming $\pi^3$ even without loop closure.

### Loss & Training
D4RT is implemented in Kauldron and trained end-to-end by minimizing a weighted composite loss over $N = 2048$ sampled queries per clip. The primary supervision $\mathcal{L}_{3D}$ ($\lambda_{3D} = 1.0$) is an L1 loss on normalized 3D point positions: predicted and ground-truth point sets are each normalized by their respective mean depths and passed through $\text{sign}(x)\cdot\log(1+|x|)$ to dampen the gradient dominance of distant points. Predicted confidence $c$ weights the 3D point error alongside a confidence penalty $c \lambda_{3D} \mathcal{L}_{3D} - \lambda_{\text{conf}}\log c$ ($\lambda_{\text{conf}} = 0.2$). Auxiliary heads (linear projections on the decoder output, supervised wherever ground truth is available) add an L1 loss on 2D image-space coordinates ($\lambda_{2D} = 0.1$), cosine similarity on 3D surface normals ($\lambda_{\text{normal}} = 0.5$), binary cross-entropy on target visibility ($\lambda_{\text{vis}} = 0.1$), and an L1 loss on 3D point motion displacement ($\lambda_{\text{disp}} = 0.1$).

The full model pairs a 40-layer **ViT-g** encoder (spatio-temporal patch size $2\times 16\times 16$, **1B parameters**, initialized from pretrained **VideoMAE v2** weights) with an 8-layer cross-attention decoder (**144M parameters**). Training uses 48-frame clips at $256\times 256$ resolution; 30% of $(u, v)$ queries are oversampled near depth discontinuities and motion boundaries detected via a Sobel filter on depth maps, and timesteps are sampled uniformly except $t_{\text{tgt}} = t_{\text{cam}}$ is enforced with probability 0.4 to align with downstream tasks. Augmentations include temporally consistent color jittering, random color drop ($p=0.2$), Gaussian blur ($p=0.4$), random spatial crops (scale 0.3–1.0, log-uniform aspect ratio, random zoom-in $p=0.05$), and random temporal striding. The training mixture combines public datasets (BlendedMVS, Co3Dv2, Dynamic Replica, Kubric, MVS-Synth, PointOdyssey, ScanNet++, ScanNet, TartanAir, VirtualKITTI, Waymo Open) with internal data. Training runs for 500k steps with AdamW (weight decay 0.03, 2,500-step warmup to peak LR $10^{-4}$, cosine annealing to $10^{-6}$, L2 gradient clipping at 10) at local batch size 1 across 64 TPU chips, completing in just over 2 days.

## Key Experimental Results

### Main Results
**1. Dynamic 4D Tracking (TAPVid-3D, Table 4, with ground-truth intrinsics)**: Left columns report Camera Coordinate 3D tracking (higher AJ / $\text{APD}_{3D}$ is better); right columns report World Coordinate 3D tracking (higher $\text{APD}_{3D}$ and lower L1 are better; PStudio has no camera motion and is therefore omitted from world-coordinate evaluation):

| Method | DriveTrack (Cam AJ / $\text{APD}_{3D}$ ↑) | ADT (Cam AJ / $\text{APD}_{3D}$ ↑) | PStudio (Cam AJ / $\text{APD}_{3D}$ ↑) | DriveTrack (World $\text{APD}_{3D}$ ↑ / L1 ↓) | ADT (World $\text{APD}_{3D}$ ↑ / L1 ↓) |
|--------|------|------|------|------|------|
| CoTracker3 + UniDepthV2 | 0.147 / 0.225 | 0.173 / 0.254 | 0.205 / 0.311 | — | — |
| DELTA | 0.170 / 0.238 | 0.199 / 0.258 | 0.175 / 0.261 | — | — |
| CoTracker3 + VGGT | 0.245 / 0.342 | 0.175 / 0.250 | 0.215 / 0.318 | 0.292 / 0.160 | 0.234 / 0.755 |
| SpatialTrackerV2 | 0.195 / 0.275 | 0.303 / 0.404 | 0.175 / 0.270 | 0.201 / 0.117 | 0.378 / 0.263 |
| **D4RT (Ours)** | **0.304** / **0.410** | **0.307** / **0.408** | **0.372** / **0.498** | **0.470** / **0.017** | **0.398** / **0.093** |

**Without ground-truth intrinsics** (Table 4, top half), D4RT maintains a commanding lead: on DriveTrack it achieves **0.257** Camera AJ (vs. 0.129 for CoTracker3+VGGT and 0.064 for SpatialTrackerV2) and **0.020** World L1 (vs. 0.139–0.499 for baselines); on PStudio it reaches **0.138** Camera AJ (best baseline 0.119); on ADT, SpatialTrackerV2 slightly edges D4RT on Camera AJ (0.260 vs. 0.240) and World $\text{APD}_{3D}$ (0.336 vs. 0.319), while D4RT still slashes World L1 error from 0.238 down to **0.096**.

**2. 3D Point Cloud Reconstruction & Video Depth Estimation (Table 5, lower is better across all metrics)**:

| Method | Sintel Point Cloud L1 ↓ | ScanNet Point Cloud L1 ↓ | Sintel Depth AbsRel(S) ↓ | ScanNet Depth AbsRel(S) ↓ | KITTI Depth AbsRel(S) ↓ | Bonn Depth AbsRel(S) ↓ |
|--------|------|------|------|------|------|------|
| MegaSaM | 1.531 | 0.072 | 0.342 | 0.050 | 0.109 | 0.056 |
| VGGT | 1.582 | 0.063 | 0.318 | 0.044 | 0.094 | 0.055 |
| MapAnything | 1.718 | 0.064 | 0.397 | 0.043 | 0.096 | 0.076 |
| SpatialTrackerV2 | 1.375 | 0.036 | 0.209 | 0.027 | 0.075 | 0.042 |
| $\pi^3$ | 1.139 | 0.030 | 0.241 | 0.021 | **0.055** | **0.033** |
| **D4RT (Ours)** | **0.768** | **0.028** | **0.171** | **0.020** | **0.055** | 0.036 |

The same pattern holds under scale-and-shift alignment AbsRel(SS): D4RT ranks first on Sintel (**0.148** vs. $\pi^3$ 0.163), ScanNet (**0.018** vs. 0.019), and KITTI (**0.051** vs. 0.053), trailing $\pi^3$ only slightly on Bonn (0.036 vs. 0.032).

**3. Camera Pose Estimation (Table 6, lower ATE / RPE is better; higher Pose AUC@30 is better)**:

| Method | Sintel ATE ↓ | Sintel RPE-T ↓ | Sintel RPE-R ↓ | ScanNet ATE ↓ | ScanNet RPE-T ↓ | ScanNet RPE-R ↓ | Re10K Pose AUC@30 ↑ |
|--------|------|------|------|------|------|------|------|
| MegaSaM | 0.074 | 0.030 | **0.126** | 0.029 | 0.016 | 0.839 | 71.0 |
| VGGT | 0.168 | 0.056 | 0.428 | 0.016 | 0.012 | 0.316 | 70.2 |
| MapAnything | 0.202 | 0.089 | 2.383 | 0.023 | 0.016 | 0.438 | 68.7 |
| SpatialTrackerV2 | 0.126 | 0.053 | 1.052 | 0.018 | 0.012 | 0.324 | 75.7 |
| $\pi^3$ | 0.086 | 0.039 | 0.248 | 0.015 | **0.010** | **0.291** | 78.7 |
| **D4RT (Ours)** | **0.065** | **0.024** | **0.126** | **0.014** | **0.010** | 0.302 | **83.5** |

**4. Inference Efficiency (single A100 GPU, Table 3 & Figure 3)**: For 3D tracking throughput at target rates of 60 / 24 / 10 / 1 FPS, D4RT produces **550 / 1,570 / 3,890 / 40,180** full-video 3D tracks, eclipsing SpatialTrackerV2 (29 / 84 / 219 / 2,290) and DELTA (0 / 5 / 408 / 5,770)—an overall **18–300×** speedup. For camera pose estimation, even after stripping non-pose decoder heads from baselines for fairness, D4RT achieves **200+ FPS**, running roughly **9× faster than VGGT** and **~100× faster than MegaSaM** while delivering superior accuracy.

### Ablation Study
Key ablations on Sintel (top section: Tables 7, 8, and 11 using the default ViT-L + 6-layer decoder trained for 300k steps with batch size 16; bottom section: Table 9 encoder scaling sweep):

| Experiment / Config | Sintel Depth AbsRel(S) ↓ | Sintel Pose ATE ↓ | Sintel Pose RPE-R ↓ | Note |
|--------|------|------|------|------|
| **D4RT default baseline (ViT-L, 6-layer decoder)** | **0.302** | **0.091** | **0.245** | VideoMAE v2 init + $9\times 9$ patch + all losses |
| w/o VideoMAE v2 pretraining init (Tab. 11) | 0.738 | 0.334 | 1.126 | Random init severely degrades both depth and pose |
| w/o local RGB patch (Tab. 7) | 0.366 | 0.173 | 0.262 | Both depth and pose degrade sharply; blurry edges |
| w/o 2D position loss (Tab. 8) | +0.071 | +0.002 | -0.028 | Largest depth degradation when removed |
| w/o normal loss (Tab. 8) | +0.043 | +0.003 | -0.022 | Substantially hurts depth geometry |
| w/o displacement loss (Tab. 8) | +0.011 | +0.011 | +0.007 | Small consistent degradation across all metrics |
| w/o visibility loss (Tab. 8) | -0.003 | +0.012 | +0.022 | Hurts pose accuracy and removes occlusion cues |
| w/o confidence loss (Tab. 8) | +0.002 | +0.126 | +0.115 | Severe pose collapse (+0.126 ATE spike) |
| Encoder scale: ViT-B (90M) (Tab. 9) | 0.319 | 0.145 | 0.266 | Smallest backbone baseline |
| Encoder scale: ViT-L → ViT-H → ViT-g (1B) (Tab. 9) | 0.256 → 0.226 → **0.191** | 0.073 → **0.070** → 0.078 | 0.191 → 0.186 → **0.160** | Depth and rotation error drop monotonically with scale |

In Appendix C's high-resolution decoding ablation (Table 10, ViT-g encoder fixed at $256\times 256$), removing RGB patches yields boundary error $\epsilon^{\text{acc}}_{\text{PDBE}} = 3.323$; adding $256\times 256$ patches lowers it to 2.254; querying at the original resolution while extracting local RGB patches from the original high-resolution frames reduces $\epsilon^{\text{acc}}_{\text{PDBE}}$ further to **2.193** (2.185 under SS alignment) with zero added encoder overhead.

### Key Findings
- **VideoMAE v2 initialization and local RGB patches deliver the largest gains**: Removing VideoMAE v2 initialization degrades Sintel AbsRel(S) from 0.302 to 0.738 and ATE from 0.091 to 0.334, while fusing a simple $9\times 9$ RGB patch into queries cuts AbsRel(S) from 0.366 to 0.302 and nearly halves ATE (0.173 → 0.091) while sharpening object boundaries without skip connections.
- **Auxiliary losses play complementary roles with a mild depth–pose trade-off**: 2D position (+0.071) and surface normal (+0.043) losses drive depth quality; confidence supervision is indispensable for camera pose stability (removing it inflates ATE by +0.126 and RPE-R by +0.115); displacement loss provides consistent small improvements across the board.
- **Disabling query self-attention is a pivotal architectural lever**: Allowing queries to attend to one another causes overfitting to training query distributions and sharp inference drops; prohibiting interaction preserves trivial parallelism and forces global consistency into the encoder representation $F$.
- **The unified query interface scales cleanly with encoder capacity**: Expanding the encoder from ViT-B (90M) to ViT-g (1B) monotonically improves Sintel depth AbsRel(S) from 0.319 to 0.191 and RPE-R from 0.266 to 0.160, confirming that the lightweight decoder does not bottleneck scaling.

## Highlights & Insights
- **Collapsing task heterogeneity into query parameterization**: Depth, point clouds, 3D trajectories, and camera parameters no longer need specialized heads—they are simply distinct slices of the same $\mathcal{D}(q, F)$ interface across $(u, v, t_{\text{src}}, t_{\text{tgt}}, t_{\text{cam}})$, directly unlocking both generality and speed.
- **Closed-form camera parameters at zero extra head cost**: Relative poses follow from dual-reference queries plus a $3\times 3$ Umeyama SVD, and intrinsics follow from median pinhole focal-length estimation; querying only a coarse grid achieves 200+ FPS while outperforming dedicated pose heads, validating the geometric completeness of the point-query representation.
- **Constrained decoding as a regularizer for global consistency**: Deliberately stripping self-attention from the decoder yields linear query scaling, avoids train-test sampling distribution shift, and pushes consistency into the encoder—a design principle readily transferable to implicit fields, point cloud completion, and unified sparse-dense perception.
- **Practical decoupling of dense redundancy and spatial resolution**: Algorithm 1's occupancy grid prunes $O(T^2HW)$ dense tracking by 5–15× via visited-pixel marking, while Appendix C's high-resolution RGB patch sampling bypasses the $256\times 256$ encoder grid to restore subpixel edges—two clean mechanisms directly reusable in any coordinate-queried 4D video model.

## Limitations & Future Work
- **High training cost and data reproducibility barrier**: The full 1B ViT-g model requires 500k steps across 64 TPUs (over 2 days), relies heavily on VideoMAE v2 pretraining (random initialization degrades Sintel AbsRel(S) from 0.302 to 0.738), and trains on a mixture that includes undisclosed internal datasets without a public-data-only ablation in the paper, raising the bar for external reproduction.
- **Pinhole assumption for closed-form intrinsics**: The direct focal-length equations assume a fixed principal point at $(0.5, 0.5)$ and zero lens distortion; handling fisheye or heavily distorted cameras requires appending a nonlinear refinement step, whose quantitative robustness is not evaluated in the paper.
- **Short-clip benchmarks and limited long-video / in-the-wild quantification**: Quantitative evaluation centers on short synthetic or controlled sequences (Sintel, ScanNet, KITTI, Bonn, TAPVid-3D), while in-the-wild performance (Figures 5 and 11) is shown only qualitatively; scaling to 1,000-frame videos (Appendix B) still depends on overlapping-chunk Sim(3) Umeyama alignment without end-to-end long-range memory or loop closure.
- **Global consistency rests entirely on the fixed representation $F$**: Disabling query interaction avoids distribution shift, but when ultra-long sequences or densely crowded dynamic scenes exceed the encoder's representational capacity, queries cannot coordinate locally to resolve ambiguities—motivating future integration of streaming memory or chunked global attention.

## Related Work & Insights
- **vs MegaSaM**: MegaSaM combines multiple off-the-shelf depth and motion-segmentation models with expensive test-time optimization and lacks dynamic correspondences; D4RT produces all 4D outputs in a single feed-forward pass, runs roughly two orders of magnitude faster on pose estimation, and significantly outperforms MegaSaM on dynamic point clouds and depth.
- **vs VGGT / $\pi^3$**: Both VGGT and $\pi^3$ scale feed-forward reconstruction via global attention, but they maintain separate heads for depth, pose, and point clouds and cannot track dynamic pixels (producing ghosted or missing moving objects); D4RT unifies static and dynamic tasks in one query interface, runs ~9× faster than VGGT on pose, and cuts Sintel dynamic point cloud L1 from 1.139 ($\pi^3$) to 0.768 (trailing $\pi^3$ only slightly on static Bonn depth).
- **vs SpatialTrackerV2**: SpatialTrackerV2 tracks dynamic points in 3D via slow multi-stage iterative refinement and can only track from a single reference frame, leaving occlusion holes; D4RT is single-stage, queries from any frame, reconstructs all pixels via Algorithm 1's occupancy grid, achieves 18–300× higher tracking throughput, and reduces world-coordinate DriveTrack L1 by nearly 7× (0.017 vs. 0.117).
- **vs St4RTrack / DPM**: Both inherit DUSt3R's pairwise paradigm and cannot process a video holistically; D4RT encodes global spatio-temporal context across the full sequence and supports arbitrary reference camera frames.
- **vs L4P**: Although L4P targets unified low-level 4D perception, it still requires separate heads for sparse versus dense predictions of the same modality (e.g., optical flow vs. 2D tracking, depth vs. 3D tracking); D4RT bridges sparse and dense inference seamlessly through a single point-query decoder.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifying all 4D reconstruction and tracking tasks into a five-tuple spatio-temporal point query while deliberately disabling query interaction to force encoder-level consistency is a genuine paradigm shift.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning camera/world 3D tracking, point clouds, four-benchmark video depth, camera pose, single-GPU throughput, long-video chunking, and systematic ablations on patches, initialization, losses, and backbone scaling.
- Writing Quality: ⭐⭐⭐⭐ Crisp narrative, escalating motivation, and an exceptionally clear unified-interface abstraction; several key details (subpixel high-res decoding, long-video alignment, and exact loss weights) reside in the appendix, which also contains a minor typo in the composite loss equation.
- Value: ⭐⭐⭐⭐⭐ Delivers top accuracy, orders-of-magnitude speedups, and architectural simplicity simultaneously, establishing a highly scalable foundation for next-generation 4D perception.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] MotionScale: Reconstructing Appearance, Geometry, and Motion of Dynamic Scenes with Scalable 4D Gaussian Splatting](motionscale_reconstructing_appearance_geometry_and_motion_of_dynamic_scenes_with.md)
- [\[CVPR 2026\] Space-Time Forecasting of Dynamic Scenes with Motion-aware Gaussian Grouping](space-time_forecasting_of_dynamic_scenes_with_motion-aware_gaussian_grouping.md)
- [\[CVPR 2026\] FunREC: Reconstructing Functional 3D Scenes from Egocentric Interaction Videos](funrec_reconstructing_functional_3d_scenes_from_egocentric_interaction_videos.md)
- [\[CVPR 2026\] Inferring Compositional 4D Scenes without Ever Seeing One](inferring_compositional_4d_scenes_without_ever_seeing_one.md)
- [\[CVPR 2026\] MoVieS: Motion-Aware 4D Dynamic View Synthesis in One Second](movies_motion-aware_4d_dynamic_view_synthesis_in_one_second.md)

</div>

<!-- RELATED:END -->
