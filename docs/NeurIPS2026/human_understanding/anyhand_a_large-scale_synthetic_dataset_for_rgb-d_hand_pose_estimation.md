---
title: >-
  [Paper Note] AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation
description: >-
  [NeurIPS 2026][Human Understanding][3D Hand Pose Estimation] This paper introduces AnyHand, a large-scale synthetic RGB-D dataset comprising 2.5M single-hand and 4.1M hand-object interaction images equipped with diffusion pose priors, physics-simulated grasps, full 3D forearm context, and aligned depth maps, which consistently improves state-of-the-art RGB models (HaMeR and WiLoR) on both in-domain and zero-shot cross-domain benchmarks without architectural modifications and…
tags:
  - "NeurIPS 2026"
  - "Human Understanding"
  - "3D Hand Pose Estimation"
  - "Hand-Object Interaction"
  - "Synthetic RGB-D Dataset"
  - "Sim-to-Real Transfer"
  - "Cross-Modal Depth Fusion"
content_hash: cf0f80a0c56a9065
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation/) for clean math rendering, diagrams, and cross-venue search.

# AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation

**Conference**: NeurIPS 2026  
**arXiv**: [2603.25726](https://arxiv.org/abs/2603.25726)  
**Paper**: [https://chen-si-cs.github.io/projects/AnyHand](https://chen-si-cs.github.io/projects/AnyHand)  
**Area**: Human Understanding  
**Keywords**: 3D Hand Pose Estimation, Hand-Object Interaction, Synthetic RGB-D Dataset, Sim-to-Real Transfer, Cross-Modal Depth Fusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation/](https://en.papernotes.org/NeurIPS2026/human_understanding/anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation/)  

## TL;DR
This paper introduces AnyHand, a large-scale synthetic RGB-D dataset comprising 2.5M single-hand and 4.1M hand-object interaction images equipped with diffusion pose priors, physics-simulated grasps, full 3D forearm context, and aligned depth maps, which consistently improves state-of-the-art RGB models (HaMeR and WiLoR) on both in-domain and zero-shot cross-domain benchmarks without architectural modifications and sets a new RGB-D SOTA via a lightweight bidirectional depth-fusion module.

## Background & Motivation
Recent transformer-based foundation pipelines for 3D hand mesh recovery—such as HaMeR, Hamba, and WiLoR—have demonstrated that scaling training data on top of simple architectures substantially improves monocular 3D hand pose estimation. However, further expanding real-world data coverage faces severe practical bottlenecks. Real multi-camera capture studios (e.g., GigaHands, HO-3D, DexYCB) are inherently constrained by camera placement, subject pools, and object variety, leaving extreme viewpoints and long-tail articulations under-represented. Moreover, because human hands are small, highly articulated, and frequently subject to severe self-occlusion and object-induced occlusion during manipulation, 3D ground-truth annotations fitted from multi-view observations or manual labeling inevitably suffer from reconstruction noise. Furthermore, monocular RGB estimation remains ill-posed in depth and global scale, yet existing real RGB-D hand datasets are too small to train generalizable cross-dataset models.

Synthetic data offers a natural path to bypass real annotation limits with guaranteed 3D ground truth, yet prior synthetic hand datasets have never jointly delivered million-scale volume, object-induced occlusion, wrist-forearm context, photorealistic lighting, and aligned depth. Early resources such as RHD (44K images) and ObMan (154K images) provide depth maps but are small in scale, rely on limited texture libraries, and use static backgrounds with manual lighting. More recent datasets like Re:InterHand (1.5M images) and RenderIH (1.2M images) scale up to over a million samples with HDR environment lighting, but they exclusively target two-hand interactions without manipulated objects, lack aligned depth supervision, and terminate hand meshes at an open wrist boundary without forearm geometry. Recent analyses of the synthetic-to-real domain gap indicate that open-wrist truncation artifacts, insufficient forearm appearance diversity, and missing object occlusions are primary bottlenecks limiting synthetic-to-real transfer.

With the maturation of diffusion-based pose priors (DPoser-Hand), generative high-fidelity hand texture models (Handy), massive physics-based grasping corpora (GraspXL / Objaverse), and metric monocular depth estimators (MoGe-2), it has now become feasible to jointly synthesize geometrically grounded and visually diverse hand data at million scale. **Core idea: construct AnyHand, a 6.6M-image synthetic RGB-D dataset consisting of 2.5M single-hand samples (AnyHand-Single) and 4.1M hand-object interaction samples (AnyHand-Interact) within a unified ray-tracing pipeline that integrates diffusion pose priors, 10,240 high-frequency hand textures, 3D-attached forearms, over 500K grasped objects, and aligned composite depth, paired with a 0.4:0.6 sim-and-real mixed-training recipe and a lightweight bidirectional RGB-D cross-attention module.**

## Method

### Overall Architecture
The overall pipeline of AnyHand spans multi-source 3D asset sampling, dual-branch ray-traced rendering with depth compositing, and downstream mixed training for both RGB-only and RGB-D foundation models. First, the generator samples hand geometry from empirical shape distributions and either a diffusion pose prior or physics-simulated grasping sequences, seamlessly attaching a textured 3D forearm mesh at the wrist. Next, the SAPIEN ray-tracing engine renders dual-view foregrounds under background-correlated illumination and fuses accurate foreground metric depth with MoGe-2 estimated background depth to yield 6.6M fully annotated RGB-D samples. Finally, AnyHand is integrated into existing RGB baselines via weighted mixed training, or paired with a lightweight bidirectional cross-attention module (AnyHandNet-D) for accurate RGB-D 3D hand pose estimation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prior Asset Pools<br/>DPoser-Hand / GraspXL / Handy / SMPLitex"] --> B["Multi-Source Hand-Arm & Grasp Sampling<br/>47.4K Shapes + 10.2K Textures + 3D Forearm"]
    B --> C["Background-Aware Ray Tracing & Depth Compositing<br/>SAPIEN Ray-Tracing + Tone Matching + MoGe-2 Depth"]
    C --> D["AnyHand Dataset (6.6M RGB-D)<br/>AnyHand-Single (2.5M) + AnyHand-Interact (4.1M)"]
    D --> E["Sim-Real Mixed Training & Bidirectional Depth Fusion<br/>0.4:0.6 Mixing Recipe + AnyHandNet-D Cross-Attn"]
    E --> F["3D Hand Pose & MANO Mesh Prediction"]
```

### Key Designs

**1. Multi-Source Hand-Arm & Grasp Sampling: Eliminating Pose Degeneracy, Texture Scarcity, and Wrist Truncation Artifacts**

Prior synthetic datasets typically rely on linear pose interpolation or heuristic joint perturbations and cut off the mesh at an open wrist boundary, causing models to overfit to floating-wrist artifacts or constrained pose spaces. AnyHand redesigns 3D foreground asset generation across five axes. For hand shapes, it samples 47,438 MANO shape parameters $\beta$ from the empirical distributions of FreiHAND and InterHand2.6M to capture realistic population variation. For single-hand poses (AnyHand-Single), it dynamically samples poses on the fly from DPoser-Hand—a diffusion pose prior trained across FreiHAND, HO-3D, DexYCB, H2O, and Re:InterHand—combined with biomechanical constraint (BMC) loss filtering to densely cover real pose distributions while extending to low-density edge cases. For hand-object interactions (AnyHand-Interact), it leverages over 10M physics-simulated grasping trajectories across more than 500K Objaverse objects from GraspXL, selecting the exact active-grasping contact frames and aligning high-resolution textured Objaverse meshes to replace simplified simulation meshes for realistic mutual occlusions.

To bridge the visual appearance gap, AnyHand employs the generative texture model Handy to synthesize high-frequency skin creases and shading transitions, augmented with controlled hue and saturation perturbations to produce 10,240 unique hand appearances (far exceeding the 176 textures in ObMan and 30 base textures in RenderIH). Crucially, to preserve structural continuity across the wrist, the pipeline extracts a full forearm mesh from SMPL/SMPL+H, rigidly aligns it to the MANO wrist frame in 3D space, and applies 254 human body textures from SMPLitex covering bare skin as well as short- and long-sleeved clothing. Jointly rendering the 3D hand-forearm geometry completely eliminates 2D compositing seams at the wrist.

**2. Background-Aware Ray Tracing & Depth Compositing: Ensuring Foreground-Background Illumination Coherence and Dense Geometric Supervision**

Pasting rendered 3D hands onto random 2D background images often creates jarring illumination mismatches and leaves the background devoid of 3D depth cues. AnyHand renders all scenes in SAPIEN using its ray-tracing renderer to faithfully capture cast shadows, self-occlusions, and specular reflections. The background pool comprises 536 high-resolution indoor images from MIT Indoor Scenes and 734 HDRI environment maps from Poly Haven (1,270 sources in total), each randomly rotated, zoomed, and cropped per sample. While HDRI maps directly provide coherent global environment illumination, 2D indoor background patches are paired with 1 to 5 randomized scene lights (sampled from point, directional, and spot lights with randomized shadow ranges) whose ambient color statistics are correlated with the dominant tone of the sampled background patch. Camera intrinsics mimic real sensors ($\text{FOV} \in [30^\circ, 40^\circ]$), and extrinsics sample 2 random 3D viewing directions per scene on a viewing sphere at Gaussian distances (means of $0.6\text{ m}$, $0.7\text{ m}$, and $1.0\text{ m}$, standard deviation $0.1\text{ m}$), yielding AnyHand-Single (1.25M scenes, 2.5M images) and AnyHand-Interact (2.05M scenes, 4.1M images).

To construct aligned depth maps at scale without full 3D scene modeling, AnyHand introduces a camera-space depth fusion scheme combining simulation ground truth with monocular metric depth estimation. Specifically, exact metric depth $D_{\text{fg}}$ for the foreground hand, forearm, and interacted object is exported directly from SAPIEN, whereas dense metric depth $D_{\text{bg}}$ for the cropped 2D background patch is estimated using MoGe-2. Using the foreground segmentation mask $M \in \{0, 1\}^{H \times W}$, the pipeline fuses both maps in camera space to produce a dense composite depth map:

$$D_{\text{comp}} = M \odot D_{\text{fg}} + (1 - M) \odot D_{\text{bg}}$$

Alongside RGB and composite depth, each sample stores the foreground mask, 2D bounding boxes, camera intrinsics/extrinsics, and exact 3D MANO pose and shape parameters, allowing downstream methods to apply geometric supervision either globally or strictly within masked hand-arm regions.

**3. Sim-Real Mixed Training & Bidirectional Depth Fusion: Boosting RGB Foundation Models and Enabling Lightweight RGB-D Estimation**

When integrating million-scale synthetic data into large-capacity ViT backbones, training exclusively on 100% synthetic data degrades real-world accuracy due to residual domain shifts. The authors therefore establish a controlled Sim-and-Real Mixed-Training Recipe: keeping the exact model architectures, loss functions, and training schedules of HaMeR and WiLoR unchanged, each training batch samples from AnyHand with a weight of $0.4$ while scaling the sampling weights of all original training datasets by $0.6$. This mixture raises the synthetic data proportion in HaMeR's training corpus from $2.3\%$ (61K RHD samples out of 2.72M) to $71.5\%$, and in WiLoR's corpus from $18.7\%$ (out of 4.19M) to $68.4\%$, marking the first successful attempt to train foundation-style transformer hand reconstruction models predominantly on synthetic supervision.

To further exploit AnyHand's aligned depth annotations, the authors extend WiLoR's RGB pipeline into AnyHandNet-D by inserting a modular depth-fusion stage. Dual parallel patch-embedding branches tokenize the RGB image and the depth map (either sensor depth or MoGe-2 estimated depth) into aligned token sequences $T_{\text{rgb}}$ and $T_{\text{depth}}$, which then exchange spatial geometric cues at corresponding patches via a lightweight bidirectional RGB-Depth cross-attention module before being concatenated with task tokens for the ViT backbone and MANO refinement head:

$$\tilde{T}_{\text{rgb}} = \text{CrossAttn}(Q=T_{\text{rgb}}, K=T_{\text{depth}}, V=T_{\text{depth}}), \quad \tilde{T}_{\text{depth}} = \text{CrossAttn}(Q=T_{\text{depth}}, K=T_{\text{rgb}}, V=T_{\text{rgb}})$$

Because this fusion module is lightweight and modular, it integrates seamlessly into standard ViT backbones and enables strong cross-dataset RGB-D generalization without benchmark-specific point-cloud architectures.

### Loss & Training
For RGB evaluations, training strictly follows the original multi-task objectives (MANO parameter regression loss, 3D joint/vertex losses, and 2D reprojection loss) and optimization hyper-parameters of HaMeR and WiLoR. All main training runs are executed on a single node equipped with 8 NVIDIA H100 GPUs, 128 CPU threads (dual Intel Xeon Platinum 8350C), and 1 TiB RAM for 5–7 days until convergence. In the fixed-budget mixing study, the total dataset size is fixed at 2.7M images (matching HaMeR's original corpus) while varying the AnyHand ratio across $0\%$, $25\%$, $50\%$, $75\%$, and $100\%$ for an identical number of steps. For RGB-D experiments, AnyHandNet-D is trained under two protocols: Real-only (HO-3D + DexYCB) and Real + AnyHand mixed training.

## Key Experimental Results

### Main Results
The following three tables summarize the dataset comparison against prior synthetic resources, main monocular RGB results across in-domain (FreiHAND, HO-3D v2) and zero-shot out-of-domain (HO-Cap) benchmarks, and RGB-D evaluation on HO-3D v2.

**Table 1: Comparison of AnyHand with representative synthetic 3D hand pose datasets**

| Dataset | Size | Background | Lighting | Aligned Depth | Forearm Context | Interacted Objects |
|---------|------|------------|----------|---------------|-----------------|--------------------|
| RHD | 44K | Static | Manual | ✓ | ✗ | ✗ |
| ObMan | 154K | Static | Manual | ✓ | ✓ | ✓ (2.7K ShapeNet) |
| Re:InterHand | 1.5M | HDR (Indoor) | Dynamic | ✗ | ✗ | ✗ |
| RenderIH | 1.2M | HDR (Indoor/Outdoor) | Dynamic | ✗ | ✗ | ✗ |
| **AnyHand-Single (Ours)** | **2.5M** | **HDR (Indoor/Outdoor)** | **Dynamic Tone-Matched** | **✓** | **✓ (254 textures)** | **✗** |
| **AnyHand-Interact (Ours)** | **4.1M** | **HDR (Indoor/Outdoor)** | **Dynamic Tone-Matched** | **✓** | **✓ (254 textures)** | **✓ (>500K Objaverse)** |

**Table 2: Monocular RGB performance on in-domain (FreiHAND, HO-3D v2) and zero-shot out-of-domain (HO-Cap) benchmarks (errors in mm)**

| Dataset (Setting) | Metric | HaMeR (Orig.) | HaMeR + RenderIH | HaMeR + AnyHand | WiLoR (Orig.) | WiLoR + AnyHand |
|-------------------|--------|---------------|------------------|-----------------|---------------|-----------------|
| FreiHAND (In-domain) | PA-MPJPE $\downarrow$ | 6.0 | 5.857 | **5.545** (-7.6%) | 5.5 | **5.394** (-1.9%) |
| FreiHAND (In-domain) | PA-MPVPE $\downarrow$ | 5.7 | 5.486 | **5.246** | 5.1 | **5.046** |
| FreiHAND (In-domain) | F@5mm / F@15mm $\uparrow$ | 0.785 / 0.990 | 0.797 / 0.992 | **0.811 / 0.993** | 0.825 / 0.993 | **0.827 / 0.994** |
| HO-3D v2 (In-domain) | PA-MPJPE $\downarrow$ | 7.7 | 7.685 | **7.471** (-3.0%) | 7.5 | **7.355** (-1.9%) |
| HO-3D v2 (In-domain) | PA-MPVPE $\downarrow$ | 7.9 | 7.902 | **7.676** | 7.7 | **7.624** |
| HO-3D v2 (In-domain) | $\text{AUC}_j$ / F@5mm $\uparrow$ | 0.846 / 0.635 | 0.846 / 0.634 | **0.851 / 0.645** | 0.851 / 0.646 | **0.853 / 0.649** |
| HO-Cap (Zero-shot OOD) | PA-MPJPE $\downarrow$ | 4.94 | - | **4.66** (-5.7%) | 5.02 | **4.69** (-6.6%) |
| HO-Cap (Zero-shot OOD) | $\text{AUC}_j$ / F@5mm $\uparrow$ | 0.901 / 0.621 | - | **0.907 / 0.662** | 0.899 / 0.615 | **0.906 / 0.652** |

**Table 3: Comparison with RGB-D methods and depth-source ablations on the HO-3D v2 benchmark (errors in cm)**

| Input Modality / Depth Source | Method | STA-MPJPE (cm) $\downarrow$ | PA-MPJPE (cm) $\downarrow$ | Note |
|-------------------------------|--------|-----------------------------|----------------------------|------|
| RGB-D | DiffHand | - | 0.93 | Diffusion-based baseline |
| Depth & Point Cloud | IPNet | 2.01 | 0.871 | Dual-head image-point cloud network |
| RGB-D | Keypoint-Fusion | 1.87 | 0.943 | Previous RGB-D SOTA |
| RGB-D (GT Depth) | AnyHandNet-D (Real-only) | 1.201 | 0.891 | Trained only on HO-3D + DexYCB |
| RGB + MoGe-2 Estimated Depth | AnyHandNet-D (Real-only) | 1.184 | 0.802 | Replacing sensor depth with MoGe-2 depth |
| RGB-D (GT Depth) | **AnyHandNet-D (Real + AnyHand)** | **1.097** | **0.814** | 41.7% relative STA-MPJPE reduction vs Keypoint-Fusion |
| RGB + MoGe-2 Estimated Depth | **AnyHandNet-D (Real + AnyHand)** | **1.068** | **0.793** | Best overall; estimated depth outperforms noisy GT depth |
| RGB-D (GT Depth) | w/o RGB-D Cross-Attention | 1.211 | 0.855 | Removing bidirectional cross-attention degrades STA by 0.114 cm |

### Ablation Study
Table 4 reports component-level ablations of AnyHand on the FreiHAND benchmark using HaMeR under identical training settings:

| Config (HaMeR Variant) | PA-MPJPE (mm) $\downarrow$ | PA-MPVPE (mm) $\downarrow$ | F@5mm $\uparrow$ | F@15mm $\uparrow$ | Note |
|------------------------|----------------------------|----------------------------|------------------|-------------------|------|
| Original HaMeR (w/o AnyHand) | 6.000 | 5.700 | 0.7850 | 0.9900 | Baseline trained on 2.7M real-dominant corpus |
| **HaMeR w/ Full AnyHand** | **5.545** | **5.246** | **0.8110** | **0.9930** | Full model with both Single and Interact branches |
| w/ AnyHand-Single only | 5.626 | 5.286 | 0.8109 | 0.9930 | Dropping Interact branch increases PA-MPJPE by 0.081 mm |
| w/ AnyHand-Interact only | 5.850 | 5.525 | 0.7940 | 0.9919 | Dropping Single branch hurts single-hand FreiHAND accuracy |
| w/o Realistic Arm Textures | 5.686 | 5.312 | 0.8096 | 0.9926 | Removing SMPLitex forearm textures degrades PA-MPJPE by 0.141 mm |
| w/ Interpolated Poses | 5.707 | 5.335 | 0.8056 | 0.9926 | Replacing DPoser-Hand diffusion prior with real pose interpolation (+0.162 mm) |

### Key Findings
- **Synthetic dataset design matters far more than raw sample count**: Under the exact same 0.4:0.6 mixed-training protocol, adding 1.2M images from RenderIH reduces HaMeR's PA-MPJPE by only $0.143\text{ mm}$ on FreiHAND and $0.015\text{ mm}$ on HO-3D v2, whereas AnyHand achieves reductions of $0.455\text{ mm}$ (7.6%) and $0.229\text{ mm}$ (3.0%), elevating the simpler HaMeR architecture to match or surpass Hamba and the original WiLoR.
- **Scaling synthetic data yields continuous gains for out-of-domain generalization**: While in-domain accuracy on FreiHAND and HO-3D v2 saturates after adding roughly $1/3$ to $2/3$ of AnyHand, zero-shot out-of-domain evaluation on HO-Cap continues to improve monotonically up to 2–4M synthetic samples. Moreover, adding AnyHand reverses the ranking on HO-Cap—allowing HaMeR w/ AnyHand ($4.66\text{ mm}$) to outperform WiLoR w/ AnyHand ($4.69\text{ mm}$)—proving that data coverage can outweigh architectural differences.
- **Optimal sim-to-real mixing lies between 50% and 75%**: Under a fixed 2.7M sample budget, training on 100% AnyHand underperforms the 0% baseline, confirming that synthetic data should complement rather than replace real data. However, 50% and 75% synthetic mixtures substantially outperform the original real-only recipe and even surpass the 4.2M-sample WiLoR baseline on multiple metrics.
- **Monocular estimated depth outperforms ground-truth sensor depth at test time**: Replacing ground-truth HO-3D v2 depth maps with monocular depth predicted by MoGe-2 further improves AnyHandNet-D from $1.097\text{ cm}$ to $1.068\text{ cm}$ in STA-MPJPE (and $0.814\text{ cm}$ to $0.793\text{ cm}$ in PA-MPJPE). This occurs because real depth sensors suffer from heavy quantization noise and missing values around boundaries, whereas MoGe-2 produces smooth, dense depth maps that closely align with the MoGe-2-composited background depth used during AnyHand training.

## Highlights & Insights
- **A compelling empirical case for data-centric scaling over architectural iteration**: By holding model architectures and training hyper-parameters strictly fixed while raising the synthetic training fraction to roughly 70% ($71.5\%$ for HaMeR and $68.4\%$ for WiLoR), this work demonstrates that a simpler ViT baseline (HaMeR) can match or beat newer architectures (Hamba, WiLoR). It shows that the primary bottleneck in 3D hand reconstruction lies in long-tail pose, occlusion, and appearance coverage rather than backbone engineering.
- **Scalable RGB-D synthesis via "SAPIEN foreground GT + MoGe-2 background pseudo-depth"**: Building millions of complete 3D indoor scenes for ray tracing is prohibitively expensive, yet pasting hands onto 2D backgrounds lacks depth supervision. Fusing exact simulator depth for the foreground hand/object with MoGe-2 metric depth estimated from 2D backgrounds solves this dilemma at minimal cost—and serendipitously makes the resulting RGB-D network highly compatible with monocular depth estimators during sensor-free deployment.
- **3D-native wrist-forearm attachment and active-grasp frame selection**: Rather than rendering disembodied hands with open wrist boundaries, attaching SMPL-H forearms textured with 254 SMPLitex skin/clothing assets in 3D space and extracting active contact frames from GraspXL with aligned Objaverse textures directly targets the two most notorious failure modes of real-world hand pose estimators: wrist truncation ambiguity and severe object occlusion.

## Limitations & Future Work
- **Residual anatomically implausible poses from the diffusion prior**: Although hand poses sampled from DPoser-Hand are filtered using a biomechanical constraint (BMC) loss, the learned diffusion prior is trained on finite real datasets and occasionally permits anatomically unlikely finger configurations. Incorporating stricter kinematic bone constraints or domain-adapted pose priors is a promising direction.
- **Depth discontinuities along hand boundaries in 2D background compositing**: Because the pipeline composites 3D rendered hands onto 2D background crops with MoGe-2 estimated depth rather than placing hands inside full 3D scenes, camera intrinsic mismatches and depth estimation noise can cause minor depth inconsistencies near hand-background boundaries (though tightly cropped hand inputs largely insulate pose estimators from this artifact).
- **Lack of temporal dynamics and two-hand interactions**: AnyHand currently renders static single-hand and single-hand-object grasping frames without modeling complex bimanual interactions or temporal motion continuity across video sequences. Extending the simulation pipeline to 4D temporal sequences and two-hand manipulation remains an important future step.

## Related Work & Insights
- **vs RenderIH / Re:InterHand**: While RenderIH and Re:InterHand scale synthetic hand images to over a million samples with HDR lighting, both are restricted to object-free two-hand interactions, rely heavily on the InterHand2.6M pose space, truncate meshes at an open wrist boundary, and omit depth maps. AnyHand covers both single-hand and 500K-object grasping scenes with 3D forearm context and aligned RGB-D supervision, delivering far larger gains than RenderIH under the same training protocol.
- **vs ObMan / RHD**: RHD and ObMan pioneered aligned synthetic RGB-D hand and hand-object supervision, but their scale (44K and 154K images), texture pools (<200 textures), and static backgrounds with manual lighting no longer suffice for modern foundation models. AnyHand expands the scale by over 40× (6.6M images) with 10,240 hand textures and ray-traced background-matched illumination.
- **vs Zhao et al. (CVPR 2025 Sim-to-Real Gap Analysis)**: Zhao et al. fit NIMBLE models to existing benchmarks (e.g., FreiHAND, DexYCB) to construct benchmark-conditioned synthetic twins for factor analysis, keeping poses tied to target benchmarks. AnyHand builds upon their findings regarding arm context and occlusion to construct an open-ended, million-scale generative training corpus powered by DPoser-Hand and GraspXL.

## Rating
- Novelty: ⭐⭐⭐⭐ The dataset generation pipeline thoughtfully integrates diffusion pose priors, physics-simulated grasps, 3D forearm attachment, and monocular background depth fusion; while primarily a systems and data-engineering effort, every design choice is well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive validation across in-domain RGB, zero-shot cross-domain RGB, and RGB-D benchmarks, supported by rigorous ablations on data scaling, sim-real mixing ratios, individual synthesis components, and pseudo-depth inference.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, informative visualizations and tables, and transparent discussion of pipeline parameters, multi-axis dataset comparisons, and limitations in both the main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Releasing a 6.6M-sample RGB-D dataset, its generation pipeline, and the finding that MoGe-2 estimated depth further boosts RGB-D models provides immense practical value to the 3D hand reconstruction and embodied dexterous manipulation communities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Analyzing the Synthetic-to-Real Domain Gap in 3D Hand Pose Estimation](../../CVPR2025/human_understanding/analyzing_the_synthetic-to-real_domain_gap_in_3d_hand_pose_estimation.md)
- [\[CVPR 2025\] EgoPressure: A Dataset for Hand Pressure and Pose Estimation in Egocentric Vision](https://en.papernotes.org/CVPR2025/human_understanding/egopressure_a_dataset_for_hand_pressure_and_pose_estimation_in_egocentric_vision/)
- [\[ECCV 2026\] SignNet-1M: Large-Scale Multilingual Sign Language Video Dataset with Downstream Benchmarks](https://en.papernotes.org/ECCV2026/human_understanding/signnet-1m_large-scale_multilingual_sign_language_video_dataset_with_downstream_/)
- [\[CVPR 2026\] RoMo: A Large-Scale, Richly Organized Dataset and Semantic Taxonomy for Human Motion Generation](../../CVPR2026/human_understanding/romo_a_large-scale_richly_organized_dataset_and_semantic_taxonomy_for_human_moti.md)
- [\[CVPR 2026\] LCA: Large-scale Codec Avatars - The Unreasonable Effectiveness of Large-scale Avatar Pretraining](../../CVPR2026/human_understanding/lca_large-scale_codec_avatars_the_unreasonable_effectiveness_of_large-scale_avata.md)

</div>

<!-- RELATED:END -->
