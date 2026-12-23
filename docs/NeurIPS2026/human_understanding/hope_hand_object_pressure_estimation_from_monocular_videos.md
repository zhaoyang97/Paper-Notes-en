---
title: >-
  [Paper Note] HOPE: Hand-Object Pressure Estimation from Monocular Videos
description: >-
  [NeurIPS 2026][Others][Hand-Object Interaction] Formulates hand-object pressure estimation as predicting per-vertex normal pressure and contact on the MANO hand mesh from monocular video via a vertex-anchored spatio-temporal transformer.
tags:
  - NeurIPS 2026
  - Others
  - Hand-Object Interaction
  - Pressure Estimation
  - Video Transformer
date: 2026-10-30
content_hash: 42ed77197316f654
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/hope_hand_object_pressure_estimation_from_monocular_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/hope_hand_object_pressure_estimation_from_monocular_videos/) for clean math rendering, diagrams, and cross-venue search.

# HOPE: Hand-Object Pressure Estimation from Monocular Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2608.06192](https://arxiv.org/abs/2608.06192)  
**Code**: [https://github.com/subin6/page-hope](https://github.com/subin6/page-hope)  
**Area**: Human Understanding  
**Keywords**: Hand-Object Interaction, Pressure Estimation, Contact Estimation, Video Transformer, Embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/hope_hand_object_pressure_estimation_from_monocular_videos/](https://en.papernotes.org/NeurIPS2026/human_understanding/hope_hand_object_pressure_estimation_from_monocular_videos/)  

## TL;DR
HOPE formulates hand-object pressure estimation as predicting temporally evolving per-vertex normal pressure and contact directly on the MANO hand mesh from monocular RGB video, leveraging a unified multi-source supervision pipeline and a contact-gated vertex video transformer to achieve tactile-free physical interaction perception.

## Background & Motivation
Understanding human hand-object interaction requires not only recovering 3D hand and object geometry, but also uncovering the underlying physical interaction mechanics—which surface regions establish contact, how these contact patterns evolve over time, and where normal pressure is exerted during pressing, grasping, or tool use. Such physical quantities are essential for egocentric perception, augmented and virtual reality, and robot manipulation learning from human demonstrations. However, because standard RGB video contains no direct force sensor feedback, inferring continuous physical pressure from monocular visual inputs is a severely ill-posed inverse problem.

Prior vision-based pressure estimation methods (such as PressureVision, PressureVision++, and recent planar setups like EgoPressure) predominantly operate under constrained sensing geometries. They rely on instrumented planar sensor pads and single-frame inputs, representing pressure as 2D planar images. This fixed 2D formulation fails to transfer to unstructured 3D manipulation involving arbitrary object shapes and diverse contact modes (such as fingertip pressing, palm support, or whole-hand grasping). Conversely, wearable tactile glove datasets like OpenTouch enable metric pressure capture during multi-object manipulation, but the physical glove entirely covers the skin. Consequently, critical visual deformation cues—such as skin blanching, wrinkles, and fingertip compression—are obscured, preventing models trained solely on tactile glove recordings from generalizing to natural bare-hand interactions.

The key tension lies in reconciling these complementary yet domain-discrepant sources: wearable tactile gloves provide dense metric pressure ground truth during object manipulation but remain tied to the gloved visual domain; 3D hand-object interaction (HOI) datasets offer broad bare-hand interactions across diverse objects but supply only binary, proximity-derived contact labels without metric force. **Core idea: unify heterogeneous pressure and contact supervision onto a shared MANO hand mesh vertex space, using abundant bare-hand contact data as a physical structural prior, and predict continuous pressure via a vertex-anchored spatio-temporal video transformer with contact-gated heads.**

## Method

### Overall Architecture
Given an input clip of $T$ monocular RGB video frames $\{I_t\}_{t=1}^T$, HOPE directly predicts the time-evolving per-vertex normal pressure field $\hat{\mathbf{p}}_t \in \mathbb{R}_{\geq 0}^V$ and per-vertex contact probabilities $\hat{\mathbf{c}}_t \in [0, 1]^V$ on the standard MANO hand mesh topology ($V=778$). The framework comprises two core pillars: a unified annotation pipeline that lifts tactile-glove taxels, planar-pad sensels, and geometric HOI contact into the shared MANO vertex space; and VertexFormer, a vertex-anchored video transformer that fuses persistent vertex tokens with DINOv3 visual patch features via interleaved spatial and temporal attention, followed by a contact-gated dual-prediction head.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Monocular Video Sequence<br/>T RGB Frames"] --> B["Feature Extraction & Hand Pose<br/>Frozen DINOv3 Patches + HaWoR MANO Pose"]
    B --> C["Unified Vertex Space Lifting<br/>Map Taxels / Sensels / HOI Contact to 778 Vertices"]
    C --> D["Spatio-Temporal Vertex Attention<br/>Vertex-SA Topology + Vertex-Patch CA + Temporal Attention"]
    D --> E["Contact-Gated Pressure Head<br/>Physical Constraint: p = c ⊙ p_raw"]
    E --> F["Output: Per-Vertex Contact & Pressure Trajectories"]
```

### Key Designs

**1. Unified Pressure–Contact Vertex Lifting: Decoupling Sensor Layouts and Object Geometry**

Sensor-based force datasets are inherently tied to hardware-specific coordinate systems: OpenTouch organizes tactile readings on a 256-taxel palmar glove grid, whereas PressureVisionDB records 2D continuous sensel images on a flat pad, both leaving the dorsal and lateral regions of the hand unmonitored. To achieve an invariant output space independent of sensor layouts or object geometry, HOPE projects all supervision signals onto the 778 vertices of the MANO mesh. For OpenTouch, calibrated correspondences between taxel patches and the underlying vertices are aggregated via local averaging and smoothed with geodesic Gaussian filtering on the canonical hand topology. For planar sensor pads, posed hand vertices are projected onto the pad plane and sampled bilinearly. Continuous pressure from both datasets is converted into binary contact using a unified physical threshold $\tau_p=1\,\text{kPa}$. To supervise the remaining uninstrumented hand regions and bridge the gap to natural bare-hand manipulation, proximity-based contact labels from DexYCB and ARCTIC are incorporated at threshold $\delta_c=10\,\text{mm}$. Because contact is a necessary physical condition for force, this unified representation allows bare-hand contact data to regularize pressure estimation where metric force annotations are unavailable.

**2. Vertex-Anchored Tokenization and Interleaved Spatio-Temporal Attention: Modeling Dynamic Loading States**

Hand pressure cannot be reliably deduced from static, single-frame appearance alone: during approach, initial touch, active loading, sustained grasping, and release, visually identical contact configurations may exert radically different force magnitudes. Furthermore, brief hand-object occlusions require temporal continuity to propagate physical contact. HOPE introduces VertexFormer, where each MANO vertex $v$ is modeled as a persistent token anchored by a learned identity embedding $\mathbf{e}_v$. Combining the local articulated vertex coordinate $\tilde{\mathbf{V}}_{t,v}$ from HaWoR with linear projections of the camera-frame orientation $\phi_t$ and global translation $\tau_t$ forms the vertex token:

$$\mathbf{z}_{t,v} = \mathbf{e}_v + W_v \tilde{\mathbf{V}}_{t,v} + W_\phi \phi_t + W_\tau \tau_t$$

In each transformer layer, vertex tokens serve as queries while DINOv3 visual patch tokens act as key-value memory. Three attention mechanisms are executed in sequence: Vertex Self-Attention (Vertex-SA) propagates contact cues across the hand mesh topology; Vertex-Patch Cross-Attention (Vertex-Patch CA) grounds each vertex in image context and object appearance beyond local projection; and Temporal Attention aggregates information across all $T$ frames for each vertex index. This factorization allows the network to distinguish distinct loading phases and smoothly track force trajectories through occlusions.

**3. Contact-Gated Force Prediction: Embedding Physical Zero-Pressure Inductive Bias**

Predicting continuous vertex-level pressure is an extreme-value regression task prone to false-positive artifacts in non-contact regions. Physically, if a vertex is not in contact with an object, its normal pressure must strictly vanish. To enforce this inductive bias, HOPE splits the vertex decoding into two distinct MLP heads: a contact head producing probabilities $\hat{\mathbf{c}}_t \in [0, 1]^V$ via Sigmoid, and an unconstrained force head predicting non-negative raw pressure values $\tilde{\mathbf{p}}_t \in \mathbb{R}_{\geq 0}^V$. The final pressure prediction is explicitly gated via Hadamard product:

$$\hat{\mathbf{p}}_t = \hat{\mathbf{c}}_t \odot \tilde{\mathbf{p}}_t$$

This formulation guarantees that pressure automatically vanishes without contact. Crucially, it establishes an explicit gradient pathway: when training on contact-only HOI datasets (which lack metric force annotations), the contact supervision optimizes $\hat{\mathbf{c}}_t$, directly regularizing the gating mechanism and teaching the model where pressure can physically occur on bare hands.

### Loss & Training
HOPE is trained end-to-end under a unified multi-task objective. Let $\Omega_t^c$ denote the set of vertices with valid contact annotations at frame $t$ (all HOI samples and force-derived contact vertices), and $\Omega_t^p$ denote vertices with valid metric pressure measurements (palmar regions in OpenTouch or pad-contacting vertices in PVDB). Contact is optimized with binary cross-entropy (BCE) and pressure with an L1 loss:

$$\mathcal{L} = \lambda_c \mathcal{L}_{\text{contact}} + \lambda_p \mathcal{L}_{\text{pressure}}$$

where:
$$\mathcal{L}_{\text{contact}} = \frac{1}{|\Omega_t^c|} \sum_{v \in \Omega_t^c} \mathrm{BCE}(\hat{c}_{t,v}, c_{t,v}), \qquad \mathcal{L}_{\text{pressure}} = \frac{1}{|\Omega_t^p|} \sum_{v \in \Omega_t^p} |\hat{p}_{t,v} - p_{t,v}|$$

For bare-hand contact-only datasets (DexYCB and ARCTIC), $\lambda_p$ is set to 0. Hyperparameters are set to $\lambda_c=1.0$ and $\lambda_p=1.0$. Training is conducted on a single RTX 3090 GPU with the AdamW optimizer (learning rate $3 \times 10^{-3}$, batch size 128) for 20 epochs with sequence length $T=10$.

## Key Experimental Results

### Main Results
The primary benchmark evaluation is performed on the held-out OpenTouch test set (egocentric hand-object manipulation) and PressureVisionDB (planar touch sensor pad), measuring frame-level and vertex-level contact F1 alongside vertex-level pressure Mean Absolute Error (MAE) and Root Mean Square Error (RMSE):

| Dataset | Method | Frame Contact F1 | Vertex Contact F1 | Vertex Force MAE (kPa) | Vertex Force RMSE (kPa) |
|---|---|---|---|---|---|
| OpenTouch | PressureVision | 0.610 | 0.013 | 1.93 (8.03 / 0.14) | 6.19 (12.94 / 0.59) |
| OpenTouch | PressureVision++ | 0.113 | 0.001 | 1.92 (8.04 / 0.12) | 6.20 (12.95 / 0.60) |
| OpenTouch | HACO | 0.835 | 0.361 | - (no pressure) | - (no pressure) |
| OpenTouch | **HOPE (Ours)** | **0.874** | **0.660** | **1.808 (5.84 / 0.61)** | **4.998 (10.13 / 1.39)** |
| PVDB | PressureVision | **0.939** | - | 0.471 | 3.726 |
| PVDB | PressureVision++ | 0.248 | - | 0.248 | 3.025 |
| PVDB | **HOPE (Ours)** | 0.905 | - | **0.449** | **2.314** |

*Note: For OpenTouch, numbers in parentheses denote errors decomposed over contact / non-contact regions, demonstrating accurate magnitude estimation alongside robust false-positive suppression.*

### Ablation Study
The first table ablates the input modalities (visual patch tokens, hand pose, and temporal context), while the second examines how dataset composition affects cross-domain generalization:

| Input Configuration | Visual (RGB) | Hand Pose | Temporal Context | Frame Contact F1 | Vertex Contact F1 | Vertex Force MAE (kPa) |
|---|---|---|---|---|---|---|
| Pose only | ✗ | ✓ | ✗ | 0.8441 | 0.5848 | 1.8717 |
| RGB only | ✓ | ✗ | ✗ | 0.8466 | 0.6106 | 1.8916 |
| RGB + Pose | ✓ | ✓ | ✗ | 0.8562 | 0.6307 | 1.8438 |
| Video (RGB + Temp) | ✓ | ✗ | ✓ | 0.8673 | 0.6328 | 1.8673 |
| **Full (Ours)** | **✓** | **✓** | **✓** | **0.8716** | **0.6538** | **1.7735** |

| Dataset Mixture | OpenTouch (OT) | PVDB (PV) | Bare-hand HOI | OT Vertex F1 | OT MAE (kPa) | PVDB MAE (kPa) | ARCTIC Bare-hand F1 |
|---|---|---|---|---|---|---|---|
| Glove force only | ✓ | ✗ | ✗ | 0.657 | 1.840 | 0.822 | 0.137 |
| Glove + Planar force | ✓ | ✓ | ✗ | 0.672 | 1.841 | 0.265 | 0.069 |
| **Glove + Planar + Bare-hand HOI** | **✓** | **✓** | **✓** | **0.671** | **1.866** | **0.285** | **0.498** |

### Key Findings
- **Complementarity of Geometry, Appearance, and Time**: Pose-only and RGB-only variants achieve comparable performance, but combining them improves vertex contact F1 to 0.6307. Incorporating temporal attention further boosts vertex F1 to 0.6538 and lowers pressure MAE to 1.7735 kPa, confirming that temporal modeling is crucial for resolving dynamic loading phases.
- **Bare-Hand Transfer via Structural Contact Priors**: Models trained without bare-hand HOI data fail completely on bare-hand interaction (achieving only 0.137 and 0.069 vertex F1 on ARCTIC). Integrating distance-based contact supervision boosts ARCTIC vertex contact F1 to 0.498 (+360% gain) while leaving in-domain OpenTouch force error virtually unaffected.
- **Robustness to Hand Pose Estimation Errors**: When adding $20^\circ$ joint rotation noise to the test-time MANO parameters, vertex contact F1 degrades by only 0.0134. Swapping HaWoR for the single-frame reconstructor WiLoR still preserves competitive accuracy (0.661 F1, 1.915 kPa MAE).

## Highlights & Insights
- **Mesh-Centric Invariance**: Projecting tactile and planar measurements onto the canonical MANO hand topology decouples force modeling from physical sensor geometries and object configurations, establishing a unified representation for 3D physical interaction.
- **Contact-Gated Inductive Bias**: Multiplying raw continuous pressure by predicted contact probabilities physically enforces zero force outside contact regions and creates a direct supervision pipeline from contact-only datasets to the force prediction network.
- **Implications for Robot Embodied Learning**: By recovering dense vertex-level pressure from commodity monocular RGB video without physical tactile instrumentation, HOPE bridges the gap between passive video demonstration and force-aware robotic imitation learning.

## Limitations & Future Work
- **Reliance on Upstream 3D Hand Estimators**: The framework depends on off-the-shelf hand reconstructors (e.g., HaWoR) and inherits their catastrophic tracking failures under severe self-occlusion or extreme egocentric perspectives.
- **Limited Diversity in Metric Force Supervision**: Current metric 3D pressure supervision is predominantly derived from a single tactile-glove dataset (OpenTouch); scaling to broader interactive manipulation will require richer physical force datasets.
- **Normal Pressure Restriction**: The model currently predicts only scalar normal pressure, leaving tangential friction forces and the complete 6D contact wrench as open challenges.

## Related Work & Insights
- **vs PressureVision / PressureVision++**: These methods constrain pressure outputs to 2D planar sensor image coordinates, making them incapable of reasoning about non-planar 3D object manipulation. HOPE predicts on the MANO mesh, generalizing to arbitrary 3D interactions.
- **vs EgoPressure**: While EgoPressure also uses MANO representations, it operates on single-frame static inputs against flat surfaces without temporal modeling or cross-domain bare-hand contact integration. HOPE leverages video context and bare-hand priors to handle complex multi-object manipulation.
- **vs HACO**: HACO predicts MANO contact but lacks pressure estimation entirely, and its distance-based supervision leads to severe over-prediction on gloved hands (high recall, poor precision). HOPE achieves sharp, physically localized contact while simultaneously predicting metric pressure values.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates video-based hand-object pressure estimation as continuous vertex fields on the MANO mesh with a contact-gated spatio-temporal architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation across OpenTouch, PVDB, MOW, and ARCTIC, validating both sensor-specific performance and bare-hand zero-shot generalization.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, clear pipeline exposition, and insightful experimental analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a critical bridge between vision-based interaction capture and tactile/force-aware embodied intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] EgoPressure: A Dataset for Hand Pressure and Pose Estimation in Egocentric Vision](https://en.papernotes.org/CVPR2025/human_understanding/egopressure_a_dataset_for_hand_pressure_and_pose_estimation_in_egocentric_vision/)
- [\[CVPR 2026\] Recovering Physically Plausible Human-Object Interactions from Monocular Videos](https://en.papernotes.org/CVPR2026/human_understanding/recovering_physically_plausible_human-object_interactions_from_monocular_videos/)
- [\[NeurIPS 2026\] AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation](anyhand_a_large-scale_synthetic_dataset_for_rgb-d_hand_pose_estimation.md)
- [\[CVPR 2025\] HOT3D: Hand and Object Tracking in 3D from Egocentric Multi-View Videos](https://en.papernotes.org/CVPR2025/human_understanding/hot3d_hand_and_object_tracking_in_3d_from_egocentric_multi-view_videos/)
- [\[CVPR 2026\] Clay-to-Stone: Phase-wise 3D Gaussian Splatting for Monocular Articulated Hand-Object Manipulation Modeling](https://en.papernotes.org/CVPR2026/human_understanding/clay-to-stone_phase-wise_3d_gaussian_splatting_for_monocular_articulated_hand-ob/)

</div>

<!-- RELATED:END -->
