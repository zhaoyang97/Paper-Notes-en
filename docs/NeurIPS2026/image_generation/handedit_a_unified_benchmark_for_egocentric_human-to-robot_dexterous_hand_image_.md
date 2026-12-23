---
title: >-
  [Paper Note] HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing
description: >-
  [NeurIPS 2026][Image Generation][Image Editing] HandEdit establishes the first large-scale embodiment-aware benchmark with 200M editing instances across 26 URDFs for egocentric human-to-robot dexterous hand and arm manipulation image editing.
tags:
  - Image Generation
  - Image Generation
  - Image Editing
  - Dexterous Manipulation
  - Embodied AI
date: 2026-10-28
content_hash: 22195328155adb0b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_/) for clean math rendering, diagrams, and cross-venue search.

# HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing

**Conference**: NeurIPS 2026  
**arXiv**: [2608.12122](https://arxiv.org/abs/2608.12122)  
**OpenReview**: [https://openreview.net/forum?id=rd5iXeQ5SH](https://openreview.net/forum?id=rd5iXeQ5SH)  
**Area**: Image Generation  
**Keywords**: Image Editing, Dexterous Manipulation, Embodied AI, Benchmark, URDF Conditioning  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_/](https://en.papernotes.org/NeurIPS2026/image_generation/handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_/)  

## TL;DR
To bridge the embodiment gap and avoid physical interaction disruption when transferring first-person human demonstrations to robot policies, HandEdit introduces the first large-scale embodiment-aware editing benchmark featuring 200M instances across 26 URDFs with a multi-dimensional metric suite.

## Background & Motivation
Dexterous manipulation with multi-fingered robotic hands forms a foundational pillar of Embodied AI, yet its advancement has long been throttled by the exorbitant data collection expenses of teleoperation demonstrations. While real-robot teleoperation and portable UMI-style setups provide direct execution signals, they remain tethered to specific platforms, confined laboratory settings, and simple parallel grippers. In contrast, vast repositories of in-the-wild egocentric human manipulation videos provide rich, diverse coverage of long-horizon tasks, everyday tools, and complex contact dynamics, making them an exceptionally scalable source of visual experience.

However, directly consuming human videos for robot policy learning is severely hindered by the fundamental embodiment gap. Human and robotic hands exhibit profound discrepancies in surface geometry, kinematics, articulation limits, degree-of-freedom constraints, and contact topology. In whole-body or hand-arm systems, the visibility of forearms introduces additional challenges regarding viewpoint consistency and base kinematics. General-purpose image editing diffusion models lack explicit kinematic and morphology priors, inevitably producing floating limbs, mutated finger topologies, residual skin artifacts, and detached contacts. Meanwhile, prior robot video translation pipelines remain restricted to parallel grippers or single rigid platforms.

To overcome these barriers, HandEdit systematizes the human-to-robot dexterous embodiment transfer as a formal, URDF-conditioned image editing problem. **Core idea: construct HandEdit, the first large-scale embodiment-aware benchmark comprising over 200M instances across 26 distinct URDFs, establishing standardized Hand-only and Hand-Arm tracks alongside an evaluation suite that combines generic perceptual similarity, VLM judges, and embodiment-aware geometric metrics.**

## Method

### Overall Architecture
The core philosophy of HandEdit lies in generating kinematically grounded pseudo-ground-truth (pseudo-GT) references and evaluating image editors under unified URDF-conditioned prompts. The curation pipeline extracts interaction clips from five public egocentric datasets, applies precision foreground segmentation to strip human hands, inpaints occluded background elements temporally, retargets 3D hand poses into robot joint states with virtual-base IK solving, renders the target URDF under egocentric viewpoints, and harmonizes composites to eliminate lighting seams. The resulting benchmark evaluates models across two tracks: the localized Hand-only track and the holistic Hand-Arm track.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Egocentric Human Interaction Clips<br/>5 Diverse Public Sources"] --> B["Pseudo-GT Curation Pipeline<br/>SAM3 Segmentation & ProPainter Inpainting"]
    B --> C["Kinematic Retargeting & Virtual-Base Solving<br/>MANO Mapping + Sequence-level IK Feasibility"]
    C --> D["Viewpoint Rendering & Image Harmonization<br/>Standardized URDF Materials + Harmonizer Refinement"]
    D --> E["Dual-Track Benchmark Protocol<br/>Hand-only & Hand-Arm Tracks"]
    E --> F["Embodiment-Aware Evaluation Suite<br/>Removal + Struct/ID Fidelity + Contact Preservation + VLM Judge"]
```

### Key Designs

**1. Cross-Embodiment Kinematic Retargeting and Virtual-Base Search: Ensuring Contact Feasibility and Arm Reachability**

Directly applying human joint rotations to multi-fingered robot hands causes severe link penetration or detached grasps. HandEdit maps extracted MANO parameters to robot joint positions using a hybrid optimization scheme that accounts for embodiment-specific kinematic trees, link lengths, joint limits, and finger geometry, followed by position-based contact refinement. In the Hand-Arm track, because the physical robot base is unseen from an egocentric camera, an adaptive local virtual-base search is conducted. The search region is initialized from shoulder keypoints or wrist trajectory centers normalized by the nominal arm reach $L_r$. A grid of 27 candidate base configurations is evaluated across translation and yaw:
$$\Delta x \in \{-0.10L_r, 0, 0.10L_r\}, \quad \Delta y \in \{-0.15L_r, 0, 0.15L_r\}, \quad \Delta \psi \in \{-15^\circ, 0, 15^\circ\}$$
Candidates undergo strict sequence-level IK feasibility, joint-limit checks, and collision detection (self, ground plane, and dual-arm), with human-in-the-loop validation selecting the most physically natural continuous trajectory.

**2. Standardized Asset Rendering and Self-Supervised Harmonization: Eliminating Composite Seams while Preserving Dynamics**

Publicly available robot URDFs typically feature fragmented, inconsistent material definitions and textures. HandEdit standardizes all 26 robotic assets with uniform physically based materials for shells, metallic links, and rubber fingertips. To resolve illumination and boundary seams between the rendered robot foreground and the restored background, the pipeline integrates Harmonizer, a lightweight white-box image harmonization model (~20 MB). Pretrained self-supervised on 10,000 egocentric hand images via appearance augmentations (lighting, color balance, contrast, edge blur), Harmonizer adjusts only the foreground mask $M_r$ and its local boundary. This guarantees harmonious visual blending without altering the underlying robot joint angles, wrist poses, object geometry, or contact interfaces.

**3. Multi-Dimensional Embodiment-Aware Metric Suite: Dissecting Geometric and Contact Fidelity Beyond Perceptual Metrics**

Standard similarity metrics (PSNR, SSIM, LPIPS, FID) quantify low-level fidelity but cannot verify whether the edited robot matches the requested URDF or if the manipulation affordance is destroyed. HandEdit introduces three embodiment-specific criteria:
- **Human-hand Removal**: Penalizes residual biological skin pixels inside the edit ROI $M$:
$$S_{\mathrm{rem}} = 1 - \frac{N_{\mathrm{skin}}(\hat{y}; M)}{N(M)}$$
- **Target-robot Fidelity**: Decomposed into structural fidelity $S_{\mathrm{struct}}$ and identity fidelity $S_{\mathrm{ID}}$. $S_{\mathrm{struct}}$ computes DINOv2 cosine similarity between the edited ROI and the pseudo-GT target. $S_{\mathrm{ID}}$ measures alignment with a canonical multi-view URDF render bank via CLIP features ($S_{\mathrm{ref}}$) balanced against CIELAB color space distance ($\Delta E$):
$$S_{\mathrm{ID}} = \lambda S_{\mathrm{ref}} + (1-\lambda)\exp(-\Delta E / \tau_{\mathrm{Lab}})$$
- **Interaction Consistency**: Evaluates local object deformation and contact preservation on dilated object contact region $M_O$ via perceptual distance $S_{\mathrm{int}} = 1 - \text{LPIPS}(x \odot M_O, \hat{y} \odot M_O)$, penalizing corrupted object states.

## Key Experimental Results

### Main Results
The benchmark evaluates 11 representative commercial and open-source image editing baselines. Performance on the Hand-only track across generic similarity (ROI), embodiment-aware metrics, and VLM judgment (GPT-4o) is summarized below:

| Model | ROI PSNR↑ | ROI LPIPS↓ | Removal $S_{\mathrm{rem}}$↑ | Struct Fidelity $S_{\mathrm{struct}}$↑ | ID Fidelity $S_{\mathrm{ID}}$↑ | Interaction $S_{\mathrm{int}}$↑ | VLM Score↑ |
|---|---|---|---|---|---|---|---|
| **GPT-Image-2** | **12.00** | **0.482** | 0.953 | **0.780** | 0.852 | **0.703** | 0.663 |
| **Nano-Banana-2** | 11.12 | 0.501 | 0.925 | 0.746 | 0.792 | 0.617 | 0.692 |
| **GPT-Image-1.5** | 12.13 | 0.611 | 0.955 | 0.730 | **0.915** | 0.435 | **0.765** |
| **Seedream-4.5** | 11.67 | 0.537 | 0.931 | 0.723 | 0.758 | 0.608 | 0.570 |
| **Flux-2-Pro** | 11.41 | 0.683 | 0.939 | 0.723 | 0.759 | 0.375 | 0.672 |
| **Hunyuan-Image-3.0** | 10.81 | 0.667 | 0.933 | 0.716 | 0.851 | 0.389 | 0.662 |
| **Qwen-Image-Edit** | 11.43 | 0.737 | 0.954 | 0.670 | 0.619 | 0.306 | 0.472 |
| **Omnigen2** | 11.70 | 0.752 | 0.904 | 0.678 | 0.529 | 0.266 | 0.471 |
| **FireRed-Image-Edit**| 11.84 | 0.728 | 0.952 | 0.630 | 0.890 | 0.293 | 0.292 |
| *Pseudo-GT (Upper Bound)*| - | - | 0.964 | 1.000 | 0.964 | 0.821 | 0.623 |

On the more challenging **Hand-Arm** track involving extensive arm kinematics and scene preservation:

| Model | ROI PSNR↑ | ROI LPIPS↓ | Removal $S_{\mathrm{rem}}$↑ | Struct Fidelity $S_{\mathrm{struct}}$↑ | ID Fidelity $S_{\mathrm{ID}}$↑ | Interaction $S_{\mathrm{int}}$↑ | VLM Score↑ |
|---|---|---|---|---|---|---|---|
| **GPT-Image-2** | 9.59 | **0.514** | 0.983 | **0.778** | 0.563 | 0.595 | 0.786 |
| **GPT-Image-1.5** | 10.09 | 0.592 | **0.985** | 0.744 | **0.606** | 0.421 | **0.856** |
| **Nano-Banana-2** | 9.22 | 0.515 | 0.968 | 0.726 | 0.503 | **0.634** | 0.673 |
| **Flux-2-Pro** | 9.47 | 0.555 | 0.960 | 0.743 | 0.516 | 0.541 | 0.704 |
| **Hunyuan-Image-3.0** | 9.73 | 0.669 | 0.977 | 0.744 | 0.519 | 0.336 | 0.812 |
| **Qwen-Image-Edit** | 8.71 | 0.599 | 0.982 | 0.743 | 0.468 | 0.489 | 0.705 |
| **FireRed-Image-Edit**| 9.06 | 0.703 | 0.983 | 0.707 | 0.510 | 0.270 | 0.400 |
| *Pseudo-GT (Upper Bound)*| - | - | 0.963 | 1.000 | 0.962 | 0.788 | 0.644 |

### Quality Control & Failure Analysis
An inspection of 5,000 rejected candidate frames sampled from the ARCTIC dataset highlights the primary bottlenecks in constructing physically grounded pseudo-GT data:

| Primary Failure Cause | Samples | Share (%) | Typical Failure Signatures |
|---|---|---|---|
| **Hand Retargeting** | 3,173 | 63.46% | Contact distance >20mm, fingertip/wrist error >50mm, penetration, contact loss |
| **Segmentation** | 927 | 18.54% | Over/under-segmentation, missing fingers, severed object boundaries |
| **Background Restoration** | 586 | 11.72% | Visible ghosting, texture tearing, structural distortion behind hands |
| **Rendering & Compositing** | 314 | 6.28% | Occlusion inversion, scale mismatch, structural artifacts |

### Key Findings
- **GPT-Image-2 leads overall, but arm identity remains difficult**: GPT-Image-2 achieves state-of-the-art local editing quality with lowest ROI LPIPS and highest structural fidelity. However, on the Hand-Arm track, ID fidelity for all models drops dramatically from ~0.8 to ~0.5, revealing that current foundation editors struggle with large mechanical articulated structures.
- **Perceptual quality decouples from physical validity**: FireRed-Image-Edit scores highest in VLM Perceptual Quality (PQ = 0.754), yet obtains low Semantic Consistency (SC = 0.228) and poor interaction scores (0.293), illustrating that visually appealing images frequently violate contact physics.
- **Hand removal is solved, contact preservation is not**: Most models achieve removal scores above 0.95, indicating that human hand erasure is relatively mature. Conversely, interaction scores exhibit extreme variance (0.23 to 0.70), proving that maintaining delicate finger-object contact geometry remains the central open bottleneck.

## Highlights & Insights
- **Formulating Embodiment Transfer as Image Editing**: Converts expensive hardware-dependent teleoperation data scaling into an accessible, scalable vision-generative editing task conditioned directly on URDF definitions.
- **Reachability-Aware Kinematic Conditioning**: Introduces virtual-base optimization normalized by reach $L_r$ combined with sequence-level IK checks, preventing unrealistic, over-extended arm trajectories in first-person camera views.
- **Multi-Level Metric Verification**: Synergizes low-level similarity, deep geometric embeddings (DINOv2/CLIP), and multi-perspective VLM evaluations, verified by human annotation (Krippendorff’s $\alpha > 0.60$).

## Limitations & Future Work
- **Pseudo-GT Domain Gap**: Generated pseudo-GT images lack tactile feedback dynamics and micro-scale friction reflections present in physical robot executions.
- **Occlusion-Induced Inpainting Artifacts**: In dense bimanual clutter, segmentation and inpainting failures discard up to 33% of raw frames during quality control.
- **Frame-Level Static Bias**: Current evaluations operate on isolated images; extending the benchmark to video sequences with temporal consistency and action-policy dynamics is essential.

## Related Work & Insights
- **vs EgoEdit / MotionEdit**: EgoEdit focuses on in-the-wild video editing with hand preservation rather than robotization; HandEdit enforces precise URDF kinematics and embodiment morphology.
- **vs H2R / Masquerade / Phantom**: Prior robotic video generation relied on rigid parallel grippers or single platforms; HandEdit provides a unified benchmark across 26 multi-fingered hand and arm embodiments.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first URDF-conditioned dexterous hand image editing benchmark and dataset.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 frontier editing models across two tracks with 42,900 human annotations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive failure-mode analysis, and elegant visual presentation.
- Value: ⭐⭐⭐⭐⭐ Vital resource enabling cross-embodiment data synthesis for scalable Embodied AI policy learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GenScale: A Benchmark for Relative Object Scale in Image Generation and Editing](https://en.papernotes.org/NeurIPS2026/image_generation/genscale_a_benchmark_for_relative_object_scale_in_image_generation_and_editing/)
- [\[CVPR 2025\] Towards Scalable Human-Aligned Benchmark for Text-Guided Image Editing](../../CVPR2025/image_generation/towards_scalable_human-aligned_benchmark_for_text-guided_image_editing.md)
- [\[NeurIPS 2026\] Inline Critic Steers Image Editing](https://en.papernotes.org/NeurIPS2026/image_generation/inline_critic_steers_image_editing/)
- [\[ECCV 2026\] DreamLite: A Lightweight On-Device Unified Model for Image Generation and Editing](https://en.papernotes.org/ECCV2026/image_generation/dreamlite_a_lightweight_on-device_unified_model_for_image_generation_and_editing/)
- [\[ECCV 2026\] Query-Kontext: An Unified Multimodal Model for Image Generation and Editing](https://en.papernotes.org/ECCV2026/image_generation/query-kontext_an_unified_multimodal_model_for_image_generation_and_editing/)

</div>

<!-- RELATED:END -->
