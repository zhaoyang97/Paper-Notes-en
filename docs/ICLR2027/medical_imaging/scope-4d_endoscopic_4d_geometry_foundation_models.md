---
title: >-
  [Paper Note] SCOPE-4D: Endoscopic 4D Geometry Foundation Models
description: >-
  [ICLR 2027][Medical Imaging][Endoscopic 4D Reconstruction] SCOPE-4D curates the 5,000-clip SCOPE-5K dataset and introduces Common-Residual Motion (CRM) on a VGGT-Omega backbone to jointly predict cameras, dense 3D geometry, and 3D tissue trajectories in a single forward pass.
tags:
  - ICLR 2027
  - Medical Imaging
  - Endoscopic 4D Reconstruction
  - Geometry Foundation Models
  - 3D Tissue Tracking
date: 2026-12-19
content_hash: b16dd972b3095ca1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/) for clean math rendering, diagrams, and cross-venue search.

# SCOPE-4D: Endoscopic 4D Geometry Foundation Models

**Conference**: ICLR 2027  
**arXiv**: [2610.02343](https://arxiv.org/abs/2610.02343)  
**OpenReview**: [https://openreview.net/forum?id=Y0HJnuGgus](https://openreview.net/forum?id=Y0HJnuGgus)  
**Paper**: [Project Page](https://chaoyizh.github.io/SCOPE-4D-page/)  
**Area**: Medical Imaging  
**Keywords**: Endoscopic 4D Reconstruction, Geometry Foundation Models, 3D Tissue Tracking, Common-Residual Motion, Camera Pose Estimation  
**Web**: [https://en.papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/](https://en.papernotes.org/ICLR2027/medical_imaging/scope-4d_endoscopic_4d_geometry_foundation_models/)  

## TL;DR
SCOPE-4D is the first feed-forward 4D geometry foundation model for monocular endoscopic video, pairing the curated ~5,000-clip SCOPE-5K dataset with Common-Residual Motion (CRM) decomposition to jointly predict camera parameters, dense 3D geometry, and 3D tissue trajectories in a single forward pass while achieving leading in-domain and out-of-domain accuracy.

## Background & Motivation
Endoscopic navigation, surgical planning, and robotic assistance rely on accurate spatial understanding within confined anatomy and a narrow field of view. In general computer vision, feed-forward geometry foundation models such as DUSt3R, VGGT, VGGT-$\Omega$, and D4RT have replaced costly per-scene SfM/MVS and per-sequence optimization methods like EndoNeRF and EndoGaussian. However, transferring these priors to endoscopy remains difficult: self-supervised feed-forward methods such as AF-SfMLearner suffer from photometric ambiguity under weak texture and tissue deformation, while adapted foundation models like Endo3R and Endo-FASt3R are constrained by limited endoscopic supervision.

Building a reliable endoscopic 4D geometry foundation model faces two core obstacles. First, dense geometric annotations are scarce and narrow in coverage: existing datasets such as SCARED and C3VD mainly capture porcine cadavers or physical phantoms under controlled conditions, whereas running standard SfM/MVS on raw clinical video fails because weak mucosal texture, specular reflections, fluids, bleeding, and abrupt lighting shifts break local-feature matching. Second, camera motion and tissue deformation are inherently confounded: endoscopic videos combine scope movement, coherent organ motion such as breathing, and local non-rigid deformation from instrument interaction. Geometry supervision alone does not constrain how tissue points move over time, causing models to hallucinate camera motion from deforming tissue even when the scope is stationary.

This paper tackles both obstacles simultaneously by scaling reliable clinical geometry supervision and explicitly structuring tissue motion. On the data side, a curation and annotation pipeline combines VLM screening, tracking-assisted SfM, and camera-conditioned dense reconstruction to build SCOPE-5K across gastrointestinal endoscopy and laparoscopy. On the modeling side, tissue motion is factorized into a shared rigid transform and a bounded local residual transform. **Core idea: jointly train a pretrained VGGT-$\Omega$ geometry backbone with geometric supervised fine-tuning on SCOPE-5K and Common-Residual Motion (CRM) trajectory supervision, disentangling camera ego-motion, coherent tissue movement, and local deformation in one forward pass to improve poses, depth, and dense 3D tissue tracking.**

## Method

### Overall Architecture
Given an uncalibrated monocular RGB endoscopic video $\mathcal{I}=(I_0,\dots,I_{T-1})$ with the first frame $t=0$ as the shared reference coordinate system, SCOPE-4D jointly predicts per-frame intrinsics $\mathbf{K}_t$, camera poses $C_t\in\mathrm{SE}(3)$, dense depth maps $D_t$, reference-frame pointmaps $P_t$, and dense 3D tissue trajectories $\widehat{X}_t$ in a single forward pass. Offline, the SCOPE-5K Curation & Geometry Annotation pipeline converts raw clinical monocular and surgical stereo recordings into multi-source geometric and tracking supervision. Online, a pretrained VGGT-$\Omega$ backbone extracts cross-view geometry features that feed camera and depth heads for 3D geometry, while four intermediate backbone layers are projected into a motion transformer and CRM heads to predict common twists, residual motion bases, and zero-residual anchor weights applied to the reference pointmap.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Clinical & Stereo Endoscopy Video"] --> B["SCOPE-5K Curation & Geometry Annotation<br/>VLM Screening -> MFT-SfM/SAV -> MapAnything + QC"]
    B -->|Geometry & Track Supervision| C["Geometry Supervised Fine-Tuning<br/>VGGT-Omega Backbone Cross-View Features"]
    D["Monocular RGB Video Input"] --> C
    C --> E["Camera & Depth Heads<br/>Intrinsics K, Poses C, Depth D, Pointmaps P"]
    C -->|4 Intermediate Layers| F["Common-Residual Motion (CRM)<br/>Motion Transformer -> Common Twist + Residual Bases + Anchor"]
    E -->|Reference Pointmap P0| G["Joint Geometry & Motion Prediction<br/>SE(3) Composition -> Dense 3D Tissue Tracks"]
    F --> G
```

### Key Designs

**1. SCOPE-5K Curation & Geometry Annotation: Scaling Reliable Supervision from Raw Clinical Video**

Routine clinical endoscopy recordings contain wall red-outs, bubbles, irrigation, motion blur, and pure rotations that break standard SfM/MVS pipelines. For monocular clinical video in EndoMapper-Real, Gemini 3.5 Flash acts as a VLM judge that segments each procedure and scores chapters along four independent axes: structural visibility (explicitly distinguishing lumen folds from specular highlights), translational camera travel, absence of obstructions, and sharpness/exposure. Frame-level filters then split clean segments into coherent 50-300-frame clips. Instead of brittle local keypoint matching on low-texture mucosa, the pipeline converts long-term MFT pixel tracks into pairwise correspondences for incremental SfM and cross-checks recovered trajectories against independent LoMa and SIFT+LightGlue reconstructions. Recovered poses and intrinsics then condition MapAnything to predict dense depth and point clouds via learned geometric priors, avoiding photometric MVS failure under reflections and varying illumination.

For calibrated stereo video in StereoMIS with robot-kinematics poses, Stereo Any Video (SAV) estimates rectified disparity and converts it to depth via $d=f_x b/\text{disparity}$. Every annotated clip undergoes strict hard-gate and soft-flag geometric quality control (including $\ge 90\%$ registered frames, $\ge 90\%$ largest point-cloud connected component, sparse-dense depth consistency, and cross-source pose residual bounds). From 93 EndoMapper-Real recordings, 2,379 clips pass QC (with only a 1.18% human-verified rejection rate), combining with existing datasets and two newly collected colonoscopy evaluation sets (SCOPE-colon-phantom and SCOPE-colon-real) into 4,910 clips (~579K frames).

**2. Geometry Supervised Fine-Tuning: Learning Feed-Forward Endoscopic 3D Priors**

General-domain geometry foundation models suffer noticeable domain shift on tubular lumens, close-range perspective distortion, and specular wet mucosa. SCOPE-4D initializes its image encoder and cross-view attention backbone from pretrained VGGT-$\Omega$ and performs geometry-only supervised fine-tuning ($\text{SCOPE-4D}_{\text{SFT}}$) on SCOPE-5K. Using the first frame as the reference coordinate system, dedicated camera and depth heads decode per-frame intrinsics, poses, and depth maps, which back-project into reference-frame dense pointmaps. Following the MapAnything supervision framework, scale-normalized robust penalties with a 5% trimmed mean on real images absorb pseudo-label edge noise and establish strong static endoscopic geometry priors.

**3. Common-Residual Motion (CRM): Disentangling Coherent Organ Motion from Local Tool Deformation**

In general 4D models such as SM4RT, Structure-of-Motion (SoM) mixes shared motion bases with point-dependent weights. In endoscopy, breathing or peristalsis moves an entire tissue surface coherently while instrument contact induces localized deformation: a single mixture either leaks local deformation into surrounding tissue or suppresses coherent motion when trying to keep unperturbed regions steady. CRM factorizes each reference pixel $x$'s 3D motion into a point-dependent local residual transform $T_r(x,t)$ composed with a frame-wide common rigid transform $T_c(t)$. Parameterizing transforms via 6D $\mathfrak{se}(3)$ twists $\xi=(v,\omega)$ and the exponential map, the model predicts one common twist $\xi_c(t)$ and $K-1$ residual bases $\{\Delta\xi_k(t)\}_{k=1}^{K-1}$ per frame ($K=10$), while fixing the 0-th basis as a zero-residual anchor $\Delta\xi_0(t)\equiv 0$. Time-invariant softmax weights $q_k(x)$ over the reference frame combine the residual bases:

$$\widehat{X}(x,t)=T_c(t)T_r(x,t)X(x,0),\qquad T_c(t)=\operatorname{Exp}(\xi_c(t)),\quad T_r(x,t)=\operatorname{Exp}\!\Bigl(\sum_{k=1}^{K-1}q_k(x)\Delta\xi_k(t)\Bigr)$$

This composition yields a provable residual displacement bound for any reference point $p=X(x,0)$: $\|\widehat{X}(x,t)-T_c(t)p\|_2\le (1-q_0(x))B(p,t)$, where $B(p,t)$ depends only on the residual bases and $p$. Pushing the anchor weight $q_0(x)\to 1$ suppresses spurious local deformation while letting the point move smoothly with the shared rigid transform $T_c(t)p$, unlike a zero mixed twist in SoM that freezes all motion.

**4. Joint Geometry & Motion Prediction: Back-Propagating Motion Structure into Shared Features**

If tissue tracking is decoupled from geometry estimation, motion cues cannot resolve camera-deformation ambiguity. SCOPE-4D taps four intermediate backbone layers (layers 4, 11, 17, and 23) and linearly projects their 2,048-D features to 1,536-D for a motion transformer initialized from SM4RT, which decodes per-frame common twists, residual twists, and reference-frame assignment logits. Subtracting first-frame twists enforces identity transforms at $t=0$. Tissue tracks are defined in the first-camera reference frame, explicitly separated from camera poses $C_t$. During joint training, motion losses back-propagate through the shared image encoder and attention backbone (while geometry heads remain frozen), shaping shared representations to separate rigid camera motion from non-rigid tissue displacement and suppressing spurious camera drift on stationary-camera clips.

### Loss & Training
The full objective combines geometry and tracking supervision: $\mathcal{L}=\mathcal{L}_{\mathrm{geo}}+\lambda_{\mathrm{tr}}\mathcal{L}_{\mathrm{tr}}+\lambda_c\mathcal{L}_c+\lambda_q\mathcal{L}_q$, with $\lambda_{\mathrm{tr}}=2000$, $\lambda_c=1$, $\lambda_q=0.5$, scaled by $2/T$ for $T$ input views:
- **Geometry loss ($\mathcal{L}_{\mathrm{geo}}=\mathcal{L}_{\mathrm{pts}}+\mathcal{L}_{\mathrm{cam}}+\mathcal{L}_{\mathrm{depth}}$)**: Mirrors MapAnything with confidence-weighted log-compressed pointmap losses in both reference and local frames, translation/quaternion/ray camera losses, and log-depth loss, applying a 5% trimmed mean on real images.
- **Tracking and CRM losses**: Tracking labels combine synthetic Sano trajectories (rendered optical flow + depth) and StereoMIS 3D trajectories (MFT correspondences lifted with stereo depth and kinematics poses, excluding occlusions and tools). A robust $\mathrm{SE}(3)$ fit to inlier tracks yields the common-motion target $T_c^\star(t)$, and per-point 90th-percentile residuals $r_i$ above a noise floor $\epsilon$ (0.03 mm for Sano, 1.32 mm for StereoMIS) partition larger- and smaller-residual groups and define smooth anchor targets $q_{0,i}^\star = 1 - r_i'/(r_i'+2\epsilon)$. The displacement loss $\mathcal{L}_{\mathrm{tr}}$ weights smaller-residual points by $2.5\times$ to curb background drift; $\mathcal{L}_c$ aligns predicted and fitted $T_c(t)X_i(0)$; $\mathcal{L}_q$ applies binary KL divergence between $q_0(x_i)$ and $q_{0,i}^\star$.
- **Optimization**: Both $\text{SCOPE-4D}_{\text{SFT}}$ and full SCOPE-4D are initialized from VGGT-$\Omega$ and trained for 29,000 AdamW steps on 8 B200 GPUs (24 images/GPU/step at 512 nominal resolution, 2-24 views per sample; ordered 64-frame temporal spans on Sano/StereoMIS; learning rates $10^{-5}$ for the backbone and $2\times 10^{-5}$ for the motion branch).

## Key Experimental Results

### Main Results
Evaluations span 7 in-domain (ID) datasets, 2 zero-shot out-of-domain (OOD) benchmarks (laparoscopic Hamlyn and the newly collected EM-tracked SCOPE-colon-phantom), 2 3D tracking benchmarks (Sano and StereoMIS), long-sequence RealSynCol reconstruction, and a blinded clinical expert study against 8 general 3D/4D models and 4 endoscopy-specific baselines.

| Method | ID Pose AUC@5°↑ | ID Pose AUC@30°↑ | ID Depth AbsRel↓ | ID Depth $\delta_{1.25}$↑ | Hamlyn(OOD) ATE↓ | Hamlyn(OOD) Depth $\delta_{1.25}$↑ | Phantom(OOD) ATE↓ | Phantom(OOD) ARE*↓ |
|--------|-----------------|------------------|------------------|--------------------------|------------------|-----------------------------------|-------------------|--------------------|
| VGGT-$\Omega$ (Pretrained) | 7.81 | 48.07 | 0.093 | 91.07 | 4.496 | 80.82 | 8.54 | 8.22 |
| 4RC (General 4D) | 6.12 | 41.85 | 0.138 | 79.71 | 3.639 | 84.26 | 13.98 | 9.13 |
| SM4RT (General 4D) | 4.86 | 38.72 | 0.147 | 77.78 | 3.517 | 83.94 | 14.46 | 9.17 |
| Endo3R (Endoscopy) | 0.26 | 11.14 | 0.185 | 70.06 | 20.982 | 62.77 | 16.42 | 16.13 |
| Endo-FASt3R (Endoscopy) | 4.13 | 35.02 | 0.230 | 60.39 | 9.152 | 64.75 | 8.70 | 9.22 |
| $\text{SCOPE-4D}_{\text{SFT}}$ (Geometry Only) | 29.44 | 67.33 | 0.042 | 98.52 | **2.927** | 83.77 | 8.41 | 7.37 |
| **SCOPE-4D (Full Model)** | **29.86** | **67.41** | **0.040** | **98.68** | 2.976 | **85.23** | **8.29** | **7.21** |
| Gain vs. Best Competing | +282.2% | +40.2% | +56.8% | +8.4% | +16.8% | +1.2% | +2.9% | +12.3% |

On 3D tissue tracking and joint geometry (Table 2), SCOPE-4D cuts StereoMIS tracking EPE to 5.022 (+19.8% over 4RC's 6.266) and raises APD to 53.08 (+19.9%), while reducing camera ATE by 59.4% (0.010 vs. 0.025) and depth AbsRel by 53.3% (0.050 vs. 0.107); on synthetic Sano it reaches 96.11 APD and 99.75% $\delta_{1.25}$. For long-sequence chunked Sim(3) reconstruction on RealSynCol without loop closure, SCOPE-4D lowers ATE to 71.17 (+8.6% over Endo3R's 77.87) and RTE by 25.9%. In the blinded user study across 10 SCOPE-colon-real clips ranked by 6 clinical and biomedical experts (1 best, 4 worst), SCOPE-4D achieves the top mean rank in camera (1.33), point cloud (1.32), and depth (1.32), ranking first in 70% of evaluations per dimension and beating VGGT-$\Omega$ (1.93/1.95/1.98) in 75.0%-76.7% of paired comparisons.

### Ablation Study
The table below summarizes the StereoMIS motion-representation ablation (8,000 steps) and the SCOPE-5K data-composition ablation (geometry-only SFT):

| Ablation Axis | Config | Metric 1 | Metric 2 | Metric 3 | Note |
|---------------|--------|----------|----------|----------|------|
| Motion Design (StereoMIS) | SoM (baseline) | EPE 5.94↓ | APD 46.58↑ | Pose AUC@5° 5.67↑ | No anchor; local deformation leaks |
| Motion Design (StereoMIS) | + Zero-Motion Anchor | EPE 5.30↓ | APD 50.11↑ | Pose AUC@5° 6.09↑ | Anchor + assignment supervision cuts error |
| Motion Design (StereoMIS) | **Full CRM** | **EPE 5.27↓** | **APD 52.63↑** | **Pose AUC@5° 6.96↑** | +13.0% APD and +22.8% AUC@5° over SoM |
| Data Source (OOD) | Pretrained VGGT-$\Omega$ | Hamlyn AbsRel 0.135↓ | Hamlyn $\delta_{1.25}$ 80.82↑ | Phantom ARE* 8.22↓ | No endoscopic fine-tuning |
| Data Source (OOD) | 5 Existing Sources | Hamlyn AbsRel 0.143↓ | Hamlyn $\delta_{1.25}$ 80.93↑ | Phantom ARE* 7.12↓ | OOD Hamlyn depth degrades without clinical data |
| Data Source (OOD) | + StereoMIS | Hamlyn AbsRel 0.142↓ | Hamlyn $\delta_{1.25}$ 81.40↑ | Phantom ARE* **6.83↓** | Real stereo laparoscopy improves phantom direction |
| Data Source (OOD) | + EndoMapper-Real | Hamlyn AbsRel **0.128↓** | Hamlyn $\delta_{1.25}$ 83.04↑ | Phantom ARE* 7.37↓ | Real monocular GI data strongly lifts OOD depth |
| Data Source (OOD) | **Full SCOPE-5K** | Hamlyn AbsRel 0.129↓ | Hamlyn $\delta_{1.25}$ **83.77↑** | Phantom ARE* 7.37↓ | Complementary gains yield best overall depth |

### Key Findings
- **Real clinical supervision unlocks OOD generalization**: Fine-tuning solely on the five pre-annotated datasets boosts ID accuracy but worsens Hamlyn OOD AbsRel from 0.135 to 0.143; adding pipeline-annotated EndoMapper-Real and StereoMIS clips lifts Hamlyn $\delta_{1.25}$ to 83.77%.
- **CRM improves both tracking and camera-geometry disentanglement**: Upgrading SoM to full CRM on StereoMIS boosts tracking APD by 13.0% (and fine-grained APD@1mm from 11.22% to 19.02%) while raising pose AUC@5° by 22.8%. Full SCOPE-4D also outperforms $\text{SCOPE-4D}_{\text{SFT}}$ on Hamlyn OOD depth $\delta_{1.25}$ (85.23 vs. 83.77) and stationary-camera stability.
- **Minor synthetic EPE trade-off on Sano**: SCOPE-4D's Sano EPE (0.442) is slightly higher than SM4RT (0.411), yet it leads clearly on APD (96.11 vs. 95.64), camera ATE (0.001 vs. 0.007), and depth AbsRel (0.033 vs. 0.182), reflecting better overall geometric consistency across multi-source training.

## Highlights & Insights
- **Weak-texture-resilient clinical annotation pipeline**: Combining a geometry-aware VLM prompt (explicitly instructing the judge to ignore moving specular highlights and score lumen folds plus translational parallax), MFT dense tracking for SfM, cross-matcher verification, and MapAnything dense prior completion turns raw clinical video into large-scale supervision. This recipe transfers directly to underwater or industrial pipe inspection.
- **Physical clarity of a zero-residual anchor in residual space**: The key insight of CRM is placing the zero anchor inside the *residual* transform rather than total point motion. Left-multiplying by $T_c(t)$ yields a clean theoretical bound $(1-q_0(x))B(p,t)$ that suppresses spurious local drift without freezing global breathing/peristalsis motion, generalizing naturally to any scene with coherent background motion and local non-rigid deformation.
- **Backbone-sharing with frozen geometry heads**: Allowing motion losses to update the shared encoder and attention backbone while keeping geometry heads fixed injects deformation awareness into visual features without overfitting the 7-source geometry decoders to the 2 tracking datasets.

## Limitations & Future Work
- **Small clinical user-study sample**: As candidly noted in Appendix D.3, the blinded evaluation covers 6 experts and 10 clinical clips, and post-hoc exact sign tests do not reach $p<0.05$ after Holm correction, so the findings reflect sample-specific visual preference rather than population-level clinical proof.
- **Lack of real GI dynamic tracking ground truth**: 3D tracking supervision currently relies on synthetic Sano and laparoscopic StereoMIS, while clinical GI clips (EndoMapper-Real) only provide geometry supervision; handling severe real-world peristalsis remains under-constrained.
- **Chunked post-processing for long sequences**: Single-pass inference is bounded by the 2-24-view training window, so long colon reconstructions still depend on VGGT-Long-style overlapping chunks and sequential Sim(3) alignment without loop closure. Integrating streaming memory or online global alignment is a promising next step.

## Related Work & Insights
- **vs SM4RT / 4RC (General 4D foundation models)**: SM4RT mixes shared motion bases (SoM) with fixed weights, struggling to separate coherent organ motion from localized tool deformation; SCOPE-4D's common-residual factorization and endoscopic SFT yield substantially better pose stability and tissue tracking.
- **vs Endo3R / Endo-FASt3R / EndoDAC (Endoscopy-specific models)**: Prior feed-forward endoscopic methods are limited by small-scale supervision or photometric ambiguity and lack dense 3D tissue tracking; SCOPE-4D's SCOPE-5K supervision and unified 4D head deliver large margins on both ID and OOD benchmarks.
- **vs EndoNeRF / EndoGaussian (Per-sequence optimization)**: Neural-field and Gaussian-splatting methods reconstruct deformable surgery scenes well but require slow per-video optimization and external pose/depth guidance; SCOPE-4D predicts cameras, depth, and 3D tracks in one forward pass, supporting both real-time navigation and high-quality initialization for fine-grained rendering.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Effectively combines VLM-assisted cross-verified clinical geometry curation with Common-Residual Motion (CRM) to solve both data scarcity and camera-deformation ambiguity in endoscopy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7 ID datasets, multiple zero-shot OOD benchmarks, EM-tracked phantom, long-sequence stitching, and a blinded clinical expert study, backed by detailed ablations and appendices.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous residual bound proof, transparent QC thresholds and failure modes, and thorough reproducibility documentation.
- Value: ⭐⭐⭐⭐⭐ Both the SCOPE-5K curation blueprint and the CRM motion representation offer high practical and methodological value for surgical robotics, endoscopic navigation, and general non-rigid 4D vision.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Scalable Diffusion Transformer for Conditional 4D fMRI Synthesis](../../NeurIPS2025/medical_imaging/scalable_diffusion_transformer_for_conditional_4d_fmri_synthesis.md)
- [\[ICLR 2026\] CRONOS: Continuous time reconstruction for 4D medical longitudinal series](../../ICLR2026/medical_imaging/cronos_continuous_time_reconstruction_for_4d_medical_longitudinal_series.md)
- [\[NeurIPS 2026\] BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics](../../NeurIPS2026/medical_imaging/brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm.md)
- [\[ICLR 2026\] CardioComposer: Leveraging Differentiable Geometry for Compositional Control of Anatomical Diffusion Models](../../ICLR2026/medical_imaging/cardiocomposer_leveraging_differentiable_geometry_for_compositional_control_of_a.md)
- [\[AAAI 2026\] PINGS-X: Physics-Informed Normalized Gaussian Splatting with Axes Alignment for Efficient Super-Resolution of 4D Flow MRI](../../AAAI2026/medical_imaging/pings-x_physics-informed_normalized_gaussian_splatting_with_axes_alignment_for_e.md)

</div>

<!-- RELATED:END -->
