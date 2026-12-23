---
title: >-
  [Paper Note] The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Video Generation][4D Hand Reconstruction] ViDiHand leverages pretrained video diffusion representations adapted via hand-overlay rendering to achieve detector-free, infiller-free 4D bimanual hand motion reconstruction under severe occlusion.
tags:
  - NeurIPS 2026
  - Video Generation
  - Hand Pose Estimation
  - Video Diffusion Models
  - 4D Reconstruction
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru/) for clean math rendering, diagrams, and cross-venue search.

# The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction

**Conference**: NeurIPS 2026  
**arXiv**: [2606.30308](https://arxiv.org/abs/2606.30308)  
**OpenReview**: [https://openreview.net/forum?id=rbIH0DXMsW](https://openreview.net/forum?id=rbIH0DXMsW)  
**Area**: Video Generation  
**Keywords**: 4D Hand Reconstruction, Video Diffusion Models, Two-Hand Pose Estimation, Hand-Object Interaction, Geometric Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru/](https://en.papernotes.org/NeurIPS2026/video_generation/the_surprising_effectiveness_of_video_diffusion_models_for_hand_motion_reconstru/)  

## TL;DR
ViDiHand adapts a pretrained video diffusion model through hand-overlay rendering, then decodes metric-scale two-hand motion from full egocentric frames without a detector, motion infiller, or test-time optimization.

## Background & Motivation
Egocentric video offers a scalable source of hand trajectories for imitation learning. In practice, hands repeatedly disappear behind the objects they manipulate or move to the edge of a wide-angle frame, where perspective distortion and motion blur make recovery harder.

Image-based systems such as HaMeR and WiLoR cannot reconstruct a hand when their upstream detector misses it. Video methods add cross-frame attention to image features, as in OmniHands, or use motion priors learned from hand trajectories. The former must learn interaction cues from limited hand-pose labels; the latter can model plausible motion but lacks direct evidence about the surrounding scene.

The authors ask whether features learned to synthesize coherent video already carry useful cues about motion and occlusion. **Core idea: teach the conditioning branch to render hand overlays, then recover whole-hand articulation and image-space joint anchors from its features and combine them with a geometric translation solve.**

## Method

### Overall Architecture
ViDiHand estimates metric-scale two-hand motion in the camera frame from an 81-frame clip without first detecting or cropping the hands. Hand-overlay rendering is used only to adapt VACE; reconstruction reads a single diffusion feature slice from the adapted backbone rather than consuming the rendered overlay video. After ray-space encoding, a 37M-parameter dual-branch decoder exchanges whole-hand pose and local evidence, and the mixed-projection head places the MANO hand model in the camera frame.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["Hand-Overlay Rendering<br/>Skeleton → mesh"] -. Adaptation only .-> B["Diffusion Feature Extraction<br/>Layer 15, τ≈0.7"]
    A["81 full video frames"] --> B
    B --> D["Ray-Space Encoding<br/>Projected features and positional codes"]
    K["Camera intrinsics"] --> D
    D --> E["Dual-Branch Decoding and Fusion<br/>Whole-hand tokens ↔ joint heatmaps"]
    E --> F["Mixed-Projection Head<br/>Regress depth, solve in-plane shift"]
    K --> F
    F --> G["Per-frame two-hand MANO<br/>Camera-frame joints and meshes"]
```

### Key Designs

**1. Hand-Overlay Rendering and Diffusion Feature Extraction: adapting video features for hand recovery**

The authors freeze Wan2.1-VACE's 1.3B-parameter base DiT and train only its VACE conditioning branch. A flow-matching objective reconstructs the input clip with translucent hand overlays, including when an object completely hides a hand. The target therefore cannot be recovered from the visible pixels of that frame alone. Stage 1a renders EgoDex's 3D joint labels as 2D skeletons without MANO labels; stage 1b switches to MANO mesh overlays from ARCTIC and HOT3D. Freezing the base DiT is meant to preserve its prior, not proof that the model maintains an explicit 3D state.

The reference video conditions every denoising step. The authors read block 15 of 30 at normalized denoising progress $\tau_k\approx0.7$ (step 34 of a 50-step sampling schedule), yielding 1536-channel spatial features at 21 latent frames. Here $\tau$ goes from pure noise to fully denoised and denotes progress, not the fraction of noise removed. Decoder training uses this cached slice without backpropagating into the diffusion backbone. Tables 2–3 support the choice on ARCTIC, not its optimality for every camera or metric.

**2. Ray-Space Encoding: giving spatial tokens a camera reference**

Each spatial token's grid position is mapped to an image pixel center, then to horizontal and vertical ray angles under pinhole intrinsics. Sines and cosines at 8 bands per angle give a 32-dimensional vector. A zero-output-initialized MLP lifts it to width 512; the linearly projected and layer-normalized diffusion features receive this code plus learned spatial and temporal codes. The same grid location can thus carry different codes for different fields of view. HOT3D fisheye frames are undistorted to a linear pinhole model first; the encoding itself does not correct lens distortion.

**3. Dual-Branch Decoding and Fusion: reading whole-hand pose and pixel anchors separately**

For each latent frame, two queries fixed to left and right slots read the spatial grid through four Transformer decoder layers, each summarizing evidence for a whole hand. In parallel a $1\times1$ convolution produces 21 joint heatmaps per hand. A spatial softmax gives weights used both to take the soft expectation of grid coordinates (the initial 2D anchor) and to pool local visual descriptors. Fixed slot identities remove the need for a handedness classifier.

One bidirectional cross-attention layer sends local image evidence to the hand tokens and whole-hand pose context to the joint descriptors. An offset MLP then refines the initial anchors. Decoding upsamples from 21 latent frames to 81 video frames, with learned temporal refinement in the regression path rather than a separate trajectory infiller after reconstruction.

**4. Mixed-Projection Head: learning depth and solving in-plane shift from 2D anchors**

The regression head predicts MANO orientation, pose, shape, and log-depth, with a separate branch for on-screen presence. Let $z_j=\hat Z_j+\exp(\hat\zeta)$ be joint depth and $\hat u_j$ the refined horizontal anchor converted back to pixels. With intrinsics, root-relative MANO joints, and predicted depth fixed, pinhole projection is linear in each of $t^x$ and $t^y$. The horizontal weighted least-squares fit is:

$$
\hat t^x=\frac{\sum_j M_j^{\mathrm{dir}} a_j (\hat u_j-c_x-a_j\hat X_j)}{\sum_j M_j^{\mathrm{dir}}a_j^2},\qquad a_j=\frac{f_x}{z_j}.
$$

The vertical fit is analogous. The training validity mask uses whether the ground-truth anchor is representable by the heatmap; inference uses only predicted anchors, retaining on-screen joints with $z_j>0.05\,\mathrm{m}$. A nonzero denominator gives a unique least-squares solution for that axis. This conditional result neither guarantees correct depth nor resolves monocular scale ambiguity. On valid regions with a fixed mask, gradients flow through the solve to the depth, MANO, and heatmap branches. Adding translation to the root-relative joints and mesh gives camera-frame outputs.

### Loss & Training

- **MANO**: an $\mathrm{SO}(3)$ geodesic loss on global orientation and the 15 finger-joint rotations (0.2 each), and mean squared error on shape coefficients (0.1).
- **Camera and image**: squared error on assembled translation (3.0) and $\ell_1$ on camera-frame 3D joints (2.0); separate $\ell_1$ terms supervise MANO reprojections and heatmap anchors in normalized image coordinates (1.0 and 2.0).
- **Presence and time**: binary cross-entropy for on-screen presence over all slots, including empty ones (0.5); $\ell_1$ on second differences of translation over valid triples (0.3), and a stop-gradient, per-slot clip mean for shape consistency (0.05). The two temporal losses are used only in training.

## Key Experimental Results

### Main Results
Table 1 compares methods on the same 81-frame segments. ARCTIC and HOT3D are in-distribution tests; because the official HOT3D test set lacks MANO ground truth, 5% of validation sequences are randomly held out for testing. HOI4D is held out from explicit supervised training for all compared methods, but the diffusion backbone's pretraining corpus cannot be audited.

Evaluation excludes fully off-screen ground-truth hands and matches by handedness and projected-box IoU above 0.1. FAcc requires every on-screen hand to be matched with no extra predictions, over frames containing at least one ground-truth hand. The `-p` metrics average errors over all on-screen ground-truth hands: actual errors for matches and sample-dependent errors against a canonical MANO at the camera origin for misses, not a fixed penalty. These scores combine coverage and geometric accuracy; Appendix C separately compares jointly detected hands. MPJPE measures mean joint error after wrist alignment, and PA-MPJPE also applies similarity alignment on matches; missed hands use the unaligned canonical pose penalty (no Procrustes alignment). EPE measures projected joint error, GO global orientation error, and CT camera-frame translation error. Jitter is the magnitude of the predicted joint second difference on continuously matched runs of at least three frames, with no miss penalty or reference to ground-truth acceleration.

| Dataset | Method | Frame Acc. FAcc ↑ | Recall ↑ | MPJPE-p (mm) ↓ | PA-MPJPE-p (mm) ↓ | EPE-p (px) ↓ | GO-p (°) ↓ | CT-p (m) ↓ | Jitter (mm/frame²) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ARCTIC** | InterWild | 0.878 | 0.943 | 30.817 | 15.952 | 53.888 | 25.386 | 0.097 | 46.577 |
| | HaMeR | 0.875 | 0.943 | 29.197 | 14.596 | 65.289 | 24.907 | 0.095 | 18.279 |
| | Hamba | 0.833 | 0.912 | 31.233 | 17.168 | 87.047 | 27.822 | 0.110 | 15.357 |
| | WildHands | 0.879 | 0.946 | 25.704 | 13.941 | 50.517 | 22.320 | 0.058 | 12.972 |
| | OmniHands | 0.866 | 0.949 | 29.674 | 14.203 | 51.505 | 24.580 | 0.087 | 45.312 |
| | WiLoR | 0.919 | 0.951 | 22.012 | 11.873 | 71.527 | 17.358 | 0.075 | 24.091 |
| | Dyn-HaMR | 0.842 | 0.918 | 27.904 | 17.017 | 85.723 | 25.951 | 0.121 | 12.840 |
| | HaWoR | 0.700 | 0.817 | 45.357 | 26.375 | 158.062 | 43.325 | 0.149 | 19.789 |
| | **ViDiHand (Ours)** | **0.997** | **0.999** | **21.668** | **9.821** | **12.407** | **14.642** | **0.047** | **3.183** |
| **HOT3D** | InterWild | 0.669 | 0.881 | 77.168 | 24.811 | 71.482 | 58.501 | 0.213 | 101.164 |
| | HaMeR | 0.692 | 0.904 | 68.314 | 21.455 | 59.077 | 49.636 | 0.102 | 23.632 |
| | Hamba | 0.632 | 0.828 | 71.732 | 29.620 | 107.625 | 56.525 | 0.128 | 18.507 |
| | WildHands | 0.655 | 0.863 | 52.791 | 28.946 | 111.438 | 53.933 | 0.157 | 22.885 |
| | OmniHands | 0.649 | 0.895 | 63.281 | 22.682 | 68.437 | 49.120 | 0.133 | 69.510 |
| | WiLoR | 0.827 | 0.897 | 30.966 | 19.980 | 72.978 | 25.746 | 0.098 | 17.976 |
| | Dyn-HaMR | 0.614 | 0.811 | 74.214 | 38.201 | 171.617 | 43.851 | 0.571 | 44.942 |
| | HaWoR | 0.348 | 0.499 | 71.396 | 66.031 | 327.294 | 79.350 | 0.262 | 23.872 |
| | **ViDiHand (Ours)** | **0.948** | **0.974** | **21.514** | **11.383** | **14.953** | **15.829** | **0.040** | **3.741** |
| **HOI4D** | InterWild | 0.731 | 0.922 | 53.072 | 22.909 | 80.549 | 41.743 | 0.228 | 98.866 |
| | HaMeR | 0.731 | 0.923 | 44.481 | 21.580 | 79.494 | 33.557 | 0.187 | 20.068 |
| | Hamba | 0.710 | 0.885 | 47.161 | 25.924 | 115.793 | 37.390 | 0.204 | 21.556 |
| | WildHands | 0.730 | 0.924 | 45.623 | 23.601 | 82.246 | 45.654 | 0.159 | 18.615 |
| | OmniHands | 0.655 | 0.937 | 44.255 | 18.689 | 70.662 | 34.392 | **0.108** | 24.212 |
| | WiLoR | 0.962 | 0.966 | 33.710 | 14.903 | 41.579 | 25.527 | 0.115 | 17.449 |
| | Dyn-HaMR | 0.750 | 0.863 | 45.097 | 29.259 | 144.643 | 40.176 | 0.258 | 17.947 |
| | HaWoR | 0.869 | 0.864 | 47.329 | 28.851 | 135.748 | 43.091 | 0.139 | 28.376 |
| | **ViDiHand (Ours)** | **0.984** | **0.991** | **30.090** | **13.960** | **24.460** | **23.420** | 0.117 | **4.010** |

### Ablation Study
Tables 4–5 below use ARCTIC-only decoder training and the ARCTIC test split, not the main comparison's mixed training. For decoder ablations, the feature slice is fixed; the restriction on decoder training does not remove HOT3D from backbone adaptation.

| Category | Variant | FAcc ↑ | MPJPE-p (mm) ↓ | EPE-p (px) ↓ | Jitter (mm/frame²) ↓ | Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Backbone Adaptation** | Randomly initialized | 0.9795 | 36.39 | 32.94 | 14.68 | Higher errors than the pretrained variants |
| | DINOv3-H+ (840M image backbone) | 0.9852 | 24.46 | 18.93 | 14.14 | More jitter in this comparison |
| | Pretrained T2V DiT (unadapted) | 0.9932 | 21.64 | 15.15 | **3.14** | Lowest backbone jitter, higher EPE-p than after adaptation |
| | Pretrained VACE (unadapted) | 0.9846 | 22.67 | 16.60 | 3.47 | VACE baseline before overlay training |
| | Mesh overlay only (Stage 1b only) | 0.9965 | 21.23 | 12.75 | 3.20 | Mesh supervision without EgoDex initialization |
| | **Joint+Mesh overlay (Full Stage 1a+1b)** | **0.9979** | **20.59** | **11.93** | 3.42 | Best detection and pose errors, not best jitter |
| **Decoder Architecture** | w/o ray-space PE | 0.9829 | 21.52 | 12.36 | **2.84** | Lower FAcc, slightly higher EPE-p |
| | w/o Joint-Heatmap Branch | 0.9819 | 22.20 | 14.91 | 3.41 | Direct coordinate regression raises EPE-p by 2.98 px |
| | w/o Hand–Joint Fusion | 0.9809 | 20.64 | 13.82 | 3.01 | Removing fusion raises EPE-p |
| | w/o Mixed-Projection solve | 0.9767 | **20.26** | 16.26 | 2.86 | EPE-p rises 4.33 px, but MPJPE-p and jitter fall |
| | **Full Decoder** | **0.9979** | 20.59 | **11.93** | 3.42 | Chosen for detection and 2D placement |

### Key Findings
- **Detection and pose accuracy**: ARCTIC FAcc rises from WiLoR's 0.919 to 0.997 (frame-error rate from 8.1% to 0.3%, about $27\times$ lower using the rounded values). ARCTIC EPE-p falls from WildHands' 50.517 to 12.407 px; HOT3D MPJPE-p falls from WiLoR's 30.966 to 21.514 mm. This supports effective reconstruction under occlusion, not proof of an explicit internal 3D representation.
- **Smoothness and transfer**: ARCTIC jitter is 3.183 versus Dyn-HaMR's 12.840 mm/frame², without a separate inference-time infiller or optimizer. On held-out HOI4D, CT-p is 0.117 m, worse than OmniHands' 0.108 m despite better pose scores.
- **Ablation trade-offs**: without the mixed-projection solve, EPE-p rises from 11.93 to 16.26 px, yet MPJPE-p falls from 20.59 to 20.26 mm and jitter from 3.42 to 2.86 mm/frame². The full design is not best on every metric. The image and video backbones differ beyond pretraining modality; Appendix F also finds that removing the acceleration loss raises jitter from 3.42 to 3.88 mm/frame². Appendix E.5's 0.35 mm MPJPE-p is a fit on one training clip, not a generalization result.

## Highlights & Insights
- **Video generative features as a source for 4D perception**: the held-out and jointly detected-hand comparisons complement coverage-aware scores and separate some of the benefits of finding a hand from those of estimating its pose.
- **Hand overlays as an adaptation target**: skeleton overlays exploit joint-only labels while mesh overlays align the target with the downstream hand model; the design need not update the base DiT.
- **Geometry helps most where it is applied**: mixed projection couples heatmap anchors to image-plane placement. The ablation shows why better reprojection should not be read as uniformly better 3D articulation or smoothness.

## Limitations & Future Work
- **Inference throughput**: the paper reports 5.5 fps on 4 A100 GPUs, suited to offline annotation rather than real-time use. Distillation and fewer-step or autoregressive generators are suggested directions.
- **Pose supervision**: EgoDex is joint-labeled, not unlabeled; stage 1b and decoder training still use MANO-annotated videos. Weaker supervision or other camera viewpoints are directions, not established results.
- **Task scope**: the method reconstructs hands in the camera frame, not whole-body motion. Extending to whole-body recovery remains future work.

## Related Work & Insights
- **vs WiLoR**: a per-image detector and reconstructor; ARCTIC frame errors drop from 8.1% to 0.3%, and jitter from 24.091 to 3.183 mm/frame².
- **vs OmniHands**: uses cross-frame attention on image features. On HOI4D, ViDiHand improves pose and jitter but does not beat OmniHands on camera translation error.
- **vs Dyn-HaMR & HaWoR**: Dyn-HaMR uses SLAM-guided test-time optimization; HaWoR pairs egocentric SLAM with a feed-forward motion infiller. ViDiHand uses neither at reconstruction time.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of video diffusion models into 4D hand reconstruction with hand-overlay adaptation and analytical mixed-projection solving]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Exhaustive evaluation across three diverse benchmarks under a strict coverage-aware protocol, accompanied by comprehensive architectural and feature ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical derivations, exceptionally clear motivation, and coherent structural narrative throughout]
- Value: ⭐⭐⭐⭐⭐ [Provides a powerful foundation for automated high-quality 4D hand demonstration extraction from wild egocentric video for embodied AI]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show](the_invisible_hand_of_physics_when_video_diffusion_models_know_more_than_they_sh.md)
- [\[NeurIPS 2026\] Holo4D: Holistic 4D Reconstruction as Geometric Control for Video Diffusion](https://en.papernotes.org/NeurIPS2026/video_generation/holo4d_holistic_4d_reconstruction_as_geometric_control_for_video_diffusion/)
- [\[ICCV 2025\] LeanVAE: An Ultra-Efficient Reconstruction VAE for Video Diffusion Models](../../ICCV2025/video_generation/leanvae_an_ultra-efficient_reconstruction_vae_for_video_diffusion_models.md)
- [\[NeurIPS 2026\] Q-ARVD: Quantizing Autoregressive Video Diffusion Models](https://en.papernotes.org/NeurIPS2026/video_generation/q-arvd_quantizing_autoregressive_video_diffusion_models/)
- [\[ICLR 2026\] MoAlign: Motion-Centric Representation Alignment for Video Diffusion Models](../../ICLR2026/video_generation/moalign_motion-centric_representation_alignment_for_video_diffusion_models.md)

</div>

<!-- RELATED:END -->
