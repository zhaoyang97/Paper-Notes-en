---
title: >-
  [Paper Note] MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Robotics][3D Point Trajectory Forecasting] Language-conditioned 3D point motion prediction in world coordinates with MolmoMotion-1M and PointMotionBench.
tags:
  - NeurIPS 2026
  - Time Series
  - 3D Point Trajectory Forecasting
  - Robot Manipulation
  - Video Generation
date: 2026-10-30
content_hash: de12177b4b385c81
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/) for clean math rendering, diagrams, and cross-venue search.

# MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction

**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/](https://en.papernotes.org/NeurIPS2026/robotics/molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction/)  

> English edition: normalized terminology via glossary, verified, and quality audited.

**Conference**: NeurIPS 2026  
**arXiv**: [2606.18558](https://arxiv.org/abs/2606.18558)  
**Code**: [https://github.com/allenai/molmo-motion](https://github.com/allenai/molmo-motion)  
**Area**: Robotics  
**Keywords**: 3D Point Trajectory Forecasting, Language-Guided Motion Prediction, Embodied AI Planning, Controllable Video Generation, World Coordinate Trajectory

## TL;DR
MolmoMotion learns to forecast object-point trajectories in metric 3D from automatically annotated videos and language instructions, leading on most PointMotionBench metrics and showing transfer to post-grasp manipulation in simulation and to video generation.

## Background & Motivation
Pixel-space forecasts describe appearance but do not directly expose metric motion. Parametric models provide explicit geometry but are typically tied to categories such as hands or rigid objects. Image-plane tracks do not require a category template, but mix object motion with camera motion.

A few surface points can represent how an object moves without specifying its full geometry. Expressing them in a fixed reference frame keeps subsequent camera motion out of the target definition. The action description narrows the plausible futures, but need not specify a unique path.

**Core idea: learn language-conditioned 3D point forecasting from automatically annotated videos, then compare autoregressive and flow-matching decoders on PointMotionBench.** The paper reports roughly 1.16 million input videos for annotation; this is not a verified count of retained pretraining segments. Section 3.1 and Appendix B, Table 3 use different corpus/count descriptions.

## Method

### Overall Architecture
Given past RGB, an action instruction, and object correspondences at reference time $t_0$ (2D pixels and initial 3D positions), MolmoMotion forecasts where those points will be over the next $T$ steps. Molmo2 provides query-point conditioning; the 3D positions use anchor-relative encoding. Autoregressive decoding and flow-matching decoding are separately trained variants, not branches selected by a gate at inference. Both return positions in a fixed world frame defined by the camera at $t_0$. A separate 3D pseudo-track annotation pipeline provides future targets for training; inference does not require future video.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["Video with action description"] --> L["3D pseudo-track annotation"]
    I["Past RGB, instruction, 2D queries"] --> C["Query-point conditioning"]
    P["Initial 3D query points"] --> A["Anchor-relative encoding"]
    C --> R["Autoregressive decoding"]
    A --> R
    C --> F["Flow-matching decoding"]
    A --> F
    L -.->|Training supervision only| R
    L -.->|Training supervision only| F
    R --> O["Future 3D world-frame trajectories"]
    F --> O
```

### Key Designs

**1. 3D pseudo-track annotation: Recover metric motion supervision from ordinary videos**

The pipeline extracts an object phrase from the action description, uses MolmoPoint with an action cue to locate the instance, and expands the resulting point into a SAM 3 mask. The K-means centers inside the mask provide 100 initial query points. AllTracker establishes 2D correspondences and visibility; ViPE estimates metric depth, intrinsics, and camera poses for back-projecting visible points into a common frame. After filtering, the pipeline thresholds the median frame-to-frame 3D displacement of valid points to retain contiguous motion segments (§3.1, Appendix B).

Filtering assumes **local near-rigidity**; it does not impose a rigid-motion constraint on the forecasting model. Within each subcluster, 16 low-velocity tracks that remain visible serve as anchors. The inconsistency score uses absolute deviations of distances to these anchors from their temporal medians; tracks with low average trust are dropped using a median absolute deviation (MAD) criterion. The remaining points can slide along their pixel rays: trusted points stay near their lifted positions, while 3D second differences at strides of 1, 3, and 5 frames discourage jitter and slower drift. Real deformation can also change inter-point distances, so the inconsistency score is not ground truth for noise.

**2. Query-point conditioning and anchor-relative encoding: Identify which point to forecast and where coordinates start**

Molmo2 tokenizes the RGB history and action description, then adds one local visual token per query by bilinearly sampling the reference-frame feature map at its 2D location. The instruction cues the intended motion, while the visual token identifies a specific location on the object. Initial 3D positions can be back-projected from measured or estimated depth and known intrinsics (§2.1–2.2).

Every position is offset by the same fixed anchor: $\bm{\delta}_t^n=\mathbf{p}_t^n-\mathbf{p}_{t_0}^{1}$. Thus the first query point is zero only at $t_0$ and can move afterward. A common translation cancels algebraically; that does not make the predictor invariant to rotation, scale, or depth errors. Adding the anchor back restores world coordinates.

**3. Autoregressive decoding and flow-matching decoding: Generate in time order or sample a full trajectory jointly**

AR multiplies metric offsets by 1000 and rounds to millimetre bins, then serializes them by timestamp and point ID. It reuses the Molmo2 language-model head to generate in time order and parses the text back into 3D positions. Appendix D.2 specifies greedy decoding; the sequence does not impute occluded points. Earlier coordinates provide context for later ones, but impose no hard smoothness constraint.

FM keeps continuous offsets and feeds clean initial coordinates and a noisy future trajectory into a 36-block DiT. Each block applies self-attention over trajectory tokens, then cross-attends to the corresponding Molmo2 layer. RoPE along the point and time axes distinguishes point identity and timestamp. Training samples along a straight path from Gaussian noise $\epsilon$ to the true future $\bm{\delta}_{\rm future}$ and regresses the flow velocity $\bm{\delta}_{\rm future}-\epsilon$, not the object's physical velocity. Inference starts from Gaussian noise and uses 10 Euler steps; varying the seed can yield different samples, but this does not establish multimodal coverage (§2.2, Appendix D).

### Loss & Training

Molmo2-4B (SigLIP2 ViT + Qwen3-4B) is trained end-to-end on 16 H100s with FSDP2 and AdamW, using 1K warmup steps, cosine decay, and gradient norm clipping at 1.0. Stage 1 runs for 40K steps with $N=8$, $H=3$, and $T=8$ at 15 fps. Stage 2 adds 10K steps, extends the horizon to $T=32$ (about 2.1 seconds), and yields separate $H=1$ and $H=3$ variants. AR computes cross-entropy only over the future answer tokens; FM computes velocity MSE only for future positions (§4.1, Appendix D.3–D.4).

## Key Experimental Results

### Main Results
PointMotionBench contains 742 clips covering 111 object categories and 61 motion types: 497 HOT3D and 155 WorldTrack clips with 3D capture, and 90 DAVIS clips with human-checked lifted tracks. Section 4.1 reports up to 2 seconds at 15 fps and best-of-5 evaluation; Appendix D.2 separately specifies greedy AR decoding, without clarifying how five distinct AR candidates would be obtained. Baselines use their native history and text settings. Appendix C.4 describes time alignment and scores only future observations of points visible both at frame 0 and at the scored frame. ADE averages Euclidean errors over valid point–frame pairs; FDE averages at the last scored frame. Both are in metres. PWT is the unitless mean fraction of valid pairs below the thresholds 0.01, 0.02, 0.05, 0.10, and 0.20 m.

| Paradigm / Model | History $H$ | Text Goal | HOT3D (ADE↓ / FDE↓ / PWT↑) | WorldTrack (ADE↓ / FDE↓ / PWT↑) | DAVIS (ADE↓ / FDE↓ / PWT↑) |
|---|---|---|---|---|---|
| Non-parametric Static | 1 | ✗ | 0.180 / 0.316 / 0.293 | 0.167 / 0.317 / 0.390 | 2.281 / 4.360 / 0.085 |
| Non-parametric Extrapolate | 3 | ✗ | 0.159 / 0.309 / 0.351 | 0.184 / 0.432 / 0.436 | 2.683 / 5.741 / 0.104 |
| Pixel-space Wan2.2-5B | 1 | ✓ | 0.200 / 0.308 / 0.253 | 0.852 / 1.046 / 0.090 | 3.074 / 5.192 / 0.051 |
| Pixel-space Cosmos Predict | 5 | ✓ | 0.225 / 0.294 / 0.199 | 0.831 / 0.988 / 0.072 | 4.191 / 6.368 / 0.033 |
| Parametric 3D ObjectForesight | 3 | ✗ | 0.129 / 0.192 / 0.353 | – / – / – | – / – / – |
| Parametric 3D EgoScaler | 1 | ✓ | 0.170 / **0.179** / 0.218 | – / – / – | – / – / – |
| Parametric 3D Robot4DGen | 3 | ✗ | 0.212 / 0.271 / 0.112 | 0.548 / 0.704 / 0.121 | 2.120 / 3.382 / 0.081 |
| 2D Track Track2Act | 1 | ✗ | 0.294 / 0.413 / 0.202 | 1.230 / 1.567 / 0.053 | 4.853 / 8.110 / 0.018 |
| **MolmoMotion-FM (Ours)** | 1 | ✓ | 0.183 / 0.311 / 0.286 | 0.165 / 0.305 / 0.401 | 1.380 / 2.205 / 0.165 |
| **MolmoMotion-FM (Ours)** | 3 | ✓ | 0.135 / 0.255 / 0.382 | 0.158 / 0.295 / 0.438 | 1.480 / 2.520 / 0.130 |
| **MolmoMotion-AR (Ours)** | 1 | ✓ | 0.157 / 0.290 / 0.303 | 0.148 / 0.269 / 0.424 | **1.146** / **1.843** / **0.199** |
| **MolmoMotion-AR (Ours)** | 3 | ✓ | **0.109** / 0.217 / **0.444** | **0.143** / **0.261** / **0.445** | 1.227 / 2.108 / 0.153 |

### Ablation Study
Appendix E, Table 6 compares AR variants with the same Molmo2-4B initialization, 40K + 10K schedule, and evaluation protocol. The absolute-coordinate row keeps the 1 mm grid and changes the origin in both input and output; the language ablation replaces the action caption with a fixed token. These are matched AR comparisons, not FM ablations or guarantees of cross-scene transfer.

| Configuration | HOT3D (ADE↓ / FDE↓ / PWT↑) | WorldTrack (ADE↓ / FDE↓ / PWT↑) | DAVIS (ADE↓ / FDE↓ / PWT↑) | Note |
|---|---|---|---|---|
| Full model (AR, $H=3$) | 0.109 / 0.217 / 0.444 | 0.143 / 0.261 / 0.445 | 1.227 / 2.108 / 0.153 | Reference configuration |
| w/o 2D point feature | 0.118 / 0.231 / 0.421 | 0.155 / 0.282 / 0.418 | 1.310 / 2.252 / 0.143 | Small, consistent degradation |
| Absolute coords (no delta) | 0.165 / 0.330 / 0.276 | 0.220 / 0.401 / 0.288 | 1.940 / 3.275 / 0.082 | Largest drop among the removals |
| w/o language instruction | 0.158 / 0.318 / 0.291 | 0.215 / 0.392 / 0.305 | 1.890 / 3.182 / 0.092 | Comparable degradation |
| $N=16$ query points | 0.106 / 0.212 / 0.452 | 0.140 / 0.255 / 0.451 | 1.198 / 2.061 / 0.158 | Small gain; doubles answer length, not measured memory use |

### Key Findings
- **History helps on some splits, not all.** At matched $H$, AR beats FM on all Table 1 metrics. Three-frame AR leads on all WorldTrack metrics, but one-frame AR does better on DAVIS. On HOT3D, mesh-dependent EgoScaler reaches 0.179 m FDE versus 0.217 m for three-frame AR, which leads on ADE and PWT. Pixel-space scores reflect both forecasting and the 3D recovery pipeline, so poor scores do not isolate a single failure source.
- **Accuracy and latency tell different stories.** At $H=3$, $N=8$, and $T=32$, Table 7 reports 148.4 s per clip for AR and 1.1 s for FM on one A100 (about 135× from the displayed values). Ten integration steps do not imply constant compute as the trajectory tensor grows.
- **Robotics transfer is scoped to post-grasp simulation and offline real-video forecasting.** On MolmoSpaces, with the same policy head and 20K training episodes, MolmoMotion initialization raises success from 19% to 51% at 10K steps and from 56.0% to 76.3% at the final checkpoint. The original MolmoBot handles grasping in both runs. On held-out DROID videos, the pretrained model reaches the control's 12K-step trajectory error in about 2K steps; this is not closed-loop real-robot control (§4.2, Appendix F).
- **Trajectory guidance improves most video-quality metrics.** With matched first frames and captions, DaS + MolmoMotion scores 0.990 on motion smoothness, versus 0.988 for CogVideoX-5B and 0.983 for Wan-14B. It leads Wan-14B on four of five metrics, but trails on dynamic degree (0.876 vs. 0.908). Temporal consistency uses adjacent-frame CLIP similarity, not a standard VBench dimension (§4.3, Table 2, Appendix G).

## Highlights & Insights
- The transfer experiment tests whether a learned motion representation improves backbone initialization, not whether predicted coordinates can directly replace robot actions.
- Fixed-world-frame targets and anchor-relative encoding address different problems: the former excludes future camera motion from the coordinate definition, while the latter changes the origin without changing metric scale.

## Limitations & Future Work
- The default eight points provide sparse geometric coverage. Appendix E reports that the 16-point AR answer exceeds the stated 4096-token context budget at $T=32$; it does not quantify memory cost or establish this limit for FM.
- The pseudo-labels depend on estimated depth and poses, and the near-rigid filtering prior can penalize real deformation. DAVIS provides human-checked estimates rather than independently captured 3D truth.
- Neither offline DROID results nor closed-loop post-grasp simulation establish closed-loop performance on real robots.

## Related Work & Insights
- **vs Track2Act**: Track2Act predicts image-plane tracks, which are lifted using ground-truth depth for this comparison; MolmoMotion predicts metric 3D trajectories directly.
- **vs ObjectForesight / EgoScaler**: These were scored only on HOT3D because they require meshes to forecast rigid poses. MolmoMotion predicts points without a category-specific mesh template.
- **vs Cosmos / Wan2.2**: Pixel-space forecasters produce future frames that need a separate lifting pipeline, whereas MolmoMotion outputs geometry directly and leaves appearance synthesis to a downstream generator.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first language-grounded 3D point trajectory forecasting paradigm with large-scale automated 4D curation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous benchmark evaluation across 742 clips, comprehensive ablations, and dual downstream validation in robotics and video synthesis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean mathematical formulation, clear pipeline exposition, and detailed implementation appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers a highly transferable motion representation bridging vision foundation models, physical robotics, and controllable generative media.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](point_tracking_improves_world_action_models.md)
- [\[ECCV 2026\] ObjectForesight: Predicting 3D Object Trajectories from Human Videos](https://en.papernotes.org/ECCV2026/robotics/objectforesight_predicting_3d_object_trajectories_from_human_videos/)
- [\[NeurIPS 2026\] FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies](finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action.md)
- [\[NeurIPS 2026\] Hide-and-Seek in Trajectories: Discovering Failure Signals for VLA Runtime Monitoring](hide_and_seek_in_trajectories_discovering_failure_signals_for_vla_runtime_monito.md)
- [\[ICLR 2026\] Vision-Language-Action Instruction Tuning: From Understanding to Manipulation](../../ICLR2026/robotics/vision-language-action_instruction_tuning_from_understanding_to_manipulation.md)

</div>

<!-- RELATED:END -->
