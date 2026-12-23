---
title: >-
  [Paper Note] When Left Is Right? Camera-Motion Understanding beyond Screen
description: >-
  [ICLR 2027][Video Understanding][Camera-Motion Understanding] CameraVLM couples pose-grounded camera tokens and trajectory-grounded flow tokens inside a 9B VLM via two-stage state-language alignment, surpassing all open-source baselines and matching GPT-6 Astra and humans.
tags:
  - ICLR 2027
  - Video Understanding
  - Camera-Motion Understanding
  - Vision-Language Model
  - Point Tracking
date: 2026-12-19
content_hash: 6b463a7b9065ec65
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/) for clean math rendering, diagrams, and cross-venue search.

# When Left Is Right? Camera-Motion Understanding beyond Screen

**Conference**: ICLR 2027  
**arXiv**: [2610.17242](https://arxiv.org/abs/2610.17242)  
**OpenReview**: [https://openreview.net/forum?id=X3rhwUJdfD](https://openreview.net/forum?id=X3rhwUJdfD)  
**Paper**: [https://3dagentworld.github.io/CameraVLM/](https://3dagentworld.github.io/CameraVLM/)  
**Area**: Video Understanding  
**Keywords**: Camera-Motion Understanding, Video Vision-Language Model, Camera Pose, Point Tracking, State-Language Alignment  
**Web**: [https://en.papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/](https://en.papernotes.org/ICLR2027/video_understanding/when_left_is_right_camera-motion_understanding_beyond_screen/)  

## TL;DR
This paper introduces **CameraVLM**, a 9B video vision-language model that combines pose-grounded camera tokens (off-screen 3D motion) with trajectory-grounded flow tokens (on-screen subject/background motion) through two-stage state-language alignment, outperforming all open-source and specialized baselines across three camera-motion benchmarks while matching or surpassing GPT-6 Astra and human viewers.

## Background & Motivation

Modern vision-language models (VLMs) such as Qwen3-VL solve visual puzzles, perform multi-step visual reasoning, and answer questions over hour-long videos, yet they still fail on a surprisingly basic question: when asked whether the camera moved left or right, most open-source and commercial VLMs score around 50%—no better than a coin flip—whereas humans reach 86%. Prior work has attacked this gap along two separate tracks. One track adds camera-motion data and instruction tuning (such as CameraBench and ACaM) to map videos to fixed motion labels, which helps on the target benchmark but transfers poorly to others. The other track injects explicit 3D geometry (such as DepthLM, DepthVLM, Cambrian-P, VLM-3R, and CamInject) via depth or camera-pose supervision, yet these geometry-aware models perform no better than—and sometimes worse than—general VLMs of similar size on camera-motion QA.

Neither direction succeeds alone because camera-motion understanding is governed by two coupled challenges. First, on-screen image motion is physically ambiguous: as shown by the projection Jacobian, pixel velocity mixes scene/camera translation, camera rotation, and intrinsic changes such as zoom. At nearly constant depth, an in-place pan and a lateral truck produce almost identical first-order flow, and optical zoom mimics axial dolly motion; resolving them requires cross-depth parallax and relative motion between subjects and background, so encoding off-screen camera geometry alone is insufficient. Second, spatial motion semantics depend on a reference frame specified by the question rather than the video itself. In a follow shot, the camera moves relative to the street while remaining nearly stationary relative to the walking subject, and left/right reverses between two facing observers. Training a standalone pose estimator or mapping clips to rigid discrete labels cannot handle queries whose target entity, reference frame, or time interval changes dynamically.

To resolve both bottlenecks simultaneously, the representation must couple off-screen camera geometry with on-screen cross-frame dynamics, and the language model must directly interpret those continuous states under the query. **Core idea: inject both pose-grounded camera tokens (encoding off-screen 3D motion) and trajectory-grounded flow tokens (encoding on-screen point motion across subjects and background) into a shared VLM backbone, and align them with language via a two-stage training strategy that jointly optimizes QA, camera-pose, and point-flow objectives on the same clips.**

## Method

### Overall Architecture

CameraVLM builds on native Qwen3.5-VL-9B without adding a separate visual encoder, formulating camera-motion understanding as reading a continuous video state $S=(S_{\mathrm{camera}}, S_{\mathrm{flow}})$ under a query $Q=(a,b,F,\tau)$ specifying the target entity, reference entity, reference frame, and temporal interval. Input frames are encoded by the native vision tower: on the camera pathway, one learnable camera token is interleaved next to each frame's visual tokens so the shared VLM backbone contextualizes camera states across the whole video before decoding them with a Camera Head; on the flow pathway, unmerged multi-layer visual features feed a CoWTracker-style tracker that predicts dense grid-point trajectories, visibility, and confidence, which are compressed via attention pooling into 64 flow tokens placed before the question. The shared backbone processes $X_{\mathrm{VLM}}=[Z_{\mathrm{video+camera}}; Z_{\mathrm{flow}}; Z_Q]$ jointly, allowing the LM Head to answer the query from unified multimodal states.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Video Frames + Question"] --> B["Native Vision Encoder<br/>Multi-layer visual features"]
    B --> C["Pose-Grounded Camera States<br/>Interleaved per-frame camera tokens"]
    B --> D["Trajectory-Grounded Flow States<br/>DPT + CoWTracker grid trajectories<br/>Attention pooling to 64 flow tokens"]
    C --> E["Shared VLM Backbone<br/>Joint video+camera, flow, question sequence"]
    D --> E
    E --> F["Camera Head Refinement<br/>Translation, quaternion rotation, FOV"]
    E --> G["Two-Stage State-Language Alignment<br/>Frozen interface adaptation -> Joint fine-tuning"]
    G --> H["LM Head Camera-Motion Answer"]
```

### Key Designs

**1. Pose-Grounded Camera States: continuous camera tokens inside the shared backbone for off-screen 3D motion**

Camera translation, rotation, and field-of-view changes cannot be inferred from a single frame, and supervising pose in an isolated external encoder leaves the language model poorly connected to those geometric cues. CameraVLM interleaves one learnable camera token alongside the visual tokens of each source frame (parameterized by a first-frame query and a shared query embedding), letting frame-specific camera states emerge through full-video multimodal self-attention inside the shared VLM backbone.

The resulting contextualized hidden states are projected to 2048 dimensions and passed to a VGGT-style Camera Head (four self-attention layers and four refinement iterations) that regresses per-frame translation, quaternion rotation, and field of view. Because pose supervision acts directly on the hidden states read by the language backbone, camera motion remains continuous in the shared representation instead of collapsing into discrete tags like pan, truck, or zoom.

**2. Trajectory-Grounded Flow States: scene-wide grid tracking and attention pooling for on-screen parallax**

Camera pose alone cannot distinguish camera-induced motion from dominant subject motion or exploit foreground-background parallax. To capture on-screen dynamics without predefining semantic regions, CameraVLM fuses unmerged features from four intermediate vision-encoder layers through a 128-channel DPT decoder and feeds them into a CoWTracker tracking head (three refinement iterations with feature warping and spatio-temporal attention) initialized on a uniform $16\times 16$ image grid (256 anchor points).

Supervising trajectories, visibility, and confidence across the entire grid preserves both subject motion and background parallax. Learned-query attention pooling with 64 queries then compresses the 256 anchor states into 64 flow tokens in the 4096-D language space, residually anchored to the mean video embedding. No pre-assignment of points to foreground or background is performed; instead, the VLM backbone interprets them jointly with camera states and the question, and all state tokens are computed once during prefill without invoking an external tracker at inference time.

**3. Two-Stage State-Language Alignment and Mixed Supervision: keeping language in the loop**

Training geometric modules separately from the VLM creates representation mismatch, whereas pure QA fine-tuning suffers from query-induced state equivalence—distinct physical states that yield the same training answers collapse and fail under new reference frames. CameraVLM therefore jointly optimizes language, camera, and flow objectives:

$$\mathcal{L} = \mathcal{L}_{\mathrm{QA}} + \lambda_c \mathcal{L}_{\mathrm{camera}} + \lambda_f \mathcal{L}_{\mathrm{flow}}$$

Training is split into two stages. In stage 1 (state-interface adaptation), the language backbone is frozen while the camera and flow pathways are trained (with a tiny learning rate on the vision encoder); crucially, QA gradients still backpropagate through the frozen LM into the new tokens so they align with the pretrained language space rather than fitting geometry in isolation. In stage 2 (joint state-language adaptation), the language backbone is unfrozen and all modules are optimized end to end with general video QA mixed in to preserve general language capabilities.

To bind visual inference to explicit geometry, training mixes three sample types: video-only samples (camera tokens act as learned queries inferred from frames), pose-only samples (ground-truth poses embedded directly into camera tokens without video so the LM learns the pose-to-language mapping), and video+pose samples (providing both to tie inferred states to explicit geometry). At inference time, only the raw video and question are supplied.

### Loss & Training

Camera supervision uses multi-stage regression on per-frame translation, quaternion rotation, and field of view, while flow supervision combines pixel-space Huber loss on trajectories with binary cross-entropy on visibility and confidence. To ensure language and motion supervision coexist on the same clips, the authors generate offline pseudo-poses with VGGT-$\Omega$ and pseudo-trajectories with CoWTracker for ACaM (27K QA) and CameraBench (68K QA and captions), and combine them with Cambrian-P/S spatial and general video QA (48.39%, with ground-truth/ViPE pseudo-poses and CoWTracker flows), Kubric synthetic ground-truth pose and trajectories (10.75%), and 3DThinker spatial CoT (7.53%). Built on Qwen3.5-VL-9B with up to 128 uniformly sampled frames, the model is trained using AdamW with a cosine schedule ($2\times 10^{-6}$ for the LM and vision tower, $1\times 10^{-4}$ for the camera module, $1.5\times 10^{-4}$ for the flow module) at batch size 256 for 20K and 30K iterations across the two stages, taking roughly 7.5 days on 32 H100 GPUs.

## Key Experimental Results

### Main Results

CameraVLM (9B) is evaluated on CameraBench (1,000 uniformly sampled Yes/No questions), CineTechBench, and ShotBench against more than 20 open-source, geometry-aware, camera-motion-specific, and closed-source models, alongside a 48-participant human study (including filmmakers, CV students, and researchers):

| Model | Params | CameraBench (%) | CineTechBench (%) | ShotBench (%) | Avg (%) |
|-------|--------|-----------------|-------------------|---------------|---------|
| Qwen3.5 (backbone) | 9B | 63.64 | 54.87 | 46.98 | 55.16 |
| Qwen3.5 + CoT | 9B | 69.20 | 53.98 | 45.47 | 56.22 |
| Cosmos3-Nano | 16B | 70.30 | 67.26 | 57.33 | 64.96 |
| Cambrian-P (geometry) | 7B | 64.30 | 53.09 | 48.06 | 55.15 |
| CamInject (geometry) | 8B | 45.50 | 46.90 | 41.81 | 44.74 |
| CameraModel-7B (specialized) | 7B | 70.90 | 52.21 | 44.83 | 55.98 |
| ACaM (specialized) | 8B | 63.00 | 57.52 | 56.03 | 58.85 |
| ShotVL-7B (specialized) | 7B | 66.10 | 42.48 | 61.21 | 56.60 |
| Claude Opus 4.8 | - | 63.49 | 54.87 | 49.03 | 55.80 |
| Gemini 3.5 Flash | - | 66.70 | 61.95 | 58.84 | 62.50 |
| GPT-6 Astra (high) | - | 82.50 | **83.19** | 79.09 | 81.59 |
| Human (48 participants) | - | 76.20 | 77.61 | **87.30** | 80.37 |
| **CameraVLM (Ours)** | **9B** | **88.20** | 77.88 | 81.47 | **82.52** |

Pooled across all evaluated items in the three benchmarks (Table 8), CameraVLM achieves **85.48%** overall accuracy (ahead of GPT-6 Astra's 81.55% and Human's 73.16%), with especially large margins on geometrically demanding primitives such as Crane (74.32%), Dolly (83.88%), Truck (87.94%), and Arc (100.00%). Auxiliary state evaluations confirm that explicit motion states are preserved: on Sintel camera-pose estimation, CameraVLM attains the best ATE (0.148) and RPEt (0.064) among all streaming baselines, and on TAP-Vid DAVIS point tracking it retains 50.0 AJ and 88.2% occlusion accuracy (OA) despite not being optimized as a standalone tracker.

### Ablation Study

For controlled comparison, two-stage ablation variants run 10K iterations per stage and one-stage runs only the 10K-iteration state-interface stage (hence lower absolute accuracy than the 20K+30K full run in the main table):

| Config | CameraBench (%) | CineTechBench (%) | ShotBench (%) | Avg (%) | Note |
|--------|-----------------|-------------------|---------------|---------|------|
| Backbone (Qwen3.5) | 63.64 | 54.87 | 46.98 | 55.2 | Untuned backbone |
| w/o Camera & Flow | 67.20 | 57.10 | 42.10 | 55.5 | QA-only tuning, near-zero overall gain |
| One-stage Training | 64.50 | 64.00 | 53.88 | 60.8 | Frozen-LM interface stage only |
| w/o Flow | 64.50 | 55.75 | **72.20** | 64.1 | Camera state only; CineTech lags |
| **Full Model (10K+10K)** | **68.20** | **67.88** | 70.79 | **69.0** | Both states + two-stage alignment |

### Key Findings

- **Both explicit motion states are essential for generalization**: Removing camera and flow supervision drops average accuracy to 55.5%—virtually indistinguishable from the untuned backbone (55.2%) and worse on ShotBench (42.10%)—confirming that QA-only tuning overfits benchmark formats. Adding camera states lifts the average to 64.1%, and adding flow states boosts CineTechBench by another +12.13 points to reach 69.0%.
- **Two-stage alignment internalizes motion cues across the shared representation**: Unfreezing the LM in stage 2 adds +8.2 points over one-stage training (60.8% -> 69.0%). Notably, masking flow tokens, camera tokens, or both at inference time on the fully trained model (Table 6) keeps average accuracy between 81.6% and 82.5%, indicating that state-language alignment distributes dynamic motion cues throughout the shared multimodal representation rather than isolating them in auxiliary tokens.
- **Insensitive to flow hyperparameters but sensitive to temporal coverage**: On CineTechBench (Table 7), varying flow token count (16/32/128), grid size (8/32), window (8/32), or refinement iterations (1/5) shifts accuracy by at most 1.69 points, whereas reducing sampled frames from 128 to 64 or 32 drops accuracy by 4.35 and 7.01 points respectively, highlighting the importance of sufficient temporal coverage.

## Highlights & Insights

- **Principled off-screen + on-screen decomposition grounded in projection geometry**: Rather than blindly injecting 3D features into a VLM, the paper derives pan/truck and zoom/dolly ambiguities from the image Jacobian and query-induced state equivalence, motivating a clean complementary pairing of camera pose tokens and scene-wide flow tokens.
- **In-backbone state supervision with language-in-the-loop alignment**: Placing camera tokens inside the shared VLM backbone, propagating QA gradients through the frozen LM in stage 1, and mixing video-only, pose-only, and video+pose samples lets a 9B model internalize continuous 3D motion semantics without needing external pose or tracking tools at test time.
- **Transferable blueprint for reference-dependent dynamic reasoning**: Pairing continuous physical state supervision with two-stage state-language alignment directly transfers to egocentric manipulation, relative ego/agent motion understanding in autonomous driving, and camera-controllable video generation or editing where discrete motion labels fail under shifting reference frames.

## Limitations & Future Work

- **Inherited pseudo-label noise**: Because ACaM and CameraBench lack ground-truth 3D annotations, supervision relies on offline VGGT-$\Omega$ poses and CoWTracker trajectories, so upstream errors under motion blur, low texture, or reflections can propagate into state learning.
- **Limited coverage of rare compound motions and multi-shot structure**: Rare compound camera moves and unusual imaging conditions remain underrepresented in training, and the current formulation addresses single-shot motion rather than camera-motion continuity across editorial cuts or longer film sequences.
- **Scale ambiguity without metric depth**: As noted in Appendix A, omitting metric depth supervision leaves world-frame object translation ambiguous in scale; incorporating lightweight metric depth cues or adaptive frame selection to reduce 128-frame compute cost are natural next steps.

## Related Work & Insights

- **vs CameraBench / ACaM / ShotVL (camera-motion-specific tuning)**: Prior specialized models fine-tune VLMs directly onto predefined motion taxonomies, yielding brittle cross-benchmark transfer (55%–59% average); CameraVLM preserves continuous pose and flow states interpreted under the query, gaining +23 to +28 points on average.
- **vs Cambrian-P / VLM-3R / CamInject (geometry-aware VLMs)**: Existing 3D-aware VLMs mainly supervise depth, static scene structure, or standalone camera pose without explicit cross-frame on-screen flow modeling and tight state-language alignment, scoring only 42%–55% average compared to CameraVLM's 82.52%.
- **vs Dedicated Geometry & Tracking Estimators (VGGT / CoWTracker)**: Standalone estimators achieve higher raw geometric or tracking accuracy but are decoupled from language and cannot resolve query-dependent reference frames; CameraVLM integrates lightweight versions of their heads into a shared VLM to unite verifiable motion states with flexible language reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Sharp problem diagnosis grounded in projection geometry and reference-frame ambiguity, paired with a clean dual-state representation and two-stage alignment strategy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 3 benchmarks, 20+ baselines, a 48-participant human study, pose/tracking state checks, per-primitive breakdowns, inference masking, and frame-count sensitivity.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and cohesive narrative connecting formal derivations (Appendix A) seamlessly to architecture choices and empirical findings.
- Value: ⭐⭐⭐⭐⭐ Breaks the coin-flip ceiling of open-source video VLMs on camera-motion understanding with only 9B parameters, offering a reusable state-language alignment paradigm for video and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Live Assistant: Learning Whether, When, and Whom to Assist in Real-World Live Social Streams](live_assistant_learning_whether_when_and_whom_to_assist_in_real-world_live_socia.md)
- [\[CVPR 2025\] Beyond Single-Sample: Reliable Multi-Sample Distillation for Video Understanding](../../CVPR2025/video_understanding/beyond_single-sample_reliable_multi-sample_distillation_for_video_understanding.md)
- [\[ICLR 2026\] Go Beyond Earth: Understanding Human Actions and Scenes in Microgravity Environments](../../ICLR2026/video_understanding/go_beyond_earth_understanding_human_actions_and_scenes_in_microgravity_environme.md)
- [\[CVPR 2025\] HuMoCon: Concept Discovery for Human Motion Understanding](../../CVPR2025/video_understanding/humocon_concept_discovery_for_human_motion_understanding.md)
- [\[NeurIPS 2025\] Seeing Beyond the Scene: Analyzing and Mitigating Background Bias in Action Recognition](../../NeurIPS2025/video_understanding/seeing_beyond_the_scene_analyzing_and_mitigating_background_bias_in_action_recog.md)

</div>

<!-- RELATED:END -->
