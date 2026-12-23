---
title: >-
  [Paper Note] DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze
description: >-
  [AAAI 2027][3D Vision][Talking Heads] DYNAMITE captures unscripted conversations from calibrated views and measures facial landmark error after rigid head pose alignment.
tags:
  - AAAI 2027
  - 3D Vision
  - Talking Heads
  - Multiview Datasets
  - Gaze Direction
date: 2026-12-10
content_hash: 94822065e10f9256
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_generation/dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_generation/dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze/) for clean math rendering, diagrams, and cross-venue search.

# DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze

**Conference**: AAAI 2027  
**arXiv**: [2612.07516](https://arxiv.org/abs/2612.07516)  
**Area**: Video Generation  
**Keywords**: audio-driven talking heads, natural conversation, multiview dataset, gaze direction, pose-invariant evaluation  
**Web**: [https://en.papernotes.org/AAAI2027/video_generation/dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze/](https://en.papernotes.org/AAAI2027/video_generation/dynamite_an_audio-driven_talking_head_dataset_with_natural_head_pose_and_gaze/)  

## TL;DR

DYNAMITE uses synchronized multiview recordings and frame-level annotations to capture a wider range of head poses and gaze directions in unscripted conversation, and introduces PI-LMD to evaluate facial landmark discrepancies separately from rigid head pose differences.

## Background & Motivation

Audio-driven talking heads can synchronize lip movements with speech, but matching the lips does not make the rest of the behavior conversational. Studio datasets such as MEAD and EmoTalk3D offer controlled views and geometric information, but participants typically read from a screen, keeping their eyes and heads directed toward a fixed target. Interviews such as those in VoxCeleb2 contain more natural behavior, but monocular footage offers no synchronized, calibrated second view to help distinguish eye rotation from head rotation.

Unlike reading from a screen, conversation allows the same utterance to accompany several head turns or shifts in gaze. This affects both training data and evaluation: when an authorized virtual character turns differently from the reference, direct landmark comparison can count the displacement of the whole face as expression error even if the mouth movement is plausible. The authors first compare viewer preferences for real footage collected under two recording conditions, then address capture and scoring separately. **Core idea: collect geometrically calibrated audiovisual data from unscripted conversation, and align rigid head pose before scoring local facial motion.**

## Method

### Overall Architecture

The paper starts with Conversation Capture and Annotation, which converts synchronized recordings into single-speaker clips with corresponding frame-level references. The Annotation-Aware Baseline tests whether behavioral labels improve aggregate scores for generated video. Rigid-Alignment Evaluation takes reference 3D landmarks and 2D detections from output frames to compute a pixel residual; it runs at evaluation time and does not provide reference answers to the generator.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unscripted conversation"] --> B["Conversation Capture<br/>and Annotation"]
    B -->|Training labels| C["Annotation-Aware<br/>Baseline"]
    U["Test audio"] -->|Stochastic inference| C
    C -->|2D landmarks from generated frames| D["Rigid-Alignment<br/>Evaluation"]
    B -->|Test reference 3D landmarks| D
    D --> E["PI-LMD pixel residual"]
```

### Key Designs

**1. Conversation Capture and Annotation: separating head turns from eye movements**

Participants converse spontaneously with a facilitator seated opposite them rather than reading from a fixed screen. The setup has 12 hardware-synchronized cameras at three heights, with 10 approximately frontal views and 2 profile views. Separate audio is aligned with video using timecode, with reported error below $1/60$ second. Speaker diarization removes facilitator speech and silence; video, audio, and frame-level labels share the same clip boundaries. The resulting data capture spontaneous speech behavior, but consist of single-speaker clips rather than full conversations that preserve turn-taking and listening.

The dataset triangulates 2D landmarks across views into 3D facial landmarks and expresses aggregated gaze directions in head coordinates to separate eye rotation from head rotation. The appendix describes OpenFace detections and EasyMocap triangulation for the landmarks. Gaze uses a confidence-weighted spherical average of valid non-contact estimates from multiple views; blink frames are excluded, and short non-blink gaps are interpolated and flagged. Head pose is relative to the main camera, whereas gaze is relative to the head, so a head turn should not change the latter if the eyes stay fixed relative to the head. Aggregation can reduce view-specific error, but there is no independent eye-tracker reference to rule out shared bias.

**2. Annotation-Aware Baseline: testing reconstruction and generation under separate conditions**

The benchmark compares the 2D method EDTalk with TalkingGaussian, which uses 3D Gaussian splatting. The adaptation extends TalkingGaussian with a dedicated eye branch alongside the mouth and remaining-face branches. Audio constrains mouth movement more strongly than it constrains gaze or blinking, which motivates treating these regions separately. The authors present this as a baseline for testing the value of the annotations, not as a general architectural contribution. Its output is synthesized video frames; the internal 3D representation supports rendering.

The deterministic evaluation supplies the adapted baseline with annotations of the recorded motion, so reconstruction quality can be measured against the corresponding frame. The stochastic evaluation does not supply recorded head pose and gaze: audio predicts head pose and blink, and those signals are used alongside audio to predict gaze. During training, the temporal modules learn from capture annotations, and the renderer is driven by observed conditions. Only at stochastic inference are the corresponding observed conditions replaced by predictions. This distinction is why deterministic scores cannot be read as audio-only generation results, or ranked together with stochastic scores.

**3. Rigid-Alignment Evaluation: counting only the remaining pixel discrepancy**

Standard Landmark Distance (LMD) directly compares 2D points in the output and reference frames. An identical mouth shape projects to different locations when the head turns, so raw distance responds to both mouth shape and head pose. Pose-Invariant Landmark Distance (PI-LMD) instead aligns reference 3D points with detected 2D landmarks in each generated frame. With the evaluation camera intrinsics, a perspective-n-point (PnP) solve fits a rigid rotation and translation by minimizing squared reprojection error on valid points. It does not deform individual points. The resulting score uses Euclidean distances, not squared distances. Let $V_t$ be the valid landmark set in frame $t$, $d_{t,i}$ the position detected in the generated frame, and $\hat d_{t,i}$ the aligned reference projection. The main text defines:

$$
\mathrm{PI\text{-}LMD}_t = \frac{1}{|V_t|}\sum_{i\in V_t}\lVert d_{t,i}-\hat d_{t,i}\rVert_2.
$$

The main text averages across valid frames. The appendix also describes reusing the last usable pose, if available, when the solve fails or reprojection error is too high, so an isolated solver failure does not dominate the result. The appendix equations still average by frame, while Algorithm 1 pools individual landmark distances before averaging. These reductions agree when each frame has the same number of valid points but can differ otherwise; a reproduction should state which one it uses. The score asks how closely facial landmarks match after accounting for global rigid motion, not whether the timing of a head turn or gaze shift looks natural.

## Key Experimental Results

### Main Results

The dataset has 30 participants, with 27–39 minutes of footage per participant and approximately 16.5 hours of synchronized material (12 views), recorded at $4096\times3008$ and 30 fps. In Figure 4, DYNAMITE covers a wider yaw–pitch range for both head pose and gaze than MEAD and EmoTalk3D. A separate preference study in Figure 1 uses two matched pairs of clips of real speakers: 30 raters gave 60 forced-choice responses, of which 71.7% favored face-to-face conversation. This supports the capture protocol, not a claim about preference for generated video.

Recordings are divided by duration into 70%/10%/20% training, validation, and test splits. Methods use non-overlapping segments from the same participant rather than testing across participants. The authors report training each model once and averaging stochastic results over three inference runs. Selected results from Tables 2–3 appear below; Sync-C is the SyncNet confidence score for lip synchronization. EDTalk uses its native $256\times256$ resolution for FID and Sync-C and is resized to $512\times512$ for PI-LMD, so the FID comparison is not resolution-matched.

| Setting | Metric | Adapted baseline | Comparison baseline |
|---|---|---:|---:|
| Deterministic | PSNR (higher is better) | 34.300 | TalkingGaussian 33.667 |
| Deterministic | FID (lower is better) | 12.670 | TalkingGaussian 15.294 |
| Deterministic | Sync-C (higher is better) | 4.592 | TalkingGaussian 4.105 |
| Deterministic | LMD (lower is better) | 2.9950 | TalkingGaussian 3.1763 |
| Stochastic | FID (lower is better) | 15.074 | EDTalk 17.808 |
| Stochastic | Sync-C (higher is better) | 4.363 | EDTalk 4.873 |
| Stochastic | PI-LMD (lower is better) | 6.222 | EDTalk 6.536 |

### Ablation Study

Table 4 compares the full stochastic baseline against two simplified configurations. Removing the eye branch also removes explicit gaze and blink conditioning, so this comparison does not isolate the effect of gaze labels. Disabling blink conditioning at inference is a narrower test.

| Config | FID (lower is better) | PI-LMD (lower is better) | Note |
|---|---:|---:|---|
| Full adapted baseline | 15.074 | 6.222 | Three branches |
| Two branches | 15.555 | 6.505 | Audio and head pose conditions only |
| No blink conditioning at inference | 15.294 | 6.304 | Does not remove the entire eye branch |

### Key Findings

- Under stochastic evaluation, the adapted baseline has lower FID and PI-LMD than EDTalk, but its Sync-C is 4.363 versus 4.873 for EDTalk. The metrics do not agree on an overall winner.
- When rigid yaw and pitch offsets take values $-20^\circ,-10^\circ,0^\circ,10^\circ,20^\circ$, LMD rises substantially with offset while PI-LMD stays nearly unchanged (Figure 6a).
- Moving upper and lower lip landmarks in opposite directions, with the perturbation scaled to interocular distance, increases PI-LMD as lip deformation increases, with similar scores across yaw offsets (Figures 6b–c). Appendix Figure 13 shows that PI-LMD remains sensitive to 2D detection noise.
- In Figure 7, generated gaze directions for one participant cover a broadly similar range to the recorded reference. This does not verify the timing of individual gaze shifts.

## Highlights & Insights

- Reporting head pose in camera coordinates and gaze in head coordinates keeps the two distributions interpretable. Otherwise, larger head turns alone could make gaze appear more varied in camera coordinates.
- The rigid perturbation and local lip perturbation separately test what the metric should ignore and what it should preserve. The same paired checks could be useful when evaluating other virtual characters where global and local motion need to be distinguished.

## Limitations & Future Work

- Participants were primarily students. There is no independent gaze reference or fine-grained ground truth for fixations and saccades. The clip boundaries also limit direct analysis of full two-way interaction.
- Held-out segments from the same participant do not establish generalization to unseen participants. Aggregate cross-participant evaluation and separate measures of head pose and gaze duration, transition timing, and distribution would extend the benchmark.
- PI-LMD requires a 3D reference, camera intrinsics, and 2D detections. A low score does not establish natural behavior and should be reported alongside temporal metrics and perceptual evaluation with authorized virtual characters.
- The authors describe the data as consented and access-controlled for approved research use, with 4TU.ResearchData as the designated repository. The paper's CC BY 4.0 does not cover identifiable participant images and should not be read as a data redistribution license.

## Related Work & Insights

- **vs MEAD / EmoTalk3D**: All use controlled multiview capture. DYNAMITE replaces screen reading with conversation, changing the behavioral distribution rather than simply adding viewpoints.
- **vs TKED**: TKED estimates annotations from existing monocular videos; DYNAMITE obtains triangulated references from synchronized, calibrated views. The two approaches emphasize sample coverage and reference geometry, respectively.
- **vs P-MPJPE**: Standard P-MPJPE aligns two sets of 3D points. PI-LMD performs 3D-to-2D perspective alignment and measures the residual in the image plane.

## Rating

- Novelty: 4/5. The combination of conversation-based capture and pose-normalized evaluation serves a clear purpose.
- Experimental Thoroughness: 4/5. The paper includes preference data, benchmark results, ablations, and controlled perturbations, though the stochastic benchmark uses only same-participant held-out segments.
- Writing Quality: 4/5. Deterministic and stochastic evaluations are distinguished clearly; the frame-wise and point-wise reductions need reconciliation.
- Value: 4/5. The paper provides data and a metric for evaluating natural motion in authorized virtual characters, with clear limits on what the metric measures.
