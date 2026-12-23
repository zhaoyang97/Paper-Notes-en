---
title: >-
  [Paper Note] VM-VLA: Viewpoint-Robust Monocular Vision-Language-Action Model via Multi-View Representation Learning
description: >-
  [AAAI 2027][Robotics & Embodied AI][Viewpoint Robustness] VM-VLA uses multi-view supervision during training to improve tabletop manipulation from a single camera at test time.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Tabletop Manipulation
  - Multi-View Supervision
  - Viewpoint Robustness
content_hash: d328554a3e1f6e6e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re/) for clean math rendering, diagrams, and cross-venue search.

# VM-VLA: Viewpoint-Robust Monocular Vision-Language-Action Model via Multi-View Representation Learning

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.10381](https://arxiv.org/abs/2612.10381)  
**Paper**: [Project page](https://vmvla.github.io)  
**Area**: Robotics  
**Keywords**: tabletop manipulation, multi-view supervision, viewpoint robustness, vision-language-action model  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re/](https://en.papernotes.org/AAAI2027/robotics/vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re/)  

## TL;DR

VM-VLA trains a monocular tabletop manipulation policy with synthetic views, cross-view reconstruction, and coarse camera-pose supervision, reaching 77.3% average novel-view success across the four LIBERO suites versus 18.4% for the strongest compared baseline, without adding test cameras or supplying camera poses.

## Background & Motivation

Vision-language-action (VLA) models turn images and language instructions into robot controls. Monocular policies such as OpenVLA need only one visual input, but demonstrations collected with a fixed camera can teach them to use an object's position or orientation in the image as a shortcut for action. Moving the camera can break that shortcut even when the tabletop arrangement, instruction, and correct robot motion have not changed.

Extra cameras supply more visual evidence but change the deployment interface. Sampling images from a handful of fixed cameras during training still leaves gaps between viewpoints. Even with synthetic images, action supervision alone does not directly tell the policy which images depict the same scene or how directions in the image relate to motions in the robot frame.

VM-VLA keeps multi-camera collection on the training side and addresses input coverage, scene representation, and action decoding separately. **Core Idea**: make the policy act from one image, use synchronized views to supervise its understanding of tabletop geometry, and retain a cue about the current viewpoint for action prediction.

## Method

### Overall Architecture

Training starts with a synchronized primary view and auxiliary views with known relative poses. Viewpoint Augmentation selects one image for the vision-language model (VLM), Cross-View Reconstruction shapes its visual representation by supervising it with another view, and Pose-Aware Action Conditioning reads viewpoint cues from within the model. At inference time, the policy predicts a chunk of low-level controls from one RGB image, a language instruction, and the robot's proprioceptive state.

“Monocular” limits the visual input; it does not exclude the instruction or proprioception. Deployment requires neither the training-time primary image nor an external camera pose or reconstruction branch. The action decoder still uses the pose-conditioning vector derived from the current input.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    M["Synchronized views"] --> A["Viewpoint Augmentation"]
    A -->|One training image| V["VLM encoding"]
    I["One RGB image"] -->|Inference| V
    C["Instruction and proprioception"] --> V
    V -.->|Training only| R["Cross-View Reconstruction"]
    M -.->|Target image and relative pose| R
    V --> P["Pose-Aware<br/>Action Conditioning"]
    P --> D["Action decoder"]
    V --> D
    D --> O["Low-level action chunk"]
```

### Key Designs

**1. Viewpoint Augmentation: cover more camera placements without encoding more images per pass**

A few fixed cameras supply complementary observations, but they are discrete samples of a continuous viewpoint space. VM-VLA uses frozen Depth Anything 3 (DA3) to reconstruct a point cloud from synchronized images and renders it from a virtual camera pose outside the observed set. Appendix A.2 distinguishes augmentation from standard testing: augmentation samples the distance to the workspace center (radius), horizontal angle (azimuth), and vertical viewing angle (elevation) jointly, whereas standard simulation tests vary one component at a time. Both keep the intrinsics fixed and point the camera at the workspace center.

The VLM still sees one image per pass: a synthetic view with probability $p$, or a uniformly sampled observed view otherwise. This changes how the same instant is observed, not the tabletop state or demonstrated action, so the training example can reuse its action supervision. Retaining observed views also keeps the policy exposed to actual camera imagery rather than replacing it with renders.

**2. Cross-View Reconstruction: supervise visual representations with synchronized observations**

With only the action loss, a policy might handle familiar images without retaining the cues needed to infer spatial relations. During training, the method samples a target uniformly from the observed views and uses an MLP to embed the relative transform from the target camera frame to the current input camera frame as a query. A U-Net with adaptive layer normalization (AdaLN) receives the query at every stage and predicts the target image from the VLM's final-layer visual tokens. The target image provides supervision; it is not a second VLM input.

The reconstruction loss combines pixelwise $L_1$ with a weighted LPIPS perceptual distance. The query specifies the desired viewpoint but does not reveal the tabletop layout from that viewpoint; the decoder must infer it from the monocular representation. This encourages the tokens to preserve information useful across views, without guaranteeing a unique or complete 3D reconstruction. The reconstruction head is used only during training.

**3. Pose-Aware Action Conditioning: retain coarse viewpoint cues for control**

Geometry-aware features need not discard all camera information: one robot-frame motion can correspond to different image-space directions across viewpoints. Rather than regress a full continuous pose from a monocular image, the model classifies each of radius, azimuth, and elevation as negative, near zero, or positive relative to the fixed primary view. The near-zero tolerance is 4% of the distance from the primary camera to the workspace center for radius and 12° relative to the primary view for each angle. Three designated VLM tokens feed separate three-class linear heads.

The action decoder uses the hidden states of those tokens, not the predicted labels or external camera parameters. An MLP projects their concatenation, and the projected vector enters the action decoder alongside the general multimodal representation, as shown in Eq. (6). Camera calibration supplies class supervision during training, but the control vector is computed from the model's own input at test time, without knowing the actual test camera pose.

### A Worked Example

Consider lifting a cup from a tabletop. If the policy samples a synthetic side view during training, Cross-View Reconstruction can ask it to recover the synchronized front image from that view's visual tokens. The pose classifiers separately receive labels for the side view relative to the primary view. The pose serves different purposes in these tasks: it specifies which image to reconstruct in one and helps the decoder distinguish which direction the current camera is looking from in the other.

At deployment, the camera supplies one current image. The model generates actions from that image, the cup-lifting instruction, and proprioception without first producing a front image or asking the operator for a camera bearing. This example illustrates the information flow, not a separately measured trial trajectory.

### Loss & Training

Action learning is the main task; Cross-View Reconstruction and the sum of three axis-wise cross-entropy terms supply auxiliary supervision. The joint objective in Eq. (7) is:

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{action}} + \lambda_{\mathrm{cv}}\mathcal{L}_{\mathrm{cv}} + \lambda_{\mathrm{pose}}\mathcal{L}_{\mathrm{pose}}.
$$

Both auxiliary losses have weight 0.01, the LPIPS term within the reconstruction loss has weight 0.03, and the probability of choosing a synthetic image is 0.3. Simulation uses 4 observed views and the real robot uses 3. LIBERO and the real-robot experiments follow the VLA-Adapter training recipe; RLBench uses OpenVLA. Each RGB image is resized to $224\times224$, and the reported batch size is 64.

## Key Experimental Results

### Main Results

Entries are task success rates (%): the fraction of trials in which the robot achieves the language-specified goal within the rollout horizon. In simulation, values following $\pm$ are the reported standard errors. The comparison column uses the strongest reported baseline for each row, not one universal baseline. Multi-view baselines can draw uniformly from the same observed training views; every method uses only one image at test time.

| Dataset | Metric | Ours | Best Compared Baseline | Gain (percentage points) |
|---|---|---:|---|---:|
| LIBERO, four suites (Table 1) | Original view | 84.6 ± 0.8 | SpatialVLA (single-view training) 78.1 ± 0.7 | +6.5 |
| LIBERO, four suites (Table 1) | Novel-view average | 77.3 ± 0.6 | π0.5 (multi-view training) 18.4 ± 0.6 | +58.9 |
| RLBench, ten tasks (Table 2) | Original view | 62.4 ± 3.1 | MoLeVLA (single-view training) 60.8 ± 3.1 | +1.6 |
| RLBench, ten tasks (Table 2) | Novel-view average | 42.7 ± 2.9 | MoLeVLA (multi-view training) 18.7 ± 2.3 | +24.0 |
| Real robot, three tasks (Table 3) | Original view | 86.7 | π0.5 (single- and multi-view training tied) 70.0 | +16.7 |
| Real robot, three tasks (Table 3) | Novel-view average | 77.8 | π0.5 (multi-view training) 25.6 | +52.2 |

LIBERO aggregates moderate and larger shifts; the main RLBench experiment uses moderate shifts only. Each standard novel-view configuration in simulation uses 20% of the primary-view trial count. The LeRobot SO-101 moves a tennis ball, lifts a cup, and pushes a cylinder, with 10 trials per task per view at one original and three unseen viewpoints. The released π0.5 configuration supports multiple cameras, but the comparison uses a version adapted to single-image input.

### Ablation Study

This table summarizes Table 4. Configurations are cumulative: the last column gives the change from the previous row, not the effect of removing a component in isolation.

| Config | Original-view success (%) | Novel-view success (%) | Novel-view change (percentage points) |
|---|---:|---:|---:|
| Single-view training | 78.7 | 13.2 | — |
| Sample multiple observed views | 78.1 | 16.0 | +2.8 |
| Add Viewpoint Augmentation | 75.1 | 51.7 | +35.7 |
| Add Cross-View Reconstruction | 81.6 | 71.2 | +19.5 |
| Add Pose-Aware Action Conditioning (full model) | 84.6 | 77.3 | +6.1 |

### Key Findings

- In the cumulative ablation across the four LIBERO suites, adding Viewpoint Augmentation raises average novel-view success from 16.0% to 51.7%, while original-view success falls from 78.1% to 75.1%. Reconstruction then restores original-view success to 81.6% and raises novel-view success to 71.2%.
- The extreme-shift evaluation on LIBERO-Goal reuses the main-experiment checkpoint without retraining: VM-VLA averages 81.0% on novel views versus 8.8% for multi-view-trained π0.5 (Table 5). This concerns one suite and specified shifts, not the full benchmark.
- On LIBERO-Goal, increasing training views from 2 to 4 raises novel-view success from 70.7% to 88.6%; increasing to 8 yields 88.8% (Figure 5). Returns taper off in this setting, but that pattern need not transfer to other datasets.

## Highlights & Insights

- Monocular deployment does not require monocular training data. Synchronized views can diversify inputs and provide supervision beyond action labels; the ablation gives separate evidence for these two uses.
- The reconstruction branch encourages scene structure that is useful across viewpoints, while the control branch preserves a cue to where the current image was taken from. This separation better fits robot control than requiring all intermediate features to be viewpoint-invariant.
- The cumulative ablation separates the gains from sampling and reconstruction along this particular training path. A full factorial experiment would be needed to establish whether the two components work independently.

## Limitations & Future Work

- Real-robot evidence covers one platform, three tabletop tasks, and a small set of viewpoints. Original- and novel-view scores alone do not establish generalization across robots, intrinsics, occlusion patterns, or longer tasks.
- Training still needs synchronized views with known relative poses and incurs the cost of point-cloud reconstruction and auxiliary branches. Appendix E.1 also notes that the point clouds can have missing regions; depth accuracy generally decreases for synthetic views farther from the observations.
- Appendix F.2 identifies fine control and spatial alignment as remaining weaknesses. Future evaluation could vary intrinsics, viewpoint, and occlusion jointly while holding tasks and trial counts fixed, then report precise alignment tasks separately rather than relying on aggregate averages.

## Related Work & Insights

- **vs VISTA / RoboNVS**: Both approaches use synthetic views for training and one view at test time. In addition to augmenting input images, VM-VLA uses synchronized-view reconstruction and coarse pose supervision to shape the policy's representation and action decoding directly.
- **vs AnyCamVLA**: According to Sec. 2.3, AnyCamVLA performs test-time adaptation with known camera configurations. VM-VLA uses no test-time camera information but requires synchronized multi-view supervision during training. The main tables do not compare the two numerically.

## Rating

- Novelty: 4/5. The contribution combines view synthesis, representation supervision, and control conditioning rather than inventing a component in isolation.
- Experimental Thoroughness: 4/5. Two simulation benchmarks and real-robot results offer complementary evidence, although real-robot coverage and independent ablations remain limited.
- Writing Quality: 4/5. The method distinguishes the two relative pose references, and the appendix supplies evaluation details.
- Value: 4/5. This is an empirically supported design for tabletop setups with multiple cameras available in training but only one at deployment.
