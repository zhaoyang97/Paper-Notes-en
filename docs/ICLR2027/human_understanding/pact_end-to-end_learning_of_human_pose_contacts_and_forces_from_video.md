---
title: >-
  [Paper Note] PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video
description: >-
  [ICLR 2027][Human Understanding][Contact Force Estimation] PACT augments a frozen SAM 3D Body foundation model with learnable contact-force tokens, world-space kinematics, iterative temporal refinement, and differentiable Newton-Euler physics supervision to jointly estimate 3D human pose, contacts, and contact forces end-to-end from monocular video, achieving 85.5 N force MAE on ForceWall and strong zero-shot generalization.
tags:
  - ICLR 2027
  - Human Understanding
  - Contact Force Estimation
  - 3D Human Pose Estimation
  - Human-Scene Contact
  - Physics-Based Dynamics
date: 2026-12-19
content_hash: 091b273e346c15db
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/human_understanding/pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/human_understanding/pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video/) for clean math rendering, diagrams, and cross-venue search.

# PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video

**Conference**: ICLR 2027  
**arXiv**: [2610.00451](https://arxiv.org/abs/2610.00451)  
**OpenReview**: [https://openreview.net/forum?id=6zIhJuWxmV](https://openreview.net/forum?id=6zIhJuWxmV)  
**Paper**: [Project Page](https://rihat99.github.io/PACT/)  
**Area**: Human Understanding  
**Keywords**: 3D human pose estimation, contact force estimation, human-scene contact, physics-based dynamics, end-to-end video learning  
**Web**: [https://en.papernotes.org/ICLR2027/human_understanding/pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video/](https://en.papernotes.org/ICLR2027/human_understanding/pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video/)  

## TL;DR
PACT augments a frozen SAM 3D Body foundation model with 35 learnable contact-force tokens, world-space kinematics, an iteratively refining temporal transformer, and differentiable Newton-Euler physics supervision to jointly estimate 3D human pose, full-body contacts, and contact forces end-to-end from monocular video, reducing force MAE to 85.5 N (0.725 correlation) on the new ForceWall climbing benchmark while generalizing zero-shot to Parkour, OpenCap, RICH, and in-the-wild footage.

## Background & Motivation
Understanding human movement from monocular video goes beyond recovering 3D body meshes and joint angles: during physical interaction with the environment, nearly identical poses can hide completely different contact configurations and force distributions. Recovering pose, contacts, and 3D interaction forces together is critical for sports biomechanics, physical effort analysis, and learning manipulation or loco-manipulation behaviors from human videos. Yet existing pipelines almost universally split visual reconstruction from physical dynamics. Trajectory-optimization approaches (e.g., Li et al., 2019) rely on separately detected contacts and initial poses before solving for forces, while learned dynamics models such as D&D and PhysPT take only reconstructed motion trajectories as input to regress forces and refine poses. Because the dynamics stage cannot see the raw video, upstream pose or contact mistakes compound downstream, and rich visual cues about holds, supports, and muscle loading are discarded.

This decoupling breaks down sharply in activities like indoor climbing, where load continuously shifts across hands and feet on non-planar holds. Motion kinematics alone often leave the load split across limbs underdetermined, whereas image pixels provide direct evidence about which surfaces support the body and how limbs press or pull. Bridging vision and physics from monocular video faces two intertwined hurdles: contacts hinge on instantaneous visual alignment between the body and surrounding geometry while forces depend on temporal accelerations in a camera-independent world frame; meanwhile, synchronized video and ground-truth force data require specialized sensor rigs and remain scarce outside flat-floor lab settings.

Rather than training a video dynamics network from scratch or relying solely on motion-only regressors, this paper keeps the generalization power of a pretrained 3D human foundation model intact while coupling visual cues, world-space temporal motion, and rigid-body mechanics in a single network backed by scalable physics-based pseudo-labeling. **Core idea: inject 35 learnable contact-force visual prompt tokens into a frozen SAM 3D Body decoder, fuse them with VGGT-Ω world-space kinematics inside an iteratively refining temporal transformer, and jointly predict refined poses, contact probabilities, and contact-gated 3D forces under end-to-end differentiable recursive Newton-Euler (RNEA) physics supervision.**

## Method

### Overall Architecture
Given a monocular video and per-frame person masks tracked by SAM 3, PACT outputs a temporally coherent world-space SMPL-X trajectory, contact probabilities across 35 body-surface points, and the corresponding 3D contact forces in newtons. The pipeline unfolds in four coordinated stages: a frozen SAM 3D Body backbone augmented with learnable contact-force tokens extracts both body pose tokens and localized interaction features; camera poses from VGGT-Ω lift per-frame predictions into a metric world frame to supply camera-invariant kinematics; a three-block temporal transformer alternates temporal and cross-slot attention while iteratively refining the pose after each block and decoding contacts, gated forces, and scene gravity; and a physics-based annotation pipeline together with differentiable RNEA supervision trains the entire model end-to-end.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Monocular Video + SAM 3 Person Masks"] --> B["Contact-Force Visual Prompt Tokens<br/>Frozen SAM 3D Body extracts pose + 35-point visual cues"]
    B --> C["World-Informed Pose Fusion<br/>VGGT-Ω world lift + body-frame kinematics"]
    C --> D["Temporal Transformer & Iterative Pose Refinement<br/>3-block spatiotemporal attention + iterative offsets & heads"]
    D --> E["Outputs: Refined World Pose / 35 Contacts / 3D Forces"]
    F["Physics-Based Annotation & Dynamics Supervision<br/>RNEA pseudo-labels + end-to-end physics & stillness losses"] -.->|Training supervision| D
```

### Key Designs

**1. Contact-Force Visual Prompt Tokens: preserving fine-grained image cues inside a frozen foundation model**

Training a visual force estimator from scratch risks overfitting to limited force datasets, whereas discarding pixels after mesh recovery blinds the model to subtle support cues. Following Visual Prompt Tuning, PACT freezes the 1.3B-parameter SAM 3D Body backbone and six-layer decoder and appends 35 learnable 1024-dimensional tokens—one for each of 35 SMPL-X surface contact points spanning heels, balls, toes, palms, fingers, knees, elbows, shoulders, torso, and head. An asymmetric attention mask prevents the original tokens from attending to the appended prompts, leaving the pretrained pose readout untouched. After each of the first five decoder layers, every contact-force token samples backbone features on a $5\times 5$ grid around its current projected 2D location (from the intermediate body readout), projects them together with positional embeddings, and adds them back to the token. This anchors each contact slot directly onto its local visual neighborhood while adding only 19.7M trainable parameters overall. Lightweight SMPL-X and weak-perspective camera heads are retrained on the pose token, and body shape is averaged across the video so shape jitter cannot masquerade as motion.

**2. World-Informed Pose Fusion: decoupling human dynamics from camera motion**

Camera-frame pose tokens and meshes conflate human acceleration with camera movement, which corrupts force inference whenever the camera pans or tracks the subject. PACT recovers camera poses and scene depth with VGGT-Ω and establishes metric world scale using the body itself as a ruler—computing the robust clip-level mean of the median log depth ratio between projected SMPL-X body vertices and the back-projected human depth cloud—thereby avoiding the flat-floor assumption used by prior world-grounded HMR methods. Once lifted to the world frame, PACT extracts 351 channels of kinematics expressed in each frame's local body frame (root-relative joint positions, 6D rotations, backward/forward joint angular rates, root linear and angular velocities, frame spacing, clip-mean shape, and camera geometry), ensuring invariance to world orientation. Concatenating and projecting these kinematics with the visual pose token yields a world-informed pose representation that preserves visual context while exposing true inertial motion.

**3. Temporal Transformer & Iterative Pose Refinement: joint reasoning across time and body supports**

Instantaneous poses cannot distinguish static hanging from explosive pushing, and the force at one limb depends on how other limbs share the load. PACT processes the world-informed pose token and 35 contact-force tokens through a three-block pre-norm temporal transformer (width 512, 8 heads). Each block first runs temporal self-attention per slot using rotary positional embeddings (RoPE) over elapsed time masked to $\pm 0.083\text{ s}$ (yielding a $\pm 0.25\text{ s}$ receptive field across three blocks), then runs cross-slot attention across all 36 slots within each frame. Crucially, a shared offset head refines the world trajectory after every block; the updated body is re-evaluated to recompute joint positions and velocities, which are fed back alongside current contact probabilities and body-frame gravity via a zero-initialized residual projection into the next block. At output, the contact head predicts sigmoid probabilities $\hat{c}_{t,k}$, while the force head regresses ungated forces $\tilde{\mathbf{f}}_{t,k}$ in body weights in the local body frame and converts them to gated world forces in newtons using root orientation $\mathbf{R}_t$ and shape-derived body mass $m$:

$$\hat{\mathbf{f}}_{t,k} = \hat{c}_{t,k}\,mg\,\mathbf{R}_{t}\,\tilde{\mathbf{f}}_{t,k}$$

Gating forces by predicted contact probability directly encodes the physical constraint that forces only act at active contacts, while iterative pose refinement suppresses per-frame jitter before accelerations are evaluated.

**4. Physics-Based Annotation & Dynamics Supervision: scaling training supervision without force sensors**

Because in-the-wild videos lack ground-truth contact forces, the authors build an offline annotation pipeline applicable to both synthetic sequences and internet videos. For real videos, SAM 3 tracks the subject, VGGT-Ω reconstructs a scene point cloud with normals, and Sapiens2 supplies 308 2D keypoints. A candidate point is labeled in contact under the union of a geometric rule (within 3 cm of the scene and drifting less than 8 cm over 0.35 s) and a physical test (solving a friction-cone least-squares problem to check whether the point must carry at least 2% body weight to explain the root wrench). Modeling the SMPL-X body as a 52-segment floating-base articulated rigid body with $45^\circ$ pyramidal friction cones, a four-pass kinematic-and-dynamic optimization jointly solves for smoothed motion and contact forces governed by the recursive Newton-Euler algorithm (RNEA):

$$\bm{\tau}_t = \mathbf{M}(\mathbf{q}_t)\ddot{\mathbf{q}}_t + \mathbf{b}(\mathbf{q}_t,\dot{\mathbf{q}}_t) + \mathbf{G}(\mathbf{q}_t) - \mathbf{J}(\mathbf{q}_t)^\top \mathbf{f}_t$$

Here $\bm{\tau}_t$ splits into the unactuated root residual force $\bm{\tau}_t^f$, root residual moment $\bm{\tau}_t^m$, and joint torques $\tau_{t,j}$. To resolve ambiguous load sharing across multiple limbs, joint torques are weighted by inverse maximum voluntary torque multipliers $\mu_j$, channeling load toward stronger joints when kinematics alone are indeterminate. Every contact and force pseudo-label is paired with a confidence weight derived from contact stillness and dynamic closure residuals, allowing the pipeline to annotate 5.5M frames of BEDLAM2 and 460k frames of a newly curated real-world climbing dataset (ClimbingVideos).

### Loss & Training
PACT is trained end-to-end with supervised multi-task terms and differentiable physics losses. The per-frame SMPL-X and camera heads use HMR 2.0 / CLIFF full-frame projection losses ($\mathcal{L}_{\text{body}}$); the refined trajectory is supervised on pelvis-relative 3D joints, 6D rotations, clip-mean and per-frame world root translation, and joint/root velocities ($\mathcal{L}_{\text{traj}}$); contacts use per-point normalized, confidence-weighted BCE ($\mathcal{L}_{\text{c}}$); forces combine Huber loss on active contacts, $L_1$ suppression on free points, plus magnitude ($\mathcal{L}_{\text{mag}}$) and net-force ($\mathcal{L}_{\text{net}}$) Huber terms; and the gravity head minimizes cosine distance against GeoCalib scene gravity. To enforce physical consistency between the predicted motion and gated forces, the model backpropagates a contact stillness loss ($\mathcal{L}_{\text{still}}$) and a differentiable RNEA physics loss:

$$\mathcal{L}_{\text{phys}} = \sum_t \left(\lambda_F\,\rho_{\delta_F}\!\left(\frac{\bm{\tau}_t^f}{mg}\right) + \lambda_T\,\rho_{\delta_T}\!\left(\frac{\bm{\tau}_t^m}{mg\ell}\right) + \lambda_J \sum_j \mu_j\,\frac{\tau_{t,j}^2}{(mg\ell)^2}\right)$$

Two careful gradient-detachment choices prevent degenerate shortcuts: the contact gate $\hat{c}_{t,k}$ is wrapped in `stop-gradient` inside $\mathcal{L}_{\text{phys}}$ so the network cannot zero out residuals by switching contacts off, and the body pose is detached in the joint-torque term so torque minimization only redistributes limb loads without distorting pose. Intermediate predictions from the first two transformer blocks are also supervised at weight 0.5. Models train on 120-frame clips (~25 fps for ClimbingVideos, 30 fps for BEDLAM2) using AdamW (weight decay 0.01, cosine schedule to $10^{-6}$, EMA evaluation). The final joint model starts from a 10-epoch BEDLAM2 checkpoint and fine-tunes for 5 epochs at learning rate $10^{-4}$ with balanced batches of 16 ClimbingVideos and 16 BEDLAM2 clips; inference handles arbitrary video lengths via 240-frame windows with 120-frame overlap.

## Key Experimental Results

### Main Results
PACT is evaluated on contact estimation (ClimbingVideos test set, the newly introduced sensorized bouldering benchmark ForceWall, and out-of-distribution RICH) and force estimation (ForceWall, Parkour, and OpenCap).

| Method | ClimbingVideos Prec. ↑ | ClimbingVideos Rec. ↑ | ClimbingVideos F1 ↑ | ForceWall Prec. ↑ | ForceWall Rec. ↑ | ForceWall F1 ↑ | RICH Prec. ↑ | RICH Rec. ↑ | RICH F1 ↑ |
|--------|------|------|------|------|------|------|------|------|------|
| BSTRO (Huang et al., 2022) | 0.472 | 0.518 | 0.494 | 0.840 | 0.454 | 0.590 | 0.800 | **0.937** | **0.863** |
| DECO (Tripathi et al., 2023a) | 0.435 | 0.594 | 0.502 | 0.821 | 0.548 | 0.658 | 0.736 | 0.751 | 0.744 |
| InteractVLM ("scene") | 0.419 | 0.503 | 0.457 | 0.830 | 0.604 | 0.699 | 0.833 | 0.855 | 0.844 |
| InteractVLM ("wall") | 0.738 | 0.849 | 0.789 | 0.820 | 0.676 | 0.741 | 0.785 | 0.669 | 0.722 |
| GVHMR (Shen et al., 2024) | 0.559 | 0.441 | 0.493 | 0.892 | 0.680 | 0.772 | 0.814 | 0.746 | 0.778 |
| PromptHMR (Wang et al., 2025b) | 0.504 | 0.517 | 0.510 | 0.852 | 0.706 | 0.772 | 0.790 | 0.814 | 0.802 |
| **PACT (Ours)** | **0.948** | **0.895** | **0.921** | **0.896** | **0.980** | **0.936** | **0.941** | 0.784 | 0.856 |

On ForceWall (four three-axis load-cell panels tilted at $0^\circ$, $16^\circ$, and $32^\circ$) and Parkour (vaults, pull-ups, and muscle-ups), PACT outperforms trajectory optimization (Li et al., 2019++), learned dynamics (PhysPT), and naive inverse dynamics by wide margins:

| Benchmark | Method | MPJPE [mm] ↓ | Avg. Force MAE [N] ↓ | Angle [°] ↓ | Corr ↑ | Share [pp] ↓ | Force Res. [bw] ↓ | Moment Res. [bw·m] ↓ |
|-----------|--------|------|------|------|------|------|------|------|
| ForceWall | SAM 3D Body | **42.8** | – | – | – | – | – | – |
| ForceWall | Li et al. (2019)++ | 137.4 | 141.4 | 21.2 | 0.243 | 18.5 | 0.384 | 0.113 |
| ForceWall | PhysPT | 86.7 | 167.8 | 21.4 | 0.169 | 28.0 | 0.785 | 0.080 |
| ForceWall | Inverse dynamics | 42.7 | 180.3 | 28.8 | 0.007 | 21.9 | **0.024** | 0.040 |
| ForceWall | **PACT (Ours)** | 49.1 | **85.5** | **14.4** | **0.725** | **8.7** | 0.167 | **0.038** |
| Parkour | SAM 3D Body | 68.9 | – | – | – | – | – | – |
| Parkour | Li et al. (2019)++ | 95.3 | 110.1 | 17.1 | 0.551 | **10.8** | 0.431 | 0.066 |
| Parkour | PhysPT | 73.1 | 128.2 | **10.3** | 0.156 | 32.7 | 0.891 | 0.092 |
| Parkour | Inverse dynamics | 68.7 | 170.6 | 23.8 | 0.527 | 18.7 | **0.042** | 0.073 |
| Parkour | **PACT (Ours)** | **66.3** | **102.4** | 16.7 | **0.712** | 14.6 | 0.283 | **0.044** |

On the OpenCap biomechanics benchmark, monocular PACT achieves 7.8 / 3.3 / 1.6 %bw (Vert. / AP / ML) on OC-Walking and 9.7 / 3.7 / 2.4 %bw on OC-All with true mass, decisively outperforming PhysPT (45.9 / 4.2 / 4.0 %bw), Li et al.++ (36.5 / 5.8 / 4.3 %bw), and OpenCap-mono (9.7 %bw vertical on OC-Walking), while matching or surpassing two-view musculoskeletal simulation OpenCap (11.4 / 3.5 / 3.8 %bw on OC-All). Notably, Appendix E.3 shows that PACT even surpasses the offline optimization pipeline that generated its training labels across ClimbingVideos, ForceWall (85.5 N vs. 94.5 N MAE; 0.725 vs. 0.654 Corr), and OpenCap.

### Ablation Study
Cumulative architectural ablations (trained on ClimbingVideos only) and training-data ablations evaluated on ForceWall:

| Config | MPJPE [mm] ↓ | Contact F1 ↑ | Force MAE [N] ↓ | Angle [°] ↓ | Corr ↑ | Share [pp] ↓ | Force Res. [bw] ↓ | Moment Res. [bw·m] ↓ |
|--------|------|------|------|------|------|------|------|------|
| Per-frame tokens & heads | 72.9 | 0.895 | 120.1 | 22.1 | 0.472 | 12.2 | 0.471 | 0.096 |
| + temporal transformer | 50.5 | 0.914 | 102.2 | 17.3 | 0.649 | 10.2 | 0.422 | 0.075 |
| + world-informed poses | 61.2 | 0.914 | 117.2 | 21.2 | 0.504 | 11.6 | 0.291 | 0.075 |
| + iterative refinement | 57.7 | 0.917 | 112.0 | 19.9 | 0.578 | 11.0 | 0.286 | 0.073 |
| + contact-force tokens | 55.4 | **0.936** | 96.0 | 18.1 | 0.711 | 8.9 | 0.240 | 0.076 |
| + physics loss (ClimbingVideos) | 56.6 | **0.936** | 87.5 | 15.0 | **0.729** | **8.6** | 0.155 | **0.037** |
| No contact head | 60.2 | – | 122.7 | 14.9 | 0.562 | 10.8 | 0.130 | 0.026 |
| Training: BEDLAM2 only | 60.0 | 0.561 | 153.0 | 16.4 | 0.410 | 24.2 | 0.445 | 0.051 |
| **Training: Both (full model)** | **49.1** | **0.936** | **85.5** | **14.4** | 0.725 | 8.7 | 0.167 | 0.038 |

### Key Findings
- **Contact-force tokens and physics supervision drive the largest force gains**: Adding the 35 visual prompt tokens lifts contact F1 from 0.917 to 0.936 and cuts force MAE from 112.0 N to 96.0 N (Corr from 0.578 to 0.711). Adding the differentiable RNEA physics loss further drops MAE to 87.5 N while roughly halving both root force and moment residuals (0.240 → 0.155 bw and 0.076 → 0.037 bw·m).
- **Removing the contact head collapses force accuracy**: Dropping the contact head and gating lowers physical residuals (0.130 bw) but degrades force MAE from 87.5 N to 122.7 N and correlation from 0.729 to 0.562, confirming that joint contact supervision prevents force leakage onto unsupported limbs.
- **Synthetic and real supervision are strongly complementary, and short temporal context suffices**: Training on flat-floor BEDLAM2 alone fails on climbing (0.561 F1, 153.0 N MAE), yet combining BEDLAM2 with ClimbingVideos lowers ForceWall MPJPE from 56.6 mm to 49.1 mm by offsetting noisy pseudo-pose labels. Appendix E.2 further shows that expanding the temporal attention window from $\pm 0.25\text{ s}$ to an unmasked 240-frame window shifts force MAE by only ~1.2 N, keeping inference linear in video length.
- **The learned student outperforms its optimization teacher**: On challenging in-the-wild YouTube clips with moving cameras, the offline annotation optimizer breaks down completely, whereas PACT leverages pretrained SAM 3D Body visual priors to predict plausible contacts and forces—and achieves 0.856 F1 zero-shot on RICH, nearly matching in-domain BSTRO (0.863).

## Highlights & Insights
- **Non-destructive prompting of a 3D human foundation model**: Appending asymmetrically masked contact-force tokens to a frozen 1.3B SAM 3D Body decoder and sampling $5\times 5$ local image features around projected contact points preserves in-the-wild generalization at just 19.7M trainable parameters. This pattern transfers cleanly to other interaction tasks such as hand-object force estimation, garment dynamics, or human-robot physical contact sensing.
- **Dual gradient detachment inside differentiable physics**: Naively backpropagating RNEA residuals invites degenerate solutions where the network turns contacts off to zero out forces or warps poses to minimize joint torques. Detaching contact gates in $\mathcal{L}_{\text{phys}}$ and detaching pose in the torque term cleanly separates physical responsibilities and is a practical recipe for physics-informed neural training.
- **Body-as-ruler world scaling and the ForceWall benchmark**: Aligning VGGT-Ω monocular reconstructions to metric scale via human mesh depth ratios removes the flat-ground dependency of prior world-frame HMR pipelines, while the four-panel, three-axis load-cell ForceWall benchmark fills a long-standing evaluation gap for non-planar, four-limb contact forces.

## Limitations & Future Work
- **Restricted to static rigid environments without handheld objects**: As noted in Appendix D, PACT neither models handheld objects (leaving lifting, carrying, and tool use out of scope) nor deformable supports such as mats, ropes, or trampolines. Extending the pipeline with 3D object tracking and compliant-surface physics is a natural next step.
- **Regression-to-the-mean in monocular mass estimation**: SMPL-X shape estimates compress subject mass toward the population mean (predicting 62.2 kg and 51.5 kg for the 72.5 kg and 48 kg ForceWall climbers). On OpenCap, supplying true mass further cuts OC-Walking vertical error from 11.8 to 7.8 %bw, pointing to value in anthropometric priors or optional scale/mass conditioning.
- **Rigid-body contact forces rather than musculoskeletal dynamics**: The model approximates the human body with 52 SMPL-X rigid segments and coarse voluntary torque weights $\mu_j$ (which understate climber finger strength) and does not estimate internal muscle activations; migrating toward biomechanical skeletons like SKEL could bridge this gap. In addition, ForceWall pose MPJPE (49.1 mm) slightly trails raw SAM 3D Body (42.8 mm), indicating a mild trade-off between physical smoothing and single-frame fit.

## Related Work & Insights
- **vs PhysPT (Zhang et al., 2024) & D&D (Li et al., 2022a)**: Both learned dynamics baselines compress video into motion-only trajectories before regressing forces, losing visual evidence of surrounding supports and focusing largely on flat-floor foot contacts. PACT retains pixel-level visual features inside a unified end-to-end architecture and cuts force MAE by more than half on ForceWall and OpenCap.
- **vs Li et al. (2019) Trajectory Optimization**: Classical monocular optimization depends on separate 2D keypoints and contact detectors per clip and easily diverges under moving cameras or noisy front-end estimates. PACT repositions physics optimization as an offline label generator and distills it into a fast feed-forward model that generalizes beyond the optimizer's own failure regimes.
- **vs BSTRO / DECO / InteractVLM**: Existing image-based human-scene contact detectors rely on scarce manual or scan-derived contact datasets and predict only surface masks without forces. PACT scales contact and force supervision across videos via geometric-plus-physical labeling while matching in-domain contact accuracy zero-shot on RICH.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First end-to-end framework to jointly learn 3D human pose, full-body contacts, and 3D contact forces directly from monocular video by prompting a frozen 3D human foundation model with differentiable RNEA supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Introduces both a sensorized climbing benchmark (ForceWall) and a 460k-frame real-world dataset (ClimbingVideos), backed by six-benchmark evaluations, thorough ablations, and direct student-vs-teacher comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-paced main narrative paired with unusually transparent appendices covering optimization weights, confidence formulas, hardware calibration, and limitations.
- Value: ⭐⭐⭐⭐⭐ Provides a scalable data-generation paradigm, a hardware-grounded benchmark, and a strong end-to-end baseline for video-based human dynamics, sports biomechanics, and robot learning from human video.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] CryptoFace: End-to-End Encrypted Face Recognition](../../CVPR2025/human_understanding/cryptoface_end-to-end_encrypted_face_recognition.md)
- [\[CVPR 2025\] WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild](../../CVPR2025/human_understanding/wilor_end-to-end_3d_hand_localization_and_reconstruction_in-the-wild.md)
- [\[CVPR 2026\] MatchED: Crisp Edge Detection Using End-to-End, Matching-based Supervision](../../CVPR2026/human_understanding/matched_crisp_edge_detection_using_end-to-end_matching-based_supervision.md)
- [\[CVPR 2026\] UniLS: End-to-End Audio-Driven Avatars for Unified Listening and Speaking](../../CVPR2026/human_understanding/unils_end-to-end_audio-driven_avatars_for_unified_listening_and_speaking.md)
- [\[ICLR 2027\] IMU4D: 4D Human-Object Understanding from Wearable IMUs](imu4d_4d_human-object_understanding_from_wearable_imus.md)

</div>

<!-- RELATED:END -->
