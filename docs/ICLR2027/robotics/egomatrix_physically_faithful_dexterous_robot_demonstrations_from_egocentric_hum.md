---
title: >-
  [Paper Note] EgoMatrix: Physically Faithful Dexterous Robot Demonstrations from Egocentric Human Videos
description: >-
  [ICLR 2027][Robotics & Embodied AI][Dexterous Manipulation] An end-to-end data engine that converts monocular egocentric human videos into physically executable bimanual dexterous robot trajectories and cross-background synchronized observation videos, reaching 54.84% simulation transfer success vs. 14.52% for the strongest baseline.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Dexterous Manipulation
  - Egocentric Video
  - Hand-Object Reconstruction
  - Reinforcement Learning
date: 2026-12-19
content_hash: 77bfc3301d327b2d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum/) for clean math rendering, diagrams, and cross-venue search.

# EgoMatrix: Physically Faithful Dexterous Robot Demonstrations from Egocentric Human Videos

**Conference**: ICLR 2027  
**arXiv**: [2610.18822](https://arxiv.org/abs/2610.18822)  
**OpenReview**: [https://openreview.net/forum?id=YNP2cX7hVN](https://openreview.net/forum?id=YNP2cX7hVN)  
**Paper**: [Project Page](https://spikew726.github.io/EgoMatrix/)  
**Area**: Robotics & Embodied AI  
**Keywords**: dexterous manipulation, egocentric video, hand-object reconstruction, reinforcement learning transfer, robot demonstration synthesis  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum/](https://en.papernotes.org/ICLR2027/robotics/egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum/)  

## TL;DR
EgoMatrix is an end-to-end data engine that converts monocular egocentric human videos into hardware-replayable bimanual dexterous robot trajectories and physically faithful, cross-background observation videos via contact-aware 3D hand-object reconstruction, lightweight retargeting with bimanual RL, and joint simulation rendering, achieving 54.84% end-to-end transfer success across 62 demonstrations versus 14.52% for the strongest baseline.

## Background & Motivation
Training generalizable dexterous manipulation policies requires large datasets that tightly pair visual observations with multi-fingered robot actions. While teleoperation and motion capture yield high-quality demonstrations, specialized hardware and operator effort make them expensive to scale. Monocular egocentric human videos provide an abundant, diverse alternative, yet converting them into reliable robot demonstrations faces two major bottlenecks. First, monocular RGB suffers from inherent 3D scale, depth, and relative-placement ambiguity: prior systems such as DexImit and Do As I Do can match 2D image projections while still leaving hand-object gaps or severe interpenetration that break physical contacts during transfer. Second, even after a task is reproduced in simulation, synthesizing matching visual observations remains difficult—approaches like EgoEngine, Kiwi-Edit, or generative image editors such as GPT-6 Astra either retain the original object pixels or edit only the hands in image space, leaving depicted contacts, object motion, and viewpoint geometry inconsistent with the actual robot trajectory.

The core tension is that downstream physical transfer does not require exact metric scene recovery so much as manipulation-relevant relative hand-object geometry and clean contact; similarly, visual policy learning does not benefit from purely image-level hand replacement, but from observations whose 3D geometry and contacts are strictly synchronized with the executed state-control records. Optimizing isolated hand pose accuracy or decoupling visual synthesis from physics execution fails to deliver both executable trajectories and faithful observations.

EgoMatrix closes this loop by treating reconstruction, physics transfer, and visual synthesis as one unified engine. Reconstruction anchors scene scale to MANO human-hand geometry and focuses optimization on relative contact; transfer uses those refined interaction references to train a bimanual RL policy in simulation; and observation synthesis jointly renders the robot hands and manipulated objects directly from the successful rollout, reusing the exact same physics trajectory across arbitrary task-compatible target workstations via support-plane rigid alignment. **Core idea: build a three-stage contact-aware monocular reconstruction pipeline (hand-anchored initialization, multi-start pose refinement, and local contact refinement) to drive bimanual dexterous RL transfer, then jointly render robot hands and objects from successful simulation rollouts and transfer them across diverse backgrounds via a single SE(3) support-plane alignment.**

## Method

### Overall Architecture
Given a monocular egocentric human manipulation video, EgoMatrix outputs bimanual dexterous state-control trajectories directly replayable on physical robots along with frame-synchronized robot observation videos in both the source scene and diverse target workstation backgrounds. The pipeline proceeds through four core stages: hand-anchored initialization establishes a shared scene scale, coarse poses, and sustained contact intervals; multi-start pose refinement resolves surface-association ambiguities on concave or multi-layered objects; local contact refinement fixes object trajectories and optimizes wrist and finger articulation against stabilized canonical-space contacts; finally, lightweight keypoint retargeting and bimanual PPO in Isaac Lab reproduce the task in simulation, from which robot hands and objects are jointly rendered, composited with simulated shadows, and rigidly mapped to target backgrounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Monocular Egocentric Human Video"] --> S1["Hand-Anchored Initialization<br/>MANO scale anchor + coarse poses + contact intervals"]
    S1 --> S2["Multi-Start Pose Refinement<br/>ray-guided starts + annealed contact loss + 2nd-order DP"]
    S2 --> S3["Local Contact Refinement<br/>canonical DBSCAN targets + GRASP opposition"]
    S3 --> S4["Bimanual Transfer & Joint Rendering<br/>keypoint retargeting + Isaac Lab PPO + SE(3) bg transfer"]
    S4 --> Out["Replayable Trajectories + Multi-Background Videos"]
```

### Key Designs

**1. Hand-Anchored Initialization: unifying camera, depth, and object scale via human-hand priors**

Without external calibration, monocular depth maps, camera trajectories, and reconstructed object meshes live in inconsistent scale spaces. EgoMatrix extracts hand and object masks with SAM 3.1, unscaled canonical object meshes with SAM 3D, shared camera intrinsics and monocular depth with MoGe-3, and MANO hand trajectories with HaWoR. Exploiting the physical human-size prior encoded in MANO, the system robustly aggregates the log-depth difference between rendered MANO surfaces and MoGe-3 depth over overlapping visible hand pixels to estimate a single sequence-wide scale factor $s_{\mathrm{seq}}$. Back-projecting the scaled depth within object masks yields a uniform scale for each object mesh, while feeding the same aligned depth into HaWoR's DROID-SLAM module puts camera translation in the exact same metric scale.

Using these scaled assets, FoundationPose augmented with SpatialTracker rigid-motion hypotheses initializes and tracks 6D object poses (falling back to translation-only refinement or propagated poses under heavy hand occlusion to avoid sudden jumps). A lightweight alignment then fixes the right hand and optimizes frame-wise translations of the left hand and both objects under 2D mask/silhouette consistency, pairwise local-patch depth ordering and relative depth-gap constraints, and temporal smoothing. Meanwhile, HACO contact probabilities are combined with hand-object mask proximity, median-filtered, and thresholded (support threshold 0.38, high-confidence threshold 0.68) to detect sustained contact intervals per hand, while background normals and non-contact frames estimate gravity and a shared tabletop support plane.

**2. Multi-Start Pose Refinement: escaping wrong surface associations via ray-rank diversity**

On concave or thin-walled multi-layered objects such as bowls, boxes, or tool handles, a camera ray through a high-confidence HACO contact vertex ($p > 0.8$) intersects multiple object surfaces, and normal compatibility alone cannot disambiguate them. Single-start local refinement therefore gets trapped in incorrect surface associations. Keeping MANO articulation fixed, EgoMatrix scans hand translations along the camera-to-hand-centroid ray over $[-85, 85]$ mm in 5 mm increments for each contact frame. Each candidate offset is represented by a per-patch histogram of selected ray-intersection ranks and hit ratios over fixed MANO mesh patches, and a greedy selector starting from zero offset picks 5 starts that maximize surface-association diversity while penalizing large vertex-to-surface distances.

Each start independently refines the rigid poses of the wrist and its bound object under an annealed contact objective:

$$\mathcal{L}_{\mathrm{coarse}}^{(k,s)} = \mathcal{L}_{\mathrm{base}} + \lambda_{\mathrm{c}}\left[\eta_{s}\mathcal{L}_{\mathrm{ray}}^{(k)} + (1-\eta_{s})\mathcal{L}_{\mathrm{surf}}\right]$$

Here $\mathcal{L}_{\mathrm{base}}$ aggregates source-view silhouette, relative depth, bidirectional penetration, and tabletop support terms, while $\eta_s$ decays from 1 to 0 so candidate-specific ray targets $\mathcal{L}_{\mathrm{ray}}^{(k)}$ steer each start toward its distinct surface association before all starts converge under the same nearest-surface objective $\mathcal{L}_{\mathrm{surf}}$. Valid candidates are scored with a common geometric cost and stitched into a temporally coherent sequence via second-order dynamic programming (unary, pairwise relative-state, and acceleration terms), followed by a world-frame temporal smoothing pass.

**3. Local Contact Refinement: canonical-space contact stabilization and GRASP opposition supplementation**

Because rigid-pose refinement freezes finger articulation, residual interpenetration, displaced contacts, and small gaps still remain and can cause grasp slippage or object ejection in physics simulation. The third stage fixes object poses and jointly optimizes wrist pose and all 15 MANO joint rotations. On contact frames, camera rays cast through temporally filtered HACO vertices keep intersections within 15 mm in ray depth that satisfy opposing-normal compatibility ($-\mathbf{n}_h^\top \mathbf{n}_o > 0.5$). Transformed into canonical object space following C2Dex, observations within locally stable segments are clustered with DBSCAN ($\epsilon=5$ mm, minimum 3 samples), and the dominant cluster's medoid serves as the stable object-side target so it stays strictly on the mesh surface.

When stabilized contacts lack sufficient opposing support, EgoMatrix supplements region-aware contacts based on the pad, palm, and side opposition types of the GRASP taxonomy, prioritizing vertices by HACO confidence. The patch-balanced contact attraction loss is written concisely as:

$$\mathcal{L}_{\mathrm{contact}} = \frac{1}{|\mathcal{T}_{h}^{\mathrm{c}}|}\sum_{t\in\mathcal{T}_{h}^{\mathrm{c}}}\sum_{i\in\mathcal{C}_{t}} w_{t,i}\left\|\mathbf{v}_{t,i}-\mathbf{y}^{*}_{t,i}\right\|_{2}^{2}$$

and is minimized jointly with bidirectional signed-distance penetration penalties (hand-to-object and object-to-hand), anatomical joint limits, second-order temporal smoothness, and table-clearance terms; non-contact frames disable contact attraction while keeping penetration and regularization active.

**4. Bimanual Transfer & Joint Rendering: physics-driven visual observations and SE(3) background transfer**

To transfer the refined human trajectories to dexterous robot hands, EgoMatrix deliberately uses lightweight keypoint-based retargeting with fixed semantic correspondences between MANO joints/fingertips and robot-hand links, minimizing forward-kinematics keypoint distances subject to joint limits, wrist-orientation, smoothness, and table-clearance regularization. Adopting ManipTrans without its pretrained imitator, a joint bimanual PPO policy is trained directly in Isaac Lab using the retargeted trajectory for reference-state initialization and the reconstructed MANO/object trajectories as tracking references (with hand/object tracking, contact, and power rewards). Rolling out the learned policy yields physically executable bimanual trajectories with complete state and control records.

Rather than editing pixels over the original object, EgoMatrix replays the successful simulation rollout and jointly renders the robot hands and reconstructed objects under the source camera intrinsics and poses. Human hands, arms, and original objects are removed from the source video via SAM 3.1 masks and SVOR video inpainting, and tabletop shadow attenuation is computed from the linear-intensity ratio of paired simulator renders with and without the foreground before binary compositing:

$$I_{t}^{\mathrm{syn}} = M_{t}^{\mathrm{sim}}\odot I_{t}^{\mathrm{sim}} + \left(1-M_{t}^{\mathrm{sim}}\right)\odot \widetilde{I}_{t}^{\mathrm{bg}}$$

To generalize the same demonstration across diverse backgrounds, source and target task frames are defined from each scene's support plane and initial object placement to obtain a single rigid transform $\mathbf{T}_{B\leftarrow A}\in\mathrm{SE}(3)$. Equivalently transforming the target camera back into the source task frame re-renders the exact same robot-object interaction under the target viewpoint and background without rescaling or per-frame realignment.

### Loss & Training
- **Multi-start pose refinement bounds**: wrist corrections are capped at $100\text{ mm} / 10^\circ$ and object corrections at $50\text{ mm} / 12^\circ$; greedy start selection uses $\lambda_q=0.05$ and retains 5 starts per contact frame.
- **Local contact refinement**: each hand is optimized independently with Adam for 1000 iterations using learning rates $0.001$ (wrist translation), $0.005$ (wrist rotation), and $0.0055$ (15 MANO joint rotations), with residual bounds of $60\text{ mm}$, $0.35\text{ rad}$, and $0.45\text{ rad}$ per joint.
- **Simulation & rendering rates**: physics simulation runs at 120 Hz, PPO control at 60 Hz, and synthesized video rendering at 30 Hz (sampling every second control state while preserving the full 60 Hz state-control log).
- **Hardware deployment**: transferred trajectories are replayed directly on two physical bimanual platforms—dual UR5e arms with XHand dexterous hands and a Rainbow Robotics RB-Y1 dual-arm robot with XHands.

## Key Experimental Results

### Main Results
End-to-end video-to-robot trajectory transfer is evaluated on 62 demonstrations across TACO (4 tasks, 37 demos), OakInk2 (2 tasks, 14 demos), and a self-collected suite (11 tasks, 11 demos). On public benchmarks, a rollout succeeds if aligned simulated object translation and rotation errors stay within $0.10\text{ m}$ and $1.0\text{ rad}$ throughout the task; self-collected rollouts are manually judged for valid grasp and task completion.

| Dataset | Task | DexImit* | Do As I Do | Ours (EgoMatrix) |
|---------|------|----------|------------|------------------|
| TACO | brush, brush, bowl | 7.14% (0.5/7) | 28.57% (2/7) | **71.43% (5/7)** |
| TACO | cut, knife, bowl | 20.83% (2.5/12) | 0.00% (0/12) | **33.33% (4/12)** |
| TACO | screw, screwdriver, box | 0.00% (0/11) | 9.09% (1/11) | **45.45% (5/11)** |
| TACO | smear, glue gun, box | 0.00% (0/7) | 0.00% (0/7) | **57.14% (4/7)** |
| OakInk2 | stir spoon/rod | 0.00% (0/8) | 25.00% (2/8) | **62.50% (5/8)** |
| OakInk2 | rearrange tableware | 0.00% (0/6) | 16.67% (1/6) | **50.00% (3/6)** |
| Self-Collected | All 11 tasks | 45.45% (5/11) | 27.27% (3/11) | **72.73% (8/11)** |
| **Overall** | **All 62 demos** | 12.90% (8/62) | 14.52% (9/62) | **54.84% (34/62)** |

> Note: DexImit receives 0.5 credit when only one hand-object trajectory succeeds; requiring both hands to succeed gives DexImit 0% on all public-dataset tasks.

For HOI reconstruction, EgoMatrix ranks first on 8 of 10 metrics on TACO and 6 of 10 on OakInk2, leading on object geometry, trajectory accuracy, and physical stability:

| Dataset | Method | CD (cm) ↓ | F@5 (%) ↑ | $\text{MPJPE}_{\text{RA}}$ (mm) ↓ | ATE (cm) ↓ | RTE (cm) ↓ | $\text{CD}_h$ (cm) ↓ | SD (cm) ↓ | $D_{\mathrm{pen}}^{\max}$ (mm) ↓ |
|---------|--------|-----------|-----------|-----------------------------------|------------|------------|----------------------|-----------|----------------------------------|
| TACO | G-HOP | 2.54 | 30.87 | 37.28 | 38.35 | 7.69 | 37.66 | 9.23 | 1.84 |
| TACO | GHOST | 2.16 | 44.32 | 37.05 | 16.01 | 1.60 | 23.60 | 5.42 | 17.87 |
| TACO | DexImit | 0.64 | 83.08 | 29.12 | 8.43 | 1.35 | 17.35 | 10.39 | **0.35** |
| TACO | Do As I Do | 0.61 | 84.81 | **22.16** | 4.99 | 1.42 | 6.00 | 4.63 | 3.69 |
| TACO | **EgoMatrix** | **0.56** | **86.27** | 23.07 | **3.35** | **0.70** | **4.06** | **2.62** | 2.64 |
| OakInk2 | G-HOP | 1.55 | 42.36 | 27.39 | 46.08 | 3.44 | 11.63 | 9.51 | 0.45 |
| OakInk2 | GHOST | 1.61 | 50.78 | 29.13 | 8.09 | 1.16 | 18.63 | 2.54 | 21.18 |
| OakInk2 | DexImit | 1.20 | 71.47 | 25.27 | 12.55 | 1.57 | 30.71 | 9.66 | **0.18** |
| OakInk2 | Do As I Do | 0.59 | 84.61 | 24.04 | 8.93 | 1.79 | 16.52 | 4.91 | 1.70 |
| OakInk2 | **EgoMatrix** | **0.57** | **87.75** | **20.47** | **2.52** | **0.56** | 14.10 | 2.52 | 1.81 |

For target-background visual fidelity (Fréchet distance over 52 frames per domain against real-robot egocentric observations, lower is better), EgoMatrix outperforms GPT-6 Astra on three of four feature spaces—ResNet18 (100.23 vs. 119.81), VGG16 (414.66 vs. 711.24), and DreamSim (0.4975 vs. 0.5934)—while trailing slightly on DINOv2 (253.15 vs. 240.54) and beating raw human frames by a wide margin (273.10 / 1003.64 / 468.06 / 1.0178).

### Ablation Study
Cumulatively adding the two refinement stages on self-collected tasks and TACO isolates their impact on interaction metrics and downstream transfer success:

| Config | Self Succ. (%) ↑ | TACO Succ. (%) ↑ | $\text{MPJPE}_{\text{RA}}$ (mm) ↓ | $\text{CD}_h$ (cm) ↓ | SD (cm) ↓ | $D_{\mathrm{pen}}^{\max}$ (mm) ↓ | Note |
|--------|------------------|------------------|-----------------------------------|----------------------|-----------|----------------------------------|------|
| Hand-Anchored Init. | 18.18 | 5.41 | **21.97** | 7.14 | 4.00 | 3.82 | Strong isolated hand pose, but very poor transfer |
| + Multi-Start Refinement | 36.36 | 27.03 | 23.17 | 4.24 | 3.31 | **1.51** | Fixes coarse misalignments; 5x TACO success |
| + Local Contact Refinement (full model) | **72.73** | **48.65** | 23.07 | **4.06** | **2.62** | 2.64 | Closes contact gaps; nearly doubles success again |

### Key Findings
- **Isolated hand-pose accuracy does not predict manipulation transferability**: Hand-Anchored Initialization already achieves a better $\text{MPJPE}_{\text{RA}}$ (21.97 mm) on TACO than every external baseline, yet yields only 5.41% transfer success. Adding both contact-aware stages trades away ~1.1 mm of root-aligned hand error while cutting $\text{CD}_h$ from 7.14 cm to 4.06 cm and simulation displacement SD from 4.00 cm to 2.62 cm, boosting TACO transfer success 9x to 48.65% and self-collected success to 72.73%.
- **Interaction metrics must be read together**: DexImit attains the lowest $D_{\mathrm{pen}}^{\max}$ on both benchmarks (0.35 mm and 0.18 mm), yet suffers severe $\text{CD}_h$ (17.35 / 30.71 cm) and SD (10.39 / 9.66 cm) because keeping the hand far from the object avoids penetration while preventing valid grasps.
- **Joint 3D rendering handles viewpoint changes better than generative editing**: When adapting to a target workstation viewpoint, GPT-6 Astra tends to copy the source object's 2D screen size and placement and distorts the bimanual arm configuration, whereas EgoMatrix re-renders the exact simulated robot-object geometry from the target camera, aligning much closer to real-robot feature distributions.

## Highlights & Insights
- **Manipulation-first reconstruction objective**: Rather than chasing exact metric recovery from uncalibrated monocular RGB, anchoring scale on MANO hands and spending optimization capacity on relative contact and opposition support directly unlocks physics transfer, as cleanly demonstrated by the 9x success jump in the ablation study.
- **Ray-intersection rank histograms for multi-start exploration**: Instead of blind random restarts on concave or multi-layered objects, characterizing candidate offsets by patch-wise ray-intersection rank distributions, annealing candidate-specific ray targets into a shared surface loss, and stitching with second-order DP is an elegant discrete-to-continuous recipe transferable to other local-minima-prone 3D registration and grasp-pose problems.
- **Simulate-then-jointly-render with SE(3) background reuse**: Rendering both robot hands and objects from a verified physics rollout eliminates visual-physical desynchronization and lets a single simulated execution populate paired training data across arbitrary target workstations at negligible extra simulation cost.

## Limitations & Future Work
- **Per-demonstration computational overhead**: Running segmentation, 3D mesh reconstruction, multi-start optimization, local contact refinement, per-clip Isaac Lab PPO training, and video inpainting is heavy; replacing per-clip RL with a generalizable pretrained bimanual tracker or faster feed-forward initialization would aid large-scale data generation.
- **Monocular depth and severe occlusion ceiling**: Even with contact refinement, heavy occlusion or thin/specular objects still cause failures (54.84% overall end-to-end success); incorporating sparse keyframe depth or lightweight multi-view cues could further raise yield.
- **No closed-loop downstream policy training evaluation yet**: The paper validates hardware trajectory replay and feature-space visual alignment, but does not yet train a visuomotor policy or VLA on the synthesized multi-background dataset to measure real-robot generalization gains.
- **No target-scene re-simulation during background transfer**: Background transfer reuses the source physics states through a single rigid transform assuming a compatible unobstructed tabletop, so adding lightweight collision checking or re-simulation against target-scene geometry is a natural extension.

## Related Work & Insights
- **vs DexImit / Do As I Do**: Recent monocular human-to-dexterous transfer pipelines still suffer from hand-object gaps and interpenetration on complex bimanual tool-use tasks (12.90% and 14.52% overall success); EgoMatrix raises end-to-end success to 54.84% via multi-start pose refinement and canonical-space local contact refinement at the cost of a heavier multi-stage pipeline.
- **vs EgoEngine / Kiwi-Edit / GPT-6 Astra**: Image- and video-level observation synthesis methods either keep source object pixels (EgoEngine) or rely on generative editing models (Kiwi-Edit, GPT-6 Astra) that drift from robot trajectories under contact and viewpoint shifts; EgoMatrix guarantees 3D contact synchronization by jointly rendering robot hands and objects from simulation, though visual photorealism remains bounded by mesh reconstruction and simulator rendering quality.
- **vs C2Dex / ManipTrans**: EgoMatrix builds directly on C2Dex's canonical-space contact stabilization and ManipTrans's reference-tracking bimanual RL, extending them with ray-diversity multi-start search, GRASP opposition supplementation, and an end-to-end cross-background observation synthesis engine.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively integrates contact-aware reconstruction, bimanual RL transfer, and cross-background joint rendering, with standout ray-rank multi-start exploration and SE(3) demonstration reuse.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough evaluation across 62 demonstrations from TACO, OakInk2, and self-collected tasks, plus ablations, feature-space fidelity, and dual-platform hardware replay; only downstream policy training is missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, sharp problem framing, and comprehensive mathematical and protocol details across the main paper and appendices.
- Value: ⭐⭐⭐⭐⭐ Directly tackles both the data scarcity and visual-action mismatch bottlenecks in dexterous manipulation, offering a practical blueprint for turning egocentric human videos into workstation-specific robot data.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Dex-One2Many: Learning Dexterous Manipulation from a Single Human Demonstration](dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] DiscoDemo: Discovering Efficient and Diverse Robot Demonstrations for Imitation Learning](discodemo_discovering_efficient_and_diverse_robot_demonstrations_for_imitation_l.md)
- [\[NeurIPS 2026\] METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model](../../NeurIPS2026/robotics/metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-.md)
- [\[ICML 2026\] Moving Out: Physically-grounded Human-AI Collaboration](../../ICML2026/robotics/moving_out_physically-grounded_human-ai_collaboration.md)

</div>

<!-- RELATED:END -->
