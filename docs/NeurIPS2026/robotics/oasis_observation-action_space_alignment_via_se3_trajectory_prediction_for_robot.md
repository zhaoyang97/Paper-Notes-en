---
title: >-
  [Paper Note] OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Robotics][Visuomotor Policies] OASIS bridges the representation gap between observation and action spaces by predicting camera-frame SE(3) end-effector trajectories as geometric inductive bias.
tags:
  - Robotics
  - Robotics
  - Visuomotor Policies
  - SE(3) Trajectory
  - 3D Manipulation
date: 2026-10-27
content_hash: 4bc8f250320b2a9a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/) for clean math rendering, diagrams, and cross-venue search.

# OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25829](https://arxiv.org/abs/2605.25829)  
**OpenReview**: [https://openreview.net/forum?id=PGq5jFALJa](https://openreview.net/forum?id=PGq5jFALJa)  
**Project page**: [OASIS](https://npuhandsome.github.io/OASIS_web)  
**Area**: Robotics
**Keywords**: robotic manipulation, visuomotor policies, observation-action alignment, SE(3) trajectory prediction, 3D spatial reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/](https://en.papernotes.org/NeurIPS2026/robotics/oasis_observation-action_space_alignment_via_se3_trajectory_prediction_for_robot/)  

## TL;DR
OASIS supervises the hidden states used by its action decoder with camera-frame $SE(3)$ end-effector trajectories, averaging 97.6% success across four LIBERO suites and 89.2% across three real-robot suites.

## Background & Motivation
Seeing a cup and its holder does not tell a robot which way to turn the handle to hang it. Standard vision-language-action (VLA) models pass multimodal features directly to an action decoder. Feature-enhanced VLAs can add depth or image-plane trajectories, while world action models (WAMs) predict future images or visual features. These signals can help locate the target or describe a future scene without making it possible to read out the desired 3D position and orientation of the end effector at each step.

The distinction is whether the predicted representation exposes poses, not whether it has a time dimension. **Core idea: supervise the intermediate hidden states with a camera-frame $SE(3)$ end-effector trajectory, then pass those states to the action decoder to handle relative motion and gripper timing.**

## Method

### Overall Architecture
The 3D-aware Feature Encoder extracts semantic and metric-depth features from third-person and wrist RGB views and a language instruction. The $SE(3)$ Trajectory Predictor builds hidden states for the next 8 steps, and a linear pose head reads out the target trajectory in the third-person camera frame. The Action Decoder reads the pose-supervised hidden states, not the six-dimensional outputs of the pose head. It combines them with the current robot state and outputs a chunk of the same length containing 6-DoF relative motions and gripper commands. Dashed arrows show training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Two RGB views and instruction"] --> Enc["3D-aware Feature Encoder"]
    Enc --> Pred["SE(3) Trajectory Predictor"]
    Pred -->|Pose-supervised hidden states| Dec["Action Decoder"]
    Pred --> Pose["Linear Pose Head<br/>Camera-frame readout"]
    Demo["Demos: camera-frame targets"] -.-> Pose
    State["Current robot state"] --> Dec
    Dec --> Out["8 relative motions<br/>with gripper commands"]
    Act["Demos: action labels"] -.-> Out
```

### Key Designs

**1. 3D-aware Feature Encoder: Add physical distance cues to language-grounded targets**

A vision-language model with a Qwen2.5-0.5B backbone and DINOv2 and SigLIP vision encoders provides visual and language tokens. A frozen DA3METRIC-LARGE extracts multiscale metric-depth features from RGB. After projection to a shared hidden dimension, the streams are concatenated along the token dimension as $\mathbf h_t^{3D}=[\mathbf h_t^l,\mathbf h_t^v,\mathbf h_t^d]$. Depth is estimated from RGB, not read from an additional depth sensor. It adds a distance scale: targets that appear close together in the image can still require different amounts of end-effector travel.

**2. SE(3) Trajectory Predictor: Make position and orientation readable at each future step**

Eight learnable trajectory queries pass through a 4-layer Transformer, exchanging temporal information through self-attention with rotary position embeddings (RoPE) and cross-attending to the encoder tokens. A linear head reads 3D position and an axis-angle vector $\boldsymbol\theta$ from each step's hidden state $\mathbf h_{\mathrm{traj}}$. The exponential map $\mathbf R=\exp([\boldsymbol\theta]_\times)$ always gives a valid $SO(3)$ rotation, but is not globally one-to-one. For tabletop manipulation, the paper assumes that target and predicted orientations remain in the canonical chart $\|\boldsymbol\theta\|<\pi$. The coordinate-space $\ell_1$ loss is not a rotation geodesic distance, and the linear head does not enforce the chart bound by construction.

In §3.2, alignment means that the target pose can be read out at each step up to a fixed left-multiplying rigid transform. If a true pose $T_i$ has readout $T_i^c=G T_i$, and adjacent poses (including the current pose for the first step) are expressed using the same $G$, then

$$
(T_i^c)^{-1}T_{i+1}^c=(G T_i)^{-1}(G T_{i+1})=T_i^{-1}T_{i+1}.
$$

The common transform cancels from the relative pose under these ideal conditions of exact poses and a shared frame. This is not a sufficiency theorem for successful control or a guarantee of robustness to camera motion. Training uses third-person camera extrinsics to convert world-frame demonstrations into pose labels; the extrinsics are not a policy input at deployment. Camera-frame prediction relieves the predictor of directly fitting world coordinates but does not eliminate frame differences from practical decoding.

**3. Action Decoder: Generate executable actions from pose-supervised hidden states**

Eight action queries in a 2-layer Transformer cross-attend to the trajectory hidden states and a projection of the current robot state. That 7-dimensional state includes position, rotation and gripper state; the output deltas describe relative translation and rotation, with a separate gripper command at each step. The hidden states can carry task information not read out by the linear pose head, letting the decoder learn to handle prediction noise, contact and gripper timing. When hanging a cup, for instance, the trajectory provides a direction for approaching the holder, but the timing of gripper release cannot be recovered from adjacent rigid-body poses alone. Appendix B.3 shows that the particular geometric converter tested was insufficient, not that all analytic or hybrid controllers would fail.

### Loss & Training
Two per-step averaged $\ell_1$ losses compare predictions with demonstrations: the trajectory loss compares camera-frame position and axis-angle coordinates; the action loss compares 6-DoF relative motions and gripper commands.

$$
\mathcal L_{\mathrm{total}}=0.1\mathcal L_{\mathrm{traj}}+\mathcal L_{\mathrm{act}}.
$$

Of 1.73B total parameters, 0.18B are trainable. The vision-language model is LoRA-tuned, the depth model stays frozen, and the predictor, decoder and projections are trained from scratch. Simulation training uses 50,000 steps per suite, 4 NVIDIA A800 GPUs, global batch size 64, and AdamW with a learning rate of $2\times10^{-4}$, 5,000 warmup steps and a cosine schedule. The policy does not use large-scale robotic pretraining, but both the vision-language and depth backbones are pretrained.

## Key Experimental Results

### Main Results
LIBERO has 10 tasks per suite and 50 evaluation rollouts per task. CALVIN trains on environments A, B and C and tests 1,000 instruction chains in unseen environment D, with up to 5 consecutive tasks and no intermediate reset. The paper averages OASIS results over 3 random seeds; baseline values come from the original papers, not a common retraining run. OASIS uses RGB as visual input; the CALVIN table also includes 3D Diffuser Actor, which uses calibrated multi-view RGB-D.

| Benchmark / Suite | Metric | OASIS | Best Comparator (paper Tables 1–2) | Difference (OASIS − comparator) |
|---|---|---|---|---|
| LIBERO-Spatial | Success Rate (%) | **99.0** | 97.6 (QDepth-VLA) | +1.4 pp |
| LIBERO-Object | Success Rate (%) | **98.8** | 98.8 (π0 / Unified-VLA) | Tied |
| LIBERO-Goal | Success Rate (%) | **97.4** | 95.8 (π0) | +1.6 pp |
| LIBERO-Long | Success Rate (%) | **95.2** | 94.0 (Unified-VLA) | +1.2 pp |
| **LIBERO Average** | **Mean Success Rate (%)** | **97.6** | 95.5 (Unified-VLA) | **+2.1 pp** |
| CALVIN (ABC→D) | First-task Success Rate (%) | 98.1 | 98.9 (Unified-VLA) | −0.8 pp |
| CALVIN (ABC→D) | Mean Consecutive Tasks Completed | **4.57** | 4.44 (DreamVLA) | +0.13 tasks |
| CALVIN (ABC→D) | Five-task Success Rate (%) | **83.3** | 78.1 (DreamVLA) | **+5.2 pp** |

The paper's real-robot protocol uses Franka Research 3 and Kinova Gen3, with 50 teleoperated demonstrations and three runs of 20 evaluation trials per task (60 trials per task, not per suite). Goal and Spatial each pool six subtasks; Long is one multi-stage task. Values below are from Table 4. The Long lead over π0.5 is numerical; the Wilson 95% intervals in Appendix C.3 overlap, and the gap is not claimed as statistically significant here.

| Real-World Suite | Metric | OASIS | π0.5 | RDT | Seer-Large | ACT |
|---|---|---|---|---|---|---|
| Goal (Instruction-guided Placement) | Success Rate (%) | **98.6** | 95.0 | 81.7 | 73.3 | 58.3 |
| Spatial (Stacking, Hanging a Cup, Placing a Pot, etc.) | Success Rate (%) | **85.8** | 78.3 | 66.7 | 55.2 | 45.0 |
| Long (Open Drawer, Retrieve Banana, Place in Bowl) | Success Rate (%) | **83.3** | 71.6 | 60.0 | 46.7 | 18.3 |
| **Real-World Suite Average** | **Mean Success Rate (%)** | **89.2** | 81.6 | 69.5 | 58.4 | 40.5 |

### Ablation Study
Success rates are from Tables 3, 10 and 11 and Figure 4. The trajectory-target comparisons share the backbone and training budget, but the no-trajectory variant removes the predictor and is not strictly parameter-matched. The auxiliary-branch variant keeps the predictor and better tests the effect of routing pose-supervised states to the decoder. Dashes indicate unreported results.

| Variant | LIBERO-Long Success Rate (%) | LIBERO-Spatial Success Rate (%) | Change |
|---|---|---|---|
| **Full Model** | **95.2** | **99.0** | Camera-frame $SE(3)$ with axis-angle |
| Quaternion | 91.6 | — | Change rotation parameterization |
| Euler Angles | 92.2 | — | Change rotation parameterization |
| World-frame $SE(3)$ | 93.2 | 96.5 | Change the pose reference frame |
| 3D Position | 92.3 | 95.4 | Supervise position but not rotation |
| 2D Trajectory | 90.7 | 93.3 | Supervise image-plane positions |
| Auxiliary Trajectory Supervision | 89.7 | 91.9 | Decoder does not read trajectory hidden states |
| Remove Trajectory Predictor | 89.5 | 91.6 | Decode directly from encoder features |
| Remove Metric-depth Branch | 91.8 | 93.4 | Withhold depth features |
| Relative Depth | 92.0 | — | Substitute Depth Anything 2, changing both model and scale |
| Hardcoded Geometric Conversion | 0.0 | 12.4 | Same predicted trajectory, known extrinsics and privileged simulator gripper information |

### Key Takeaways
- The full model leads auxiliary-only trajectory supervision by 5.5 (Long) and 7.1 (Spatial) percentage points and world-frame pose supervision by 2.0 and 2.5 points. This supports the hidden-state routing and frame choices on those suites; the Long gap between no trajectory and 2D supervision is within the seed variation described in the paper.
- Under unseen backgrounds, camera translation and human relocation of the target in real-world Goal trials, OASIS achieved 94.8%, 91.2% and 86.5%, versus 88.6%, 76.4% and 81.5% for π0.5 (Figure 6). Only the third-person camera was translated by about 15 cm; the wrist camera was unchanged and there was no recalibration or test-time adaptation. This does not establish invariance to arbitrary 6-DoF extrinsic changes.
- The geometric converter fell well short of the learned decoder even with known extrinsics and privileged gripper information. This shows that the predicted trajectory was not a ready-made action script, but does not quantify how many failures were due to contact, gripper timing or prediction noise individually.

## Highlights & Insights
- The linear pose head provides an inspectable geometric readout without compressing the decoder input into six pose coordinates. Figure 3 qualitatively compares predicted and executed trajectories; it does not report aggregate pose error.
- On the real-world Long task, 10 demonstrations give OASIS 35.0% success, matching π0.5 with 25. This data-efficiency result is specific to one task and that success level (Table 14).

## Limitations & Future Work
- Evidence is limited to single-arm tabletop manipulation; coupled base-and-arm trajectories and contact-conditioned dexterous hand control were not tested.
- Hanging a cup (76.6%) and placing a pot (83.3%) remain sensitive to small position or orientation errors. In the long-horizon task, drawer-opening errors can also propagate into the subsequent grasp (Appendix C.2).

## Related Work & Insights
- **vs ThinkAct [Huang et al., 2025]**: ThinkAct uses image-plane trajectories and scores 70.9% on LIBERO-Long; OASIS scores 95.2% (+24.3 percentage points). This cross-method gap cannot be attributed solely to switching from 2D to $SE(3)$.
- **vs World Action Models (WorldVLA / Seer / Unified-VLA)**: WAMs predict future images or latent visual states; OASIS reads explicit end-effector poses from the temporally indexed hidden states.
- **vs Structured Pose Policies (3D Diffuser Actor / RVT-2)**: These policies use structured poses as action outputs; OASIS uses poses as intermediate supervision and leaves relative action chunks to the decoder.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The design uses $SE(3)$ trajectories to align observation and action representations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluations cover LIBERO, CALVIN, the hardcoded geometric comparison, two real-robot platforms and OOD perturbations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical motivation, elegant Lie-algebraic formulations, and structured empirical validation.
- Impact: ⭐⭐⭐⭐⭐ Offers an architectural template for manipulation without large-scale robotic pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Trajectory-Level Continuous Action Representation for Robotic Manipulation](https://en.papernotes.org/ECCV2026/robotics/trajectory-level_continuous_action_representation_for_robotic_manipulation/)
- [\[AAAI 2026\] H-GAR: A Hierarchical Interaction Framework via Goal-Driven Observation-Action Refinement for Robotic Manipulation](../../AAAI2026/robotics/h-gar_a_hierarchical_interaction_framework_via_goal-driven_observation-action_re.md)
- [\[ICLR 2026\] EquAct: An SE(3)-Equivariant Multi-Task Transformer for 3D Robotic Manipulation](../../ICLR2026/robotics/equact_an_se3-equivariant_multi-task_transformer_for_3d_robotic_manipulation.md)
- [\[ICML 2025\] SE(3)-Equivariant Diffusion Policy in Spherical Fourier Space](https://en.papernotes.org/ICML2025/robotics/se3-equivariant_diffusion_policy_in_spherical_fourier_space/)
- [\[NeurIPS 2026\] CSO: Refining Robotic Policies via Skill Distribution Alignment and Skill-Grained Optimization](https://en.papernotes.org/NeurIPS2026/robotics/cso_refining_robotic_policies_via_skill_distribution_alignment_and_skill_gr/)

</div>

<!-- RELATED:END -->
