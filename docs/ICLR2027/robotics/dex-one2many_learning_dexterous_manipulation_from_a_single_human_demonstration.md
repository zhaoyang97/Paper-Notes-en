---
title: >-
  [Paper Note] Dex-One2Many: Learning Dexterous Manipulation from a Single Human Demonstration
description: >-
  [ICLR 2027][Robotics & Embodied AI][Dexterous Manipulation] Dex-One2Many abstracts a single human video into stage-wise scene graphs to generate physically verified reset states and predicate rewards for RL, reaching 75% zero-shot real-world success on unseen configurations (+71 percentage points over baselines).
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Dexterous Manipulation
  - Scene Graph Abstraction
  - Reinforcement Learning
date: 2026-12-19
content_hash: cf8eae63a74e22cd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration/) for clean math rendering, diagrams, and cross-venue search.

# Dex-One2Many: Learning Dexterous Manipulation from a Single Human Demonstration

**Conference**: ICLR 2027  
**arXiv**: [2610.12470](https://arxiv.org/abs/2610.12470)  
**OpenReview**: [https://openreview.net/forum?id=mFld0i4oyi](https://openreview.net/forum?id=mFld0i4oyi)  
**Paper**: [Project Page](https://dex-one2many.github.io)  
**Area**: Robotics & Embodied AI  
**Keywords**: Dexterous Manipulation, Scene Graph Abstraction, Reinforcement Learning, Single-Video Learning, Zero-Shot Sim-to-Real  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration/](https://en.papernotes.org/ICLR2027/robotics/dex-one2many_learning_dexterous_manipulation_from_a_single_human_demonstration/)  

## TL;DR
Dex-One2Many abstracts a single human demonstration video into coordinate-free, stage-wise scene graphs that constrain physically verified reset-state generation and assemble predicate-level RL rewards, achieving 75% mean real-world success on unseen object configurations across five dexterous manipulation tasks (+71 percentage points over the next-best baseline).

## Background & Motivation
Multi-fingered dexterous hands unlock intricate object manipulation and tool use, yet collecting robot demonstrations at scale is notoriously expensive: teleoperation rigs for high-DoF hands are hard to build and operate, and the recorded motions remain tied to a single robot morphology. A single human video is far easier to capture and naturally encodes rich hand-object interactions. Recent single-video methods—such as Do as I Do, CHORD, and Human2Sim2Robot—extract execution-level guidance from the video, including reconstructed object trajectories, retargeted hand joint motions, or contact-wrench references. While this guidance makes high-dimensional policy learning tractable, it anchors the resulting policy to the demonstrated motion and spatial layout; once initial object poses, goal locations, or required grasps deviate from the video, performance collapses.

Generalizing beyond the demonstrated execution exposes two tightly coupled challenges. The first is task abstraction: retaining too many execution details reduces the policy to replaying a single trajectory, whereas discarding too much leaves the task underspecified. The second is hard exploration: without trajectory-tracking guidance, reinforcement learning (RL) struggles to discover contact-rich, multi-finger coordination across long-horizon, multi-stage tasks such as picking up a tool, making contact with a target object, and driving it to a goal.

Dex-One2Many decouples *what* the task requires from *how* the hand executes it: across different spatial configurations, trajectories and grasp poses vary widely, yet the required hand-object and object-object relations and their temporal ordering remain invariant. **Core idea: abstract the single human video via a VLM into a coordinate-free, stage-wise scene graph, use each stage graph as a generative constraint to sample diverse, backward-verified reset states with synthesized multi-finger grasps, and train a task-space RL policy with predicate-derived observations and dense rewards for zero-shot sim-to-real transfer via a safety-constrained QP controller.**

## Method

### Overall Architecture
Dex-One2Many is an end-to-end real-to-sim-to-real framework that turns a single human manipulation video into a generalizable dexterous policy. First, a vision-language model (VLM) and a 3D asset reconstruction pipeline extract a stage-wise scene graph together with metric object meshes and localized functional regions (grasp regions and tool working surfaces). Second, each stage graph acts as a generative constraint to synthesize diverse multi-finger grasps and backward-verified reset states across the workspace, while its nodes and edges automatically assemble reusable RL observations and dense predicate rewards. Finally, a task-space velocity policy is trained via massively parallel asymmetric actor-critic PPO and deployed zero-shot on real hardware through a low-level quadratic programming (QP) inverse-kinematics controller paired with dual-view depth-consistency pose fusion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Single Human Video"] --> S1["Stage-Wise Scene Graph Abstraction<br/>VLM entities, functional parts & predicate sequence"]
    S1 --> S2["Backward-Constrained Resets & Task-Compatible Grasps<br/>Dexonomy grasps + backward sampling + physics checks"]
    S1 --> S3["Predicate-Grounded Observations & Quality Rewards<br/>Graph pose features + progress & force-closure rewards"]
    S2 --> RL["Massively Parallel PPO Training<br/>49,152 envs + asymmetric actor-critic"]
    S3 --> RL
    RL --> S4["Task-Space Policy & Safety-Constrained QP Control<br/>QP velocity IK + clearance constraints + dual-view fusion"]
    S4 --> OUT["Zero-Shot Real-World Dexterous Deployment"]
```

### Key Designs

**1. Stage-Wise Scene Graph Abstraction: Stripping Execution Motion to Preserve Task Structure**

Existing single-video approaches bind policy learning to video-specific coordinates or retargeted hand trajectories, preventing generalization to new layouts. Dex-One2Many introduces a task-independent predicate vocabulary for tabletop manipulation covering established relations (`grasp`, `contact`, `inside`, `on_top`, `seat`) and their corresponding approach phases (`pre_grasp`, `pre_inside`, `pre_contact`, etc.). A single Gemini 3.1 Pro query over the full video (12–21 s and under $0.05 per task) identifies task-relevant objects, their semantic roles (`held`, `site`, `acted_on`, `fixture`), functional part names, and the ordered predicate transitions $\mathcal{G}_{1:K}$. A new stage begins whenever a relation is added or transitions from an approach predicate to an established one. Because no coordinates or keypoint tracks from the video are stored, each stage graph represents the entire manifold of states satisfying its relations rather than one recorded frame.

To build simulation assets, the pipeline takes the VLM's visual phrases on the first frame only, segmenting objects with SAM 3.1 and reconstructing metric meshes via SAM 3D Objects (with CAD meshes used for selected standard parts), followed by CoACD convex decomposition and watertight remeshing. A text-only GPT-5 query estimates plausible mass ranges and friction coefficients from object categories and measured longest-axis lengths. Functional regions are localized by rendering each mesh from 34 viewpoints, running SAM 3 with the part prompts, back-projecting multi-view masks onto the mesh, and explicitly subtracting negative tool-head concepts (such as blades or bristles) from grasp regions so grasps stay on handles.

**2. Backward-Constrained Resets & Task-Compatible Grasps: Turning One Video into Workspace-Wide Training States**

Removing trajectory-tracking guidance creates a severe long-horizon exploration bottleneck. Dex-One2Many treats each stage graph $\mathcal{G}_k$ as a generative constraint to build a pool of 10,000 physically verified reset states per stage, and starts training episodes uniformly across all stages so the policy can practice late-stage interactions before mastering early stages. Placement follows the edge dependency order of $\mathcal{G}_k$: anchor nodes (targets that are not sources of any predicate) are placed first, dependent source nodes are sampled within the geometric predicate bounds relative to their targets, and unconstrained objects are placed in free space; for the final stage, goal-satisfying states are sampled and perturbed into near-goal configurations to retain useful learning signal.

For the `grasp` predicate, instead of retargeting the human hand, Dexonomy synthesizes diverse multi-finger grasps from a 33-type grasp taxonomy within the localized grasp region, storing each grasp's finger-closing command $q_{\mathrm{cmd}}$ to restore active contact forces upon reset. To prevent locally valid but globally dead-end states—such as an enveloping grasp that lifts an object stably yet collides with a narrow container at placement—the framework enforces two compatibility mechanisms. At the grasp level, candidates from each grasp type are tested across all grasped stages and ranked by full-task pass rate, keeping only the top $n=4$ task-compatible types. At the stage level, reset pools are generated backward from the goal stage: verified anchor poses and grasps from stage $k$ are propagated into stage $k-1$, resampling only the remaining entities so every intermediate state can physically transition forward. Every candidate is checked under worst-case domain-randomization parameters (maximum mass, minimum friction) for scene collision, 6 s gravitational settling stability, and six-axis external wrench robustness.

**3. Predicate-Grounded Observations & Quality Rewards: Reusable MDP Construction Across Tasks**

To eliminate per-task engineering of observations and rewards, the MDP is assembled directly from the scene graph. Node features combine robot proprioception (hand node), object geometry and 6D poses, and functional-region descriptors (grasp-region bounding boxes and working-surface centers/normals). Each edge contributes a relative 6D pose computed between the exact geometric features referenced by its predicate rather than naive object centers.

Rewards are composed stage by stage from fixed predicate-level functions. For geometric predicates expressible as Cartesian or joint distances, dense progress is measured solely by improvement over the best distance reached so far in the episode, $\max(d^*_{AB,t-1} - d_{AB,t}, 0)$, preventing reward hacking via stationary hovering. For `grasp`, directional force-closure coverage $r_{\mathrm{fc}}$ from CHORD alone can reward unstable pushing contacts (e.g., shoving a brush against a toy without grasping it). The authors therefore augment $r_{\mathrm{fc}}$ with the Ferrari–Canny grasp quality $Q_t = \min_j \sigma_{j,t}$, which measures support along the weakest wrench direction, gated by multi-finger contact:

$$r_{\mathrm{grasp}}(o_t, a_t) = r_{\mathrm{fc}}(o_t, a_t) + \mathbb{I}\!\left[N_{\mathrm{finger},t} \ge 2\right]\max(Q_t, 0)$$

Subsequent post-grasp stage rewards are gated by a hold indicator $\mathbb{I}_{\mathrm{hold},t} = \mathbb{I}[N_{\mathrm{finger},t} \ge 2]\mathbb{I}[Q_t > 0]\mathbb{I}[z_t - z_0 > 5\,\mathrm{cm}]$, ensuring the policy first secures and lifts the held object before earning progress on downstream manipulation stages.

**4. Task-Space Policy & Safety-Constrained QP Control: Decoupled Zero-Shot Sim-to-Real Deployment**

Simulation rarely models every hardware failure mode; on the physical UR3 + Wuji 1 platform, benign-looking table contact can mechanically disengage the hand coupler. Dex-One2Many decouples task-space learning from joint-space execution: the RL policy outputs desired palm twist $\xi_P^{\mathcal{B}} \in \mathbb{R}^6$ and palm-relative fingertip linear velocities $\{v_i^{\mathcal{P}}\}_{i \in \mathcal{F}}$ (18-D for four-finger hands, 21-D for five-finger hands), while a model-based QP velocity-IK controller solves for joint velocities $\dot{q}_{\mathrm{des}}$ subject to joint limits and collision-clearance constraints:

$$\dot{q}_{\mathrm{des}} = \arg\min_{\dot{q}} \left\|\xi_P^{\mathcal{B}} - J_P^{\mathcal{B}}(q)\dot{q}\right\|_2^2 + \sum_{i \in \mathcal{F}} \left\|v_i^{\mathcal{P}} - J_i^{\mathcal{P}}(q)\dot{q}\right\|_2^2 + \lambda\|\dot{q}\|_2^2$$

Because fingertip velocities are expressed in the palm frame, arm columns of $J_i^{\mathcal{P}}$ vanish, cleanly separating arm and finger control. Crucially, at real-world deployment, joint-velocity bounds can be tightened and a hand-table clearance constraint can be added directly into the QP to prevent coupler disengagement without retraining the policy. On the perception side, two complementary Intel RealSense D435i cameras run FoundationPose++ independently; each view's estimate is weighted by its normalized rendered-vs-sensor depth consistency over the projected mesh silhouette, rejecting occluded or flipped tracks before blending translation linearly and rotation via slerp, and feeding the fused pose back as the next tracking prior.

### A Worked Example
Consider the 7-stage tool-use task **Sweep** (sweeping a plush cat into a dustpan with a brush). Given a 5.77 s human video, Gemini 3.1 Pro identifies three objects—`brush` (`held`, black handle as grasp region, blue bristles as horizontal working surface), `toy` (`acted_on`), and `dustpan` (`site`)—and extracts the stage sequence $\varnothing \to \texttt{pre-grasp}(\text{ee},\text{brush}) \to \texttt{grasp}(\text{ee},\text{brush}) \to \texttt{pre-contact}(\text{brush},\text{toy}) \to \texttt{contact}(\text{brush},\text{toy}) \to \texttt{pre-inside}(\text{toy},\text{dustpan}) \to \texttt{inside}(\text{toy},\text{dustpan})$.

Backward reset generation begins at the goal `inside(toy, dustpan)` and perturbs it into a near-goal state. Stepping back to `pre-inside`, the `dustpan` serves as the anchor placed first, `toy` is placed outside its interior box, and `brush` plus a verified multi-finger handle grasp follow along the `contact` and `grasp` edges. Stepping back further to `contact`, `toy` becomes the anchor while `dustpan` is sampled randomly in free space. After passing collision and 6 s stability checks, 10,000 states per stage populate the reset distribution. Trained via PPO across 49,152 parallel environments with uniform stage resets, the resulting policy starts empty-handed on the real UR3 + Wuji 1 robot and completes the full brush pickup, contact, and sweeping sequence across dustpan and toy placements never seen in the input video.

### Loss & Training
Policies are trained in Isaac Sim / Isaac Lab on the GPU PhysX pipeline (120 Hz simulation, 10 Hz control, 16 s / 160-step episodes) using asymmetric actor-critic PPO. The actor consumes only deployment-available scene-graph observations through a single-layer 1024-wide LSTM with LayerNorm followed by a four-layer ELU MLP (`[1024, 1024, 512, 512]`), while the memoryless critic receives privileged simulation states. One shared hyperparameter set is used across all tasks and robot embodiments: 49,152 parallel environments, 32-step rollouts, 0.2 clip range, $\gamma = 0.99$, GAE $\lambda = 0.95$, entropy coefficient 0.006, and an adaptive KL learning-rate schedule ($\mathrm{KL}^* = 0.01$, initial lr $10^{-4}$).

Domain randomization covers GPT-5 mass intervals, $\pm 10\%$ static/dynamic friction, $0.8\text{--}1.25\times$ hand stiffness and damping, actor observation noise (1 cm std Gaussian object position noise capped at 3 cm, $\pm 5^\circ$ orientation noise, $\pm 10\%$ perceived size error), and observation/action delays (0–150 ms for object poses, 0–50 ms for robot state and actions).

## Key Experimental Results

### Main Results
The authors evaluate five tasks spanning direct manipulation (Doll, Can, Stamp) and tool use (Hammer, Sweep) against two single-video dexterous baselines: Do as I Do (retargeted 4D hand motion) and CHORD (object-trajectory imitation with contact-wrench guidance). Each method is tested over 30 empty-hand episodes in simulation and 30 zero-shot real-world trials on UR3 + Wuji 1 (10 Seen configurations matching the video; 20 Unseen initial/goal pose configurations).

| Evaluation Setting | Metric | Ours (Dex-One2Many) | Prev. SOTA (Do as I Do / CHORD) | Gain |
|--------------------|--------|---------------------|---------------------------------|------|
| Sim Seen (5 tasks) | Success rate | Slightly above baselines | High (reproduces video layout) | +6.5% overall Seen |
| Sim Unseen (5 tasks) | Success rate range | **85%–100%** | $\le$ 15% | +70+ pp |
| Real Unseen (5 tasks) | Mean success (range) | **75%** (60%–85%) | $\le$ 15% (next-best ~4% mean) | **+71 pp** |

To test embodiment generality, the authors swap only the robot URDF and re-synthesize the grasp set across four kinematically distinct arm-hand platforms (22–28 actuated joints, 4- and 5-finger hands), evaluating 500 episodes per task across $(x,y) \in [0.3, 0.7] \times [-0.17, 0.4]\,\text{m}$:

| Task | UR3 + Wuji 1 | UR5e + Sharpa Wave | UR5e + Wuji 2 | UR5e + Allegro |
|------|--------------|--------------------|---------------|----------------|
| Doll | 88.4% | 98.4% | 97.2% | 97.2% |
| Can | 93.6% | 97.4% | 95.2% | 92.2% |
| Stamp | 98.6% | 96.6% | 97.0% | 98.8% |
| Hammer | 94.6% | 94.2% | 97.6% | 91.8% |
| Sweep | 98.0% | 96.6% | 97.0% | 100.0% |
| **Mean** | **94.6%** | **96.6%** | **96.8%** | **96.0%** |

### Ablation Study
Ablations on the simulated Sweep task (empty-hand full-task success rate after 2k PPO updates) remove one component at a time or reduce the number of parallel environments:

| Config | Metric (Sweep Success) | Note |
|--------|------------------------|------|
| Full model (49,152 envs) | **> 90%** (98.0% full training) | full model: backward resets + predicate rewards + closing command |
| w/o stage-wise reset | ~16% | Removing intermediate resets cripples multi-stage exploration |
| w/o dense reward | 0% | Without predicate-derived dense feedback, policy never solves the task |
| w/o $q_{\mathrm{cmd}}$ | ~48% | Omitting active closing commands at reset causes frequent grasp slips and drops |
| 24,576 / 12,288 envs | < 25% | Fewer parallel environments underfit the diverse reset distribution within the same updates |

### Key Findings
- **Both dense predicate rewards and stage-wise resets are indispensable**: removing dense predicate rewards drops success to 0%, and removing stage-wise resets collapses it to ~16%, proving that broad state coverage and local progress gradients must work together once execution trajectories are discarded.
- **Active contact-force initialization stabilizes stage transitions**: restoring only static hand joint positions without the closing command $q_{\mathrm{cmd}}$ leads to immediate slips at episode start, cutting success roughly in half (~48%).
- **Embodiment- and configuration-adaptive grasps emerge naturally**: freed from human grasp retargeting, different hands—and even the same hand under different object poses—select distinct grasp types from the 33-type taxonomy, sustaining 94.6%–96.8% mean simulation success across all four morphologies.
- **Massive parallelism unlocks diverse reset distributions**: scaling to 49,152 parallel environments pushes Sweep past 90% within 2k updates, whereas 24,576 or 12,288 environments remain below 25% under the same update budget.

## Highlights & Insights
- **Scene graphs as state generators rather than symbolic planners**: instead of using VLM scene graphs merely for high-level planning or trajectory warping, Dex-One2Many turns them into generative constraints that expand one human video into tens of thousands of physically verified training states across the workspace.
- **Backward reset propagation paired with task-compatible grasp ranking**: independent per-stage sampling creates locally valid dead ends (e.g., grasps that cannot fit into a target container); ranking grasp types by full-task pass rate and propagating verified anchor poses backward cleanly ensures cross-stage reachability.
- **Task-space RL + deployment-tunable QP safety layer**: isolating velocity limits and collision avoidance inside a low-level QP controller allows real-world hardware quirks—such as Wuji 1 coupler disengagement on table contact—to be fixed at deployment without retraining, a pattern directly transferable to other high-DoF manipulators and humanoids.
- **Weakest-direction Ferrari–Canny quality closes force-closure loopholes**: augmenting directional force-closure coverage with minimum-wrench-direction quality and a 5 cm lift gate prevents RL policies from exploiting pushing contacts in tool-use tasks.

## Limitations & Future Work
- **Reliance on real-time 6D object pose estimation**: as the authors acknowledge, real-world execution depends on FoundationPose++ tracking, so pose-estimation noise and mesh-to-reality geometry mismatches still induce a sim-to-real drop (85–100% in simulation vs. 60–85% on hardware) during contact-rich phases; distilling into vision/tactile end-to-end policies is a natural next step.
- **Rigid-object reconstruction only**: the automated real-to-sim pipeline (SAM 3.1 + SAM 3D Objects) handles only rigid objects and still substitutes CAD meshes for several items; articulated or deformable objects require manual asset modeling because joint axes and limits are hard to infer from a single unconstrained video.
- **Fixed predicate vocabulary and high simulation compute**: the predefined tabletop predicate set does not yet cover fine in-hand reorientation, tight-tolerance assembly, or bimanual coordination, and training with 49,152 parallel environments demands substantial GPU simulation throughput.

## Related Work & Insights
- **vs Do as I Do / CHORD**: both learn dexterous policies from a single human video, but rely on retargeted human hand motions or object-trajectory and contact-wrench tracking, confining generalization to a narrow neighborhood around the video; Dex-One2Many drops execution imitation in favor of scene-graph-constrained RL, gaining +71 percentage points on unseen real-world layouts at the cost of large-scale simulation training.
- **vs OmniReset / Video2Policy**: OmniReset leverages diverse resets with large-scale RL and Video2Policy generates reset/reward programs from video, yet both require user-specified task details or video-derived object states and were demonstrated only on parallel-jaw grippers; Dex-One2Many extracts the full relational specification automatically from one video and scales it to multi-fingered hands and tool use.
- **vs ORION**: ORION also builds object-centric graphs from a single human video, but anchors them to video keypoint trajectories adapted via warping; Dex-One2Many strips all coordinates from its stage-wise graphs, using them strictly as relational constraints for reset sampling and RL rewards.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing a single human video as a coordinate-free stage-wise scene graph that drives backward-verified reset generation and task-compatible grasp selection cleanly resolves the tension between single-video generalization and dexterous exploration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong validation across five direct-manipulation and tool-use tasks, zero-shot Seen/Unseen real-robot trials, four distinct arm-hand embodiments, and targeted component and scaling ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation with remarkably thorough appendix documentation covering VLM prompts, mesh reconstruction, physical verification, QP formulation, and dual-view pose fusion.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, reusable real-to-sim-to-real blueprint for generalizable dexterous manipulation, with backward reset generation and the deployment-tunable QP safety layer immediately useful across robotics stacks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] EgoMatrix: Physically Faithful Dexterous Robot Demonstrations from Egocentric Human Videos](egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2026\] DemoGrasp: Universal Dexterous Grasping from a Single Demonstration](../../ICLR2026/robotics/demograsp_universal_dexterous_grasping_from_a_single_demonstration.md)
- [\[ICLR 2027\] ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds](foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds.md)

</div>

<!-- RELATED:END -->
