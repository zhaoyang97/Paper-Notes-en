---
title: >-
  [Paper Note] FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies
description: >-
  [NeurIPS 2026][robotics][steerable VLA] FineVLA constructs a human-verified dataset of 47K fine-grained trajectories and RoboFine-Bench, showing that mixing fine-grained and raw instructions achieves superior steerable dual-arm control without sacrificing goal-level task success.
tags:
  - NeurIPS 2026
  - robotics
  - steerable VLA
  - vision-language-action
  - instruction alignment
date: 2026-10-30
content_hash: bb27ccbadd5e6c80
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action/) for clean math rendering, diagrams, and cross-venue search.

# FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27284](https://arxiv.org/abs/2605.27284)  
**Code**: [https://finevla.xlang.ai/](https://finevla.xlang.ai/)  
**Area**: Robotics  
**Keywords**: Embodied AI, Vision-Language-Action Models, Steerable Policies, Fine-Grained Instruction Alignment, Dual-Arm Manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action/](https://en.papernotes.org/NeurIPS2026/robotics/finevla_fine_grained_instruction_alignment_for_steerable_vision_language_action/)  

## TL;DR
FineVLA introduces an open framework for action-instruction alignment, constructing FineVLA-Data (47,159 human-verified fine-grained trajectories) and RoboFine-Bench, and demonstrating that a 1:1 mixture of fine-grained and raw instructions significantly enhances factor-level steerable control without sacrificing goal-level task success.

## Background & Motivation
Vision-Language-Action (VLA) models are rapidly advancing from coarse task-level robotic control toward policies that can be precisely steered by human instructions. In real-world manipulation, a high-level goal can often be achieved through multiple physical execution pathways: users frequently require specific constraints on which robotic arm to actuate, which target instance to manipulate, what approach trajectory to take, which surface region to contact, and how to rotate or position the object. However, current open-source robotic datasets (such as Open X-Embodiment and DROID) predominantly associate trajectories with high-level goal descriptions (e.g., "pick up the cup"), leaving process-critical details like active arm, approach angle, contact region, and state transitions entirely unspecified.

This limitation presents three fundamental bottlenecks to the community. First, open-source demonstration datasets exhibit severe format heterogeneity across embodiments, coupled with massive temporal redundancy within identical tasks, while lacking open infrastructure for scalable action-aligned fine-grained supervision. Second, general-purpose vision-language models and embodied benchmarks focus largely on scene appearance or spatial affordance, lacking specialized benchmarks and scalable annotators designed to capture step-by-step physical manipulation dynamics. Finally, empirical evidence has been lacking regarding whether fine-grained process supervision actually aids policy learning, and what supervision mixture between fine-grained and goal-level instructions achieves optimal steerability.

To address these challenges, this paper reframes steerable VLA policy learning as an action-instruction alignment problem, emphasizing that language supervision must specify not only "what to do" but also "how to do it." **Core idea: establish an open-source infrastructure uniting multi-source canonicalization, dynamic time warping clustering, and ten-dimensional action-aligned annotation (FineVLA-Data), and train VLA policies with controlled mixtures of fine-grained and goal-level instructions (peaking at 1:2 to 1:1) to unlock factor-level steerable control across dual-arm platforms.**

## Method

### Overall Architecture
FineVLA establishes a closed-loop framework connecting fine-grained robotic data curation, robotic video understanding evaluation, scalable annotation, and steerable policy learning. The pipeline is composed of four principal components: FineVLA-Tool, RoboFine-Bench, RoboFine-VLM, and FineVLA-Policy.

The curation process begins with FineVLA-Tool, which converts 972,247 demonstrations from 10 open-source datasets into a canonical LeRobot format, standardizing continuous action and state representations into global coordinates and normalized quaternions. Trajectories with temporal or execution inconsistencies are pruned via action-state DTW filtering. Agglomerative hierarchical clustering over pairwise DTW distance matrices compresses redundant demonstrations down to 47,159 high-quality representative trajectories. These trajectories are annotated across ten fine-grained control dimensions via Qwen3.5-Plus followed by comprehensive human-in-the-loop review, yielding FineVLA-Data.

Next, RoboFine-Bench provides an independent evaluation benchmark (500 held-out videos, 11,631 atomic facts, and 1,030 VQA questions) to measure process-level robotic video understanding across VQA and captioning tracks. RoboFine-VLM is fine-tuned on FineVLA-Data as a scalable annotator for extending this schema to future unannotated videos. Finally, FineVLA-Policy is trained by pairing identical trajectories and visual inputs with controlled sampling mixtures of fine-grained (FG) and raw goal-level (Raw) instructions, evaluated across two distinct action decoders (StarVLA-OFT and StarVLA-GR00T) in simulation and real-world dual-arm platforms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Heterogeneous Demonstrations<br/>10 open-source datasets / 972K trajectories"] --> B["Action-State Canonicalization & Cleaning<br/>Unified LeRobot format / Absolute pose & quaternions"]
    B --> C["DTW-Based Trajectory Clustering & Sampling<br/>Pairwise action DTW distance & hierarchical clustering"]
    C --> D["Ten-Dimensional Fine-Grained Annotation<br/>Qwen3.5-Plus decomposition + Human verification"]
    D --> E["FineVLA-Data (47,159 representative trajectories)"]
    E --> F["RoboFine-Bench Independent Benchmark<br/>500 videos / 11,631 atomic facts / 1,030 VQA questions"]
    E --> G["RoboFine-VLM Scalable Annotator<br/>Full-parameter SFT on Qwen3.5-397B-A17B"]
    E --> H["Controlled Instruction Mixture Mechanism<br/>Systematic sampling ratio FG:Raw (1:4 to 4:1)"]
    H --> I["FineVLA-Policy Steerable Control<br/>StarVLA-OFT (MLP head) / StarVLA-GR00T (DiT flow matching)"]
    I --> J["Simulated & Physical Steerable Execution<br/>RoboTwin bimanual sim / Cobot Magic real dual-arm"]
```

### Key Designs

**1. Action-State Canonicalization and DTW Trajectory Clustering: Preserving Multi-Strategy Diversity While Drastically Slashing Annotation Overhead**

Open-source robotic datasets exhibit severe divergences in coordinate conventions, temporal references (delta vs. absolute), and kinematic representations. FineVLA-Tool canonicalizes all non-EEF variables (joints, gripper commands) to absolute values, while end-effector poses are standardized into 3D translation vectors and unit quaternions $\mathbf{q} \in \mathbb{R}^4$ in $xyzw$ convention (handling the antipodal equivalence $\mathbf{q} \equiv -\mathbf{q}$). To eliminate corrupted logs or trajectories with actuator lag, the system computes action-state DTW distances and removes inconsistent demonstrations.

Because demonstrations within a task group often share the same underlying execution pattern differing only in duration or minor spatial jitter, annotating every trajectory is cost-prohibitive and redundant. FineVLA-Tool evaluates pairwise DTW distances between action sequences within each task. For EEF-space trajectories, the per-frame cost incorporates position Euclidean distance, quaternion geodesic distance, and gripper discrepancy:

$$c_{\text{eef}}(\mathbf{x}, \mathbf{y}) = w_{\text{pos}} \|\mathbf{p}_x - \mathbf{p}_y\|_2 + w_{\text{rot}} \cdot 2\arccos(|\mathbf{q}_x \cdot \mathbf{q}_y|) + w_{\text{grip}} |g_x - g_y|$$

By assigning a high weight to gripper transitions ($w_{\text{grip}} = 100.0$), the metric prioritizes grasping state changes over continuous positional drift. Agglomerative hierarchical clustering with average linkage automatically groups trajectories into distinct execution strategies using merge height gaps. Sampling 2–3 representative medoids per cluster compresses 972,247 raw demonstrations into 47,159 diverse, informative trajectories, increasing average instruction word count by $10.4\times$ (from 9.3 to 96.8 words).

**2. Ten-Dimensional Fine-Grained Annotation Schema and Dual-Track Benchmark: Grounding Execution Semantics and Preventing Video Caption Hallucination**

To explicitly capture physical constraints omitted by task names, FineVLA defines a structured ten-dimensional annotation schema: Action sequence, Active actor (left/right arm, bimanual), Target object (with spatial and visual disambiguation), Initial configuration, Final configuration, Contact & approach (approach angle and contact surface), Trajectory & orientation (path direction and angular rotation), Object interaction (secondary collisions and pushing), Failure & recovery (slippage, retries), and Body motion (mobile base translation). Video samples are first decomposed into temporally ordered steps by Qwen3.5-Plus and subsequently verified by human reviewers against multi-camera footage to eliminate temporal and factual inaccuracies.

RoboFine-Bench was curated as an independent benchmark with 500 held-out videos spanning 32 embodiments, featuring zero overlap with training splits. It provides two complementary tracks: a VQA track with 1,030 questions categorized into Grounding, Action, and State axes; and a Captioning track aligning model descriptions with 11,631 ground-truth atomic facts. To establish rigorous hallucination quantification without penalizing legitimate open-vocabulary scene observations, Anti-Hallucination is strictly defined over the action sequence dimension:

$$\text{Anti-Hallucination} = 1 - \frac{H}{S}$$

where $H$ represents the number of fabricated action events ungrounded in the ground-truth sequence, and $S$ denotes the total number of predicted action steps.

**3. Controlled Instruction Mixture Training: Bridging Architecture Discrepancies and Unlocking Factor-Level Steerability**

Rather than altering backbone architectures, FineVLA adopts StarVLA-OFT (MLP-based parallel action chunk regression) and StarVLA-GR00T (DiT-based flow matching action chunk generation), both anchored on a Qwen3.5-4B vision-language backbone. This isolates the impact of language supervision from network variations.

Relying exclusively on fine-grained instructions during training risks degrading generalization to concise user requests, whereas using only raw goal-level instructions leaves execution factors unsteerable. FineVLA introduces a controlled instruction-mixing mechanism: holding visual observations, trajectories, and action chunk targets constant, it systematically varies the sampling probability ratio between fine-grained process descriptions (FG) and raw task names (Raw) across seven settings (Raw-only, 1:4, 1:2, 1:1, 2:1, 4:1, and FG-only). This reveals an inverted-U performance curve, demonstrating that fine-grained language and goal-level abstractions are deeply complementary.

### A Worked Example
Consider a physical dual-arm sorting task where two pens reside on the workspace—one lying flat and one standing vertically in a holder:
- Multi-view visual input: Synchronized head camera and dual wrist cameras capture the tabletop layout.
- Raw goal-level command: "Put the pen into the box." The policy lacks execution grounding and relies on dataset frequency, leading to arbitrary grasping.
- Steerable instruction A (Pose / Approach): "Use the right arm to approach the horizontally lying pen from the side, grasp the middle body, lift it, and place it into the storage box."
- Steerable instruction B (Pose / Approach): "Use the right arm to vertically descend onto the standing pen from above, pinch the pen cap, extract it upward, and place it into the storage box."
- Outcome: FineVLA-Policy dynamically adjusts its approach angle, gripper orientation, and trajectory path to comply with the specified pose factor under identical visual scenes.

### Loss & Training
Pretraining is conducted across 64 NVIDIA A100 GPUs for 100k steps with a global batch size of 512. Supervised fine-tuning on RoboTwin is performed on 8 A100 GPUs for 100k steps with batch size 128 over 27,500 trajectories. Real-world fine-tuning is executed on 8 NVIDIA A800 GPUs for 100k steps with batch size 64 across 600 teleoperated demonstrations on the Cobot Magic platform. StarVLA-OFT is trained with an L1 loss over 50-step action chunks, while StarVLA-GR00T is trained via flow matching velocity prediction loss.

## Key Experimental Results

### Main Results
Simulated policy evaluations on the official RoboTwin bimanual benchmark across 20 rollout episodes per task demonstrate consistent inverted-U gains:

| Setup & Architecture | Supervision Setting | Easy Success Rate (%) | Hard Success Rate (%) | Gain vs. Raw-only |
|---|---|---|---|---|
| RDT-OFT | Raw-only | 61.5 | 60.0 | Baseline |
| RDT-OFT | FG-only | 62.9 | 62.0 | +1.4 / +2.0 |
| RDT-OFT | FG : Raw == 1 : 1 | 73.9 | 72.4 | +12.4 / +12.4 |
| RDT-GR00T | Raw-only | 55.1 | 53.4 | Baseline |
| RDT-GR00T | FG-only | 62.1 | 61.5 | +7.0 / +8.1 |
| RDT-GR00T | FG : Raw == 1 : 1 | 69.4 | 68.2 | +14.3 / +14.8 |
| AlohaMix-OFT | Raw-only | 71.8 | 71.4 | Baseline |
| AlohaMix-OFT | FG-only | 78.3 | 76.1 | +6.5 / +4.7 |
| AlohaMix-OFT | FG : Raw == 1 : 1 (Best) | **86.8** | **82.5** | **+15.0 / +11.1** |

Physical evaluation on the Cobot Magic dual-arm platform evaluates factor-level compliance across 10 trials per paired task, normalized to a 100-point rubric:

| Supervision Setting | Routine Tasks (Clean / Stack) | Color Selection | Object Pose | Approach Direction | Rotation Angle | Active Arm | Unseen Binding (L→R OOD) | ID Average |
|---|---|---|---|---|---|---|---|---|
| Raw-only | 53.5 (72/35) | 22 | 24 | 60 | 76 | 60 | 0 | 49.9 |
| FG : Raw == 1 : 4 | 56.0 (76/36) | 28 | 32 | 65 | 79 | 61 | 0 | 53.9 |
| FG : Raw == 1 : 2 | 59.0 (79/39) | 36 | 48 | 76 | 87 | 63 | 5 | 61.1 |
| FG : Raw == 1 : 1 (Best) | **62.0 (84/40)** | **40** | **47** | **78** | **86** | **64** | **10** | **62.7** |
| FG : Raw == 2 : 1 | 59.0 (80/38) | 34 | 42 | 72 | 83 | 62 | 5 | 58.7 |
| FG-only | 52.5 (70/35) | 25 | 41 | 70 | 80 | 60 | 0 | 54.4 |

### Ablation Study
On the held-out RoboFine-Bench, RoboFine-VLM is compared against leading commercial and open-source foundation VLMs on VQA accuracy and caption generation:

| Model Name | Overall VQA (%) | Grounding Gnd. (%) | Action Understanding Act. (%) | State Reasoning State (%) | Caption Easy Overall (%) | Caption Hard Overall (%) | Hard Anti-Hallucination (%) |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-Plus | 47.7 | 57.7 | 47.1 | 44.2 | 75.4 | 64.4 | 71.6 |
| Qwen3.5-Plus (Base) | 55.9 | 73.1 | 60.0 | 58.4 | 76.6 | 72.4 | 91.2 |
| Doubao-Seed-2.0-Pro | 58.5 | 63.5 | 55.3 | 53.2 | 80.2 | 73.4 | 84.0 |
| Gemini-3.1-Pro | 59.6 | 84.6 | 60.0 | 53.2 | 80.1 | 75.9 | 93.4 |
| GPT-5.4 | 60.2 | **84.6** | 60.0 | 49.4 | 81.4 | 78.0 | 93.4 |
| **RoboFine-VLM (Ours)** | **68.2** | 82.7 | **75.7** | **68.5** | **83.2** | **82.2** | **94.8** |

### Key Findings
- **Consistent Inverted-U Performance Curve**: Across both simulation and physical dual-arm setups, policy performance consistently peaks when fine-grained and raw instructions are mixed at 1:2 to 1:1 ratios. Raw instructions anchor high-level task goals, while fine-grained instructions provide dense execution constraints, demonstrating strong complementarity.
- **Narrowing of Architecture Discrepancies**: Under Raw-only supervision, the MLP-based OFT decoder outperforms the flow matching GR00T decoder by 6.4/6.6 points on Easy/Hard splits. As the fine-grained ratio increases, this architectural gap diminishes to just 0.8/0.5 points under FG-only, indicating that high-density language supervision alleviates representational bottlenecks.
- **Substantial Gains on Underspecified Execution Factors**: In real-world paired steerability trials, the largest improvements over Raw-only occur on factors where goal-level instructions provide no guidance: Pose (+23 points), Color (+18 points), and Approach direction (+18 points).

## Highlights & Insights
- **DTW-Guided Representation Clustering**: By applying weighted DTW over canonicalized poses and gripper transitions, FineVLA captures diverse manipulation strategies from 972K demonstrations using only 47K representative samples, establishing a principled methodology for scalable embodied data annotation.
- **Resolving the Goal-vs-Process Dilemma in VLA Training**: The paper disproves the common concern that detailed language distracts models from high-level goals. Instead, controlled instruction mixing improves routine task completion while unlocking factor-level steerability.
- **Paired-Probe Real-World Evaluation Protocol**: By maintaining identical physical scenes while toggling individual linguistic factors, the evaluation isolates execution steerability from perceptual confounders.

## Limitations & Future Work
- **Compositional Generalization to Novel Actor-Target Bindings**: In the out-of-distribution probe where an arm must cross over to place an object into an opposite receptacle, even the best model scored only 10/100, showing that factor-level steerability does not yet guarantee full compositional reasoning.
- **Human Verification Dependence**: While RoboFine-VLM achieves state-of-the-art robotic video understanding, automated annotations still require human verification to catch subtle contact and slippage errors.
- **Integration of Physical Safety Checks**: Following unconstrained fine-grained natural language commands can potentially trigger kinematically unsafe or colliding trajectories, necessitating runtime feasibility and collision-avoidance filters.

## Related Work & Insights
- **vs. RT-2 / OpenVLA / π0**: Traditional VLA models rely predominantly on terse goal-level task descriptions; FineVLA demonstrates that augmenting demonstrations with action-aligned process descriptions substantially enhances policy performance and steerability without collecting additional robot hardware data.
- **vs. STEER / PartInstruct**: Prior work focuses primarily on subtask segmentation or part-level bounding; FineVLA introduces a holistic ten-dimensional schema covering actors, trajectories, contacts, and state transitions.
- **vs. RoboBench / RoboVQA**: Existing embodied benchmarks focus largely on static scene QA or coarse affordances; RoboFine-Bench establishes an atomic-fact alignment protocol that directly evaluates process-level manipulation understanding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a complete open-source closed loop for action-instruction alignment and steerable VLA learning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive data canonicalization across 10 datasets, 500-video benchmark, dual policy architectures, and meticulous real-world paired trials.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously argued, transparently documented, with compelling empirical insights.
- Value: ⭐⭐⭐⭐⭐ Open-sourcing tools, datasets, models, and training recipes provides high value for the embodied AI and robotics community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CSO: Refining Robotic Policies via Skill Distribution Alignment and Skill-Grained Optimization](https://en.papernotes.org/NeurIPS2026/robotics/cso_refining_robotic_policies_via_skill_distribution_alignment_and_skill_gr/)
- [\[NeurIPS 2026\] Event-Grounded Sparse Autoencoders for Vision-Language-Action Policies](event_grounded_sparse_autoencoders_for_vision_language_action_policies.md)
- [\[NeurIPS 2026\] Continually Evolving Skill Knowledge in Vision Language Action Model](continually_evolving_skill_knowledge_in_vision_language_action_model.md)
- [\[AAAI 2026\] Cross Modal Fine-Grained Alignment via Granularity-Aware and Region-Uncertain Modeling](../../AAAI2026/robotics/cross_modal_fine-grained_alignment_via_granularity-aware_and_region-uncertain_mo.md)
- [\[NeurIPS 2026\] RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models](repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models.md)

</div>

<!-- RELATED:END -->
