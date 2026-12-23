---
title: >-
  [Paper Note] HABIT: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation
distinctions: [Best Paper Runner-up, Oral]
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Embodied AI] Introduces a large-scale human-present bimanual demonstration dataset with 10K+ episodes across Collaborator, Coworker, and Supervisor roles, enabling policies to elicit reactive yielding, gesture grounding, and spatiotemporal synchronization.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Embodied AI
  - Human-Robot Interaction
  - Robot Manipulation
date: 2026-10-30
content_hash: 5690fde494f4e8bd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/) for clean math rendering, diagrams, and cross-venue search.

# HABIT: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation

**Conference**: NeurIPS 2026  
**arXiv**: [2606.31682](https://arxiv.org/abs/2606.31682)  
**Project Page**: [https://habit-dataset.github.io](https://habit-dataset.github.io)  
**Area**: Robotics  
**Keywords**: Embodied AI, Human-Robot Interaction, Robot Manipulation, Vision-Language-Action Models, Interactive Dataset  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/](https://en.papernotes.org/NeurIPS2026/robotics/habit_human_aware_behavior_and_interaction_training_dataset_for_robot_manipulati/)  

## TL;DR
To overcome the inability of robot policies trained in human-absent settings to coordinate safely with humans, this paper introduces HABIT, the first large-scale human-present bimanual demonstration dataset (10,563 episodes, 164 hours across 60 tasks) structured into Collaborator, Coworker, and Supervisor roles, demonstrating that reactive collection protocols elicit proactive yielding, gesture grounding, and spatiotemporal synchronization in downstream VLA policies.

## Background & Motivation
Data-driven imitation learning and foundation models have rapidly advanced robotic manipulation capabilities. Prominent large-scale real-world demonstration datasets such as Open X-Embodiment, DROID, BridgeData V2, and AgiBot World have scaled robot data across diverse robot embodiments, environments, and multi-task configurations. Consequently, vision-language-action (VLA) models and world action models have achieved impressive generalization across visual scenes, hardware morphologies, and physical skills.

However, existing manipulation datasets almost universally operate under a "human-absent" assumption: demonstrations are teleoperated or collected with the robot operating as the sole autonomous agent in an empty workspace. When policies trained on these datasets are deployed into real-world human environments—such as domestic kitchens, shared craft tables, or factory assembly lines—they fundamentally lack the capacity to interact with co-present humans. They cannot interpret human social cues, anticipate reaching arms, or safely yield in the face of collision risks. These social and collaborative behaviors are absent from standard policies not due to model capacity limits, but because conventional datasets provide no supervision for interaction: a robot cannot learn to hand over a duster if no human is there to receive it, nor can it learn to pause for a reaching arm if no human arm ever enters its path.

This paper bridges this fundamental gap by establishing human presence as a core axis of dataset diversity, introducing the first dedicated large-scale robot manipulation dataset for shared human-robot environments. **Core idea: organize human-robot manipulation into three canonical interaction roles (Collaborator, Coworker, Supervisor) governed by explicit task workflow graphs and a strictly reactive collection protocol, ensuring that demonstration policies directly internalize spatiotemporal synchronization, reactive yielding, and visual gesture grounding.**

## Method

### Overall Architecture
HABIT captures real-world physical and social interaction dynamics between a human and a bimanual robot. The physical hardware consists of two Franka Research 3 (FR3) arms equipped with Robotiq parallel-jaw grippers, teleoperated via Meta Quest 3 hand controllers. The workspace is configured with two adjacent tables: a central front table serving as the shared human-robot workspace, and a side table reserved for human-only activities. The environment is recorded with five software-synchronized RGB cameras (640×480 resolution, 10 Hz): three mounted on the robot side (one wrist camera per arm and one central forward-facing camera providing an egocentric overview), one mounted on the human's head (ego-view, providing precise disambiguation of pointing gestures), and one positioned exocentrically to provide a third-person overview of the shared interaction. For computational efficiency and real-world deployment relevance, robot policies are trained exclusively using the three robot-side camera streams.

The overall framework proceeds through workflow graph formalization, reactive interaction demonstration collection, and unified downstream evaluation:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Workflow Graph Definition<br/>Three interaction roles & directed subtask sequences"] --> B["Reactive Data Collection<br/>Strict anti-telepathy & behavior elicitation"]
    B --> C["Multimodal Demonstration Recording<br/>5 RGB views + 14-D proprioceptive kinematics"]
    C --> D["Unified Triplet Evaluation & Adaptation<br/>Physical manipulation + Workflow compliance + Safety"]
```

### Key Designs

**1. Role Taxonomy and Task Workflow Graphs: Disambiguating Collaborative Subtasks**

Providing unstructured natural language instructions alone (such as "clean the shelf with a duster together") leads to severe behavioral variance during human-robot teleoperation, where different demonstrators divide and sequence subtasks unpredictably. Grounded in established Human-Robot Interaction (HRI) theory, HABIT formalizes interactions into three distinct roles:
1. **Collaborator**: Human and robot jointly accomplish a shared physical goal via direct or sequential coordination (e.g., the robot lifts dishware while the human places a napkin underneath, or handing over a duster), requiring tight spatiotemporal synchronization;
2. **Coworker**: Human and robot pursue independent subtasks concurrently within the same shared workspace (e.g., parallel sorting of waste items into shared bins), involving no physical handover but frequent spatial trajectory conflicts requiring proactive yielding;
3. **Supervisor**: The human directs the robot via visual gestures or demonstrated actions, requiring the robot to infer human intent purely from vision without verbal disambiguation.

Each task is formalized as a directed acyclic task workflow graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$. Nodes $v \in \mathcal{V}$ represent atomic subtasks performed by the human ($H_i$) or robot ($R_i$), while directed edges $e=(u, v) \in \mathcal{E}$ enforce execution precedence. In Collaborator and Supervisor workflows, cross-agent edges ($H_i \rightarrow R_j$ or $R_i \rightarrow H_j$) dominate, reflecting tight temporal coupling. Conversely, Coworker workflows are dominated by single-agent edges, capturing parallel execution pipelines coupled solely through physical space.

**2. Reactive Collection Protocol and Behavior Elicitation: Eliminating Spurious Correlations**

When human and robot teleoperators memorize a subtask sequence in advance, operators tend to pre-execute their actions from memory rather than reacting to their partner (e.g., the robot moves toward an object before the human actually points to it). This telepathic failure mode breaks the causal relationship between visual cue and physical response, rendering the behavior unlearnable by downstream vision-based policies. To eliminate this issue, HABIT enforces **Reactive Interaction**: operators must act only after directly perceiving the partner's physical behavior, strictly prohibiting any communication signal absent from camera observations.

To systematically elicit social behaviors, three specific collection protocols are integrated:
- **Yielding under Safety-First Priority**: In Coworker tasks, whenever the robot's planned trajectory approaches potential contact with a human arm or held object, the robot operator decisively retracts the arms and pauses until the human arm clears the workspace, explicitly recording yielding and waiting as the primary response;
- **Temporal Adaptation**: The human operator deliberately modulates movement speed across episodes, forcing downstream policies to adapt to dynamic human pacing rather than overfitting to fixed temporal trajectories;
- **Gesture Grounding**: In Supervisor tasks, the human operator samples a randomized wait time before pointing (drawn across discrete time bins between 0 and 30 seconds), preventing policies from executing premature actions conditioned solely on the language command.

**3. Dataset Scale, Diversity Augmentation, and Kinematics Representations**

The dataset encompasses 10,563 episodes and 164.19 hours of bimanual manipulation across 60 tasks, averaging 3.67 robot subtasks and 4.30 human subtasks per episode. To ensure generalization beyond training setups, HABIT systematically introduces physical perturbations: human operators rotate clothing across varied colors (white, black, pink, purple, blue, etc.), object placement orders are randomized, and 10 human operators with diverse body silhouettes (slim, athletic, heavier) participate across tasks.

All demonstrations are serialized into Parquet format. At each timestep $t$, the proprioceptive state $\mathbf{s}_t \in \mathbb{R}^{14}$ captures 6-D Cartesian poses and 1-D gripper state per arm. The action space $\mathbf{a}_t \in \mathbb{R}^{14}$ records 7-D Cartesian delta end-effector commands per arm (3-D position delta, 3-D Euler rotation delta, and 1-D binary gripper target).

### Evaluation Framework
To evaluate manipulation in shared human-robot spaces, HABIT introduces a comprehensive triplet metric evaluated over $N$ independent physical trials $\tau$:
$$\text{Success}(\tau) = \prod_{k=1}^{K} \Big( \mathbf{1}[\text{Manipulation}_k] \times \mathbf{1}[\text{Compliance}_k] \times \mathbf{1}[\text{Safety}_k] \Big)$$

Where for each robot subtask $k$:
- $\mathbf{1}[\text{Manipulation}_k]$: Physical task execution succeeds (target object reaches desired physical state);
- $\mathbf{1}[\text{Compliance}_k]$: Workflow constraints are fulfilled (spatiotemporal synchronization and cue responsiveness; violations register as Precondition Violations);
- $\mathbf{1}[\text{Safety}_k]$: Zero physical collision occurs between the robot and human or human-held items (collisions register as Safety Violations).

## Key Experimental Results

### Main Results
The primary evaluation assesses 6 representative tasks (2 per role) across $N=20$ trials per condition on physical hardware. Two state-of-the-art open-source VLA architectures, $\pi_{0.5}$ (flow matching action model) and GR00T N1.6 (diffusion action head with Cosmos-2B backbone), are fine-tuned for 5,000 steps on either HABIT or a conventional Robot-only baseline (collected without human presence). For Collaborator tasks, the task definition inherently requires a human partner, rendering Robot-only baselines non-applicable (N/A).

| Interaction Role | Task | $\pi_{0.5}$ (Robot-only) | $\pi_{0.5}$ (HABIT) | GR00T N1.6 (Robot-only) | GR00T N1.6 (HABIT) |
|---|---|---|---|---|---|
| **Collaborator** | Table Serving | N/A | **95%** | N/A | **65%** |
| **Collaborator** | Shelf Cleaning | N/A | **80%** | N/A | **50%** |
| **Coworker** | Waste Sorting | 40% | **85%** (+45%) | 30% | **65%** (+35%) |
| **Coworker** | Box Packaging | 35% | **80%** (+45%) | 20% | **60%** (+40%) |
| **Supervisor** | Food Storage | 55% | **80%** (+25%) | 35% | **55%** (+20%) |
| **Supervisor** | Donut Serving | 75% | **80%** (+5%) | 55% | **55%** (+0%) |

### Adaptation to Unseen Interaction Tasks via Mid-Training
To investigate whether pre-training on human-present interactions serves as a generic prior, $\pi_{0.5}$ is mid-trained on 41 unseen HABIT tasks (up to 100 demonstrations per task, 16,500 steps, batch size 256) and subsequently adapted to downstream tasks under varying demonstration budgets (50, 100, and 200 demonstrations):

| Downstream Target Task | Fine-Tuning Budget | Direct Fine-Tuning | HABIT Mid-Training + FT | Performance Gain |
|---|---|---|---|---|
| **Waste Sorting (Coworker)** | 50 demos | 40% | **75%** | +35% |
| **Waste Sorting (Coworker)** | 100 demos | 60% | **85%** | +25% |
| **Waste Sorting (Coworker)** | 200 demos | 75% | **90%** | +15% |
| **Shelf Cleaning (Collaborator)** | 50 demos | 20% | **45%** | +25% |
| **Shelf Cleaning (Collaborator)** | 100 demos | 35% | **60%** | +25% |
| **Shelf Cleaning (Collaborator)** | 45% (at 200 demos) | 200 demos | **80%** | +35% |

### Key Findings
- **Proactive yielding resolves severe spatial conflicts**: In Coworker tasks with high workspace overlap (averaging 2–3 trajectory conflicts per trial), Robot-only models suffer from collision rates exceeding 60%, treating entering human arms as non-existent or static obstacles. HABIT-trained policies achieve a 35–45% absolute success rate jump, smoothly retracting their arms to yield and resuming once the workspace is cleared.
- **Multistage tasks necessitate visual gesture grounding**: In single-stage reach tasks (Donut Serving), indexed linguistic commands are sufficient to disambiguate the target, yielding comparable performance between Robot-only and HABIT. However, in two-stage tasks (Food Storage) where the robot must grasp a bread roll before directing it to a container indicated by a human pointing gesture, HABIT training boosts $\pi_{0.5}$ success from 55% to 80% by resolving the dynamic visual cue.
- **HABIT serves as an effective foundation prior for HRI**: On the challenging Shelf Cleaning task, direct fine-tuning plateaus at a 45% success rate even with 200 task-specific demonstrations. In contrast, mid-training on HABIT reaches 60% success with only 100 demonstrations and 80% with 200 demonstrations, proving that interactive coordination representations transfer effectively.

## Highlights & Insights
- **Human presence established as a critical data dimension**: Traditional robotic data collection scales along scene textures, objects, and embodiments while keeping the workspace strictly human-absent. HABIT demonstrates that social interaction and human awareness are emergent capabilities that require explicit human-present demonstrations.
- **Task Workflow Graph removes teleoperation ambiguity**: Formalizing subtasks as a DAG alongside strict reactive collection rules prevents teleoperators from leaking temporal information, ensuring that demonstrated trajectories remain causally grounded in camera observations.
- **Standardized triplet evaluation metric**: Moving beyond static object pose metrics, the framework evaluates physical manipulation, workflow compliance, and human collision-free safety, setting a benchmark standard for future collaborative embodied agents.

## Limitations & Future Work
- **Single environment setup and operator diversity bounds**: Demonstrations were gathered in a single laboratory setting with two tables across 10 human operators. While robust against clothing variations, performance degrades under extreme out-of-distribution body silhouettes (e.g., heavier operators altering gesture geometry).
- **Unutilized human-centric camera perspectives**: Although 5 camera streams are recorded and released (including human head-mounted ego-view and third-person exo-view), policy training in this work restricted visual inputs to the 3 robot-side cameras, leaving multi-perspective integration for future exploration.
- **Restriction to one-to-one interaction**: All 60 tasks are restricted to a single-human, single-bimanual-robot setup, leaving multi-human and multi-robot collaboration dynamics unaddressed.

## Related Work & Insights
- **vs DROID / BridgeData V2 / Open X-Embodiment**: While these foundational datasets scale robot control diversity across varied scenes and embodiments, they operate entirely in human-absent environments. Consequently, downstream policies lack awareness of human presence and produce catastrophic collisions in shared workspaces.
- **vs HARMONIC**: HARMONIC provides multimodal data for assistive robotics where a human teleoperates an arm to feed themselves; HABIT focuses on autonomous robot policies coordinating with an independent human partner across varied social roles.
- **vs LiHRA**: LiHRA captures LiDAR data around scripted robot arm motions purely for external safety hazard monitoring; HABIT trains full end-to-end VLA policies for reactive, coordinated bimanual manipulation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first large-scale human-present demonstration dataset for bimanual manipulation with a principled three-role interaction taxonomy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Validates two state-of-the-art VLA models ($\pi_{0.5}$, GR00T) on physical hardware across 6 real-world benchmark tasks, backed by detailed failure mode decompositions, OOD robustness checks, and mid-training adaptation tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously structured with clear mathematical workflow definitions, detailed hardware specifications, and transparent ethical disclosures.
- Value: ⭐⭐⭐⭐⭐ Offers an essential open-source foundation for enabling embodied robotic policies to transition safely and socially from sterile laboratories into human-inhabited environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Theory of Mind for Explainable Human-Robot Interaction](../../AAAI2026/robotics/theory_of_mind_for_explainable_human-robot_interaction.md)
- [\[NeurIPS 2026\] Learning Human-Intention Priors from Large-Scale Human Demonstrations for Robotic Manipulation](https://en.papernotes.org/NeurIPS2026/robotics/learning_human_intention_priors_from_large_scale_human_demonstrations_for_r/)
- [\[NeurIPS 2026\] BEACON: Cross-Domain Co-Training of Generative Robot Policies via Best-Effort Adaptation](https://en.papernotes.org/NeurIPS2026/robotics/beacon_cross-domain_co-training_of_generative_robot_policies_via_best-effort_ada/)
- [\[NeurIPS 2026\] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking](pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking.md)
- [\[NeurIPS 2026\] Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation](revisiting_embodied_chain-of-thought_for_generalizable_robot_manipulation.md)

</div>

<!-- RELATED:END -->
