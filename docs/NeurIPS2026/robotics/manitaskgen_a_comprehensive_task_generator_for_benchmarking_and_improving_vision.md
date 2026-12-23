---
title: >-
  [Paper Note] ManiTaskGen: A Comprehensive Task Generator for Benchmarking and Improving Vision-Language Agents on Embodied Decision-Making
description: >-
  [NeurIPS 2026][robotics][Embodied Task Generation] Generates logically near-exhaustive process- and outcome-based mobile manipulation tasks for arbitrary scenes via receptacle-aware 3D scene graphs, establishing an embodied VLM benchmark and boosting agent success via inference-time self-reflection.
tags:
  - NeurIPS 2026
  - robotics
  - Embodied AI
  - Task Generation
  - 3D Scene Graph
  - Mobile Manipulation
date: 2026-10-26
content_hash: 6db212efe64118b0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/manitaskgen_a_comprehensive_task_generator_for_benchmarking_and_improving_vision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/manitaskgen_a_comprehensive_task_generator_for_benchmarking_and_improving_vision/) for clean math rendering, diagrams, and cross-venue search.

# ManiTaskGen: A Comprehensive Task Generator for Benchmarking and Improving Vision-Language Agents on Embodied Decision-Making

**Conference**: NeurIPS 2026  
**arXiv**: [2505.20726](https://arxiv.org/abs/2505.20726)  
**Area**: robotics  
**Keywords**: Embodied AI, Mobile Manipulation, Task Generation, 3D Scene Graph, Vision-Language Decision-Making  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/manitaskgen_a_comprehensive_task_generator_for_benchmarking_and_improving_vision/](https://en.papernotes.org/NeurIPS2026/robotics/manitaskgen_a_comprehensive_task_generator_for_benchmarking_and_improving_vision/)  

## TL;DR
ManiTaskGen addresses the task scarcity and scene dependency of embodied decision-making by grounding task synthesis in the agent-environment interaction cycle and receptacle-aware 3D scene graphs, automatically generating logically comprehensive process- and outcome-based mobile manipulation tasks for arbitrary scenes while enabling inference-time self-reflection optimization.

## Background & Motivation
Developing general-purpose embodied agents capable of executing arbitrary everyday tasks across diverse environments remains a cornerstone of Embodied Artificial General Intelligence (E-AGI). Recent advances have coupled Vision-Language Models (VLMs) and Vision-Language-Action (VLA) architectures with primitive robotic skills such as navigation, grasping, and placement to tackle mobile manipulation challenges. However, training and benchmarking these decision-making systems currently suffer from severe scene dependency and task sparsity. The prevailing standard relies on human annotators authoring a handful of bespoke tasks restricted to fixed simulated layouts, incurring prohibitive scaling costs and yielding narrow evaluation distributions that fail to reflect the diversity of real-world environments.

The root tension underlying this evaluation paradigm is the stark contrast between the virtually infinite physical interaction space available in any given environment and the highly constrained, handcrafted trajectories explored by existing benchmarks. Whenever movable objects and accessible support surfaces exist, combinatorial sequences of valid relocation operations define an immense state-action graph. Yet prior task generation techniques (such as ALFRED or GenSim) either focus narrowly on trajectory augmentation within predefined scenes or rely on prompt-driven LLM task synthesis that lacks 3D physical grounding, routinely generating physically impossible or hallucinated directives.

To overcome these fundamental scaling barriers, this paper formalizes the mobile manipulation problem directly from the discrete agent-environment interaction cycle, decomposing the task universe into process-based tasks (explicit trajectory sequences) and outcome-based tasks (goal scene states). **The core idea is to construct a Receptacle-Aware 3D Scene Graph that explicitly encodes containment geometry and free-space receptacle regions, derive the exhaustive space of feasible atomic relocations, and combine systematic action sequence sampling with a multi-VLM-filtered template framework to generate comprehensive, valid, and diverse mobile manipulation tasks for arbitrary scenes.**

## Method

### Overall Architecture
ManiTaskGen takes arbitrary 3D scene information—including object 3D poses, oriented bounding boxes, and optional CAD surface meshes—and automatically synthesizes a diverse, logically near-exhaustive suite of executable tasks. The pipeline first constructs a Receptacle-Aware 3D Scene Graph $\mathbb{S}$, parsing hierarchical containment relationships, directional free-space placement regions, and walkable navigation spaces. Grounded in the discrete interaction cycle $\mathcal{S}_t \xrightarrow{a_t} \mathcal{S}_{t+1}$, the system forks into two complementary task generation branches: process-based tasks synthesized via transition-consistent atomic action chaining with spatial language grounding, and outcome-based tasks synthesized by instantiating the curated ManiTaskOT-200 template corpus under multi-VLM consensus filtering.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Scene Information<br/>Poses / 3D Bounding Boxes / Meshes"] --> B["Receptacle-Aware 3D Scene Graph Construction<br/>Spatial tree init + 8-direction receptacle segmentation"]
    B --> C["Atomic Action Space Derivation<br/>Enumerate feasible object-to-receptacle relocations"]
    C --> D["Process-based Task Generation<br/>Chained action sampling + spatial template grounding"]
    B --> E["Outcome-based Task Generation<br/>ManiTaskOT-200 instantiation + multi-VLM consensus voting"]
    D --> F["Automated Simulation Benchmark & Inference Optimization<br/>4 difficulty tiers + sub-step intermediate scoring & reflection"]
    E --> F
```

### Key Designs

**1. Receptacle-Aware 3D Scene Graph Construction: Spatial Support Trees and 8-Directional Receptacle Segmentation**
To enforce strict physical feasibility and prevent object penetration or floating artifacts, ManiTaskGen organizes scene geometry into a structured hierarchical scene graph $\mathbb{S}$. The algorithm first establishes a vertical containment tree rooted at the ground plane. Objects directly resting on the floor (e.g., tables, counters) are identified as Ground Objects, while items resting atop their support surfaces become child nodes designated as Surface Objects. For objects equipped with 3D mesh representations, internal placement shelves (such as drawer interiors) are extracted as dedicated containment attributes. Navigable spaces (Walkable Spaces) around each ground object are calculated using an unobstructed clearance threshold of 50 cm to serve as valid base navigation waypoints.

Building upon the containment tree, the algorithm characteristically defines receptacles by partitioning unoccupied surface areas. Unoccupied platforms default to a regular $3 \times 3$ grid yielding 9 standardized placement tiles. For occupied platforms, every surface object acts as an Anchor Object: bounding box edges are projected outward perpendicular to the object boundaries to define 4 cardinal receptacles (front, rear, left, right), while vertex paths are projected into corner intersections to form 4 diagonal receptacles (front-left, front-right, rear-left, rear-right), extending until encountering adjacent obstacles or platform boundaries. When a target object exceeds the footprint of an individual receptacle, the algorithm dynamically merges up to four adjacent or overlapping regions, geometrically guaranteeing that every candidate placement target satisfies physical support constraints.

**2. Process-based Task Generation via State Transition Cycles: Action Chaining and Spatial Grounding**
Process-based tasks explicitly dictate an executable sequence of atomic actions $\langle a_1, a_2, \dots, a_n \rangle$. The environment state $\mathcal{S}_t = \{s_1, \dots, s_N\}$ updates under parameterized relocations $a_t \in \mathcal{A}$ mapping object $o_i$ from pose $p_i$ to a valid receptacle pose $p'_i$, transitioning the scene to $\mathcal{S}_{t+1} = a_t(\mathcal{S}_t)$. Single-step tasks are drawn directly from the admissible atomic action set $\mathcal{A}$. Multi-step long-horizon tasks are generated by forward-simulating the state transition and sampling subsequent feasible actions connected via logical operators such as THEN, AND, or OR.

To ensure natural linguistic expression and fine-grained spatial clarity, each atomic relocation is grounded using distinct spatial reference strategies queried from the scene graph:
- Moving to a designated platform surface (e.g., "Place the mug on the dining table");
- Moving adjacent to a specific anchor item (e.g., "Move the mug to the area near the lamp");
- Moving along a directional vector relative to an anchor item (e.g., "Place the mug to the left of the laptop");
- Moving into a bounded slot between two items (e.g., "Place the mug between the laptop and the bowl").
These rule-based spatial expressions are optionally paraphrased by an LLM to inject syntactic variety without corrupting the geometric semantics.

**3. Outcome-based Task Generation and Multi-VLM Consensus Verification: Abstract Templates and Physical Feasibility Filtering**
Outcome-based tasks specify an abstract target scene state $\mathcal{S}_{\text{target}}$ (e.g., "declutter the kitchen counter") rather than prescriptive action steps, demanding sophisticated common-sense reasoning from the agent. Generating these tasks directly via unstructured LLM prompts frequently produces unachievable or hallucinated tasks. ManiTaskGen tackles this via a hybrid template-instantiation and consensus-verification paradigm.

The authors constructed ManiTaskOT-200, a curated dataset of 200 abstract task templates harvested from Amazon Mechanical Turk (AMT) crowdsourced annotations across simulated and real-world indoor scenes (including instructions like "Create a tidy arrangement on [PLATFORM0]" or "Sort all [SUB-OBJECTS] on [PLATFORM0] by size"). Candidate tasks are instantiated by binding valid scene platforms and objects into template placeholders. To filter out physically implausible combinations, an ensemble of three state-of-the-art VLMs (GPT-4o, Gemini-2.5-pro, and Claude-3.7-sonnet) evaluates the candidate instruction alongside global and platform-centric visual views. Each model casts an independent vote (feasible, partially feasible, or infeasible), and only candidates securing at least two "feasible" votes are admitted into the final benchmark.

**4. Inference-Time Reinforcement Fine-Tuning: Sub-Step Self-Reflection for Cross-Scene Generalization**
Recognizing the error-prone nature of VLM decision-making in long-horizon mobile manipulation, ManiTaskGen leverages its automated execution-monitoring capability to enhance agent policies without requiring costly supervised demonstration data. Inspired by Reflexion and ReAct, the framework deploys an inference-time reinforcement fine-tuning (RFT) loop powered by episodic self-reflection. Because the simulation environment tracks exact state-graph transitions, it provides automatic verdicts on both overall episode success and four intermediate milestones: reaching the pick location, grasping the target object, navigating to the destination platform, and placing the object.

Following a failed trial, a rule-based reflection module inspects the execution log and synthesizes a structured verbal critique comprising:
- The task goal, historical action sequence, and overall outcome;
- An explicit breakdown of which intermediate milestones succeeded and exactly where execution failed;
- Recommended corrective actions for subsequent attempts, grounded by corresponding visual observation frames.
These reflection logs are archived in a persistent Long-term Memory. When encountering subsequent tasks in novel scenes, the agent retrieves relevant self-reflections as in-context guidance, systematically avoiding previously repeated execution errors.

### A Worked Example: Two-Step Relocation and Reflection Loop
Consider an agent deployed in the ReplicaCAD apartment environment tasked with rearranging objects on an L-shaped kitchen counter:
1. **Scene Graph Ingestion**: The system detects the kitchen counter (Ground Object) supporting a spice container, a ceramic bowl, and a cutting board. The counter's free space is segmented into directional receptacles relative to each object, and walkable approach poses are mapped along its perimeter.
2. **Two-Step Task Formulation**: The generator samples atomic step $a_1$: relocate `kitchenware_spice_container` to the rear-left receptacle of the counter. Simulating this transition clears the container's original surface slot, enabling step $a_2$: relocate `kitchenware_small_white_bowl` into the newly vacant space. The chained directive is emitted: *"Move the spice container to the rear-left side of the kitchen counter THEN move the small white bowl to the area near the cutting board."*
3. **Execution & Reflection**: In the simulator, the VLM successfully navigates to the counter and picks the spice container, but prematurely places it into an overlapping sink basin due to visual ambiguity (earning IP = 50, SR = 0%). The automated evaluator diagnoses a placement failure at milestone 4 and commits a reflection critique to long-term memory: *"Grasp succeeded, but placement target was obstructed; verify receptacle boundaries using show_receptacle before issuing place_s."* On the subsequent trial, the agent references this critique, requests receptacle visualization, selects the correct slot, and completes the entire two-step sequence (IP = 100, SR = 100%).

### Loss & Training
The benchmark establishes an abstracted discrete action interface: `go_to(platform_id)`, `change_view`, `pick(object_id)`, `show_receptacle(object_id)`, `place_r` (random valid placement), `place_s([receptacle_ids])` (targeted placement), and `call_end`.

Tasks are stratified into four difficulty tiers:
- **Level 1**: Single-step pick-and-place involving visually unique target objects;
- **Level 2**: Single-step pick-and-place with visual category ambiguity (e.g., multiple mugs on one table requiring fine-grained descriptive disambiguation);
- **Level 3**: Two-step pick-and-place tasks chained sequentially with the THEN operator;
- **Level 4**: Abstract outcome-based tasks instantiated from ManiTaskOT-200.

Performance is quantified via Success Rate (SR) and Intermediate Points (IP). For Level 1 and Level 2 episodes, the trajectory is scored across four discrete sub-goals (25 points each, total 100 points):
$$\text{IP}_{\text{single}} = 25 \times \sum_{k=1}^4 \mathbb{I}(\text{Step}_k \text{ achieved})$$
For Level 3 episodes, IP represents the unweighted mean across both sequential sub-tasks:
$$\text{IP}_{\text{Level 3}} = \frac{1}{2} \left( \text{IP}_{\text{sub1}} + \text{IP}_{\text{sub2}} \right)$$

## Key Experimental Results

### Main Results: Benchmarking Frontier VLMs on Embodied Decision-Making
Evaluations were conducted across simulated environments in ReplicaCAD and AI2THOR, sampling 1,000 tasks per difficulty tier. The step horizon was capped at 20 steps for Level 1 & 2 tasks and 40 steps for Level 3 tasks.

| Model | Level 1 IP | Level 1 SR (%) | Level 2 IP | Level 2 SR (%) | Level 3 IP | Level 3 SR (%) | Average IP | Average SR (%) |
|---|---|---|---|---|---|---|---|---|
| **Human Expert** | **96.0** | **82.5** | **95.0** | **80.5** | **95.0** | **80.0** | **95.3** | **81.0** |
| Random Baseline | 0.7 | 0.0 | 0.7 | 0.0 | 0.7 | 0.0 | 0.7 | 0.0 |
| **Proprietary Frontier VLMs** | | | | | | | | |
| GPT-4o | 71.6 | 40.1 | 42.9 | 16.3 | 57.0 | 8.2 | 57.2 | 21.5 |
| GPT-4.1 | 67.5 | 36.4 | 46.4 | 20.4 | 54.4 | 4.2 | 56.1 | 20.3 |
| GPT-4.1-mini | 67.0 | 34.0 | 45.9 | 22.4 | 45.3 | 0.0 | 52.7 | 18.8 |
| Gemini-2.5-flash | 75.0 | 40.3 | 40.8 | 14.3 | 56.0 | 4.1 | 57.3 | 19.6 |
| Gemini-2.5-pro | 82.3 | 51.5 | 54.1 | 22.4 | 68.9 | 13.3 | 68.4 | **29.1** |
| Claude-3.7-sonnet | 73.9 | 45.7 | 55.6 | 28.6 | 54.7 | 8.9 | 61.4 | 27.7 |
| Claude-3.5-haiku | 60.0 | 31.5 | 40.3 | 12.2 | 37.8 | 2.2 | 46.0 | 15.3 |
| **Open-Source VLMs** | | | | | | | | |
| Qwen-2.5-VL-72B-Ins | 55.1 | 28.2 | 37.2 | 8.2 | 43.5 | 4.4 | 45.3 | 13.6 |
| Llama-3.3-70B-Vision-Ins | 66.1 | 37.6 | 42.9 | 12.2 | 51.4 | 0.0 | 53.5 | 16.6 |

### Ablation & Analysis: Task Physical Validity and Self-Reflection Gains
The table below contrasts human-verified task validity against an ungrounded GPT-4o generation baseline (GPTTaskGen-RAS), alongside cross-scene transfer gains achieved via 10 reflection episodes (optimized in ReplicaCAD and evaluated on 100 unseen Level 1 tasks in AI2THOR).

| Method / Model | Process Validity (%) | Outcome Validity (%) | IP (Before) | IP (After) | SR Before (%) | SR After (%) |
|---|---|---|---|---|---|---|
| **Task Validity Comparison** | | | | | | |
| GPTTaskGen-RAS (Prompt Baseline) | 29.4 | 21.1 | - | - | - | - |
| ManiTaskGen-RAS-40K (Ours) | **94.0** | **86.5** | - | - | - | - |
| **Inference-Time RFT Transfer** | | | | | | |
| GPT-4.1 | - | - | 75.5 | **79.4** | 38.0 | **49.0** (+11.0%) |
| Gemini-2.5-flash | - | - | 79.4 | **81.7** | 36.0 | **58.0** (+22.0%) |
| Claude-3.5-haiku | - | - | 68.9 | **79.4** | 36.0 | **51.0** (+15.0%) |

### Key Findings
1. **Massive Human-VLM Performance Gap**: Even leading commercial models such as Gemini-2.5-pro (29.1% average SR) and Claude-3.7-sonnet (27.7% average SR) lag far behind human proficiency (81.0%), highlighting mobile manipulation decision-making as an open challenge for foundation models.
2. **Precipitous Drop Across Difficulty Tiers**: As tasks scale from single-step (Level 1) to multi-step long-horizon sequences (Level 3), performance collapses across all architectures; models such as GPT-4.1-mini and Llama-3.3-70B-Vision achieve 0.0% SR on Level 3, indicating catastrophic multi-step error accumulation.
3. **Spatial Placement as the Primary Bottleneck**: Analysis of execution traces on Gemini-2.5-pro reveals that incorrect placement decisions constitute the largest single failure mode, demonstrating that fine-grained 3D spatial grounding remains substantially harder for VLMs than high-level semantic navigation.
4. **Substantial Gains from Episodic Reflection**: Injecting structured verbal reflections from just 10 prior trial episodes improved Gemini-2.5-flash's success rate from 36.0% to 58.0% (a relative gain exceeding 60%), underscoring the utility of ManiTaskGen's milestone-level feedback for test-time policy enhancement.

## Highlights & Insights
- **Grounded 8-Directional Receptacle Geometry**: By projecting bounding box facets to dynamically segment and merge surface receptacles, ManiTaskGen eliminates physical hallucinations and interpenetration, boosting process-based task validity from 29.4% to 94.0%.
- **Exhaustive Transition-Cycle Formalization**: Modeling task formulation through discrete state-transition cycles provides a rigorous framework for synthesizing arbitrarily long multi-step manipulation trajectories.
- **Milestone-Level Automatic Attribution**: Fine-grained tracking of navigation, grasp, and placement milestones provides dense diagnostic feedback, unlocking training-free test-time policy refinement.

## Limitations & Future Work
- **Primitive Action Scope**: The current framework is restricted to navigation, pick, and place primitives, lacking support for articulated object interactions (opening doors, drawers) or non-rigid state transformations (cleaning, slicing, pouring).
- **Automated Outcome-Based Evaluation**: Because abstract goal conditions (e.g., "arrange aesthetically") inherently involve open-ended subjectivity, Level 4 outcome-based tasks currently lack a closed-loop automated evaluation metric.

## Related Work & Insights
- **vs ALFRED & BEHAVIOR**: ALFRED synthesizes trajectory variants over fixed tasks in limited environments, while BEHAVIOR-1K relies on labor-intensive human modeling of 1,000 distinct activities. ManiTaskGen introduces an automated, scene-agnostic engine that scales to arbitrary 3D indoor scenes.
- **vs GenSim & AgentGen**: While GenSim leverages LLMs to generate tabletop simulation code, it suffers from frequent geometric invalidity and narrow workspace coverage. ManiTaskGen guarantees 94.0% physical validity via explicit 3D scene graphs and multi-model consensus verification.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a principled, scene-agnostic dual-track task generation framework grounded in interaction cycles and receptacle-aware 3D scene graphs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across virtual and real datasets (generating ~40k tasks), extensive benchmarking of 9 frontier VLMs, and cross-scene reflection transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, mathematically formalized, with exhaustive ablation and diagnostic analysis.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the task scarcity bottleneck in embodied AI, offering a foundational platform for evaluating and improving generalist robotic agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://en.papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)
- [\[NeurIPS 2026\] VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models](vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents](mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m.md)
- [\[ICML 2026\] Dive into the Scene: Breaking the Perceptual Bottleneck in Vision-Language Decision Making via Focus Plan Generation](../../ICML2026/robotics/dive_into_the_scene_breaking_the_perceptual_bottleneck_in_vision-language_decisi.md)
- [\[CVPR 2026\] AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions](../../CVPR2026/robotics/agentsafe_benchmarking_the_safety_of_embodied_agents_on_hazardous_instructions.md)

</div>

<!-- RELATED:END -->
