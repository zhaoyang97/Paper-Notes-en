---
title: >-
  [Paper Note] How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Dense Language Annotation] Proposes DeMiAn to augment robot demonstrations with four-aspect dense language and an asynchronous learned instructor, boosting VLA and WAM policy success rates.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Dense Language Annotation
  - Vision-Language-Action Models
  - Asynchronous Instruction Injection
date: 2026-10-30
content_hash: 02d3cc41de81c3f5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin/) for clean math rendering, diagrams, and cross-venue search.

# How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17077](https://arxiv.org/abs/2605.17077)  
**Area**: Robotics  
**Keywords**: robot policy learning, dense language annotations, vision-language-action models, multi-aspect annotations, asynchronous instruction generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin/](https://en.papernotes.org/NeurIPS2026/robotics/how_to_instruct_your_robot_dense_language_annotations_power_robot_policy_learnin/)  

## TL;DR
DeMiAn leverages frozen VLMs to augment existing robot and human demonstration corpora across four complementary dense language aspects (physical motion, scene composition, arm pose, and reasoning), and deploys a lightweight asynchronous instructor to dynamically supply task-optimal annotations, substantially improving policy success rates without added execution latency.

## Background & Motivation
Scaling imitation learning in robotics is fundamentally bottlenecked by the staggering cost of demonstration collection. Modern policy learning demands thousands of skilled teleoperation hours on physical robot platforms, and even capturing human-egocentric video corpora like EgoVerse 50K requires over 1,500 hours of laborious in-person recording. In stark contrast, the language instructions paired with these rich physical trajectories are remarkably impoverished: demonstrations are typically coupled with a single high-level phrase such as "open the drawer", completely leaving implicit the fine-grained spatial configurations, contact phase transitions, embodiment constraints, and sequential subgoal hierarchies that are already vivid within the visual frames.

Prior endeavors that explore dense linguistic supervision have largely committed to a single, monolithic captioning style—such as motion primitives in RT-H, step-level reasoning rationales in embodied chain-of-thought (ECoT), or visual-linguistic contrastive pretraining. However, different robotic manipulation primitives suffer from fundamentally divergent bottlenecks: tasks with abrupt contact dynamics benefit from explicit motion profiles, cluttered pick-and-place setups require precise spatial grounding, and long-horizon tasks demand causal subgoal structuring. Enforcing a single fixed caption format across an entire benchmark inevitably caps performance and can even degrade tasks sensitive to prompt noise.

This paper views dense language annotation not as a static format choice, but as an ultra-cheap scaling lever to amplify supervision signal from a fixed physical demonstration corpus. Because querying modern vision-language models costs orders of magnitude less than teleoperating robot hardware, one can automatically extract multifaceted structural descriptions and learn to selectively route the most effective language aspect to each task at test time. **Core idea: develop DeMiAn, an end-to-end framework that automatically re-annotates offline demonstrations along physical motion, scene composition, arm pose, and reasoning dimensions, and trains a lightweight, asynchronous learned instructor to predict and inject task-optimal dense instructions during rollout at zero effective latency.**

## Method

### Overall Architecture
DeMiAn (Dense Multi-aspect Annotation) consists of two tightly coupled stages: a training-time multi-aspect annotation pipeline and an inference-time asynchronous instructor. During offline annotation, demonstrations are segmented into semantic sub-intervals, and a frozen Qwen3-VL-30B-A3B-Instruct model generates dense descriptions across four complementary axes. Policy models—spanning flow-matching VLAs (DeMiAn VLA on openpi 0.5) and generative video world-action models (DeMiAn WAM on Cosmos-Predict 2.5)—are trained with these dense annotations paired with an auxiliary representation regularizer. At test time, a lightweight instructor model (Qwen3.5-2B) inspects initial scene camera frames and the task goal, dynamically generates the optimal dense annotation, and splices it asynchronously into the policy's conditioning slot at the earliest action-chunk boundary.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Fixed Demonstration Datasets<br/>Trajectories + High-level Task Labels"] --> B["Offline Multi-Aspect Re-Annotation<br/>Qwen3-VL extracts 4 complementary views"]
    B --> C["Robust Policy Co-Training<br/>Action Flow Matching + Auxiliary LM Loss"]
    C --> D["Reward-Weighted Target Sampling SFT<br/>Build offline validation reward table"]
    D --> E["Asynchronous Inference Deployment<br/>Inject adaptive dense prompt with zero latency"]
    E --> F["Low-Level Robot Action Execution<br/>VLA / WAM outputs chunked 7-DoF actions"]
```

### Key Designs

**1. Offline Multi-Aspect Re-Annotation: Decoupling Structural Interaction Priors**
A single sparse task label fails to convey the underlying geometric and physical state transitions required for robust control. DeMiAn partitions episodes into contiguous primitive segments (e.g., decomposing a two-door opening routine into individual single-door tasks). For each segment, $F=10$ frames are uniformly sampled, accompanied by a context block detailing the initial task label, scene objects, and neighboring actions. A frozen Qwen3-VL-30B-A3B-Instruct is queried independently along four complementary aspects under strict JSON formatting capped at two sentences:
- `physical_motion`: grounds end-effector trajectories, contact dynamics, and directional kinematics (e.g., reaching, lifting, pressing inward);
- `scene_composition`: details spatial relations, task-relevant receptacles, visual clutter, and obstacle proximities;
- `arm_pose`: articulates arm configuration, reach directions, and contact postures at segment boundary transitions;
- `reasoning`: articulates the causal purpose of the sub-step (preparation, core manipulation, cleanup) and sequential inter-dependencies.
With an inference cost of only $\approx 5.0 \times 10^{13}$ FLOPs ($\approx \$0.0011$) per call, this re-annotation process multiplies the instructional density of fixed demonstration data by orders of magnitude without requiring additional teleoperation.

**2. Robust Policy Co-Training and Auxiliary Representation Regularization**
DeMiAn applies dense language conditioning to two diverse policy paradigms: flow-matching vision-language-action policies (DeMiAn VLA) and generative video world-action models (DeMiAn WAM). In DeMiAn VLA, the model computes full bidirectional attention across the prefix composed of visual tokens $x^{\text{img}}$, task tokens $x^{\text{task}}$, and annotation tokens $x^{\text{cap}}=(c_1, \dots, c_N)$. Because bidirectional transformers risk collapsing detailed text descriptions into an overly coarse global summary that discards critical nouns and directional cues, DeMiAn incorporates an auxiliary masked language modeling regularizer with weight $\lambda_{\text{LM}}=0.1$:

$$\mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda_{\text{LM}} \mathcal{L}_{\text{cap}}, \qquad \mathcal{L}_{\text{cap}} = -\frac{1}{\sum_{i=1}^{N-1} m_i} \sum_{i=1}^{N-1} m_i \log p_\theta(c_{i+1} \mid h_i)$$

where $h_i$ represents the transformer representation at position $i$, and $W$ is the tied language modeling head. The regularizer forces the hidden representations of annotation tokens to remain linearly decodable, ensuring that the downstream action expert actively reads fine-grained linguistic grounding (such as specific object targets and motion adverbs) rather than collapsing attention onto the start-of-sequence token.

**3. Reward-Weighted Target Sampling SFT: Closing the Per-Task Oracle Gap**
Empirical analysis demonstrates that no single annotation aspect uniformly outperforms all others: physical motion excels in contact-intensive tasks, scene composition dominates pick operations, and reasoning aids spatial relations. To avoid sub-optimal fixed choices, DeMiAn trains a compact instructor (Qwen3.5-2B) via supervised fine-tuning. First, an offline validation reward table $w(\tau, k)$ is constructed by executing the policy across all training tasks $\tau$ under each fixed ground-truth aspect $k$. For each training episode, the target aspect is sampled from a temperature-scaled ($T=2$) softmax distribution with top-3 truncation:

$$p(k \mid \tau) \propto \exp\left(\frac{w(\tau, k)}{T}\right)$$

For tasks where every dense aspect underperforms the sparse baseline, the instructor is supervised with an empty target string, effectively training it to abstain from injecting unhelpful text. Conditioned solely on the initial 3 camera frames and the task description, the instructor directly predicts the most effective dense annotation for each new scene.

**4. Asynchronous Inference Deployment: Zero-Latency Rollout Injection**
Generating dense text via a vision-language model inevitably incurs 1.5 to 2.0 seconds of decoding latency, which would severely disrupt the high-frequency control loop if deployed synchronously. DeMiAn resolves this via an asynchronous pipeline: the robot immediately commences rollout conditioned solely on the high-level task instruction, outputting actions at the policy server's native 8-step open-loop cadence. Meanwhile, the instructor decodes in parallel in the background. Once the generated text is finalized at approximately step 22 ($\approx 1.87$ s), it is smoothly spliced into the prompt buffer at the next action-chunk boundary. Because initial trajectory steps largely consist of coarse free-space reaches, this asynchronous injection achieves virtually identical success rates to a blocking synchronous variant (49.0% vs. 49.5%) while eliminating all deployment idle time.

## Key Experimental Results

### Main Results
Evaluations are conducted on RoboCasa365 (17 kitchen atomic tasks) and MolmoSpaces bench-v2 (covering Pick, Pick+Place, NextTo, and Color task families). We benchmark the task-only baseline against individual fixed annotation aspects, the learned asynchronous instructor, and the theoretical per-task oracle upper bound.

| Policy Architecture / Annotation Condition | RoboCasa365 Avg. SR | MolmoSpaces Pick Family | MolmoSpaces NextTo | MolmoSpaces Color | MolmoSpaces Overall Avg. SR |
|---|---|---|---|---|---|
| **DeMiAn VLA** | | | | | |
| Task-only Baseline | 0.44 | 0.48 | 0.25 | 0.41 | 0.44 |
| Physical Motion | 0.46 | 0.59 | 0.20 | 0.46 | 0.46 |
| Scene Composition | 0.44 | **0.61** | 0.26 | 0.40 | 0.47 |
| Arm Pose | 0.38 | 0.54 | 0.18 | 0.45 | 0.44 |
| Reasoning | 0.37 | 0.59 | **0.33** | 0.39 | 0.48 |
| **w/ Instructor (Ours)** | **0.49** | 0.60 | 0.27 | **0.48** | **0.49** |
| *Per-task Best (Oracle)* | *0.52* | *0.61* | *0.33* | *0.46* | *0.51* |
| **DeMiAn WAM** | | | | | |
| Task-only Baseline | 0.18 | 0.26 | 0.06 | 0.14 | 0.16 |
| Physical Motion | 0.18 | 0.30 | 0.07 | 0.15 | 0.18 |
| Scene Composition | 0.18 | 0.30 | 0.09 | 0.13 | 0.18 |
| Arm Pose | 0.15 | 0.25 | 0.06 | 0.15 | 0.16 |
| Reasoning | 0.15 | 0.28 | **0.11** | 0.13 | 0.18 |
| **w/ Instructor (Ours)** | **0.19** | **0.31** | 0.09 | **0.16** | **0.20** |
| *Per-task Best (Oracle)* | *0.20* | *0.30* | *0.11* | *0.15* | *0.19* |

### Ablation Study
On the RoboCasa development set, ablations evaluate instruction injection mechanics, annotation styles, and delivery latency (evaluated on identical frozen action-policy weights):

| Inference Prompting / Delivery Configuration | Dev Success Rate (SR) | $\Delta$ vs. Baseline | Injection Step / Latency |
|---|---|---|---|
| Baseline (No Annotation) | 44.3% | — | — |
| GT physical_motion Injection | 46.1% | +1.8% | Step 1 / 0 s (Static GT) |
| GT scene_composition Injection | 48.4% | +4.1% | Step 1 / 0 s (Static GT) |
| GT arm_pose Injection | 47.4% | +3.1% | Step 1 / 0 s (Static GT) |
| GT reasoning Injection | 50.1% | +5.8% | Step 1 / 0 s (Static GT) |
| Random Per-Episode Aspect Selection | 46.6% | +2.3% | Step 1 / 0 s |
| **DeMiAn Sync Instructor (Blocking)** | **49.5%** | **+5.2%** | Step 1 / 1.87 s (Latency added) |
| **DeMiAn Async Instructor (Ours)** | **49.0%** | **+4.7%** | Step 21.9 / 0 s (Hidden latency) |
| *Per-task Oracle (Best Ground-Truth Aspect)* | *52.4%* | *+8.1%* | — |

In long-horizon composite task chaining across 18 multi-stage RoboCasa365 tasks, driving dynamic subgoal switching with the DeMiAn instructor elevates full-task success to 18% (compared to 13% for the fixed-instruction baseline), while raising Phase-1 milestone completion from 50% to 61%.

### Key Findings
- **Task-specific heterogeneity dominates dense language efficacy**: No single annotation aspect is universally best. For instance, `physical_motion` elevates `SlideDishwasherRack` success from 38% to 75% (+37%), yet drastically hampers `TurnOnSinkFaucet` (plummeting from 43% to 18%). In contrast, `scene_composition` adds +13% on MolmoSpaces Pick, while `reasoning` yields the highest gain (+8%) on NextTo tasks.
- **Learned instruction bridges the oracle gap**: The Qwen3.5-2B instructor achieves 49.0% overall success, clearly exceeding random aspect assignment (46.6%) and sitting within 2–3% of the theoretical upper-bound oracle (51%–52%), proving that the model successfully acquires scene-aware task routing.
- **Substantial compute-efficiency multiplier**: Accounting for all FLOPs consumed during offline VLM re-annotation, DeMiAn matches the task-only baseline on 1M MolmoBot trajectories (NextTo and Color) using 62% less compute, saving approximately $1.3 \times 10^{20}$ FLOPs and demonstrating that language density is an exceptionally compute-favorable scaling axis.

## Highlights & Insights
- **Decoupled multi-aspect representation with dynamic routing**: Moves beyond the rigid "single caption style" dogma by decomposing manipulation into four orthogonal descriptive facets, replacing brittle prompt engineering with an adaptive, data-driven instructor.
- **Zero-overhead asynchronous rollout injection**: Decouples the 1.87 s generation latency of a 2B VLM from the policy's real-time control loop, allowing the agent to begin acting on coarse instructions and seamlessly ingest refined guidance mid-flight.
- **Cross-architecture scaling validation**: Consistently accelerates the compute-performance frontier across both flow-matching VLAs (openpi) and generative video world-action models (Cosmos WAM), demonstrating that dense language is fundamentally architecture-agnostic.

## Limitations & Future Work
- **Reliance on a single frozen annotator**: Multi-aspect labels are generated exclusively by Qwen3-VL-30B, potentially inheriting visual hallucinations and inductive biases from that specific backbone.
- **Simulation-exclusive validation**: Benchmark evaluations are restricted to RoboCasa365 and MolmoSpaces simulators; real-world evaluations remain necessary to assess robustness against physical lighting shifts, camera vibration, and actuator latency.
- **Future directions**: Exploring joint end-to-end policy-instructor training with reinforcement learning (optimizing the instructor directly against policy execution success rather than an offline reward table), and investigating hybrid annotations that dynamically blend multiple aspects within a single segment.

## Related Work & Insights
- **vs. RT-H [3]**: RT-H inserts intermediate "language motion" primitives between tasks and actions; DeMiAn demonstrates that a fixed motion-primitive format is sub-optimal across broad task distributions, expanding to 4 distinct aspects and introducing adaptive inference-time routing.
- **vs. ECoT [40]**: ECoT forces the policy to synchronously output rationales before actions, adding substantial control latency; DeMiAn hides generation latency via asynchronous injection and utilizes an auxiliary LM regularizer during training to dispense with test-time chain-of-thought decoding.
- **vs. R3M [24] & Voltron [17]**: Prior work leveraged video-caption pairs primarily for visual representation pretraining; DeMiAn demonstrates that direct conditioning during post-training and WAM mid-training yields dramatic execution improvements that surpass purely passive feature learning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Challenges the fixed-caption paradigm in robotics and introduces an elegant multi-aspect asynchronous instruction framework]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 1M trajectories, two distinct policy paradigms (VLA and WAM), 17 atomic and 18 composite tasks, with rigorous FLOPs accounting]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptional clarity, well-structured problem formulation, and insightful attention visualization and ablation analyses]
- Value: ⭐⭐⭐⭐⭐ [Establishes dense language re-annotation as a practical, compute-efficient alternative to physical teleoperation scaling]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] NestedVLA: Learning to Consolidate and Generate Skills for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/nestedvla_learning_to_consolidate_and_generate_skills_for_vision-language-action/)
- [\[NeurIPS 2026\] Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation](revisiting_embodied_chain-of-thought_for_generalizable_robot_manipulation.md)
- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[NeurIPS 2026\] NoTVLA: Semantics-Preserving Robot Adaptation via Narrative Action Interfaces](notvla_semantics-preserving_robot_adaptation_via_narrative_action_interfaces.md)
- [\[NeurIPS 2026\] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking](pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking.md)

</div>

<!-- RELATED:END -->
