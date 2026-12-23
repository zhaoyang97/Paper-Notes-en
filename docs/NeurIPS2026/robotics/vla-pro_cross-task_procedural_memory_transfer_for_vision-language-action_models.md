---
title: >-
  [Paper Note] VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics][Vision-Language-Action Models] To tackle cross-task generalization bottlenecks and execution biases in vision-language-action models, VLA-Pro constructs a retrievable procedural memory bank of structured states and task-specific LoRA adapters, dynamically retrieving and fusing adapters at runtime for plug-and-play experience transfer to unseen tasks.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Vision-Language-Action Models"
  - "Embodied AI"
  - "Procedural Memory"
  - "Cross-Task Transfer"
  - "LoRA Merging"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models/) for clean math rendering, diagrams, and cross-venue search.

# VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.29562](https://arxiv.org/abs/2605.29562)  
**OpenReview**: [https://openreview.net/forum?id=8GvqvSyg1S](https://openreview.net/forum?id=8GvqvSyg1S)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language-Action Models, Embodied AI, Procedural Memory, Cross-Task Transfer, LoRA Merging  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models/](https://en.papernotes.org/NeurIPS2026/robotics/vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models/)  

## TL;DR
To tackle cross-task generalization bottlenecks and execution biases in vision-language-action models, VLA-Pro constructs a retrievable procedural memory bank of structured states and task-specific LoRA adapters, dynamically retrieving and fusing adapters at runtime for plug-and-play experience transfer to unseen tasks.

## Background & Motivation
Vision-Language-Action (VLA) models have demonstrated impressive progress in end-to-end embodied manipulation by appending action prediction heads onto pretrained vision-language backbones. However, current VLAs suffer from severe cross-task generalization bottlenecks when deployed in novel scenarios involving unfamiliar objects and unseen operational environments. Even when an unseen target task shares underlying semantic or physical structures with previously seen training tasks, the policy tends to collapse toward dominant, high-frequency execution patterns encountered during pre-training—for example, defaulting to an upright grasp when a task specifically demands horizontal manipulation of a lying bottle.

In contrast, humans effectively adapt to novel situations by leveraging procedural memory, intuitively recalling familiar motor experiences and physical feel (such as handling cylindrical umbrellas or microphones) to govern grip orientations and contact forces. Prior works that aim to improve VLA adaptability generally fall into two camps: architectural modularization (e.g., AtomicVLA with skill-guided MoE or MemoryVLA with dual-stream perceptual-cognitive buffers) and contextual prompting (e.g., X-ICM concatenating textual trajectory demonstrations). Nonetheless, architectural approaches rely on rigid structural priors, while contextual prompting fails to internalize manipulation experiences into executable parameters and imposes substantial runtime context overhead.

The core tension lies in how to internalize fine-grained cross-task motor skills into retrievable, executable model parameters that can be seamlessly injected into unseen manipulation tasks without requiring downstream fine-tuning. **The core idea is to encapsulate seen task experiences into a procedural memory bank pairing structured state sequences with task-specific LoRA adapters, and dynamically retrieve the top-k most relevant memories via action-aware matching to fuse their parameters on-the-fly for each action chunk, immediately restoring the base model upon execution.**

## Method

### Overall Architecture
VLA-Pro formulates manipulation task execution as sequential procedural stages, querying an external procedural memory bank and fusing parameter adapters dynamically for each chunk. The framework consists of three main stages: offline procedural memory construction, online action-aware procedural memory retrieval, and dynamic chunk-level LoRA merging with base restoration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input<br/>Current Observation + Instruction + History"] --> B["Procedural State Extractor<br/>VLM extracts structured 4-field state"]
    B --> C["Action-Aware Matching Retrieval<br/>Action-conditioned weighted similarity & Top-k"]
    subgraph MEM["Procedural Memory Bank"]
        direction TB
        M1["Source Memory 1<br/>State sequence + Task LoRA"]
        M2["Source Memory i<br/>State sequence + Task LoRA"]
    end
    MEM -.-> C
    C --> D["Parameter Fusion & Execution<br/>Softmax-weighted LoRA merging & chunk execution"]
    D --> E["Robot Action Output<br/>Immediate unloading restoring base VLA"]
```

During offline preparation, a base LoRA $\Delta \theta_{\mathrm{base}}$ is trained across all training tasks to capture shared manipulation priors. Then, task-specific LoRA adapters $\Delta \theta_i$ are trained on individual tasks and indexed by structured procedural state sequences $D_i$ to populate the memory bank. During online inference, for each action chunk, a vision-language model extracts the ongoing procedural state query, performs action-aware similarity matching against the memory bank, blends the top-$k$ relevant task LoRAs into a temporary adapter, and unloads it once the chunk is executed.

### Key Designs

**1. Structured Procedural Memory Storage: Decoupling Semantic Addressing from Motor Execution**

Rather than relying on noisy visual embeddings or unstructured natural language prompts, VLA-Pro models each source task $T_i$ as a dual procedural memory entry:
$$\mathcal{M}_i = (D_i, \Delta \theta_i)$$
where $\Delta \theta_i$ is a lightweight task-specific LoRA adapter fine-tuned on top of the shared base adapter $\Delta \theta_{\mathrm{base}}$, preserving specialized motor coordination patterns. The index $D_i = \{z_i^{(1)}, z_i^{(2)}, \dots, z_i^{(m_i)}\}$ is a sequence of structured procedural states. Each state is explicitly defined as a 4-field tuple $z = \{a, o, e, p\}$, comprising action type $a$, object-related geometric property $o$, end-effector orientation $e$, and target interaction point $p$. This compact formalization eliminates superficial background cues and enables precise, interpretable cross-task alignment.

**2. Action-Aware Procedural Retrieval: Action-Conditioned Geometric Attribute Weighting**

Because different manipulation primitives prioritize distinct physical constraints—for instance, grasping depends critically on object orientation and gripper pose, whereas pushing or pressing centers on contact surfaces—uniform similarity computation across all fields causes interference. VLA-Pro first extracts the current procedural state query $\hat{z}_t = \{\hat{a}_t, \hat{o}_t, \hat{e}_t, \hat{p}_t\}$ from current observation $O_t$, instruction $l$, and interaction history $H_{<t}$ using a vision-language model. When matching against a cached memory state $z_i^{(m)}$, an action-aware similarity mechanism modulates the field contributions:
$$\operatorname{Sim}(\hat{z}_t, z_i^{(m)}) = \sum_{f \in \{a, o, e, p\}} w_f(\hat{a}_t) \operatorname{Sim}_f(\hat{z}_{t,f}, z_{i,f}^{(m)})$$
where $\operatorname{Sim}_f$ denotes cosine similarity over pre-computed text embeddings, and $w_f(\hat{a}_t)$ dynamically assigns relative importance based on the active action category. The task-level relevance score is defined as $s_i = \max_m \operatorname{Sim}(\hat{z}_t, z_i^{(m)})$, from which the top-$k$ memory candidates $\mathcal{K}_t$ are selected.

**3. Action-Chunk Dynamic Parameter Merging and Execution: Mitigating High-Frequency Biases**

Fixing retrieved parameters across an entire long-horizon episode risks inducing negative transfer across distinct execution stages. VLA-Pro applies temporary parameter-wise weighted fusion at the action-chunk level. For the retrieved candidate set $\mathcal{K}_t$, similarity scores are normalized using Softmax into fusion weights $\alpha_j$:
$$\Delta \theta_t^{\mathrm{fused}} = \sum_{j \in \mathcal{K}_t} \alpha_j \Delta \theta_j$$
The composite adapter $\Delta \theta_t^{\mathrm{fused}}$ is loaded onto the frozen VLA backbone exclusively for generating the active action chunk. As soon as the chunk is sent to the robot controller, the fused adapter is unloaded, restoring the base model. This transient injection provides precise execution priors tailored to the ongoing physical interaction while preventing behavioral drift.

### A Worked Example
Consider an unseen evaluation task: "Place the lying bottle on the display stand (`place_lyingb_stand`)":
1. **Procedural State Extraction**: Confronting a horizontal bottle, the VLM extracts state $\hat{z}_t = \{\text{action: "pick"}, \text{entity\_shape: "lying\_cylindrical"}, \text{ee\_orientation: "vertical"}, \text{target\_point: "center"}\}$.
2. **Action-Aware Matching**: Because the action is "pick", the system weights entity shape and gripper orientation heavily. Although the memory bank contains an upright bottle task (`place_uprightb_stand`), its horizontal gripper orientation yields a lower score; instead, the microphone task (`place_mic_stand`), which shares a horizontal cylinder shape and vertical gripper alignment, is retrieved as the top match.
3. **Execution**: The task LoRA from `place_mic_stand` is loaded onto $\pi_{0.5}$, driving the gripper to align vertically and grasp the bottle center stably, overriding the base model's default upright grasping bias. Once grasped, the adapter is unloaded.

### Loss & Training
The learning process decouples into two stages:
1. **Base LoRA Joint Pre-training**: The base adapter $\Delta \theta_{\mathrm{base}}$ is optimized across all seen training demonstrations using the standard flow-matching or action chunk loss.
2. **Task-Specific LoRA Fine-tuning**: Starting from $\Delta \theta_{\mathrm{base}}$, a dedicated adapter $\Delta \theta_i$ is trained for each seen task using its 50 expert demonstrations for 1,000–3,000 steps.
3. **Inference**: Backbone and task LoRA weights remain frozen. Retrieval utilizes pre-encoded and cached text embeddings, incurring negligible runtime latency.

## Key Experimental Results

### Main Results
VLA-Pro is evaluated on the RoboTwin benchmark (9 unseen test tasks, 30 trials each), RLBench (9 non-zero unseen tasks, 25 trials each), and a real-world UR7e robot setup (6 unseen tasks, 20 trials each).

#### Table 1: Success Rate (%) on RoboTwin Unseen Benchmark

| Backbone | Method Config | Apple Stand | RCube Stand | Cup Stand | Lying Bottle | Upright Bottle | Bell Behind | Close Micro. | Close Cab. | Stack Bowls | Mean (Avg.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| X-VLA | Base LoRA | 0.0 | 3.3 | 23.3 | 0.0 | 30.0 | 0.0 | 43.3 | 53.3 | 0.0 | 17.0 |
| X-VLA | **VLA-Pro** | 3.3 | 23.3 | 46.7 | 0.0 | 46.7 | 0.0 | 50.0 | 96.7 | 3.3 | **30.0 (+76%↑)** |
| RDT | Base LoRA | 16.7 | 13.3 | 30.0 | 13.3 | 0.0 | 0.0 | 10.0 | 13.3 | 3.3 | 11.1 |
| RDT | **VLA-Pro** | 26.7 | 23.3 | 40.0 | 16.7 | 6.7 | 6.7 | 70.0 | 80.0 | 36.7 | **34.1 (+207%↑)** |
| $\pi_{0.5}$ | Base LoRA | 20.0 | 6.7 | 16.7 | 73.3 | 46.7 | 0.0 | 96.7 | 76.7 | 26.7 | 40.4 |
| $\pi_{0.5}$ | **VLA-Pro** | 33.3 | 16.7 | 33.3 | 86.7 | 66.7 | 100.0 | 70.0 | 96.7 | 30.0 | **59.3 (+47%↑)** |

#### Table 2: Success Rate (%) on RLBench Zero-Shot Benchmark

| Method | Close Fridge | Laptop Lid | Turn Oven On | Toilet Seat | Water Plants | Close Micro. | Take USB Out | Take Lid Off | Beat the Buzz | Mean (Avg.) |
|---|---|---|---|---|---|---|---|---|---|
| RDT | 20.0 | 12.0 | 0.0 | 16.0 | 0.0 | 12.0 | 32.0 | 0.0 | 0.0 | 10.2 |
| $\pi_{0.5}$ (Base) | 24.0 | 0.0 | 0.0 | 28.0 | 0.0 | 0.0 | 72.0 | 0.0 | 0.0 | 13.8 |
| AtomicVLA | 64.0 | 4.0 | 12.0 | 16.0 | 0.0 | 0.0 | 36.0 | 0.0 | 0.0 | 14.7 |
| **VLA-Pro ($\pi_{0.5}$)** | 40.0 | 4.0 | 8.0 | 32.0 | 4.0 | 4.0 | 88.0 | 4.0 | 4.0 | **20.9 (+51%↑)** |

In real-world robot experiments across 6 held-out manipulation tasks, VLA-Pro based on $\pi_{0.5}$ elevates the average success rate from 5.8% to **65.0%** (a ~59.2 percentage point absolute gain), confirming robust transfer in noisy real-world physics.

### Ablation Study

#### Table 3: Parameter Component Roles and Top-$k$ Selection Analysis

| Dimension | Configuration | Benchmark / Setup | Key Metric (Success Rate %) | Description & Finding |
|---|---|---|---|---|
| Parameter Role | VLM-Backbone LoRA Only | RoboTwin Unseen Tasks | Moderate-High (e.g. apple, cup) | Excels at novel geometric reasoning and high-level semantic generalization |
| Parameter Role | Action-Expert LoRA Only | RoboTwin Unseen Tasks | Lower (high on upright bottle) | Specializes in fine-grained trajectory execution; prone to overfitting if context shifts |
| Parameter Role | Full Adaptation (Both) | RoboTwin Seen Tasks | Optimal (100.0%) | Joint vision-language and motor policy adaptation yields highest execution precision |
| Retrieval Top-$k$ | $k=0$ (Base LoRA) | RLBench Zero-Shot | 13.8 | Baseline multi-task policy without procedural experience injection |
| Retrieval Top-$k$ | $k=1$ (Single Candidate) | RLBench Zero-Shot | 17.8 | Substantial gain, but single memory source lacks coverage for composite sub-actions |
| Retrieval Top-$k$ | **$k=2$ (Optimal)** | RLBench Zero-Shot | **20.9** | Best balance: integrates complementary manipulation experiences without noise |
| Retrieval Top-$k$ | $k=3$ (Multiple Candidates) | RLBench Zero-Shot | 18.2 | Performance slightly degrades due to dilution from weakly related source memories |

### Key Findings
- **Mitigating Execution Bias**: On the `place_bell_behind` task in RoboTwin, the base $\pi_{0.5}$ policy scored 0.0% due to an overwhelming bias toward placing objects on the stand; VLA-Pro retrieved the correct spatial procedure to achieve **100.0%** success.
- **Retrieval Quality Correlates with Performance**: More capable VLM extractors (Gemini-3-Flash achieving higher MRR than Qwen2.5-VL-7B) directly translate into higher physical task success. Furthermore, higher similarity between unseen and source procedural states correlates strongly with greater transfer gain.
- **Negligible Latency Overhead**: Thanks to pre-encoded text embeddings and modular LoRA switching, extra retrieval and parameter loading introduces minor delay relative to chunk execution time, making VLA-Pro well-suited for online deployment.

## Highlights & Insights
- **Materializing Procedural Memory as Executable Weights**: Unlike prompt-based context injection or rigid expert routers, VLA-Pro stores procedural knowledge directly in modular LoRA weights, enabling direct execution upon retrieval.
- **Action-Conditioned Multimodal Matching**: Weighting geometric fields dynamically according to the inferred action primitive guarantees that retrieval prioritizes task-critical physical affordances over incidental visual similarities.
- **Decoupled Life-Long Memory Architecture**: The separation between base generalist weights and modular task LoRAs allows continuous expansion of the procedural memory bank without catastrophic forgetting or expensive full-model retraining.

## Limitations & Future Work
- **Reliance on Extractor Accuracy**: Suboptimal state extraction due to severe visual occlusion or ambiguous scenes can trigger the retrieval of mismatched memories, injecting inappropriate action biases.
- **Memory Bank Scale**: Current evaluations span 8 to 18 source tasks; scaling procedural memory banks to hundreds of diverse manipulation behaviors remains an open challenge.
- **Future Directions**: Exploring continual memory expansion, hierarchical procedural states, and uncertainty-aware gating to decide when to merge memories and when to fall back to the base policy.

## Related Work & Insights
- **vs AtomicVLA / Chameleon**: While prior memory-augmented systems rely on complex internal recurrent buffers or fixed MoE topologies that require specialized training, VLA-Pro is completely plug-and-play and readily applies across heterogeneous VLA architectures (X-VLA, RDT, $\pi_{0.5}$).
- **vs X-ICM**: Contextual prompting approaches like X-ICM append textual demonstrations to prompts, which clutters the context window without providing direct parameter-level motor priors. VLA-Pro parameterizes experiences for direct zero-shot policy execution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates procedural memory as structured states paired with task LoRA adapters for dynamic runtime injection.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 3 foundational VLA architectures, 2 benchmarks, and a real-world UR7e manipulator.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean conceptual formulation, clear mathematical grounding, and comprehensive experimental analysis.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, low-overhead blueprint for addressing cross-task generalization and behavioral biases in generalist robotic agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection](https://en.papernotes.org/NeurIPS2026/robotics/ati-vla_action-centric_predictive_visionlanguageaction_models_via_actionable_ali/)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] RedVLA: Physical Red Teaming for Vision-Language-Action Models](redvla_physical_red_teaming_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models](priorvla_prior-preserving_adaptation_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] Beyond Appearance Shifts: Task-Semantic Action Calibration for VLA Models](https://en.papernotes.org/NeurIPS2026/robotics/beyond_appearance_shifts_task_semantic_action_calibration_for_vla_models/)

</div>

<!-- RELATED:END -->
