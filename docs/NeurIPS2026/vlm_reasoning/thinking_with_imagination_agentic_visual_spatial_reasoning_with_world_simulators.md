---
title: >-
  [Paper Note] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators
description: >-
  [NeurIPS 2026][VLM Reasoning][World Simulators] Proposes Astra, coupling an RL-trained VLM policy with an action-conditioned world simulator to enable active visual imagination for spatial reasoning.
tags:
  - NeurIPS 2026
  - VLM Reasoning
  - Spatial Reasoning
  - World Simulators
  - Reinforcement Learning
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/) for clean math rendering, diagrams, and cross-venue search.

# Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators

**Conference**: NeurIPS 2026  
**arXiv**: [2606.06476](https://arxiv.org/abs/2606.06476)  
**OpenReview**: [https://openreview.net/forum?id=wYAS2pbniI](https://openreview.net/forum?id=wYAS2pbniI)  
**Paper**: [https://arxiv.org/abs/2606.06476](https://arxiv.org/abs/2606.06476)  
**Area**: VLM Reasoning  
**Keywords**: spatial reasoning, world simulator, visual imagination, reinforcement learning, view consistency  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators/)  

## TL;DR
This paper presents Astra, an agentic spatial reasoning framework that couples an action-conditioned world simulator (Astra-WM) with a two-phase RL-trained VLM policy (Astra-VL), enabling models to actively query and ground imagined novel-view observations to resolve spatial ambiguity.

## Background & Motivation
Multi-view visual spatial reasoning requires much more than simply categorizing visible objects in an image; an agent must infer unobserved scene layouts, maintain cross-view consistency, and reason from alternative viewpoints given limited egocentric observations. When humans encounter geometric ambiguity or physical occlusions, they intuitively maintain dynamic mental models of 3D spaces—mentally shifting perspective or taking imaginary steps forward to inspect relationships from informative angles. In sharp contrast, existing vision-language models (VLMs) remain tightly tethered to static input images and text-based chains-of-thought (CoT), frequently hallucinating when critical spatial perspectives are missing.

Recent studies have explored spatial reasoning scaffolds such as explicit reasoning chains, intermediate viewpoints, or cognitive maps. While promising, these methods treat visual inputs as static contexts or utilize deterministic geometric solvers for predefined operations, lacking any mechanism for the agent to actively decide which alternative perspective would resolve ambiguity and acquire corresponding visual evidence during deduction. Directly attaching off-the-shelf image/video generation models (such as Bagel) to general-purpose VLMs fails completely: standard generative models lack rigorous 3D geometric pose and content consistency, producing hallucinated views that mislead downstream reasoning. Furthermore, open-source VLMs are not trained to govern tool usage; prompting them into forced tool calls introduces extraneous noise and severely degrades performance on otherwise clear spatial relations.

The core tension lies in the fact that effective spatial mental modeling demands reliable generative fidelity paired with an autonomous policy that knows when, where, and how to imagine. **Core idea: formulate multi-view visual-spatial reasoning as an interactive decision process with a world simulator, introducing view consistency tuning to build a reliable simulator (Astra-WM) and a two-phase simulator-in-the-loop RL curriculum to train an agentic VLM policy (Astra-VL) for selective visual imagination.**

## Method

### Overall Architecture
Astra formalizes visual-spatial reasoning as an interactive decision trajectory: given a spatial question $q$ and an initial context observation set $\mathcal{O}_0 = \{I_1, \dots, I_n\}$, the agent reasons over the available visual history. At each turn, it can either formulate a final response and terminate the trajectory or generate a high-level action to query an external action-conditioned world simulator with a reference image index, a motion type, and a motion magnitude. The world simulator synthesizes a novel-view observation and returns it alongside motion provenance metadata, which is appended to the trajectory for subsequent reasoning.

The framework decouples reasoning and simulation into two core components: Astra-WM, an action-conditioned world simulator fine-tuned from Bagel via View Consistency Tuning, and Astra-VL, an agentic reasoning policy initialized from Qwen3-VL-8B and trained via a Two-Phase RL Curriculum.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Spatial question q and context images 𝒪₀"] --> B["Astra-VL spatial chain-of-thought reasoning"]
    B --> C{"Is supplementary viewpoint evidence required?"}
    C -->|Need additional evidence| D["Action-conditioned query generation: reference frame + camera motion"]
    D --> E["Astra-WM view consistency simulation"]
    E -->|Return novel-view observation and motion metadata| B
    C -->|Sufficient evidence| F["Selective termination and final answer output"]
```

### Key Designs

**1. View Consistency Tuning: enforcing pose and content consistency in action-conditioned simulation**
Generic multi-view generation models often fail to faithfully follow specified camera translations or suffer from object drift and spatial distortion across viewpoints. To overcome this, the authors construct a quality-verified dataset of 544k training samples from 11,292 indoor/outdoor RGB-D scans (ScanNet, ScanNet++, Matterport3D, ARKitScenes, and DL3DV). Each sample consists of context images, a reference camera, a natural-language motion prompt, and a ground-truth target view. Strict geometric filtering is enforced: a **view coverage constraint** ($\text{Coverage} \ge 0.85$) ensures target visible point clouds substantially overlap with context observations to guarantee complete background synthesis, while a **viewpoint diversity constraint** mandates inter-camera translation $\ge 1.0\text{ m}$ or angular disparity $\ge 30^\circ$ to prevent visual redundancy. Fine-tuning Bagel on this verified corpus equips Astra-WM with high pose consistency and layout fidelity across canonical camera motions (lateral, forward/backward, vertical, yaw, and pitch).

**2. Trajectory State and Provenance-Aware Action Space: tracking synthetic visual evidence**
During multi-turn reasoning, agents can easily confuse original context images with synthetic imagination frames. Astra explicitly maintains motion provenance in its trajectory representation: whenever the simulator is invoked, the returned observation tuple is $o_{t+1} = (m_{t+1}, \hat{I}_{t+1})$, where $m_{t+1}$ explicitly tracks the reference camera index and the relative camera transformation $\Delta \mathbf{T}$. The action space is formalized as:
$$a_t \in \{\textsc{Invoke}(\rho_t), \textsc{Answer}(y_t)\}$$
where $\rho_t$ encapsulates the reference image, motion axis, and magnitude. This explicit provenance allows Astra-VL to ground the newly generated observation within the proper spatial reference frame without collapsing physical coordinate relations.

**3. Two-Phase Reinforcement Learning Curriculum: transitioning from tool acquisition to selective imagination**
Training an open-source VLM to govern world simulation faces a fundamental exploration dilemma: using sparse relative-gain rewards directly causes the policy to prematurely collapse to direct answering, whereas unconstrained usage rewards induce severe over-imagination where the model blindly calls the simulator on every sample regardless of need. Astra resolves this through a two-phase RL curriculum:
- **Phase 1 (Exploration and Tool Acquisition)**: Encourages valid tool interaction while keeping invocation trajectories in the on-policy distribution using a capped usage bonus:
$$r^{(1)}_i = r^{\text{em}}_i + \lambda_{\text{fmt}} r^{\text{fmt}}_i + \lambda_{\text{use}} \min(n^{\text{tool}}_i, c)$$
where $c=1$ caps the invocation bonus and $\lambda_{\text{fmt}}$ enforces formatting compliance, preventing tool exploration collapse.
- **Phase 2 (Selective Imagination)**: Introduces a prompt-enforced direct no-tool baseline $e^{\text{direct}}_g$ evaluated concurrently within each rollout group to compute the net tool gain $\Delta_i = e_i - e^{\text{direct}}_g$. The objective shifts to:
$$r^{(2)}_i = r^{\text{em}}_i + \lambda_{\text{fmt}} r^{\text{fmt}}_i + \lambda_{\text{use}} \min(n^{\text{tool}}_i, c) + \alpha \max(0, \Delta_i) - \beta \max(0, -\Delta_i)$$
Rewarding positive tool gain ($\alpha=0.1$) while penalizing detrimental simulator invocations ($\beta=0.03$) teaches the agent to trigger imagination only when alternative viewpoints genuinely resolve spatial ambiguity.

### Loss & Training
Astra-VL is initialized from Qwen3-VL-8B-Instruct with its vision encoder frozen. RL training is performed using GRPO in the veRL framework on 6,000 challenging spatial QA samples filtered from SenseNova-800K, VST-500K, and Hard-UMMQA (retaining samples where the base model succeeded $\le 1$ out of 5 high-temperature trials). It utilizes Clip-Higher ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$) without explicit KL penalties, setting $\lambda_{\text{fmt}}=0.5, \lambda_{\text{use}}=0.02, c=1, \alpha=0.1, \beta=0.03$. Astra-WM is served online via vLLM-Omni.

## Key Experimental Results

### Main Results
Astra is evaluated on two held-out multi-view spatial reasoning benchmarks: MMSI-Bench and MindCube-tiny. Three interaction modes are compared: Direct Answer (no simulator access), Forced Tool-Use (prompted to call the simulator for fixed turns), and Agentic Tool-Use (autonomous invocation).

| Workflow Setting | Model | MMSI-Bench (All) | MMSI Pos. Rel. (PR) | MindCube (All) | MindCube Rot. |
|---|---|---|---|---|---|
| Direct Answer | Qwen3-VL-8B-Instruct | 29.8 | 30.8 | 36.8 | 53.6 |
| Direct Answer | Qwen3-VL-30B-Instruct | 30.6 | 31.2 | 41.8 | 39.9 |
| Direct Answer | Bagel-7B-MoT | 31.0 | 33.5 | 34.7 | 34.5 |
| Direct Answer | SpatialLLM (CVPR25) | 25.3 | 24.5 | 31.1 | 34.0 |
| Direct Answer | Gemini-3-Flash | 45.4 | 45.6 | 70.5 | 93.0 |
| Forced Tool-Use | Qwen3-VL-8B-Instruct | 28.6 (-1.2) | 30.4 (-0.4) | 27.6 (-9.2) | 31.1 (-22.5) |
| Forced Tool-Use | Qwen3-VL-30B-Instruct | 28.9 (-1.7) | 31.5 (+0.3) | 35.7 (-6.1) | 34.7 (-5.2) |
| Forced Tool-Use | Gemini-3-Flash (+ Astra-WM) | 49.5 (+4.1) | 50.4 (+4.8) | 72.7 (+2.2) | 93.0 (+0.0) |
| Agentic Tool-Use | **Astra (Qwen3-VL-8B)** | **38.8 (+9.0)** | **42.3 (+11.5)** | **42.7 (+5.9)** | **60.1 (+6.5)** |

### Ablation Study

**1. Effectiveness of the Two-Phase RL Curriculum on MMSI-Bench**

| RL Configuration / Phase | Tool Rate (%) | Calls / Rollout | PR Acc. (%) | MMSI-Bench All (%) | Note |
|---|---|---|---|---|---|
| Single-stage: Tool-gain only ($\lambda_{\text{use}}=0$) | 4.9 | 0.049 | 36.5 | 34.3 | Exploration collapses to zero tool calls |
| Single-stage: Usage bonus only ($\lambda_{\text{use}}=0.02$) | 98.1 | 1.400 | 39.4 | 36.1 | Over-imagination; accumulates generative noise |
| Two-phase: Phase 1 only | 98.0 | 1.120 | 40.1 | 36.8 | Acquires syntax but lacks stopping criterion |
| **Full Two-Phase: Phase 1 → Phase 2** | **61.5** | **0.780** | **42.3** | **38.8** | **Optimal balance of exploration and selectivity** |

**2. World Simulator Quality and Zero-Shot Reasoning on MMSI-Bench (Gemini-3-Flash)**

| Simulator Variant | Pose Cons. | Content Cons. (P / R / Topology) | MMSI All | Cam.–Cam. | Cam.–Obj. |
|---|---|---|---|---|---|
| Direct (No Simulator) | – | – | 0.451 | 0.430 | 0.442 |
| + Off-the-shelf Bagel-7B | 9.0 / 3.0 | 0.356 / 0.396 / 0.102 | 0.458 | 0.443 | 0.523 |
| + Astra-WM (30k SFT) | 72.5 / 70.5 | 0.532 / 0.560 / 0.230 | 0.463 | 0.411 | 0.510 |
| **+ Astra-WM (60k SFT)** | **69.0 / 75.0** | **0.534 / 0.561 / 0.234** | **0.495** | **0.554** | **0.500** |

### Key Findings
- **Forced tool use is harmful without learned governance**: For un-tuned open-source models like Qwen3-VL-8B, mechanically forcing simulator invocations degrades overall MMSI-Bench accuracy from 29.8 to 28.6 and plummets MindCube performance by 9.2 points. In contrast, Astra's agentic policy achieves a massive +9.0 gain on MMSI-Bench (38.8) and +5.9 on MindCube (42.7), outperforming the direct-answer performance of a 30B model.
- **Task-dependent utility of visual imagination**: Viewpoint generation yields dramatic gains for camera-centric spatial relations (e.g., Cam.–Cam. jumps from 39.1 to 47.9; Cam.–Obj. jumps from 39.2 to 56.8) where missing perspectives are crucial. For object-centric or region-centric tasks (Obj.–Obj., Reg.–Reg.) that rely on existing layouts, forced tool calls hurt performance; Astra's learned policy selectively avoids unnecessary imagination, preserving high accuracy.
- **Geometric fidelity bounds reasoning utility**: Vanilla Bagel achieves a dismal pose consistency of 9.0, yielding negligible reasoning gains (0.451 to 0.458 on Gemini-3-Flash). After view consistency tuning, pose consistency reaches ~70-75%, unlocking substantial gains (reaching 0.495).

## Highlights & Insights
- **Decoupled Architecture for Generative Reasoning**: Rather than forcing a single model to handle both 3D visual synthesis and multi-turn symbolic reasoning, Astra elegantly decouples them into an agentic reasoning policy and an external action-conditioned world simulator, optimizing each for its distinct inductive bias.
- **Two-Phase Curriculum for Agentic Tool RL**: Overcoming the exploration collapse of sparse gain rewards and the over-imagination pitfall of dense bonuses via a staged "mechanics acquisition $\rightarrow$ selective pruning" curriculum provides a universal blueprint for other tool-augmented multimodal agents.
- **Rigorous Evaluation Metrics for Generative Simulators**: The evaluation protocol combining Depth-Anything pose recovery for geometric consistency with GroundingDINO bounding box topology checks offers a robust standard for benchmarking visual world models.

## Limitations & Future Work
- **Single-DoF and Single-Step Constraints**: Training data for Astra-WM currently filters for single dominant degrees of freedom in camera motion, limiting its generalization to continuous trajectories or complex multi-DoF robotic movements.
- **Vulnerability to Simulator Hallucinations**: Error analysis reveals that when Astra-WM produces subtle spatial inconsistencies, Astra-VL occasionally over-relies on the synthetic frame rather than identifying artifacts against context images.
- **Future Directions**: Developing explicit verification modules (verifier-in-the-loop) to audit imagined frames and training camera action policies guided by expected information gain.

## Related Work & Insights
- **vs. Static Spatial VLMs (e.g., SpatialLLM, Spatial-MLLM)**: Existing methods inject static 3D geometric tokens or depth maps into VLM inputs, remaining passive observers bounded by initially captured pixels. Astra introduces active perspective seeking through interactive imagination.
- **vs. Geometric Tool Agents (e.g., TIGeR, Geometrically-Constrained Agents)**: Traditional agents invoke deterministic solvers (depth back-projection, point cloud registration) over existing frames. Astra queries a generative world model capable of extrapolating unobserved regions beyond the physical visual cone.
- **vs. Thinking with Images (e.g., DeepEyes, Pixel Reasoner, Mini-o3)**: Prior work primarily manipulates existing 2D images via cropping, zooming, or drawing. Astra elevates visual CoT into 3D action-conditioned world simulation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework formulating spatial reasoning as interactive world simulation with tailored view consistency tuning and two-phase RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous comparisons across Direct, Forced, and Agentic settings with extensive ablations on curriculum stages and simulator fidelity.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, elegant narrative bridging cognitive mental modeling with mathematical formulation and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Opens a promising paradigm for embodied AI, autonomous driving, and general 3D spatial intelligence through "generation as mental simulation."

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UniVR: Thinking in Visual Space for Unified Visual Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/univr_thinking_in_visual_space_for_unified_visual_reaso/)
- [\[NeurIPS 2026\] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning.md)
- [\[NeurIPS 2026\] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning](when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi.md)
- [\[CVPR 2026\] Think with 3D: Geometric Imagination Grounded Spatial Reasoning from Limited Views](../../CVPR2026/vlm_reasoning/think_with_3d_geometric_imagination_grounded_spatial_reasoning_from_limited_view.md)
- [\[NeurIPS 2026\] On the Faithfulness of Visual Thinking: Measurement and Enhancement](on_the_faithfulness_of_visual_thinking_measurement_and_enhancement.md)

</div>

<!-- RELATED:END -->
