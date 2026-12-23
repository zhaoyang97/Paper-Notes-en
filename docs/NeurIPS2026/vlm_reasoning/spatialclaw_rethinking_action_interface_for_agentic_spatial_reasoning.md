---
title: >-
  [Paper Note] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning
description: >-
  [NeurIPS 2026][vlm_reasoning][Spatial Reasoning] A training-free spatial agent framework using code execution in a persistent Python kernel as the action interface, outperforming prior spatial agents across 20 benchmarks.
tags:
  - NeurIPS 2026
  - vlm_reasoning
  - Spatial Reasoning
  - Vision-Language Models
  - Agentic Code Execution
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.13673](https://arxiv.org/abs/2606.13673)  
**OpenReview**: [https://openreview.net/forum?id=tHCYfFr3sR](https://openreview.net/forum?id=tHCYfFr3sR)  
**Code**: [https://github.com/NVlabs/SpatialClaw](https://github.com/NVlabs/SpatialClaw)  
**Area**: Multimodal VLM  
**Keywords**: spatial reasoning, vision-language model, agent action interface, Python code execution, 3D/4D perception  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning/)  

## TL;DR
Addressing the rigidity of single-pass code synthesis and structured JSON tool-calls in spatial agents, SpatialClaw establishes code execution within a persistent Python kernel as the agent action interface, empowering VLMs to iteratively compose perceptual and geometric primitives, inspect intermediate feedback, and dynamically refine spatial reasoning across 20 benchmarks.

## Background & Motivation
Spatial reasoning—the capacity to determine where objects are located in 3D, how they move across time, and how multi-view perspectives geometrically interrelate—is a cornerstone of visual intelligence. For state-of-the-art vision-language models (VLMs), however, performing fine-grained spatial and geometric reasoning directly from raw pixels via purely textual chain-of-thought rationales remains notoriously unreliable. To overcome this limitation, recent research has augmented VLMs with specialized visual perception modules, including object detectors, segmenters, and depth or camera pose estimators, offloading metric and geometric extraction to specialized tools.

Nevertheless, the effectiveness of tool-augmented spatial agents is strictly bounded by their action interface. Prior frameworks have predominantly adopted one of two interface paradigms: single-pass code execution, where the agent commits to an entire script before observing any intermediate visual masks or depth reconstructions, rendering failure recovery impossible; or predefined structured tool-call interfaces (such as JSON or XML schemas), which restrict interactions to fixed APIs and prevent the model from dynamically composing outputs via scientific computing libraries like NumPy or SciPy at test time. Both paradigms prove brittle when faced with open-ended, complex 3D multi-view and 4D spatio-temporal reasoning tasks.

This work rethinks the role of code, arguing that code should not merely serve as a one-shot executable script or an API dispatch layer, but rather as an expressive orchestration medium and the primary action interface for spatial agents. **Core idea: SpatialClaw introduces a training-free spatial reasoning framework that adopts code as the action interface, utilizing a persistent Python kernel to iteratively execute code cells, inspect intermediate visual and numerical evidence across turns, and dynamically compose geometric primitives and scientific libraries to revise spatial hypotheses.**

## Method

### Overall Architecture
SpatialClaw wraps a persistent Python kernel within an outer five-stage control loop executed on an isolated per-sample basis. The kernel environment comes pre-loaded with sampled input frames, temporal video metadata, specialized perception modules (Depth Anything 3 and SAM 3), and general-purpose scientific computing libraries (NumPy, SciPy, Matplotlib). The problem-solving flow operates across five sequential stages: an isolated text-only planner first formulates a structured execution blueprint; the main VLM agent then generates single-step Python code cells; an AST-based static sandbox verifies code safety; the kernel executes the cell, retaining all updated variables; and feedback—comprising printed metrics, variable summaries, and registered inline inspection images—is returned to the context to guide the next iteration until a verified answer is submitted.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Images and Question Metadata"] --> B["Stage I: Planner Analysis Blueprint<br/>Decouple planning from execution"]
    B --> C["Stage II: Main Agent Code Generation<br/>Emit single-step Python analysis cell"]
    C --> D["Stage III: AST Sandbox Static Validation<br/>Reject unsafe system calls and syntax errors"]
    D --> E["Stage IV: Persistent Kernel Execution & Feedback<br/>Capture stdout/variables/rendered images"]
    E -->|Insufficient evidence or revision needed| C
    E -->|Sufficient verified evidence collected| F["Stage V: Structured Answer Submission<br/>Submit final answer via ReturnAnswer"]
```

### Key Designs

**1. Persistent Kernel Workspace and Cross-Turn State Retention: Enabling Progressive Hypothesis Verification**

Unlike single-pass code agents that fail upon encountering an initial segmentation error, and structured tool agents unable to retain intermediate tensors, SpatialClaw maintains an active IPython session across all reasoning steps for each problem instance. Intermediate outputs—including binary masks, camera projection matrices, dense 3D point maps, and fitted geometric planes—are preserved as ordinary Python variables in memory. The agent can initiate coarse visual segmentation or metric depth estimation at step $t$ and subsequently reuse those variables for KD-tree nearest neighbor queries, RANSAC surface fitting, or camera trajectory tracing without redundant perception calls. Six entry points govern the workspace: `InputImages` provides preprocessed reference frames; `Metadata` tracks temporal parameters; `tools.Reconstruct` provides metric depth, camera intrinsics/extrinsics, and dense point maps; `tools.SAM3` delivers promptable single-image and video object segmentation; `show()` registers visual overlays and Matplotlib diagnostic figures directly into the visual context of subsequent turns; and `ReturnAnswer()` cleanly terminates the episode upon reaching high confidence.

**2. Decoupled Planning and Execution Control Loop: Enforcing Disciplined Code Reasoning**

To prevent unconstrained LLM code generation from devolving into hallucinated loops or unfocused exploratory searches, SpatialClaw enforces a disciplined five-stage agentic workflow guided by a unified system prompt. Prior to code generation, an isolated planner session—which ingests the question, metadata, and tool specifications without images—synthesizes an explicit investigation plan outlining coordinate system choices, required geometric evidence, and verification checkpoints. The main agent is constrained to structure every response into four markdown sections: Purpose, Reasoning, Next Goal, and Code. Before execution, code cells undergo static AST parsing to reject file I/O, network sockets, dynamic evaluation primitives, and unauthorized system builtins. Runtime exceptions are caught and sanitized into concise tracebacks, prompting the agent to diagnose and self-heal its code. A hard budget of $N_{\text{max}}=30$ steps prevents runaway sessions, supported by a guaranteed chain-of-thought and regex termination fallback.

**3. On-the-Fly Scientific Library Composition and Per-Frame Type Contracts: Eliminating Fixed APIs and Temporal Misalignment**

Conventional spatial agents rely on rigid, hardcoded tool routines whenever a specific geometric relationship is required. SpatialClaw replaces fixed API schemas with open code generation powered by foundational scientific libraries: the agent writes native NumPy and SciPy routines to compute metric distances via `scipy.spatial.KDTree`, measure heading changes via vector dot products and trigonometric operations, or estimate surface orientations. To eliminate dimensional confusion and semantic frame mismatch in dynamic video contexts, all temporal perception outputs are encapsulated in typed containers bound to absolute video frame indices. Attempting to multiply a mask from frame $i$ with a 3D point cloud from frame $j$ triggers an immediate runtime exception at the composition boundary, surfacing semantic mismatches directly to the agent's feedback buffer before corrupting downstream calculations.

### A Worked Example
Consider a complex multi-view spatial query: "From the perspective of Camera 2, is the red sedan located behind or in front of the oak tree?"
1. **Planning Stage**: The planner establishes a strategy: extract keyframes from Camera 1 and 2, invoke SAM 3 to segment the red sedan and oak tree, run 3D reconstruction to extract metric camera extrinsics and world point clouds, and project relative depth along Camera 2's optical axis.
2. **Step 1 (Perception Invocation)**: The main agent generates Python code invoking `tools.SAM3.segment_image_by_text(InputImages[0], "red sedan")` and `tools.Reconstruct.Reconstruct(InputImages)`. The kernel binds `seg_car` and `recon` to persistent variables.
3. **Step 2 (Visual Inspection)**: The agent issues `show(seg_car.visualize(0))`. The returned feedback displays the overlaid mask, confirming that the vehicle boundaries are correctly captured without background leakage.
4. **Step 3 (Metric Computation)**: The agent accesses `recon.points`, filters 3D coordinates using `seg_car` and `seg_tree`, computes their respective centroids, transforms both into Camera 2's reference frame via `extrinsics[1]`, and checks their Z-depth coordinates. Printing the relative metric distance reveals that the sedan is $+1.42\text{m}$ further along the camera axis.
5. **Step 4 (Answer Submission)**: The agent executes `ReturnAnswer("behind")`, solving the multi-view occlusion problem without relying on ambiguous 2D visual heuristics.

## Key Experimental Results

### Main Results
SpatialClaw was comprehensively evaluated across 20 spatial reasoning benchmarks spanning single-image spatial reasoning, multi-view geometry, general spatial understanding, 4D video reasoning, and general video QA, using six open-source VLM backbones from the Qwen3.5, Qwen3.6, and Gemma4 families with a maximum step budget of $N_{\text{max}}=30$. The table below presents comparative performance on Gemma4-31B across representative benchmarks against a no-tool baseline, single-pass code generation, and existing spatial agents:

| Benchmark Category / Dataset | Metric | No-tool Baseline | pySpatial (Single-pass) | SpaceTools (Structured Tool) | SpatialClaw (Ours) |
|------------------------------|--------|------------------|-------------------------|------------------------------|--------------------|
| **Single-Image** (ERQA) | Acc (%) | 58.3 | 50.8 | 52.0 | **61.3** (+3.0) |
| **Single-Image** (SPBench) | Acc + MRA (%) | 55.1 | 53.5 | 45.1 | **68.4** (+13.3) |
| **Multi-View** (MindCube) | Acc (%) | 57.5 | 67.1 | 52.9 | **72.8** (+15.3) |
| **Multi-View** (MMSI) | Acc (%) | 37.9 | 33.2 | 33.1 | **51.3** (+13.4) |
| **Multi-View** (SPAR-Bench) | Acc+MRA+VCI (%) | 55.2 | 51.7 | 53.9 | **63.3** (+8.1) |
| **Video & 4D** (OSI-Bench) | Acc + MRA (%) | 35.6 | 32.0 | 30.2 | **41.9** (+6.3) |
| **Video & 4D** (VSTI-Bench) | Acc + MRA (%) | 54.7 | 55.0 | 56.0 | **67.6** (+12.9) |
| **Video & 4D** (DSI-Bench) | Acc (%) | 45.3 | 43.7 | 43.0 | **62.9** (+17.6) |
| **General Spatial** (ViewSpatial) | Acc (%) | 51.7 | 49.9 | 52.1 | **60.2** (+8.5) |
| **20-Benchmark Overall Avg.** | Score (%) | 53.4 | 47.8 | 48.7 | **59.9** (+6.5) |

SpatialClaw consistently improves over the no-tool baseline across all six evaluated models: reaching **60.4%** on Qwen3.5-397B-A17B (+3.1%p), **62.7%** on Qwen3.6-27B (+7.7%p), and **54.3%** on Gemma4-26B-A4B (+6.3%p). Against SpaceTools, SpatialClaw delivers an average performance gain of **+11.2%p**.

### Ablation Study
Ablation experiments conducted with Gemma4-26B-A4B across 15 representative benchmarks (subsampled to 500 samples per benchmark) isolate the contributions of the action interface, perception tools, and utility helper functions:

| Configuration Variant | Description | 15-Benchmark Avg. (%) | Relative Change (%p) |
|-----------------------|-------------|-----------------------|----------------------|
| **SpatialClaw (Full)** | Full model: persistent code interface + SAM3/DA3 + utilities | **56.9** | - |
| **(I) No Utility Functions** | Strips `tools.Geometry`/`tools.Mask`; retains SAM3/DA3 + NumPy/SciPy | **56.4** | -0.5 |
| **(II) No Perception Tools** | Strips SAM3 and DA3; retains persistent Python kernel + NumPy/SciPy | **51.4** | -5.5 |
| **No-Tool Baseline** | Pure thinking mode without external tool access or code execution | **48.7** | -8.2 |

When holding the toolset and backbone identical while altering only the action interface format, Single-Pass Code achieves **55.2%** and Structured Tool-Calls achieves **56.7%**, both falling well behind SpatialClaw's **59.9%**.

### Key Findings
- **The Action Interface Itself Delivers Intrinsic Gains**: Variant (II), which completely removes specialized depth and segmentation models, still outperforms the no-tool baseline by **+2.7%p** (51.4% vs 48.7%), proving that stateful code execution and numeric introspection intrinsically enhance spatial reasoning.
- **Dynamic Scientific Computing Replaces Hardcoded Utility APIs**: Removing all convenience geometry and mask utility wrappers in Variant (I) results in a negligible drop of only **0.5%p** (56.9% to 56.4%), demonstrating that modern VLMs can fluently write NumPy/SciPy code to solve custom geometric formulations without bespoke APIs.
- **Greatest Gains in Multi-View and Dynamic 4D Tasks**: An LLM-as-judge analysis reveals that over **50%** of SpatialClaw's wins over structured tool-calling stem from multi-step code composition, and **19.5%** from control flow (loops and conditional branching). The largest improvements concentrate in camera motion and trajectory reasoning benchmarks, such as DSI-Bench (+17.6%p to +20.1%p).

## Highlights & Insights
- **Repositioning Code from Execution Endpoint to Orchestration Medium**: Rather than treating code as an isolated, one-off script, SpatialClaw treats the persistent Python namespace as an interactive, inspectable reasoning workspace where perceptual data can be progressively explored, queried, and verified.
- **Training-Free Universal Generalization**: SpatialClaw achieves large, consistent improvements across six diverse vision-language backbones and 20 benchmarks using a single, unified system prompt without any benchmark-specific prompt tuning, fine-tuning, or reinforcement learning.
- **Defensive Type Contracts Guarding Spatial Semantics**: By binding absolute temporal frame indices to perception containers and throwing immediate composition exceptions, SpatialClaw effectively prevents subtle spatial-temporal alignment bugs from silently corrupting multimodal reasoning.

## Limitations & Future Work
- **Perception Quality Remains the Dominant Bottleneck**: Analysis of failure traces reveals that over half of remaining errors stem from segmentation failures, depth scale distortions, or backbone visual hallucinations that cannot be corrected by the action interface alone.
- **Higher Latency and Computation Overhead**: Multi-turn agent interaction involving repeated code generation and heavy 3D visual reconstruction incurs substantial inference latency, restricting immediate application in real-time robotic control.
- **Future Directions**: The authors suggest incorporating reinforcement learning (RL) to optimize code generation strategies, geometric tool selection, and automated error-recovery behaviors within the persistent kernel environment.

## Related Work & Insights
- **vs SpaceTools**: SpaceTools relies on interactive reinforcement learning to fine-tune VLMs over a predefined menu of JSON tool invocations, limiting out-of-distribution generalization; SpatialClaw is training-free, uses open Python code execution, and outperforms SpaceTools by +11.2%p on Gemma4-31B.
- **vs pySpatial / VADAR**: pySpatial and VADAR synthesize monolithic 3D visual programs in a single pass without intermediate feedback; SpatialClaw enables step-by-step code execution, intermediate visual inspection via `show()`, and iterative error recovery.
- **vs CodeAct**: CodeAct established executable Python code as a general action space for LLM agents; SpatialClaw specializes and extends this paradigm to multimodal spatial reasoning by incorporating 3D metric reconstruction, temporal frame contracts, and visual introspection.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneers the paradigm of multi-turn code execution as an interactive action interface for 3D/4D spatial reasoning agents)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Evaluated across 20 spatial benchmarks, six VLM backbones from two major model families, with meticulous controlled ablations and trace-level win/failure analyses)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear problem formulation, compelling architectural rationale, and precise technical descriptions)
- Value: ⭐⭐⭐⭐⭐ (Offers a practical, training-free pathway to dramatically improve spatial and geometric cognition in multimodal AI systems)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators](thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators.md)
- [\[ECCV 2026\] Spatial Amsan: A Benchmark for Perception-Grounded Spatial Reasoning and Action Evaluation in Egocentric Manipulation](https://en.papernotes.org/ECCV2026/vlm_reasoning/spatial_amsan_a_benchmark_for_perception-grounded_spatial_reasoning_and_action_e/)
- [\[NeurIPS 2026\] Perceive, Interact, Reason: Building Tool-Augmented Visual Agents for Spatial Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/perceive_interact_reason_building_tool-augmented_visual_agents_for_spatial_reaso/)
- [\[NeurIPS 2026\] AlloSpatial: Agentic Harness Framework for Spatial Reasoning in Foundation Models](allospatial_agentic_harness_framework_for_spatial_reasoning_in_foundation_models.md)
- [\[CVPR 2026\] GThinker: Towards General Multimodal Reasoning via Cue-Guided Rethinking](../../CVPR2026/vlm_reasoning/gthinker_towards_general_multimodal_reasoning_via_cue-guided_rethinking.md)

</div>

<!-- RELATED:END -->
