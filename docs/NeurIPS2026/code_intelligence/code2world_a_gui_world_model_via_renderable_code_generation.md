---
title: >-
  [Paper Note] Code2World: A GUI World Model via Renderable Code Generation
description: >-
  [NeurIPS 2026][Code Intelligence][GUI World Model] A vision-language GUI world model that predicts future UI states via renderable HTML code generation, aligned with dual render-aware rewards to enhance agent planning.
tags:
  - Code Intelligence
  - Code Intelligence
  - GUI World Model
  - Code Generation
  - Reinforcement Learning
date: 2026-10-27
content_hash: 4c53011c44f4f7d9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/code2world_a_gui_world_model_via_renderable_code_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/code2world_a_gui_world_model_via_renderable_code_generation/) for clean math rendering, diagrams, and cross-venue search.

# Code2World: A GUI World Model via Renderable Code Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.09856](https://arxiv.org/abs/2602.09856)  
**OpenReview**: [https://openreview.net/forum?id=aG2jCapnlk](https://openreview.net/forum?id=aG2jCapnlk)  
**Code**: [https://github.com/Code2World/Code2World](https://github.com/Code2World/Code2World)  
**Area**: Code Intelligence  
**Keywords**: GUI world model, renderable code generation, reinforcement learning, visual feedback revision, agent planning  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/code2world_a_gui_world_model_via_renderable_code_generation/](https://en.papernotes.org/NeurIPS2026/code_intelligence/code2world_a_gui_world_model_via_renderable_code_generation/)  

## TL;DR
Code2World shifts GUI next-state prediction from raw pixels or abstract text to renderable HTML code generation, aligning layout fidelity and action logic via dual-reward Render-Aware Reinforcement Learning (RARL) to serve as a high-fidelity virtual sandbox that enhances downstream agent navigation.

## Background & Motivation
Autonomous GUI agents driven by Multimodal Large Language Models have shown immense potential in automating user tasks across mobile and web interfaces. However, a stark performance gap remains between autonomous agents and human users on long-horizon navigation tasks requiring trial-and-error reasoning and error recovery. A fundamental cornerstone of human proficiency is the cognitive capacity for proactive mental simulation: humans visualize the immediate visual and state consequences of an action prior to execution, allowing them to adjust plans before committing to mistakes. In contrast, current GUI agents typically execute actions directly in a purely reactive fashion. Without predictive foresight, executing an erroneous action at an early step can lead to irreversible side effects—such as accidental data deletion or unauthorized financial transactions—requiring expensive multi-step rollbacks or inducing catastrophic task failure. Providing agents with an action-conditioned virtual sandbox or world model is therefore critical for enabling safe exploration and deliberate planning.

Existing GUI world models remain fundamentally divided across two suboptimal representational paradigms. Text-based methods utilize large language models to forecast state changes through natural language summaries or raw DOM diffs; while these capture semantic goals, they discard critical pixel-level visual layouts and visual appearance essential for visual-language agents. Conversely, pixel-based approaches deploy diffusion models to synthesize future screenshots directly; however, modeling discrete state transitions within continuous pixel spaces struggles with fine-grained structural controllability, frequently causing blurry text artifacts and collapsed interactive geometries. Graphical user interfaces are natively built from structured, programmatic code such as HTML and CSS, which inherently embodies deterministic geometry and discrete layout constraints. **Core idea: frame GUI state simulation as renderable structured code generation, leveraging native HTML as the bridge between symbolic control and high-fidelity deterministic visual rendering, combined with a visual-feedback iterative data revision pipeline and render-aware reinforcement learning with dual rewards.**

## Method

### Overall Architecture
Code2World defines next UI prediction as a two-step conditional generation process: given the current visual observation screenshot $I_t$, the executed user action $a_t$, and the high-level task goal $\mathcal{G}$, a multimodal code generator $\mathcal{M}_\theta$ synthesizes structured HTML code $\hat{C}_{t+1}=\mathcal{M}_\theta(I_t, a_t, \mathcal{G})$, which is subsequently parsed and rendered into a deterministic future visual screenshot $\hat{I}_{t+1}=\mathcal{R}(\hat{C}_{t+1})$ by a headless browser rendering engine $\mathcal{R}$. The framework comprises three core stages: first, curating a high-fidelity corpus of over 80K screen-action-code pairs named AndroidCode via constrained synthesis and visual-feedback revision; second, initializing a vision-language model through code-level Supervised Fine-Tuning (SFT) followed by Render-Aware Reinforcement Learning (RARL) using outcome-based rendering rewards; third, deploying the trained world model as a plug-and-play simulator within a "Propose, Simulate, Select" inference loop to guide agent action selection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Context<br/>(Screenshot It, Action at, Goal G)"] --> B["High-Fidelity Code Corpus Construction<br/>Constrained synthesis + visual-feedback revision"]
    B --> C["Code-level Supervised Fine-Tuning (SFT)<br/>Cold start for HTML syntax and layout"]
    C --> D["Render-Aware Reinforcement Learning (RARL)<br/>Dual rendered outcome rewards + GRPO policy updates"]
    D --> E["Plug-and-Play Agent Foresight Deployment<br/>Propose → Simulate → Select decision cycle"]
```

### Key Designs

**1. High-Fidelity Code Corpus Construction: Constrained Synthesis and Visual-Feedback Revision**

Directly converting mobile UI screenshots into compilable, pixel-accurate HTML using commercial multimodal models typically suffers from structural hallucinations, layout collapse, and unresolvable external asset dependencies. To assemble AndroidCode from raw AndroidControl trajectories, the authors construct a two-tier automated synthesis pipeline. During constrained initial synthesis, the model generates HTML strictly contained within a fixed-dimension root container to mirror native device aspect ratios, while replacing external image URLs with semantic text placeholders (e.g., `[IMG: Red Shoe]`) and rendering interactive icons as inline SVGs. This ensures self-contained, deterministic code. Next, a visual-feedback revision loop renders the generated HTML into an image and computes its SigLIP cosine similarity against the ground-truth target screenshot. If the similarity falls below $\tau=0.9$, the ground truth image, the rendered image, and the candidate code are fed back into the multimodal coder to visually inspect discrepancies and refine the code, yielding over 80K rigorously validated screen-action-code triplets.

**2. Render-Aware Reinforcement Learning: Dual Outcome Rewards for Strategy Alignment**

Standard SFT treats code generation merely as a next-token language modeling task, leaving the model visually oblivious to whether the generated HTML actually renders into a semantically valid and logically coherent interface. To bridge this gap, Render-Aware Reinforcement Learning (RARL) guides policy updates using the visual screenshot rendered directly from the predicted HTML. To prevent embedding models from unfairly penalizing valid stylistic abstractions (such as semantic placeholders), a unified VLM-as-a-Judge evaluates dual decoupled rewards:
- **Visual Semantic Reward ($R_{\text{sem}}$)**: A multimodal judge evaluates the global structural layout alignment and component containment between the rendered prediction $\hat{I}_{t+1}$ and the ground-truth target screenshot $I^*_{t+1}$, rewarding correct structural reconstruction while remaining invariant to placeholder textures:
$$R_{\text{sem}} = \text{VLM}_{\text{judge}}(\hat{I}_{t+1}, I^*_{t+1})$$
- **Action Consistency Reward ($R_{\text{act}}$)**: The judge inspects the triplet $(I_t, a_t, \hat{I}_{t+1})$ to assess whether the visual update between the initial and simulated state logically and causally corresponds to executing action $a_t$, strictly penalizing hallucinated transitions or unresponsive static predictions:
$$R_{\text{act}} = \text{VLM}_{\text{judge}}(I_t, a_t, \hat{I}_{t+1})$$

The composite reward $R_{\text{total}} = \lambda_1 R_{\text{sem}} + \lambda_2 R_{\text{act}}$ is optimized using Group Relative Policy Optimization (GRPO). For each conditioning input, $G=4$ candidate HTML sequences are sampled, advantages are computed via group-normalized relative rewards, and the policy parameters are updated under a clipped surrogate objective with a KL-divergence penalty against the SFT policy.

**3. Plug-and-Play Agent Foresight Deployment: The "Propose, Simulate, Select" Paradigm**

Once trained, Code2World serves as an environment-agnostic virtual sandbox that integrates into any downstream GUI agent without requiring internal parameter updates. During inference, the agent framework operates in three distinct phases: first, the base policy proposes $K$ candidate actions with rationales $\mathcal{P}_t = \{(r_t^{(k)}, a_t^{(k)}, c_t^{(k)})\}_{k=1}^K$; second, Code2World synthesizes HTML code for each branch and deterministically renders their anticipated visual outcomes $\{\hat{I}_{t+1}^{(k)}\}$; third, an external multimodal verifier $\mathcal{S}$ evaluates the simulated future states against task goal $\mathcal{G}$ to score and select the optimal execution branch:
$$a_t^\star = \arg\max_{a_t^{(i)} \in \mathcal{A}_t} \mathcal{S}(I_t, \mathcal{G}, a_t^{(i)}, \hat{I}_{t+1}^{(i)})$$
This look-ahead verification effectively prunes irrational actions, breaks redundant loops, and corrects grounding errors before real-world execution.

### A Worked Example
Consider an agent operating on a note-taking application in AndroidWorld:
1. **Proposal Generation**: The agent has already tapped the save icon in the preceding step, graying out the button. Lacking fine-grained visual acuity, the base agent remains unsure whether saving succeeded and proposes two candidates: Action 1 (tapping the save button again) and Action 2 (tapping the top-left return arrow).
2. **Code Simulation & Rendering**: Code2World simulates both candidates. For Action 1, the synthesized HTML accurately models an inactive button response, rendering an identical screen. For Action 2, the synthesized HTML renders the parent notebook overview list.
3. **Outcome Selection**: The VLM verifier compares both predictions against the user goal "save note and exit". It detects that Action 1 yields zero forward progress (a redundant click), whereas Action 2 successfully advances the workflow to completion. The system selects Action 2, seamlessly preventing an infinite execution loop.

### Loss & Training
The backbone uses Qwen3-VL-8B-Instruct. In Stage 1 (SFT), the vision encoder and multimodal projector are frozen while the language decoder undergoes full-parameter tuning using DeepSpeed ZeRO-2 and Flash Attention on 8 NVIDIA H20 GPUs for 2 epochs, with a 24,576 token context window and a peak learning rate of $2\times 10^{-5}$. In Stage 2 (RL), GRPO uses group size $G=4$, rollout batch size 16, learning rate $1\times 10^{-6}$, KL coefficient $\beta=0.01$, and equal reward weights ($\lambda_1=\lambda_2=0.5$).

## Key Experimental Results

### Main Results
Evaluation assesses both intrinsic Next UI Prediction quality across in-domain (Android Control) and out-of-distribution cross-app (GUI Odyssey) benchmarks, as well as downstream navigation gains on AndroidControl-High (offline) and AndroidWorld (online). Evaluation metrics include Action Adherence ($S_{\text{ad}}$), Action Identifiability ($S_{\text{id}}$), Element Alignment ($S_{\text{ele}}$), Layout Integrity ($S_{\text{lay}}$), SigLIP, and DINO.

| Generation Modality | Model | Android Control (ID) $S_{\text{ad}}$ | Android Control $S_{\text{lay}}$ | GUI Odyssey (OOD) $S_{\text{ad}}$ | GUI Odyssey $S_{\text{lay}}$ |
|---|---|---|---|---|---|
| Pixel Synthesis | Gemini-3-Pro-Image | 92.63 | 63.67 | 88.50 | 42.30 |
| Pixel Synthesis | Doubao-Seedream-4.5 | 85.36 | 55.82 | 89.30 | 40.75 |
| Code Generation | GPT-5 (Zero-shot) | 94.02 | 69.78 | 93.45 | 60.33 |
| Code Generation | Qwen2.5-VL-72B | 73.34 | 48.26 | 56.12 | 20.73 |
| Code Generation | Qwen3-VL-8B (Base) | 59.20 | 42.70 | 34.60 | 14.00 |
| **Ours** | **Code2World-8B** | **94.28** | **70.32** | **92.73** | **49.78** |

In downstream offline navigation on AndroidControl-High, Code2World provides substantial boosts to both generalist and specialized agents:

| Base Agent | Configuration | Action Type Acc. | Grounding Acc. | Success Rate (SR) |
|---|---|---|---|---|
| Qwen2.5-VL-7B | Standalone | 76.66% | 69.64% | 65.16% |
| Qwen2.5-VL-7B | **+ Code2World** | **78.74%** (+2.08) | **74.87%** (+5.23) | **66.47%** (+1.31) |
| Mobile-Agent-v3-7B | Standalone | 82.05% | 75.16% | 67.20% |
| Mobile-Agent-v3-7B | **+ Code2World** | **84.13%** (+2.09) | **78.78%** (+3.62) | **68.41%** (+1.21) |

On the online live-emulator benchmark AndroidWorld (116 tasks across 20 applications), Code2World provides proactive foresight that lifts the task completion rate of Gemini-2.5-Flash from 41.4% to 50.9% (+9.5% absolute improvement).

### Ablation Study
Ablations on Android Control dissect the cumulative contributions of each training phase and reward formulation:

| Training Setup | Action Adherence $S_{\text{ad}}$ | Action Identifiability $S_{\text{id}}$ | Element Align. $S_{\text{ele}}$ | Layout Integrity $S_{\text{lay}}$ | SigLIP |
|---|---|---|---|---|---|
| Qwen3-VL-8B (Base) | 59.20 | 65.80 | 43.10 | 42.70 | 63.88 |
| + SFT Cold Start | 78.45 | 79.12 | 58.65 | 56.30 | 71.50 |
| + SFT + Visual Reward only ($R_{\text{sem}}$) | 78.90 | 78.85 | 65.40 | 61.20 | 76.10 |
| + SFT + Action Reward only ($R_{\text{act}}$) | 88.20 | 84.53 | 60.10 | 57.80 | 74.80 |
| **Code2World (Full SFT + RARL)** | **94.28** | **88.64** | **71.35** | **70.32** | **79.44** |

### Key Findings
- **Complementary Dual Rewards Prevent Hacking**: Optimizing with $R_{\text{sem}}$ alone leads to reward hacking where the model mirrors surface textures while action adherence plateaus; conversely, optimizing with $R_{\text{act}}$ alone sharpens transition causality but fails to refine fine-grained geometric alignments. Combining both is vital for comprehensive world simulation.
- **Extreme Parameter Efficiency**: At 8B parameters, Code2World matches or surpasses open-source models exceeding it by 10x in scale (such as Qwen2.5-VL-72B and InternVL3-78B), demonstrating that native code representation provides far superior inductive bias for UI layouts than unconstrained language modeling.
- **Causal Invariance Across Unseen Environments**: In the OOD GUI Odyssey benchmark, while visual appearance scores drop due to novel graphical styles, action adherence remains exceptionally resilient ($S_{\text{ad}}=92.73$), proving the model learns genuine UI transition dynamics rather than memorizing training layouts.

## Highlights & Insights
- **Paradigm Transformation**: Reframes GUI world modeling away from the dichotomy of abstract language diffs vs. continuous diffusion synthesis, pioneering renderable structured code generation as an optimal compromise between symbolic controllability and visual fidelity.
- **Render-in-the-Loop Optimization**: Embeds browser rendering directly into both the data construction loop (visual-feedback revision) and the policy training loop (RARL outcome rewards), grounding discrete text tokens in visual reality.
- **Emergence of Latent Environmental Dynamics**: The model naturally captures subtle background temporal dynamics, such as realistically advancing the status-bar clock (e.g., 5:46 to 5:47) across multi-step action transitions.

## Limitations & Future Work
- **Dynamic Animations and Complex Media**: Current HTML code generation struggles to model continuous fluid animations, real-time video playback components, or specialized Canvas/WebGL graphics.
- **Inference Latency Overhead**: Parallel candidate simulation and multimodal verification introduce computational latency during online agent deployment; future directions include speculative decoding and compact code representations.
- **Mobile-to-Desktop Expansion**: The current dataset centers around Android mobile interfaces; extending the methodology to multi-window desktop environments (Windows/macOS) remains an open challenge.

## Related Work & Insights
- **vs. Text-Based GUI World Models (Chae et al., 2024; Gu et al., 2024)**: Text-based models produce textual state descriptions or raw DOM updates without visual feedback, which hinders visual grounding; Code2World deterministically renders actual screenshots for multimodal agents.
- **vs. Diffusion-Based GUI Simulators (ViMo, Luo et al., 2025a; Wei et al., 2023)**: Pixel diffusion models blur small text characters and warp button boundaries; Code2World leverages structured HTML syntax to preserve crisp fonts and precise element positioning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a pioneering renderable code generation paradigm for GUI world models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates next UI prediction across ID and OOD setups alongside extensive offline and online agent navigation benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, clear motivations, and detailed qualitative examples.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, plug-and-play simulation sandbox for building safe and capable autonomous GUI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] A Theoretical Analysis of Test-Driven Code Generation](https://en.papernotes.org/NeurIPS2026/code_intelligence/a_theoretical_analysis_of_test-driven_code_generation/)
- [\[ECCV 2026\] Coding with Eyes: Visual Feedback Unlocks Reliable GUI Code Generating and Debugging](https://en.papernotes.org/ECCV2026/code_intelligence/coding_with_eyes_visual_feedback_unlocks_reliable_gui_code_generating_and_debugg/)
- [\[ICLR 2026\] Code World Models for General Game Playing](../../ICLR2026/code_intelligence/code_world_models_for_general_game_playing.md)
- [\[NeurIPS 2026\] Precise Debugging Benchmark: Is Your Model Debugging or Regenerating?](https://en.papernotes.org/NeurIPS2026/code_intelligence/precise_debugging_benchmark_is_your_model_debugging_or_regenerating/)
- [\[ICLR 2026\] CodeSense: a Real-World Benchmark and Dataset for Code Semantic Reasoning](../../ICLR2026/code_intelligence/codesense_a_real-world_benchmark_and_dataset_for_code_semantic_reasoning.md)

</div>

<!-- RELATED:END -->
