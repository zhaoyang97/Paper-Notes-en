---
title: >-
  [Paper Note] VisGym: Diverse, Customizable, Scalable Environments for Multimodal Agents
description: >-
  [NeurIPS2026][Multimodal VLM][VisGym] A standardized benchmark and training suite of 17 long-horizon visually interactive environments across diverse domains, state observability, and dynamics, systematically diagnosing frontier VLM failure modes and demonstrating generalization via information-revealing SFT demonstrations.
tags:
  - "NeurIPS2026"
  - "Multimodal VLM"
  - "multimodal agents"
  - "interactive decision-making"
  - "vision-language gym"
  - "failure diagnosis"
  - "supervised finetuning"
date: 2026-10-31
content_hash: 51ee5b8ddfa2d092
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visgym_diverse_customizable_scalableenvironments_for_multimodal_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visgym_diverse_customizable_scalableenvironments_for_multimodal_agents/) for clean math rendering, diagrams, and cross-venue search.

# VisGym: Diverse, Customizable, Scalable Environments for Multimodal Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2601.16973](https://arxiv.org/abs/2601.16973)  
**Code**: [https://github.com/visgym/visgym](https://github.com/visgym/visgym)  
**Area**: Multimodal VLM  
**Keywords**: multimodal agents, interactive decision-making, vision gym environments, failure mode diagnosis, heuristic solver SFT  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visgym_diverse_customizable_scalableenvironments_for_multimodal_agents/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visgym_diverse_customizable_scalableenvironments_for_multimodal_agents/)  

## TL;DR
VisGym introduces 17 diverse, long-horizon visually interactive environments with fine-grained parameterization and heuristic multi-step oracle solvers, providing controlled cross-domain diagnoses of 12 frontier VLMs that reveal long-context reverse-scaling and visual grounding bottlenecks, while substantially boosting generalization via information-revealing SFT demonstrations.

## Background & Motivation
Human execution of everyday tasks inherently depends on the tight, closed-loop integration of perception, working memory, and sequential decision-making over extended horizons—such as operating physical tools, navigating unfamiliar interactive software interfaces, or exploring unknown 3D environments. While foundation Vision-Language Models (VLMs) have demonstrated exceptional proficiency on static visual question answering, cross-modal multiple-choice benchmarks, and pure-text multi-step reasoning tasks (e.g., web search and code execution), their capabilities and failure mechanisms remain poorly understood when visual perception must be tightly coupled with sequential, interactive decision-making. Prior empirical studies in robotic manipulation, computer-use GUI agents, and video games frequently observe brittle visual grounding, high failure rates, and poor generalization. However, these insights are largely domain-specific and observational, offering little systematic, controlled diagnosis of how domain-agnostic factors—such as context horizon, representation modality, environment feedback, and goal visibility—govern agent behavior across tasks.

Existing visually interactive benchmarks suffer from notable limitations: many suites either focus narrowly on a single domain, support evaluation only without providing scalable ground-truth supervision trajectories, or conflate environmental dynamics, partial observability, and visual complexity. Consequently, researchers cannot easily determine whether an agent fails due to deficits in high-level temporal reasoning or bottlenecks in low-level visual grounding and state tracking. To advance interactive visual intelligence, the community requires a benchmark that unites broad domain diversity, fine-grained parametric difficulty controls, a standardized function-calling interface, and built-in heuristic solvers for both evaluation and scalable post-training.

VisGym addresses these challenges by extending the classic Gymnasium architecture to long-horizon multimodal decision-making across 17 environments spanning symbolic puzzles, real-world image manipulation, active 3D navigation, and simulated robotic physics. Each environment is equipped with a stochastic multi-step oracle solver and exposes unified control knobs over context truncation, text versus image representation, linguistic feedback removal, and goal observation conditioning. **Core Idea: construct VisGym, a unified suite of 17 customizable multimodal environments with oracle solvers, enabling cross-domain controlled diagnosis of frontier VLM failure modes and effective post-training via information-revealing demonstrations.**

## Method

### Overall Architecture
VisGym extends the standard reinforcement learning Gymnasium abstraction to accommodate the native function-calling and multimodal reasoning properties of vision-language models. At each interaction turn $t$, the agent receives a multi-turn multimodal interaction history $H_t = \bigl(I, \{(o_\tau, a_\tau, f_\tau)\}_{\tau < t}\bigr)$, where $I$ denotes the natural language task specification and function constraints, $o_\tau \in \mathbb{R}^{H \times W \times C}$ represents the rendered visual observation (or its optional ASCII text equivalent), $a_\tau$ is the agent's parameterized action, and $f_\tau$ is textual environment feedback. The agent selects an action conditioned on $H_t$, and the episode proceeds until the agent issues an explicit `stop()` action or reaches the maximum step threshold.

Architecturally, VisGym decouples task-specific environment dynamics, step validation, and expert trajectory synthesis. Each environment manages its own observation renderer, transition rules, and difficulty controllers; a unified `Step` function robustly parses the free-form text output into an action name and argument payload, executes domain validation, updates environment state, and compiles structured feedback. Meanwhile, built-in heuristic oracle solvers provide deterministic or exploratory demonstration trajectories, supplying rigorous zero-shot performance baselines as well as scalable datasets for Supervised Fine-Tuning (SFT) and online reinforcement learning.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task instruction and visual observation<br/>Instruction I + Observation o_t"] --> B["Function-conditioned action parser<br/>Validation & Payload Extraction"]
    B -->|Format error or bounds violation| C["Textual error feedback<br/>Format / Bounds Feedback f_t"]
    B -->|Valid function call| D["Gym transition and visual rendering<br/>Environment State Update"]
    D --> E["Termination check and reward evaluation<br/>Reward & Step Quota Check"]
    E -->|Episode active| F["Update interaction history H_t<br/>History Buffer (o_t, a_t, f_t)"]
    F -->|Multi-turn feedback loop| A
    E -->|Terminated| G["Return binary success reward<br/>Evaluation Metric"]
    H["Multi-step heuristic oracle solver<br/>BFS / Graph Search / FSM Oracles"] -.->|Information-revealing traces| I["SFT & Online RL post-training pipeline<br/>Demonstration Generation"]
```

### Key Designs

**1. Function-Conditioned Action Space and Grounded Environment Feedback: Decoupling Semantics from Low-Level Control**

Standard Gymnasium environments typically rely on fixed-dimensional discrete indexes or continuous numerical control vectors, which disrupt the natural function-calling and cross-task transfer capabilities of foundation VLMs. VisGym abstracts actions into expressive function calls with explicit parameter signatures, such as `swap((r1, c1), (r2, c2))` in Jigsaw, `rotate([dy, dp, dr])` in 3D mental rotation, or `move([x, y, z])` and `gripper(g)` in robotic manipulation. Prior to interaction, the full function schema, argument bounds, and constraints are provided in the system prompt, enabling zero-shot execution without domain-specific action head adaptations.

To prevent agents from becoming trapped when subtle visual changes cannot be perceived, VisGym introduces a structured textual feedback channel $f_\tau$. When a model issues an invalid payload, attempts to move into an obstacle (e.g., hitting a maze wall or sliding a block into an occupied cell), or exceeds spatial limits, the environment retains its visual state and returns a concrete diagnostic message (e.g., `"Cannot move into a wall"` or `"invalid format"`), alongside the remaining turn quota. This separates failures caused by format misunderstandings from fundamental breakdowns in high-level reasoning.

**2. Dual-Modality Observation and Factor-Isolated Environments: Dissecting Perception versus Planning Bottlenecks**

To diagnose why multimodal agents fail, VisGym incorporates controlled perturbations across modalities and information channels. For four symbolic tasks—Matchstick Equation, Maze 2D, Patch Reassembly, and Sliding Block—the platform provides fully aligned, isomorphic ASCII text representations alongside default RGB renderings. By eliminating the visual encoding module entirely, researchers can isolate whether an agent's failure stems from combinatorial planning complexity or brittle low-level visual grounding.

VisGym further provides dynamic levers over interaction histories (retaining 1 turn, 2 turns, 4 turns, or full unbounded history), the complete removal of textual feedback (forcing pure visual state-transition inference), and upfront exposure of the final goal observation $o_{gt}$. These controllable knobs transform VisGym into an experimental testbed capable of quantifying the negative effects of visual context dilation, perceptual numbness without text confirmation, and premature task termination induced by goal misjudgment.

**3. Heuristic Oracle Solvers and Information-Revealing Demonstrations: Overcoming Partial Observability and Unknown Dynamics**

Post-training multimodal agents for interactive tasks is severely bottlenecked by the absence of scalable, multi-step demonstration data. VisGym equips all 17 environments with analytical or graph-search oracle solvers, including Breadth-First Search (BFS) for sliding blocks, A*/Dijkstra for 2D/3D mazes, and finite-state machines for robotic pick-and-place. Beyond computing optimal shortest paths, these solvers can inject stochastic, reversible exploratory moves (such as temporary back-and-forth steps), synthesizing diverse demonstration sets with varying horizon distributions.

Crucially, in partially observable Markov decision processes (POMDPs) or environments with uncalibrated dynamics, standard greedy shortest-path trajectories fail to expose hidden environmental variables. VisGym implements an "information-revealing" demonstration design: in Matchstick Rotation with an unknown coordinate scale, the solver performs two calibrated unit moves to ground the visual-to-action ratio before making the final alignment; in 3D object rotation with partial viewpoint visibility, the solver executes full 360-degree rotations across principal axes to reveal hidden 3D geometry before homing in on the target pose. This enables imitation learning to acquire active exploration behaviors necessary for state disambiguation.

## Key Experimental Results

### Main Results
Evaluation of 12 representative vision-language models across the 17 VisGym environments under Easy (max 20 steps) and Hard (max 30 steps) configurations, evaluated across 70 independent episodes per task and setting:

| Model Category | Evaluated Model | Easy Avg. Success (%) | Hard Avg. Success (%) | Behavioral Strengths & Weaknesses |
|---|---|---|---|---|
| Proprietary Frontier | Gemini 3 Pro | **46.61** | **26.00** | Highest baseline overall; strong low-level visual grounding, but drops sharply on Hard |
| Proprietary Frontier | GPT-5 | 42.15 | 24.85 | Best resilience to long visual context; strongest on Matchstick Rotation and long-tail steps |
| Proprietary Frontier | Gemini 2.5 Pro | 41.80 | 22.30 | Excels at fine-grained spatial alignment (top on Jigsaw, Maze 2D, Sliding Block) |
| Proprietary Frontier | Claude Sonnet 4 | 35.20 | 18.70 | Fewer action loops; trajectory step distribution strongly concentrates at 3–5 steps |
| Proprietary Frontier | Grok 4 Fast | 31.40 | 15.60 | Notable state tracking degradation in complex 3D and partially observable tasks |
| Proprietary Frontier | Qwen-VL-Max | 28.90 | 14.10 | Relies on immediate visual cues; brittle multi-step consistency |
| Open-Weight General | Qwen3-VL-235B-Instruct | 36.80 | 20.40 | Top open model; outstanding object localization (leads Referring Dot-Pointing) |
| Open-Weight General | GLM-4.5V | 29.50 | 15.20 | Decent textual instruction adherence; weak in geometric rotation and manipulation |
| Open-Weight General | Llama-4-Maverick | 27.10 | 13.80 | Steep step density drop-off; success rate plunges when requiring >5 steps |
| Open-Weight General | Qwen-2.5-VL-72B-Instruct | 25.40 | 12.60 | Strong at Counting; prone to action looping in long-horizon planning |
| Open-Weight General | Gemma 3-27B-Instruct | 18.20 | 8.90 | High frequency of early giving-up and premature termination |
| Domain-Specific | UI-Tars-1.5-7B | 14.30 | 6.50 | Severe action looping (87% of traces) and state mismanagement (35%) |
| Finetuned Comparison | Qwen2.5-VL-7B (Mixed SFT) | 59.00 | 21.00 | Outperforms all frontier models on seen Easy tasks; limited Hard generalization |
| Finetuned Comparison | Qwen3-VL-8B (Mixed SFT) | 64.00 | **39.50** | Substantially outperforms Qwen2.5-VL on unseen Hard tasks (nearly 2x gain) |

### Ablation & Controlled Diagnostic Studies
Controlled diagnostic experiments isolating interaction context, representation modality, environment feedback, and goal exposure:

| Diagnostic Dimension | Experimental Setting | Environments / Models Evaluated | Performance & Metric Shift | Key Empirical Findings & Insights |
|---|---|---|---|---|
| **Context History Length** (Turns Kept) | 1 turn (current)<br/>2 turns (curr + 1 prev)<br/>4 turns (curr + 3 prev)<br/>$\infty$ (unbounded full history) | Maze 2D, Sliding Block, Fetch Reach, Match Rotation<br/>(GPT-5, Gemini 2.5 Pro) | 1 Turn: 18.5%<br/>2 Turns: 27.2%<br/>**4 Turns: 36.8%**<br/>$\infty$ History: 24.1% | Clear reversed-U curve: moderate context grounds action dynamics, while unbounded history dilutes attention with stale, redundant image frames |
| **Observation Modality** (Vision vs. Text) | Visual Image (Image)<br/>Symbolic ASCII (Text) | Patch Reassembly, Maze 2D, Sliding Block, Match Equation<br/>(GPT-5) | Image: 14.5%<br/>**Text (ASCII): 48.2%** | GPT-5 achieves 3–4x higher success with ASCII text, indicating its primary bottleneck is low-level perceptual grounding rather than long-horizon reasoning |
| **Environment Feedback** (Text Feedback) | With Environment Feedback<br/>No Textual Feedback | Maze 3D, Maze 2D, Sliding Block, Match Equation<br/>(All primary models) | With FB: 29.4%<br/>**No FB: 17.8%**<br/>(>35% relative decline) | Performance drops consistently across models, demonstrating that VLMs struggle to infer constraint violations from visual transitions alone |
| **Initial Goal Exposure** (Final Goal Image) | Without Final Goal Obs.<br/>With Final Goal Obs. | Jigsaw, Colorization, Patch, Zoom-In, Match Equation<br/>(GPT-5, Gemini 2.5 Pro) | Jigsaw/Patch: Marked gains<br/>Zoom-In/Match: **Sharp drops** | While goals aid search, fine-grained perceptual limitations cause models to mistakenly perceive the initial state as already solved (80% false match rate), prompting premature stops |
| **Demonstration Curation** (SFT Strategy) | Greedy Shortest (3 Moves)<br/>Information-Revealing (2 Units + 1) | Matchstick Rotation (Unknown Scale Dynamics)<br/>Qwen2.5-VL-7B SFT | 3 Moves: 32.9%<br/>**2 Units+1: 70.0%** | Probing unit steps calibrate unknown scale dynamics, more than doubling success rate; demonstrates SFT quality hinges on information-revealing structure |
| **Module Specificity** (Module Finetuning) | Vision Encoder Only<br/>LLM Backbone Only<br/>Joint Full Finetuning | Entire VisGym Task Suite<br/>(Synergy Analysis) | Vision: Gains on spatial tasks<br/>**LLM: Dominates overall gains**<br/>Joint: Superior synergy | LLM backbone finetuning is the primary driver of multi-step decision improvements, especially under partial observability and unknown dynamics |

### Key Findings
- **Low Overall Success Rates Across Frontier VLMs**: Constrained to 20–30 interaction steps, even top proprietary models like Gemini 3 Pro and GPT-5 achieve only 26.0% and 24.85% success on VisGym Hard, while open-weight models achieve 10%–20%, confirming that visually grounded sequential decision-making remains an open challenge.
- **Prevalence of Four Core Failure Patterns**: Automated StringSight clustering identifies that failures are dominated by: (1) **Action Looping** (over 60% of traces), where agents oscillate between fixed actions when uncertain; (2) **State Mismanagement**, where agents repeatedly ignore collision feedback; (3) **Early Termination**, giving up prematurely; and (4) **Failure to Exploit Visual Signals**, ignoring objects drifting out of frame or already aligned targets.
- **Stronger Base Models Enhance Out-of-Distribution Generalization**: When trained exclusively on Easy solver demonstrations, Qwen3-VL-8B nearly doubles the Hard success rate of Qwen2.5-VL-7B (39.50% vs. 21.00%), demonstrating that improved base model representations are critical for generalizing across difficulty gaps.

## Highlights & Insights
- **Standardized and Extensible Multimodal Gym**: Elevates visual gym benchmarks from fixed pixel grids and continuous joint vectors into a customizable, function-calling framework with parametric difficulty controls.
- **Reversed-U Context Scaling Law in Multi-Step Vision**: Disproves the assumption that longer visual context windows monotonically improve performance, showing that unbounded image histories cause attention dilution and performance degradation.
- **Information-Revealing SFT Demonstration Paradigm**: Demonstrates that for partially observable environments and uncalibrated dynamics, trajectories that actively disambiguate hidden states deliver far superior imitation learning outcomes compared to standard greedy shortest paths.

## Limitations & Future Work
- **High-Level Semantic Action Discretization**: VisGym operates primarily on discrete function-calling primitives and does not yet capture continuous, millisecond-level torque control or real-time visual servoing.
- **Gap Between Synthetic/Rendered Assets and Real-World Physical Noise**: Environments like Matchstick Equation and ASCII variants are somewhat idealized; real robotic tasks involve sensor noise, non-rigid deformations, and challenging lighting variations.
- **Computational Cost of Automated VLM Diagnostic Annotators**: Relying on external models (e.g., GPT-4.1) for trajectory clustering introduces API costs, limiting automated failure analysis across every ablation setting.

## Related Work & Insights
- **vs. OSWorld / VisualAgentBench / VLABench**: Prior benchmarks focus on single domains (e.g., OSWorld for desktop operating systems, VLABench for robot arms) and primarily support evaluation without native multi-step oracle solvers. VisGym spans 17 diverse tasks across puzzles, 3D navigation, and manipulation, supporting both zero-shot evaluation and scalable post-training.
- **vs. VLM-Gym / KORGym**: Earlier visual game environments typically feature only 4–6 tasks confined to fully observable 2D toy domains. VisGym incorporates 3D rendering, partial observability (POMDP), uncalibrated dynamics, and paired ASCII ablation suites.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a comprehensive, customizable multimodal gym platform uniting parametric difficulty, domain diversity, and multi-step oracle solvers.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 12 leading frontier models with extensive controlled ablations spanning context length, modality shifts, and feedback removal.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, sharp failure taxonomy, and clear presentation across figures and appendices.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational benchmark and training methodology for next-generation vision-language and vision-language-action agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] ProSoftArena: Benchmarking Hierarchical Capabilities of Multi-modal Agents in Professional Software Environments](../../CVPR2026/multimodal_vlm/prosoftarena_benchmarking_hierarchical_capabilities_of_multi-modal_agents_in_pro.md)
- [\[NeurIPS 2026\] CogArena: Benchmarking Multimodal Agents on Interactive Behavioral Experiments](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/cogarena_benchmarking_multimodal_agents_on_interactive_behavioral_experiments/)
- [\[CVPR 2025\] Scalable Video-to-Dataset Generation for Cross-Platform Mobile Agents](../../CVPR2025/multimodal_vlm/scalable_video-to-dataset_generation_for_cross-platform_mobile_agents.md)
- [\[NeurIPS 2026\] MMSkills: Towards Multimodal Skills for General Visual Agents](mmskills_towards_multimodal_skills_for_general_visual_agents.md)
- [\[NeurIPS 2026\] Automotive-Env: Benchmarking Multimodal Models in Automotive Cockpit Environments](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/automotive-env_benchmarking_multimodal_models_in_automotive_cockpit_environments/)

</div>

<!-- RELATED:END -->
