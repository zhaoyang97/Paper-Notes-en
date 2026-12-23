---
description: Evaluation and analysis of TALES (Text Adventure Learning Environment Suite), a benchmark unifying 5 environments and 122 games to test composite reasoning in LLMs under minimal scaffolding.
tags:
  - LLM Reasoning
  - Text Adventure Games
  - Sequential Decision Making
  - Agent Benchmark
  - Zero-Shot Evaluation
content_hash: a30c2427752a12d3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/tales_text_adventure_learning_environment_suite/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/tales_text_adventure_learning_environment_suite/) for clean math rendering, diagrams, and cross-venue search.

# TALES: Text Adventure Learning Environment Suite

**Conference**: NeurIPS 2026  
**arXiv**: [2504.14128](https://arxiv.org/abs/2504.14128)  
**Code**: [https://microsoft.github.io/tale-suite](https://microsoft.github.io/tale-suite)  
**Area**: LLM Reasoning  
**Keywords**: Text-Adventure Games, Composite Reasoning, Sequential Decision-Making, Agent Benchmark, Zero-Shot Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/tales_text_adventure_learning_environment_suite/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/tales_text_adventure_learning_environment_suite/)  

## TL;DR
TALES establishes a unified benchmark spanning 5 classic text-adventure environments and 122 games under minimal scaffolding, revealing that while top LLMs succeed on synthetic tasks, they collapse to under 15% on human-authored interactive fiction.

## Background & Motivation
The central bottleneck for Large Language Models (LLMs) in sequential decision-making stems from cascading compounding errors: as interaction trajectories lengthen, grounded causal constraints become increasingly rigid, meaning a failure in any single reasoning dimension rapidly derails subsequent task execution. Text-adventure games serve as canonical grounded environments featuring long-horizon causal dependencies, partially observable state spaces, and intricate puzzles. However, prior benchmarks either focus on narrow sub-frameworks, inject excessive domain-expert scaffolding (e.g., explicit affordance hints, admissible action filtering, external goal decomposition), or truncate game scope to artificially inflate success rates, thereby obscuring models' genuine autonomous reasoning capabilities.

Real-world deployment of autonomous LLM agents demands an intertwined composition of distinct reasoning skills: spatial reasoning to traverse and map topological environments, deductive reasoning to derive valid actions from general world principles and eliminate distractors, inductive reasoning to discover latent environment-specific physics and grammar from execution feedback, and grounded reasoning to maintain situational awareness across expanding interaction histories. In complex, unguided domains, an agent cannot rely on external human heuristics; it must explore, make errors, and recover entirely on its own.

To rigorously benchmark frontier models in raw, unaugmented settings, this work follows the Evidence-Centered Benchmark Design (ECBD) framework to consolidate the full spectrum of synthetic and human-authored interactive fiction. **Core idea: build TALES, a minimally scaffolded text-adventure benchmark unifying 5 classic frameworks and 122 games, using a four-skill composite reasoning taxonomy and a novel Simon Says memory litmus test to diagnose why state-of-the-art models collapse on human-designed puzzles.**

## Method

### Overall Architecture
TALES unifies five established text-adventure frameworks (TextWorld, TextWorldExpress, ALFWorld, ScienceWorld, and Jericho) under a standardized text interaction interface comprising 122 diverse games. Operating strictly in a zero-shot setting with minimal system prompting, the environment feeds textual observations and feedback directly to the model, which outputs short action phrases executed by the game engine. To verify whether candidate models possess the necessary baseline sequential memory and instruction-following abilities before entering complex worlds, TALES introduces "Simon Says" as an initial litmus test.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Observation & History"] --> B["Simon Says Instruction & Memory Litmus Test"]
    B -->|Exceeds Baseline Threshold| C["TALES Unified Multi-Environment Suite"]
    C --> D["Four-Skill Composite Reasoning Decoupling"]
    D --> E["Minimal Scaffolding & Error Cascade Attribution"]
    E --> F["Action Generation & Engine Feedback Execution"]
```

### Key Designs

**1. Simon Says Instruction & Memory Litmus Test: Pre-requisite gatekeeper for long-horizon reasoning**

Before subjecting LLMs to sprawling text worlds, the benchmark requires a clean diagnostic unit test to determine whether a model can reliably follow sequential instructions over extended horizons. Implemented in TextWorldExpress, Simon Says provides two modes: a basic version requiring immediate single-step instruction echoing, and a "Simon Says With Memory" version that presents an expert walkthrough sequence at the start of the game, requiring the agent to execute actions step-by-step in exact order. Any wrong command or out-of-order execution immediately aborts and resets the game to zero. Despite being conceptually simple—analogous to a programmatic copy task—performance on the 100-step memory variant strongly predicts an agent's downstream progress across the wider TALES benchmark (Pearson correlation $r = 0.83$), effectively filtering out models that cannot maintain basic chronological state alignment.

**2. TALES Unified Multi-Environment Suite: Spanning synthetic rules to human-authored literature**

Addressing fragmented evaluations in the literature, TALES standardizes five canonical frameworks into a single evaluation suite. The benchmark covers synthetic recipe following in CookingWorld (TextWorld, 10 difficulty tiers with ingredients across up to 12 rooms), high-throughput simulation (TextWorldExpress, 16 scenarios operating orders of magnitude faster with strict syntactic parsing), vision-degraded embodied household chores (ALFWorld, 12 tasks with single-item inventory limits and notoriously uninformative error messages), open-world elementary science curriculum experiments (ScienceWorld, 30 tasks with non-linear completion paths and irreversible dead states), and human-written interactive fiction classics (Jericho, 54 long-horizon games spanning 17 to over 500 steps across diverse literary genres). This graded progression allows researchers to isolate precisely where models falter along the spectrum of environmental complexity.

**3. Four-Skill Composite Reasoning Decoupling: Systematic diagnosis of interactive failure modes**

TALES formally evaluates decision-making across four fundamental reasoning dimensions:
- **Spatial Reasoning**: Tracking spatial relationships, building mental topological graphs, navigating room layouts, and backtracking to locate items;
- **Deductive Reasoning**: Applying general world principles and commonsense logic to prioritize relevant receptacles, filter distractor objects, and anticipate irreversible consequences;
- **Inductive Reasoning**: Inferring implicit environment dynamics and interaction rules from observations and execution feedback (e.g., discovering strict command syntax or latent physical affordances);
- **Grounded Reasoning**: Maintaining situational awareness by filtering out stale or irrelevant context from long dialogue histories to determine admissible actions in the current state.

These four capabilities are deeply interdependent. In ALFWorld, for instance, an inductive failure to infer that the uninformative feedback "Nothing happens" means the agent's hands are full directly precipitates subsequent deductive and spatial planning breakdowns.

**4. Minimal Scaffolding & Error Cascade Attribution: Pure capability evaluation devoid of expert bias**

Unlike existing benchmarks that supply candidate action sets, domain-specific grammar parsers, or handcrafted sub-goal planners, TALES enforces minimal inductive bias. Agents receive only raw room descriptions and system feedback without extra human guidance. Trajectories are capped at 100 steps (a horizon where human walkthroughs can achieve an average of 57% of total points in Jericho). This unaugmented zero-shot setup reveals three pervasive architectural failure modes across frontier models: state hallucinations caused by context dilution in long horizons, infinite action loops stemming from failure to process negative feedback, and the inability of parametric memory (such as pre-trained walkthroughs of Zork1) to ground dynamically into closed-loop execution.

### Loss & Training
TALES is an evaluation and benchmarking framework testing 34 frontier open-weights and closed-weights language models under zero-shot prompting. For native reasoning models (e.g., Claude-3.7-Sonnet, OpenAI o1, o3-mini, DeepSeek-R1, and Gemini-2.5-Pro), intermediate reasoning traces are generated per step; DeepSeek-R1 utilizes a two-stage sequential prompting strategy (first generating the thinking trace, then predicting the action). All evaluations are run with greedy decoding ($\tau = 0$) across 5 random environment seeds to calculate average scores and standard deviations.

## Key Experimental Results

### Main Results
The authors evaluated 34 frontier LLMs across all 122 games. Table 1 summarizes the core attributes of each constituent framework alongside top agent scores.

| Framework | #Games | Avg. Walkthrough Length | Informative Feedback | Synthetic | Intermediate Rewards | Nearest-Neighbor Parser | Dead States | Top Zero-Shot Score (Claude-3.5-Sonnet) | Top Reasoning Model Score |
|---|---|---|---|---|---|---|---|---|---|
| TextWorld | 10 | 13.70 | Yes | Yes | Yes | Yes | Yes | 95.5 | 100.0 (Gemini-2.5-Pro) |
| TextWorldExpress | 16 | 33.06 | Yes | Yes | Yes | No | Yes | 81.6 | 91.8 (Gemini-2.5-Pro) |
| ALFWorld | 12 | 5.83 | No | Yes | No | No | No | 75.0 | 83.3 (Claude-3.7-Sonnet) |
| ScienceWorld | 30 | 41.67 | Yes | Yes | Yes | Yes | Yes | 82.3 | 80.1 (o1) |
| Jericho | 54 | 87.15 | Yes | No | Yes | Yes | Yes | 9.6 | 13.4 (Gemini-2.5-Pro) |

Table 2 presents the overall performance breakdown of representative frontier models across all five environments (extracted from Table 3 in the paper):

| Model | TextWorld | TextWorldExpress | ALFWorld | ScienceWorld | Jericho | Cumulative Average Score |
|---|---|---|---|---|---|---|
| Claude-3.7-Sonnet | 97.3 | 91.3 | 83.3 | 76.5 | 12.5 | 52.5 |
| Claude-3.5-Sonnet | 95.5 | 81.6 | 75.0 | 82.3 | 9.6 | 50.4 |
| Gemini-2.5-Pro (preview) | 100.0 | 91.8 | 75.0 | 64.2 | 13.4 | 49.3 |
| OpenAI o1 | 97.8 | 70.2 | 28.3 | 80.1 | 10.3 | 44.2 |
| GPT-4o | 83.6 | 80.6 | 56.7 | 61.4 | 5.6 | 40.6 |
| Claude-3.5-Haiku | 94.9 | 79.8 | 26.7 | 67.3 | 5.0 | 39.6 |
| Llama-3.1-405B-Instruct | 90.9 | 79.2 | 31.7 | 51.8 | 6.1 | 36.4 |
| Qwen2.5-72B-Instruct | 76.5 | 83.8 | 36.7 | 35.0 | 2.9 | 30.7 |
| OpenAI o3-mini | 83.2 | 61.1 | 11.7 | 48.4 | 4.5 | 29.9 |
| DeepSeek-R1 | 37.1 | 38.6 | 0.0 | 15.8 | 1.0 | 12.4 |
| Llama-3.1-8B-Instruct | 29.7 | 50.3 | 0.0 | 15.7 | 2.3 | 13.9 |

### Ablation Study
To investigate sequential memory, uninformative feedback resilience, and human-level narrative complexity, targeted ablations were analyzed:

| Diagnostic Task / Setting | Representative Model Performance | Key Findings & Empirical Observations |
|---|---|---|
| Simon Says (Basic 10-100 steps) | Nearly all frontier models score ~100.0 | Direct instruction following without temporal planning is readily solved by most modern LLMs. |
| Simon Says With Memory (100 steps) | Claude-3.7 (99.6), o1 (20.4), GPT-4o (100.0) | Multi-step blind execution exposes severe sequencing slips; o1 fails repeatedly due to single-step execution divergence resetting the game. |
| ALFWorld Feedback Ablation | Top models: 75%–83%; Small models: 0% | Without visual grounding and with feedback collapsed to "Nothing happens", weaker models fail to infer the single-item inventory constraint and stall permanently. |
| Zork1 (Human Interactive Fiction) | Claude-3.7 (<30%), 100-step ceiling = 29.1% | Despite thinking traces explicitly recalling Zork lore and walkthrough text, agents fail to ground instructions into consistent actions, dying or looping early. |

### Key Findings
- **The Chasm Between Synthetic Environments and Human Fiction**: While top models achieve 80–100% on synthetic environments (TextWorld, ScienceWorld), they fail dramatically on Jericho (scoring only 9.6–13.4%), achieving less than a quarter of the score accessible to a human player within 100 steps.
- **Parametric Knowledge Cannot Substitute for Grounded Reasoning**: In Zork1, Claude-3.7-Sonnet's internal chain-of-thought frequently references Zork puzzle solutions verbatim (indicating training data contamination). However, the moment an action fails or the environment diverges slightly, the agent fails to re-ground itself, falling into repetitive loops or fatal traps (e.g., the Grue puzzle).
- **Context Dilution Degrades Inductive Feedback Processing**: In long-horizon tasks like ScienceWorld, increasing history length causes models to overlook critical feedback. After an invalid action syntax error, agents routinely abandon the room rather than correcting the syntax, or become trapped in infinite self-resetting loops.

## Highlights & Insights
- Evaluates autonomous agents under zero-shot conditions without artificial scaffolding, providing a true reflection of LLMs interacting with grounded APIs in the wild.
- Introduces Simon Says with Memory as an elegant, computationally inexpensive unit test that strongly correlates ($r = 0.83$) with full-suite text-adventure performance.
- Illuminates the "thought-action gap" in modern reasoning models: extended thinking traces often express valid commonsense hypotheses but fail to translate them into compliant, grounded environmental commands when confronted with negative feedback.

## Limitations & Future Work
- Due to API expenditure and computational constraints, gameplay was capped at 100 steps, which truncates the later stages of massive human-written games requiring 500+ steps.
- Reasoning model analysis discarded previous thinking traces at each turn, which contributed to inter-step reasoning contradictions; persistent reasoning graphs or external memory buffers remain an open research avenue.
- Performance metrics rely primarily on game engine scores rather than automated semantic slicing of the four distinct reasoning failure types along individual trajectories.

## Related Work & Insights
- **vs Balrog (Paglieri et al., 2024)**: Balrog incorporates multimodal gaming environments but simplifies game scopes and provides action filtering; TALES preserves canonical game rules and minimal scaffolding to benchmark raw linguistic reasoning.
- **vs AgentBoard (Chang et al., 2024)**: AgentBoard offers multi-turn progress tracking but injects substantial inductive biases and expert guidance; TALES proves that unassisted autonomous exploration remains an unsolved challenge for state-of-the-art LLMs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifies 5 diverse text-adventure ecosystems into a single benchmark and introduces the Simon Says memory litmus test.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive zero-shot evaluation across 34 models and 122 games with rigorous qualitative error attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured, insightful analysis of composite reasoning bottlenecks and model failure trajectories.
- Value: ⭐⭐⭐⭐⭐ Sets a challenging, contamination-resistant standard for evaluating long-horizon sequential decision-making in autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] CSRP: Chain-of-Thought Reasoning for Chinese Text Correction via Reinforcement Learning with Efficiency-Aware Rewards](../../ACL2026/llm_reasoning/csrp_chain-of-thought_reasoning_for_chinese_text_correction_via_reinforcement_le.md)
- [\[AAAI 2026\] Text-to-Scene with Large Reasoning Models](../../AAAI2026/llm_reasoning/text-to-scene_with_large_reasoning_models.md)
- [\[ICLR 2026\] LaDiR: Latent Diffusion Enhances LLMs for Text Reasoning](../../ICLR2026/llm_reasoning/ladir_latent_diffusion_enhances_llms_for_text_reasoning.md)
- [\[NeurIPS 2026\] Parameter Exploration for RLVR via Variational Learning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/parameter_exploration_for_rlvr_via_variational_learning/)
- [\[ICLR 2026\] Uni-CoT: Towards Unified Chain-of-Thought Reasoning Across Text and Vision](../../ICLR2026/llm_reasoning/uni-cot_towards_unified_chain-of-thought_reasoning_across_text_and_vision.md)

</div>

<!-- RELATED:END -->
