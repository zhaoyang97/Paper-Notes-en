---
title: >-
  [Paper Note] Useful Memories Become Faulty When Continuously Updated by LLMs
description: >-
  [NeurIPS 2026][LLM (Other)][Agentic Memory] This paper reveals that continuously updating textual memory banks in LLM agents causes memory utility to degrade over time—even when distilling from ground-truth trajectories—and demonstrates that preserving raw episodic traces while gating abstraction prevents severe regression.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Agentic Memory"
  - "Memory Consolidation"
  - "Continual Learning"
  - "Destructive Rewriting"
  - "Episodic Memory"
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/useful_memories_become_faulty_when_continuously_updated_by_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/useful_memories_become_faulty_when_continuously_updated_by_llms/) for clean math rendering, diagrams, and cross-venue search.

# Useful Memories Become Faulty When Continuously Updated by LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12978](https://arxiv.org/abs/2605.12978)  
**OpenReview**: [https://openreview.net/forum?id=vagovELSsT](https://openreview.net/forum?id=vagovELSsT)  
**Paper**: [https://arxiv.org/abs/2605.12978](https://arxiv.org/abs/2605.12978)  
**Code**: [https://github.com/DylanZhang1027/Faulty-Memory](https://github.com/DylanZhang1027/Faulty-Memory)  
**Area**: LLM (Other)  
**Keywords**: Agentic Memory, Memory Consolidation, Continual Learning, Destructive Rewriting, Episodic Memory  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/useful_memories_become_faulty_when_continuously_updated_by_llms/](https://en.papernotes.org/NeurIPS2026/llm_agent/useful_memories_become_faulty_when_continuously_updated_by_llms/)  

## TL;DR
This paper systematically demonstrates that LLM-based agentic memory consolidation suffers from severe non-monotonic utility degradation—even when distilling from ground-truth trajectories—and shows that preserving raw episodic traces alongside explicitly gated consolidation outperforms forced iterative rewrites.

## Background & Motivation
Learning from past experience is fundamental to autonomous agents. Human cognitive architecture relies on Complementary Learning Systems (CLS): a fast episodic memory system preserves raw interaction traces in rich detail, while a slow memory consolidation process extracts reusable abstract schemas across episodes to guide transfer and reasoning in novel contexts. Inspired by this dual-system perspective, recent agentic memory frameworks—such as CLIN, Agent Workflow Memory (AWM), Dynamic Cheatsheet, and ACE—embrace an "interact-abstract-update" loop. After each task, the language model compresses its trajectory into textual guidelines or workflow templates stored in persistent memory, promising self-evolving agents without expensive parameter updates.

However, current agentic-memory architectures rest on an unverified optimistic assumption: that each consolidation step is at worst neutral, and that more high-quality experience naturally translates into a richer and more effective memory bank. To rigorously test this premise, one must eliminate trajectory noise from the equation. When agents are provided exclusively with ground-truth solutions or trajectories from problems they have already solved correctly in a zero-memory state, does repeated memory abstraction lead to monotonic self-improvement over long deployment horizons?

Empirical evidence across ALFWorld, ScienceWorld, WebShop, AppWorld, and the controlled ARC-AGI Stream testbed indicates the opposite: current LLMs are unreliable memory consolidators. Across environments, accumulated consolidation produces an inverted-U utility trajectory—performance rises early, plateaus, and subsequently degrades below the no-memory baseline. In the most stark failure mode, GPT-5.4, which originally achieved 100% accuracy on a subset of ARC-AGI problems without memory, failed on 46% of those very same problems after consolidating memory from their ground-truth solutions. **Core idea: Continuous textual memory degradation stems from destructive in-place rewriting and flawed abstraction dynamics within LLMs; robust agentic architectures must decouple episodic evidence from abstract schemas, treating raw rollouts as first-class evidence and gating consolidation explicitly rather than rewriting memory on every interaction.**

## Method

### Overall Architecture
To systematically introspect the abstraction dynamics of agentic memory, the authors design **ARC-AGI Stream**, a diagnostic environment based on ConceptARC featuring 6 orthogonal task families (selection rules) and 7 deterministic geometric transformations (skills). In ARC-AGI Stream, the agent maintains two decoupled stores: an **Episodic Buffer** holding raw problem-solution trajectory pairs, and an **Abstract Store** containing distilled natural-language strategies.

At each step, the solver inspects the available memory alongside task input-output examples to generate a candidate Python `solve` function. Upon verification against the programmatic ground truth, passing trajectories trigger a memory management prompt. The model can choose from structured meta-actions: retain a raw trajectory (Retain), prune outdated entries (Delete), or consolidate buffered episodes into abstract strategies (Consolidate). The authors evaluate three core control regimes:
1. **Force Regime**: Enforces immediate consolidation at every step, resetting the episodic buffer between rounds so all information must be compressed into abstract text;
2. **Auto Regime**: Grants the agent full autonomy to retain raw episodes, delete entries, or selectively consolidate;
3. **Episodic Management Only**: Completely disables abstraction, permitting only retention and deletion of raw trajectory rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Task: IO Examples + Candidates"] --> B["Dual-Store Retrieval<br/>Episodic Buffer & Abstract Store"]
    B --> C["Solver Execution<br/>Call helpers and generate solve code"]
    C --> D{"Verification<br/>Unit tests & environment feedback"}
    D -->|Passing Traces| E["Structured Meta-Action Arbitration<br/>Retain / Delete / Consolidate"]
    E -->|Force Regime| F["Destructive In-Place Rewriting<br/>Lossy abstraction & rule drift"]
    E -->|Auto / Episodic Regime| G["Decoupled Storage & Evidence Retention<br/>Raw trajectories kept as primary evidence"]
    F --> H["Downstream Performance Degradation"]
    G --> I["Robust Long-Horizon Generalization"]
```

### Key Designs

**1. Three-Component Decomposition of Consolidation Failure: Destructive Rewriting Drives Degradation**
The erosion of memory utility can be decomposed into three distinct mechanisms: initial compression error, cross-update conditioning (where flawed earlier abstractions bias the consolidation of subsequent batches), and destructive in-place rewriting of existing memory entries. By ablating these factors on ARC-AGI Stream, the authors demonstrate that merely forbidding in-place rewriting (adopting an append-only protocol) raises accuracy from 43.2% to 50.0%. When previous abstractions are additionally hidden during consolidation—preventing prior biases from conditioning new entries—accuracy jumps to 70.0%. Retaining the raw trajectories without any consolidation achieves 76.6%. This confirms that degradation is not caused by shifting task distributions, but by destructive in-place edits that progressively erode critical task preconditions.

**2. Three Pathological Abstraction Failure Modes: Misgrouping, Overgeneralization, and Narrow Overfitting**
Detailed analysis uncovers three concrete failure modes during LLM memory distillation:
- **Misgrouping Before Abstraction**: LLMs struggle to segment heterogeneous input streams correctly, frequently fusing trajectories belonging to distinct task families into a single hybrid strategy. Forced consolidation sharply increases these cross-family merge errors;
- **Interference via Overgeneralization**: As consolidation cycles proceed, the consolidator smooths away the strict applicability conditions of a skill, producing generic rules (e.g., stripping color and coordinate bounds to describe a general bounding-box operation) that mislead the agent on neighboring tasks;
- **Overspecification / Narrow Overfitting**: When exposed to a narrow distribution of tasks across consecutive updates, the consolidator overfits to superficial instance details (such as hardcoding exact grid coordinates or tie-breaking heuristics), causing catastrophic failure on simple task variants within the same family.

**3. Episodic-Only Diagnostic Baseline: Preserved Raw Trajectories Outperform Distilled Lessons**
Recognizing the lossy nature of LLM abstraction, the authors establish a foundational control baseline: **directly providing unabstracted raw trajectory rollouts in the solver's context window without cross-trajectory distillation**. Across WebShop, ALFWorld, and AppWorld, an episodic store holding 16, 32, or 64 raw rollouts consistently matches or surpasses sophisticated consolidation frameworks such as ACE, AWM, and Dynamic Cheatsheet. On ARC-AGI Stream, Episodic Management Only matches the performance of the Auto regime, doubling the accuracy of forced consolidation.

### Loss & Training
The framework operates entirely within the in-context learning and textual memory management regime without updating neural network weights. Memory operations are orchestrated via structured prompts where the meta-action space is formally defined as:
$$a_t \in \{\text{Keep}, \text{Remove}(\text{indices}), \text{Strategy extraction}(\text{indices})\}$$
Extracted strategies follow a structured JSON schema comprising triggering conditions (`when_to_use`), step-by-step procedural recipes (`solve_strategy`), and source trajectory indices (`from_functions`), enabling end-to-end lineage tracking across compression stages.

## Key Experimental Results

### Main Results
The authors conduct comprehensive evaluations across AppWorld (Task Goal Completion, TGC%), ALFWorld (Task Success Rate, %), and ARC-AGI Stream, comparing no-memory baselines, raw trajectory in-context learning, and prominent consolidated memory frameworks:

| Benchmark | Backbone Model | No Memory (NoMem) | Raw Trajectories (All) | Raw Trajectories (FS=32) | Raw Trajectories (Incr. Keep) | ACE (GT) | AWM | Dynamic Cheatsheet |
|---|---|---|---|---|---|---|---|---|
| **AppWorld** (TGC%) | Qwen3.5-27B | 66.0% | 73.0% | 65.0% | 69.0% | **76.0%** | 68.0% | 68.0% |
| **AppWorld** (TGC%) | GPT-5-Mini | 14.0% | **23.0%** | 20.0% | 15.0% | 10.0% | 19.0% | 8.0% |
| **AppWorld** (TGC%) | GPT-5.4-Mini | 52.0% | 59.0% | 58.0% | **64.0%** | 57.0% | 52.0% | 52.0% |
| **AppWorld** (TGC%) | Claude-Haiku-4.5 | 68.0% | 66.0% | 69.0% | 70.0% | 60.0% | 68.0% | 64.0% |
| **ALFWorld** (Success%) | GPT-5.4-Mini | 54.0% | 90.0% | 81.0% | 85.0% | 85.0% | 65.0% | 58.0% |
| **ALFWorld** (Success%) | GPT-5-Mini | 52.0% | **81.0%** | 77.0% | 75.0% | 56.0% | 48.0% | 50.0% |
| **ALFWorld** (Success%) | Claude-Haiku-4.5 | 79.0% | **92.0%** | 77.0% | 79.0% | 83.0% | 81.0% | 81.0% |

On ARC-AGI Stream, evaluating autonomous memory management under OpenCode across frontier models (with maximum reasoning budget) confirms the universal improve-then-degrade trajectory:

| Backbone Model (OpenCode) | No Memory (NoMem) | Peak Memory Accuracy | Step 400 Accuracy | Peak to Step 400 Decline |
|---|---|---|---|---|
| **GPT-5.5** | 78.0% | 80.0% | 68.0% | **-12.0%** |
| **Claude Sonnet 5** | 40.0% | 58.0% | 48.0% | **-10.0%** |
| **GLM 5.2** | 22.0% | 44.0% | 22.0% | **-22.0%** |
| **DeepSeek V4 Pro** | 28.0% | 40.0% | 18.0% | **-22.0%** |

### Ablation Study
To isolate which component of the streaming update loop causes memory degradation, the authors ablate update capabilities on ARC-AGI Stream (GPT-5.4, batch size 1, forced updates, step 400):

| Streaming Variant Configuration | Component Removed vs. Default | Final Accuracy (%) | Gain vs. Default |
|---|---|---|---|
| **Default consolidation** | None (in-place rewriting and prior store visible) | 43.2% | Baseline |
| **Append-only, prior store visible** | In-place rewriting prohibited | 50.0% | +6.8% |
| **Add + delete, no in-place edit** | In-place rewriting prohibited (pruning allowed) | 64.0% | +20.8% |
| **Append-only, prior store hidden** | Rewriting and conditioning prohibited | 70.0% | +26.8% |
| **Raw trajectories (no consolidation)** | All consolidation disabled (raw rollouts preserved) | **76.6%** | **+33.4%** |

### Key Findings
- **Frontier reasoning models do not eliminate memory degradation**: Stronger backbones (such as GPT-5.5 and Claude Sonnet 5) achieve higher peaks but still experience 10%–22% accuracy drops by step 400, demonstrating that consolidation failure is an architectural dilemma rather than a basic model capability deficit;
- **In-place destructive rewriting is the most damaging factor**: Successive rewrites of existing memory entries compound distortion much more severely than initial abstraction loss;
- **Heterogeneous batches accelerate memory collapse**: Presenting tasks from mixed domains in the same consolidation batch leads to rapid cross-contamination compared to homogeneous batches;
- **Single flawed rules can paralyze agents**: In the WebShop "memory surgery" ablation, surgically removing a single pathological rule (Workflow 8, which caused paging dead loops) doubled GPT-5.4-mini's success rate from 7/50 to 14/50.

## Highlights & Insights
- **Challenging the Monotonic Self-Improvement Assumption**: Demonstrates that persistent textual memory can actively harm agents over long horizons even when constructed entirely from ground-truth trajectories;
- **Empirical Superiority of Episodic Memory**: Proves that preserving raw, uncompressed interaction traces provides more reliable grounding for in-context reasoning than lossy schema consolidation;
- **Alignment with Cognitive Complementary Learning Systems (CLS)**: Validates that robust continual learning requires architectural decoupling between fast episodic retention and slow, explicitly gated abstraction.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Experiments primarily center on discrete-action embodied and algorithmic domains (ALFWorld, ScienceWorld, ARC-AGI); open-ended multi-agent discourse and long-horizon web browsing remain to be evaluated. Furthermore, unbounded episodic accumulation leads to linear context growth and elevated inference token costs;
- **Future Directions**: Exploring execution-grounded verification protocols where abstract rules are admitted only if they losslessly reproduce preserved episodic traces; developing asynchronous dual-system memory architectures that gate consolidation offline.

## Related Work & Insights
- **vs CLIN / Dynamic Cheatsheet / ACE**: These frameworks mandate per-interaction updates to textual memory banks; this paper demonstrates that continuous streaming updates inevitably lead to error compounding and utility collapse;
- **vs Parameter-Level Catastrophic Forgetting**: Classical neural network forgetting arises from weight overwriting under distribution shift, whereas textual memory degradation occurs with task distributions held fixed, stemming from lossy semantic smoothing and condition stripping during text generation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to systematically disprove monotonic self-improvement in agentic memory and characterize the inverted-U degradation dynamic.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 5 standard agent benchmarks and a custom controlled stream testbed with fine-grained surgery ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, seamlessly integrating empirical findings with cognitive science memory theory.
- Value: ⭐⭐⭐⭐⭐ Provides profound design guidelines for long-horizon agentic memory, advocating for episodic preservation and gated abstraction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] More Capable, Less Cooperative? When LLMs Fail At Zero-Cost Collaboration](https://en.papernotes.org/ICML2026/llm_agent/more_capable_less_cooperative_when_llms_fail_at_zero-cost_collaboration/)
- [\[NeurIPS 2026\] Understanding the Challenges in Iterative Generative Optimization with LLMs](understanding_the_challenges_in_iterative_generative_opt.md)
- [\[NeurIPS 2026\] When Do Multi-Agent Systems Help? An Information Bottleneck Perspective](when_do_multi_agent_systems_help_an_information_bottleneck_perspective.md)
- [\[NeurIPS 2026\] RuleSmith: Multi-Agent LLMs for Automated Game Balancing](https://en.papernotes.org/NeurIPS2026/llm_agent/rulesmith_multi_agent_llms_for_automated_game_balancing/)
- [\[NeurIPS 2026\] llm agents already know when to call tools - even without reasoning](llm_agents_already_know_when_to_call_tools_even_without_reasoning.md)

</div>

<!-- RELATED:END -->
