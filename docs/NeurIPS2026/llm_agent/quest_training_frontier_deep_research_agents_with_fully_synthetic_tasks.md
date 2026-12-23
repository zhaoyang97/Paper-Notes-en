---
title: >-
  [Paper Note] Quest: Training Frontier Deep Research Agents with Fully Synthetic Tasks
description: >-
  [NeurIPS2026][LLM Agent][deep research agent] Presents Quest, an open deep research agent family trained with 8K fully synthetic rubric-tree tasks across MT, SFT, and asynchronous GRPO with structured context condensation.
tags:
  - NeurIPS2026
  - LLM Agent
  - deep research agent
  - rubric tree
  - context management
  - reinforcement learning
date: 2026-10-30
content_hash: 7d6c8b3a1e4f5092
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/quest_training_frontier_deep_research_agents_with_fully_synthetic_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/quest_training_frontier_deep_research_agents_with_fully_synthetic_tasks/) for clean math rendering, diagrams, and cross-venue search.

# Quest: Training Frontier Deep Research Agents with Fully Synthetic Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.24218](https://arxiv.org/abs/2605.24218)  
**OpenReview**: [https://openreview.net/forum?id=eKFW4EIOJx](https://openreview.net/forum?id=eKFW4EIOJx)  
**Code**: [https://github.com/OSU-NLP-Group/Quest](https://github.com/OSU-NLP-Group/Quest)  
**Area**: LLM Agent  
**Keywords**: deep research agent, synthetic tasks, rubric tree, context management, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/quest_training_frontier_deep_research_agents_with_fully_synthetic_tasks/](https://en.papernotes.org/NeurIPS2026/llm_agent/quest_training_frontier_deep_research_agents_with_fully_synthetic_tasks/)  

## TL;DR
Quest presents a fully open, reproducible recipe for frontier deep research agents that leverages only 8K fully synthetic rubric-tree tasks, structured three-bucket context condensation, and a three-stage training pipeline (MT+SFT+RL), matching or outperforming proprietary deep research agents across eight diverse benchmarks.

## Background & Motivation
Web search is undergoing a foundational paradigm shift from manual keyword retrieval and single-turn retrieval-augmented generation (RAG) toward autonomous, multi-step evidence-seeking and synthesis powered by deep research agents. Commercial frontier systems such as OpenAI DeepResearch and Google DeepMind have showcased remarkable abilities to decompose complex goals, execute extensive web-scale tool calls, examine primary sources, and write citation-grounded reports. However, these leading systems remain strictly proprietary, keeping their underlying data pipelines, long-horizon state management strategies, and reinforcement learning recipes completely opaque. Existing open-weight research agents (e.g., Tongyi-DR, OpenResearcher, REDSearcher) have attempted to fill this void, but they predominantly focus on narrow task distributions—most notably single-answer fact seeking where evaluation reduces to verifying a short entity string—and struggle to synthesize coherent, comprehensive long-form reports or maintain rigorous citation grounding.

This capability gap originates from two fundamental challenges: evaluation duality in research tasks and context degradation over extended search trajectories. Deep research tasks span two distinct correctness regimes: objective tasks with externally verifiable facts, and open-ended tasks governed by multi-faceted subjective criteria (coverage, organization, insightfulness). Supervising agents solely with single-answer QA yields binary rewards (0/1) during RL, severely crippling fine-grained credit assignment across multi-dimensional criteria like source attribution and synthesis depth. Furthermore, long-horizon deep research routinely accumulates dozens or hundreds of raw web pages and intermediate reasoning traces. Naive strategies such as clearing the entire context (discard-all) or retaining only the latest turns (keep-last-N) indiscriminately erase the agent's epistemic history, forcing costly, redundant searches and causing catastrophic forgetting of verified findings.

To bridge this divide without prohibitive human annotation costs, the authors propose a unified synthetic task framework built upon hierarchical constraint trees. **The core idea is to synthesize both objective and open-ended research tasks paired with verifiable rubric trees that provide dense, structured rewards, and optimize the agent through a three-stage training recipe (mid-training, session-level SFT, and asynchronous GRPO) coupled with a structured three-bucket context condenser.**

## Method

### Overall Architecture
Quest is designed as an end-to-end, general-purpose deep research agent family capable of fact seeking, citation grounding, and report synthesis. The architecture consists of three core components:
1. **Fully Synthetic Data Synthesis via Rubric Trees**: Starting from trending seed keywords from Google Trends, a capable LLM explores the web and constructs hierarchical rubric trees representing multi-dimensional criteria; objective tasks are paired with auto-generated executable Python evaluation scripts, while open-ended tasks use fixed macro-criteria and adaptive sub-nodes evaluated via comparative reference scoring;
2. **Epistemic Context Management (Context Condenser)**: When working context exceeds a preset threshold (16K tokens), a dedicated condenser compresses the raw interaction history into a structured three-bucket JSON state (Trusted, Untrusted, Uncertain) and resumes execution inside a refreshed context window without context overflow;
3. **Three-Stage Training Recipe**: A structured training progression consisting of Mid-Training (MT for context summarization and noisy web extraction), Supervised Fine-Tuning (SFT across session-level trajectory chunks with reflection-based retry and retrofitted inline citations), and Reinforcement Learning (RL with asynchronous GRPO optimizing a composite rubric-and-fact-checking reward).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trending Keyword Seeds (Google Trends)"] --> B["Synthetic Rubric Tree Construction<br/>Hierarchical Multi-aspect Evaluation Rules"]
    B --> C["Epistemic Context Management<br/>Context Condenser to 3-Bucket State"]
    C --> D["Auxiliary Mid-Training<br/>Context Summarization & HTML Extraction"]
    D --> E["Session-Level Supervised Fine-Tuning<br/>Chunked Trajectories & Reflection Retry"]
    E --> F["Asynchronous Outcome RL<br/>GRPO with Fact-Checking & Rubric Rewards"]
    F --> G["Frontier Deep Research Agent (Quest-35B)"]
```

### Key Designs

**1. Synthetic Rubric Tree Construction: Unified Multi-Aspect Formulation for Objective and Open-Ended Research**

To eliminate human annotation bottlenecks and overcome the credit assignment limits of binary single-answer rewards, Quest formulates all research tasks as hierarchical rubric trees. For objective queries, the synthesis model browses the web, identifies multi-source constraints, and organizes them into an evaluation tree where leaves represent atomic verifiable facts; an automated code generator (GPT-5) translates the tree into an executable Python script that programmatically grades candidate agent outputs into a normalized score $s_{\mathrm{rubric}} \in [0, 1]$. For open-ended queries, the root branches into four fixed criteria—instruction following, comprehensiveness, readability, and insight—with adaptive task-specific child nodes. Candidates $r_{\mathrm{cand}}$ are evaluated simultaneously alongside an LLM-generated reference report $r_{\mathrm{ref}}$ to compute a relative normalized score:
$$\mathrm{Score} = \frac{J(r_{\mathrm{cand}})}{J(r_{\mathrm{cand}}) + J(r_{\mathrm{ref}})}$$
This comparative formulation avoids the severe score inflation of standalone pointwise grading (~50% false saturation) and prevents the gradient collapse observed in ternary win/tie/lose classification.

**2. Epistemic Context Condenser: Structured Three-Bucket State for Unbounded Search Horizons**

Extended research trajectories spanning dozens of tool interactions suffer from context degradation and exponential attention costs. Rather than blindly discarding past turns, Quest deploys an event-triggered Context Condenser (GPT-5-mini) when context surpasses 16K tokens. The condenser summarizes the full conversation into a compact `Context State` JSON organized into three epistemic buckets:
- **Trusted entries**: Verified facts grounded in cited URLs, directly reusable without redundant retrieval;
- **Untrusted entries**: Claims contradicted by external sources or failed cross-verification, flagged with explicit distrust reasons;
- **Uncertain entries**: Partially supported hypotheses requiring further investigation, explicitly annotated with follow-up action directives (e.g., specific URLs or target search queries).
The agent resumes in a fresh context window initialized with this structured snapshot, ensuring that verified knowledge is carried forward while preserving explicit meta-cognitive awareness of pending actions across arbitrarily long trajectories.

**3. Session-Level Supervised Fine-Tuning: Decoupling Memory Overhead from Trajectory Length**

Standard full-trajectory SFT requires backpropagating through up to 200K tokens, which exceeds single-node GPU memory limits and mismatches the test-time operating mode. Quest introduces session-level training: each long trajectory is segmented into self-contained "sessions" bounded by consecutive context condensation events. Each session instance contains only the incoming `Context State`, the local tool-use interactions, and the resulting observations. Furthermore, trajectories that fail objective verification undergo reflection-based retry, wherein execution failure traces from the rubric script are injected into the teacher prompt to guide successful recovery. All final reports are enriched with retrospective inline citations linking factual assertions to visited URLs, establishing the citation-grounding structure required for downstream policy optimization.

**4. Asynchronous Outcome RL with Fact-Checking Rewards: Mitigating Hallucination and Evaluation Bubbles**

During the RL stage, policy optimization must incentivize thorough search while curbing citation fabrication and reward hacking. Quest introduces a composite outcome reward combining the rubric score $s_{\mathrm{rubric}}$ with an automated citation support score $s_{\mathrm{fact}} \in [0, 1]$ (the fraction of verifiable inline citations confirmed as supported by an LLM inspector):
$$R = 0.75 \cdot s_{\mathrm{rubric}} + 0.25 \cdot \min(s_{\mathrm{fact}}, s_{\mathrm{rubric}})$$
The critical $\min$ operator caps the fact-checking contribution by the task rubric score, fundamentally preventing reward hacking where an agent quotes authentic sources but delivers completely off-topic reports. On the systems side, because multi-criteria rubric evaluation incurs substantial latency (averaging ~4 minutes and up to 30 minutes for long-tail trajectories), Quest augments VERL by offloading evaluations to an independent pool of Ray actors. The trainer continuously consumes asynchronously scored rollouts from a shared queue, eliminating pipeline bubbles caused by long-tail evaluators.

### Loss & Training
The staged training pipeline progresses through:
1. **Mid-Training (MT)**: Full-parameter training on 32 H100 GPUs for 1 epoch using Megatron-LlamaFactory, BF16 precision, learning rate $3 \times 10^{-6}$ with a constant scheduler, sequence length 24,576 tokens. Covers 309K context summarization samples and 1.05M HTML information extraction instances;
2. **Supervised Fine-Tuning (SFT)**: Full-parameter fine-tuning for 3 epochs on 32 H100 GPUs using 8K synthetic tasks segmented into sessions, learning rate $3 \times 10^{-6}$, max sequence length 32,768 tokens;
3. **Reinforcement Learning (RL)**: Asynchronous GRPO (excluding KL penalty) over 80 training steps (320 mini-batch updates) across 32 H100s (16 Rollout + 16 Trainer), actor learning rate $1 \times 10^{-6}$, sampling temperature 1.0, sampling 8 rollouts per prompt with up to 100 interaction turns.

## Key Experimental Results

### Main Results
Quest-35B was evaluated against frontier closed-source systems and competitive open-weight research agents across eight deep research benchmarks covering objective fact seeking (BrowseComp, BrowseComp-Plus, Mind2Web 2, WideSearch, HLE-Text, GAIA-Text) and open-ended report synthesis (DeepResearch Bench, LiveResearchBench):

| Model | Type | Base Model | BC (Acc.) | M2W2 (SR) | WideSearch (Acc.) | HLE (Acc.) | GAIA (Acc.) | DRB (RACE) | LRB (Overall) |
|---|---|---|---|---|---|---|---|---|---|
| OpenAI-DR | Proprietary | - | 51.5 | 28.0 | - | 26.6 | 67.4 | 47.0 | - |
| GPT-5 | Proprietary | - | 59.9 | - | 54.0 | 35.2 | 76.4 | - | 73.1 |
| Claude Opus 4.5 | Proprietary | - | 67.8 | - | 76.2 | 43.2 | - | 50.6 | - |
| Tongyi-DR | Open Weight | Qwen3-30B-A3B | 43.4 | 16.7 | 37.3 | 32.9 | 70.9 | 40.5 | 56.3 |
| OpenResearcher | Open Weight | Nemotron-3-30B | 26.3 | 14.8 | 19.2 | 19.6 | 64.1 | 35.4 | 61.3 |
| DR Tulu | Open Weight | Qwen3-8B | - | 1.6 | - | - | - | 43.4 | - |
| Quest-30B | Open Weight | Qwen3-30B-A3B | 37.0 | 28.6 | 54.2 | 24.6 | 69.0 | 45.3 | 74.1 |
| **Quest-35B** | Open Weight | Qwen3.5-35B-A3B | **64.6\*** / 45.5 | **30.7** | **60.6** | **37.2** | **80.8** | **48.2** | **68.2** |

Note: `*` indicates results obtained under the discard-all context strategy following standard evaluation setups for BrowseComp.

### Ablation Study
A systematic comparison of Quest-35B across different cumulative training stages highlights the distinct contributions of each phase:

| Config | Objective Benchmarks (BC / GAIA) | Open-Ended Benchmarks (DRB / LRB) | Key Takeaway |
|---|---|---|---|
| Vanilla (Qwen3.5-35B-A3B) | Baseline level | Baseline level | Lacks reliable tool invocation and structured long-horizon discipline |
| + SFT | Large improvements across objective tasks | Slight drop relative to Vanilla | SFT shifts behavior toward concise, fact-seeking outputs, narrowing open-ended report synthesis |
| + MT + SFT | Consistent gains across all tasks | Solid recovery and gain | Mid-training instills robust noise filtering and state compression priors |
| **+ MT + SFT + RL (Full)** | High performance (slight alignment tax on HLE/GAIA) | Peaks across report synthesis benchmarks | RL unlocks coherent long-form organization, citation grounding, and deep synthesis |

### Key Findings
- **Staged Specialization and the Alignment Tax**: SFT teaches agents the fundamental grammar of multi-turn tool interaction but biases generation toward short-form factual answers; MT builds necessary long-context resilience; RL drastically boosts report synthesis and citation grounding, though specialized optimization for readability introduces a mild alignment tax on extreme reasoning benchmarks like HLE and GAIA.
- **Small Models Excel at Localized Fact Seeking**: Across model scale sweeps (2B, 4B, 9B, 35B), Quest-2B-SFT demonstrates remarkable competitiveness on fact seeking benchmarks, scoring 24.9%+ on HLE and 70.5%+ on GAIA—rivaling OpenAI-DR and o3. However, report synthesis benchmarks (DRB, LRB) exhibit significant capacity bottlenecks, showing that open-ended multi-source report writing requires higher parameter capacity.
- **Critical Negative Empirical Insights**: Introducing search result prediction into MT produced conflicting learning signals with context summarization; direct DPO on long-form reports failed due to high variance across multiple rhetorical dimensions; and pointwise scoring in open-ended evaluation led to severe score saturation (~50% top scores), necessitating comparative reference grading.

## Highlights & Insights
- **Unified Rubric Trees Bridge Binary vs. Open-Ended Supervision**: Decomposing both verifiable queries and comprehensive reports into hierarchical rubric trees provides a principled mechanism for programmatic automated evaluation and dense, non-binary RL rewards without human annotators.
- **Bounded Fact Reward Prevents Shortcut Learning**: Enforcing $\min(s_{\mathrm{fact}}, s_{\mathrm{rubric}})$ elegantly removes the incentive for agents to quote arbitrary real web pages to inflate citation scores on incomplete or flawed reports.
- **Session-Level Trajectory Decoupling**: Decomposing monolithic 200K-token agent trajectories into condenser-bounded sessions enables large-scale training on standard GPU clusters while maintaining test-time extrapolation to over 200 interaction turns.

## Limitations & Future Work
- **Alignment Tax on Pure Reasoning**: The authors note that full RL optimization slightly dampens expert-level pure reasoning on benchmarks like HLE and GAIA compared to the MT+SFT checkpoint.
- **External Condenser Dependency**: The context condenser currently relies on an auxiliary model (GPT-5-mini), introducing runtime latency and API dependencies during extended rollouts; distilling this compression capability directly into the base agent represents an important future step.

## Related Work & Insights
- **vs Tongyi-DR & OpenResearcher**: Prior open-weight deep research systems optimize exclusively on single-answer QA, succeeding on narrow fact seeking but faltering on citation grounding (Mind2Web 2) and report synthesis (DeepResearch Bench); Quest covers the full spectrum of deep research capabilities with open data and training code.
- **vs OpenAI DeepResearch**: While proprietary frontier systems achieve high performance behind closed APIs, Quest-35B demonstrates that a fully synthetic 8K-task recipe and staged post-training can rival or exceed closed-source systems on GAIA, Mind2Web 2, and DeepResearch Bench.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates deep research evaluation via fully synthetic rubric trees and introduces structured three-bucket epistemic context management.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across eight comprehensive benchmarks, compares against four proprietary and three open-weight agents, and provides thorough ablations and negative results.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined structure, precise mathematical formulations, and honest accounts of experimental setbacks.
- Value: ⭐⭐⭐⭐⭐ Delivers an open-source, fully reproducible blueprint and state-of-the-art model family for general-purpose deep research agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DAGent: Evaluate-then-Grow Planning for Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/dagent_evaluate-then-grow_planning_for_deep_research_agents/)
- [\[NeurIPS 2026\] From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_intent_to_evidence_a_categorical_approach_for_structural_evaluation_of_deep/)
- [\[NeurIPS 2026\] Neglected Free Lunch from Post-Training: Progress Advantage for LLM Agents](neglected_free_lunch_from_post_training_progress_advantage_for_llm_agents.md)
- [\[ICLR 2026\] Open Data Synthesis for Deep Research](../../ICLR2026/llm_agent/open_data_synthesis_for_deep_research.md)
- [\[ICLR 2026\] Scaling Synthetic Task Generation for Agents via Exploration](../../ICLR2026/llm_agent/scaling_synthetic_task_generation_for_agents_via_exploration.md)

</div>

<!-- RELATED:END -->
