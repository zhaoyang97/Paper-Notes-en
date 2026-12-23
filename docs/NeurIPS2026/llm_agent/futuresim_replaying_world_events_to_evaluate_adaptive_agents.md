---
title: "FutureSim: Replaying World Events to Evaluate Adaptive Agents"
description: "FutureSim (NeurIPS 2026) establishes a reproducible simulation replaying post-cutoff real-world news and event resolutions to evaluate LLM agents on long-horizon test-time adaptation and forecasting."
date: 2026-10-30
content_hash: 7533e2aa7ddcb923
tags: [LLM Agent, Forecasting, Test-Time Adaptation, World Model, Benchmark]
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/futuresim_replaying_world_events_to_evaluate_adaptive_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/futuresim_replaying_world_events_to_evaluate_adaptive_agents/) for clean math rendering, diagrams, and cross-venue search.

# FutureSim: Replaying World Events to Evaluate Adaptive Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15188](https://arxiv.org/abs/2605.15188)  
**OpenReview**: [https://openreview.net/forum?id=VBt2tCcXYT](https://openreview.net/forum?id=VBt2tCcXYT)  
**Paper**: [https://arxiv.org/abs/2605.15188](https://arxiv.org/abs/2605.15188)  
**Code**: [https://openrewardstandard.io/](https://openrewardstandard.io/)  
**Area**: LLM Agent  
**Keywords**: Agent Evaluation, Open-Ended Forecasting, Test-Time Adaptation, Sandbox Isolation, Brier Skill Score  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/futuresim_replaying_world_events_to_evaluate_adaptive_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/futuresim_replaying_world_events_to_evaluate_adaptive_agents/)  

## TL;DR
FutureSim evaluates frontier LLM agents on long-horizon test-time adaptation and uncertainty reasoning by sandboxing them within an offline chronological replay of post-cutoff world news and evaluating their evolving probability distributions via the strictly proper Brier Skill Score.

## Background & Motivation
Autonomous language model agents have achieved remarkable milestones across static question-answering benchmarks, competitive coding arenas, and fixed-rule synthetic games such as BALROG and ARC-AGI 3. However, when deployed in dynamic, open-ended environments where critical facts unfold unpredictably over months, frontier agents consistently struggle with continuous belief updating, persistent memory, and temporal adaptation. Prior long-horizon agent benchmarks remain largely restricted to human-authored games, software repository maintenance (e.g., SWE-Evo), or simulated economic sandbox games (e.g., Vending-Bench, YC-Bench), whose underlying transitions are driven by hand-coded rules or synthetic user models that poorly reflect genuine societal dynamics. Conversely, live prediction market deployments (such as ProphetArena and PredictionArena) offer authentic stakes but suffer from noisy, shifting conditions, prohibitive financial costs, and an inability to perform reproducible, controlled counterfactual ablations.

The core tension lies in measuring adaptation against real-world complexity without sacrificing scientific reproducibility or suffering from future data contamination. Furthermore, interactive actions that alter physical or online states make counterfactual verification intractable or prohibitively expensive; in contrast, judgmental forecasting provides an ideal testbed where agent actions never alter the underlying course of history, enabling historical timestamps to serve as a natural source of temporal distribution shift.

FutureSim resolves this dilemma by constructing an offline chronological simulation grounded in reliable, timestamp-validated news snapshots (CCNews), tasking agents with forecasting world events strictly beyond their training cutoffs as daily news streams arrive. **Core idea: build FutureSim as an offline, leak-proof interactive event-replay sandbox that challenges agents to maintain and revise free-form probability distributions over evolving world events, evaluated under the strictly proper Brier Skill Score to measure long-horizon test-time adaptation, agentic search, and uncertainty calibration.**

## Method

### Overall Architecture
FutureSim simulates a dynamic forecasting environment operating on a daily cadence across a multi-month historical replay. On each simulated day, the agent observes two core environmental states: a read-only task state file containing all active forecasting questions, background context, resolution criteria, and prior predictions; and an external context state comprising an offline news snapshot gated strictly to articles published on or before the current simulated date. The agent navigates this environment using standard tool suites—including terminal commands, workspace file manipulation, and hybrid vector search over the news corpus—to gather evidence, actively revise its probability beliefs across active questions, and advance the simulation by one day once daily operations conclude.

The agent interacts with the environment through a minimal, two-action interface (`submit_forecast` and `next_day`) complemented by internal scaffolded tooling, as illustrated in the following workflow:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: 330 post-cutoff forecasting questions + CCNews snapshot"] --> B["Sandbox Isolation & Chronological Gating<br/>bwrap Linux sandbox, date-partitioned corpus"]
    B --> C["Sequential Interaction & Belief Revision Loop<br/>submit_forecast subdistributions, next_day resolution"]
    C --> D["Test-Time Adaptation Baseline Harness<br/>Context budget feedback + structured memory + forced compaction"]
    D --> E["Strictly Proper Scoring Evaluation<br/>BSS and Top-1 accuracy matching via LLM judge"]
    E --> F["Output: Long-horizon adaptation trajectories and capability diagnosis"]
```

### Key Designs

**1. Sandbox Isolation & Chronological Gating: Preventing Temporal Leakage and API Hallucination**

Public search engines (such as the Brave Search API) fail to guarantee temporal purity even when date filters are specified: post-hoc edits to Wikipedia and news index ranking drift routinely expose future outcomes prior to event dates (for example, queries for Milan-Cortina Winter Olympics downhill contenders returned snippets naming actual medalists weeks before the race occurred). To eliminate temporal leakage, FutureSim bans live web browsing entirely, constructing a local corpus of 7.36 million deduplicated articles from Common Crawl News (CCNews) spanning January 2023 through March 2026. Hosted inside a hardened Linux `bwrap` container, the agent can only access daily article folders up to the current simulation date. A local LanceDB search engine, backed by Qwen3-Embedding-8B (trained in mid-2025 without post-cutoff knowledge) and BM25 keyword matching, enforces hardcoded date bounds on all semantic and lexical retrieval queries while keeping task metadata strictly read-only.

**2. Open-Ended Multi-Outcome Forecasting & Strictly Proper Brier Skill Score: Rewarding Calibrated Uncertainty**

Standard forecasting benchmarks either force binary classification or restrict choices to pre-defined multiple-choice options, failing to evaluate true open-ended uncertainty. FutureSim permits agents to independently identify up to 5 mutually exclusive candidate outcomes $\Omega_q = \{o_1, \dots, o_k\}$ per question and assign non-negative probability mass $p_q(o_i) \ge 0$ satisfying the subdistribution condition $\sum_{i=1}^k p_q(o_i) \le 1$. To evaluate predictions without biasing against open-ended generation, the benchmark extends the multi-category Brier score into a Brier Skill Score (BSS):

$$BSS(q) = 1 - \sum_{o \in \Omega_q \cup \{y_q\}} \left( p_q(o) - \mathbf{1}[o = y_q] \right)^2$$

where $y_q$ represents the ground-truth resolution validated by DeepSeek-V3.2 semantic matching. Unassigned probability mass implicitly defaults to unlisted outcomes with zero probability. Under this formulation, BSS is strictly proper: declaring absolute certainty in the correct outcome ($p=1$) earns the maximum score of $+1$; choosing complete abstention ($p=0$) receives exactly $0$; and assigning high confidence to an incorrect outcome incurs severe penalization down to $-1$. This prevents naive guessing and strictly incentivizes truthful, well-calibrated probabilistic beliefs. The environment additionally tracks Time-Weighted Scores (TW) to reward agents that commit to accurate forecasts early in the question lifecycle:

$$TW = 100 \sum_{q \in \mathcal{Q}} \frac{1}{|T_q|} \sum_{t \in T_q} BSS_t(q)$$

**3. Test-Time Adaptation Baseline Harness: Mitigating Long-Horizon Context Drift and Prediction Inertia**

Evaluating frontier models across an 88-day simulation involving thousands of tool turns (e.g., GPT-5.5 executes ~3,700 actions and consumes 12.4 million tokens) reveals severe pathologies in standard coding harnesses: open-weight models frequently freeze after Day 0 or lose crucial historical clues when context windows compact. To address this, the authors introduce a structured baseline harness:
- **Context Consumption Feedback & Daily Reset**: Models receive explicit warnings regarding remaining token capacity after each tool call, with interactive working context cleared daily to force externalized note-taking;
- **Hierarchical Structured Memory**: The harness exposes discrete tools for managing general forecasting principles alongside per-question persistent memory slots, preserving candidate lists and domain rationale;
- **Forced Memory Compaction Phase**: Prior to executing `next_day` or upon approaching token limits, the agent enters a mandatory compression routine to summarize newly found evidence before context compaction occurs;
- **Procedural Scaffolding**: Structured prompts guide agents through an explicit daily loop: inspect active tasks $\to$ prioritize imminent resolutions $\to$ perform agentic multi-hop search $\to$ update probability distributions $\to$ persist memories $\to$ advance the clock.

### A Worked Example
Consider a real-world forecasting task: "Which NFL team will win Super Bowl LX in February 2026?" (Ground-truth: Seattle Seahawks).
- In mid-January, the agent searches seasonal injury updates and playoff brackets, recording conference odds into its per-question memory. It calls `submit_forecast` with: `{"Seattle Seahawks": 0.35, "Kansas City Chiefs": 0.40, "San Francisco 49ers": 0.15}` (leaving 0.10 probability mass unallocated to account for tail risks);
- In late January, newly ingested articles reveal that the Seahawks secured the NFC championship. The agent retrieves its prior rationale, refines its search queries, and revises its prediction in early February to: `{"Seattle Seahawks": 0.65, "Kansas City Chiefs": 0.25}`;
- On February 9, the game concludes and the question resolves. Scoring the agent's latest prediction yields $BSS = 1 - (0.65-1)^2 - (0.25-0)^2 = 1 - 0.1225 - 0.0625 = +0.815$. In contrast, an unadaptive agent that stubbornly retained an initial overconfident belief on the Chiefs ($p=0.80$) would receive a disastrous score of $1 - (0.80-0)^2 - (0-1)^2 = -0.64$, severely depressing its aggregate evaluation.

## Key Experimental Results

### Main Results: Frontier Models Across Native and Enhanced Harnesses
The primary benchmark evaluates frontier closed-source and open-weight models over the 88-day window (December 24, 2025 to March 28, 2026) across 330 real-world forecasting questions. All models are tested at maximum reasoning effort across 3 independent seeds.

| Model | Agent Harness | Final Top-1 Acc (%) | Day 0 BSS | Final Day 88 BSS | Total Environment Actions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-5.5** | Native Codex | **24.8** | **+0.04** | **+0.16** | ~3,700 |
| **Claude Opus 4.6** | Native Claude Code | 16.5 | -0.12 | -0.05 | ~2,100 |
| **DeepSeek-V4 Pro** | Native Claude Code | 14.2 | -0.21 | -0.11 | ~2,000 |
| **GLM-5.1** | Native Claude Code | 12.1 | -0.18 | -0.14 | ~1,200 |
| **Qwen-3.6 Plus** | Native OpenCode | 8.4 | -0.32 | -0.38 | ~520 |
| **Claude Opus 4.6** | Baseline Harness (Ours) | 19.4 | -0.10 | **+0.06** | ~2,500 |
| **DeepSeek-V4 Pro** | Baseline Harness (Ours) | 18.2 | -0.18 | **+0.04** | ~2,400 |
| **GLM-5.1** | Baseline Harness (Ours) | 15.6 | -0.16 | **+0.01** | ~1,600 |
| **Qwen-3.6 Plus** | Baseline Harness (Ours) | 13.5 | -0.28 | **+0.02** | ~1,100 |

*Note: A positive BSS indicates predictions superior to complete abstention ($BSS = 0$). In native coding harnesses, all open-weight models exhibit negative BSS scores throughout the run, indicating that their uncalibrated, overconfident errors produce worse utility than submitting no forecast at all.*

### Ablation Study: Dissecting Core Capabilities (GPT-5.5 / Baseline Harness)

| Configuration / Setting | Top-1 Acc (%) | Brier Skill Score (BSS) | Key Finding & Mechanism |
| :--- | :--- | :--- | :--- |
| **Full Simulation + Agentic Search** | **24.8** | **+0.16** | Full pipeline ingesting 244k incremental articles with iterative retrieval |
| **w/o Daily Context Ingestion (Day 0 Frozen)** | 17.9 | -0.08 | Stale corpus causes recursive self-conditioning and overconfidence |
| **w/o Agentic Search (Single Title Query)** | 12.4 | -0.15 | Single-turn retrieval fails to assemble multi-hop evidence chains |
| **Direct Full-Knowledge Oracle (1 Day Pre-Resolution)** | **31.2** | +0.15 | Solves tasks individually without sequential anchoring; sets accuracy upper bound |
| **w/o Persistent Memory Tools** | 18.1 | +0.03 | Context compactions induce knowledge loss, policy drift, and rediscovery loops |
| **Zero Reasoning Effort (Reasoning: None)** | 9.2 | -0.42 | Disabling test-time compute decimates uncertainty calibration and scoring |

### Key Findings
- **Pervasive Anchoring and Adaptation Inertia**: When all models were initialized with the weakest prediction set (Qwen-3.6 Plus initial forecasts), none of the frontier agents—including GPT-5.5 and Claude Opus 4.6—managed to overcome their starting anchors to reach the neutral baseline ($BSS = 0$), despite observing negative score feedback and resolving facts.
- **Harness Orchestration Rescues Open-Weight Calibration**: Open-weight models suffered from passivity and negative calibration drift under native coding harnesses. Injecting explicit memory management and workflow scaffolding transitioned all models into positive BSS territory, demonstrating that harness architecture is as critical as raw foundation weights.
- **Alignment and Divergence from Prediction Markets**: Comparing GPT-5.5 trajectories against Polymarket trading volume showed that the model actively led human crowd aggregates on analytical events (such as Super Bowl LX and Portuguese national elections) while significantly lagging behind human consensus on culturally subjective markets like the Grammys.

## Highlights & Insights
- **Predictive Grounding Eliminates Sim2Real Gaps**: By leveraging time-sequenced historical news rather than synthetic agent interactions, FutureSim evaluates long-horizon reasoning within authentic human societal dynamics without risking counterfactual simulation divergence.
- **Proper Scoring Mathematically Penalizes Hallucinated Confidence**: Extending the multi-outcome Brier score to subdistributions provides an elegant, game-theoretically sound mechanism that penalizes unjustified confidence far more heavily than cautious abstention.
- **Diagnosing the "Self-Conditioning" Vulnerability**: Qualitative traces revealed that models frequently mistake their own past speculative memory summaries for verified ground-truth facts, creating compounding confirmation bias across extended simulations.

## Limitations & Future Work
- **Lack of Bidirectional Environment Interactivity**: The purely predictive formulation means agent decisions cannot influence future historical outcomes, precluding direct evaluation of performative reinforcement learning or active physical manipulation.
- **Text-Centric Modality Scope**: The offline corpus relies predominantly on mainstream journalistic reports (CCNews and Al Jazeera), omitting high-frequency social media discourse (e.g., X, Reddit) and real-time audiovisual streams.
- **High Simulation Compute Costs**: A full 90-day evaluation for a top-tier closed model requires thousands of tool calls and upwards of 12 million tokens, presenting financial barriers for rapid iterative debugging.

## Related Work & Insights
- **vs ForecastBench / ProphetArena**: While earlier forecasting benchmarks rely on static, single-turn question-answering or uncontrolled, non-reproducible live prediction markets, FutureSim provides the first completely deterministic, leak-free, long-horizon interactive environment.
- **vs SWE-Evo / ARC-AGI 3 / BALROG**: Unlike game-centric or code-specific benchmarks, FutureSim tests multimodal reasoning across diverse macroeconomic, political, and scientific domains over multi-month horizons.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of timestamped news replay for zero-leakage long-horizon agent evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous multi-seed benchmarking across 5 frontier models, 330 questions, and extensive ablation suites.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, mathematically rigorous scoring derivations, and thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational testbed for research into test-time adaptation, agent memory architecture, and calibrated uncertainty.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DAGent: Evaluate-then-Grow Planning for Deep Research Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/dagent_evaluate_then_grow_planning_for_deep_research_agents/)
- [\[NeurIPS 2026\] UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks](uniclawbench_a_universal_benchmark_for_proactive_agents.md)
- [\[NeurIPS 2026\] Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback](agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_.md)
- [\[ICML 2026\] AdaMEM: Test-Time Adaptive Memory for Language Agents](../../ICML2026/llm_agent/adamem_test-time_adaptive_memory_for_language_agents.md)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)

</div>

<!-- RELATED:END -->
