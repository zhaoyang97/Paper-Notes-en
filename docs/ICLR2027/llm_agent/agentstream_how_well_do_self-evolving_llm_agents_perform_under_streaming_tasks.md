---
title: >-
  [Paper Note] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?
description: >-
  [ICLR 2027][LLM Agent][Self-Evolving Agents] Unified streaming evaluation framework showing that self-evolution gains are capability-gated, non-monotonic in model strength, and strongly shaped by the interaction between evolution architecture and stream structure.
tags:
  - ICLR 2027
  - LLM Agent
  - Self-Evolving Agents
  - Streaming Evaluation
  - Test-Time Learning
date: 2026-12-19
content_hash: ff08fb2407b34330
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/) for clean math rendering, diagrams, and cross-venue search.

# AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?

**Conference**: ICLR 2027  
**arXiv**: [2608.00155](https://arxiv.org/abs/2608.00155)  
**OpenReview**: [https://openreview.net/forum?id=GGUmZybpbd](https://openreview.net/forum?id=GGUmZybpbd)  
**Area**: LLM Agent  
**Keywords**: self-evolving agents, streaming evaluation, test-time learning, cross-domain transfer, agentic benchmarks  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/](https://en.papernotes.org/ICLR2027/llm_agent/agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks/)  

## TL;DR
AgentStream introduces a unified test-time streaming evaluation framework that combinatorially benchmarks five self-evolving methods across three frontier models and six agentic benchmarks under Isolated, Sequential, and Interleaved streams, showing that self-evolution gains are capability-gated, non-monotonic in model strength, and governed by how each method couples experience to execution context.

## Background & Motivation
Large language model (LLM) agents are moving from static, deploy-once systems toward self-evolving architectures that continuously accumulate experience during deployment. Depending on which component is updated, recent methods evolve prompt contexts (e.g., ACE), structured memory (e.g., A-Mem, ReasoningBank), reusable skill libraries (e.g., AutoSkill), or an integrated harness combining system prompts, skills, and memory. Yet nearly all agentic benchmarks and self-evolution studies rely on independent evaluation, solving each task in isolation without persistent cross-task state. Even recent streaming efforts such as StreamBench and Evo-Memory stream a single benchmark at a time under one evolution component, leaving open whether reported gains survive realistic deployment where tasks span diverse domains without explicit boundaries or ground-truth supervision.

Systematically answering this question has been difficult for two reasons. First, agentic benchmarks vary widely in environment interfaces, tool protocols, and scoring pipelines, making it hard to compose them into a single unified stream. Second, foundation model capability, evolution architecture, and stream composition are tightly coupled; evaluating any one factor in isolation cannot disentangle whether observed gains or regressions come from the base model, the evolution mechanism, or cross-domain interference. With standardized agent evaluation infrastructure such as Exgentic and stronger frontier reasoning models now available, a controlled factorial study across all three dimensions becomes feasible.

To fill this gap, this work introduces AgentStream, organizing six diverse agentic benchmarks into configurable test-time task streams without ground-truth labels and evaluating self-evolving methods across stream structure, method architecture, and model capability. **Core idea: unify heterogeneous agentic benchmarks into configurable Isolated, Sequential, and Interleaved test-time task streams and run a combinatorial evaluation across models and evolution components to decouple how model strength, evolution architecture, and stream composition jointly govern self-evolution.**

## Method

### Overall Architecture
AgentStream wraps multiple heterogeneous agentic benchmarks inside a standardized test-time learning loop built on Exgentic. Tasks arrive sequentially as a stream $\mathcal{Q}=\{q_1,\ldots,q_N\}$, with each task revealed only after the previous one finishes and with no ground-truth labels available at test time. For each incoming task, the agent executes a multi-step tool-use trajectory conditioned on its current evolution state, produces a final solution, and then updates its evolution state solely from intrinsic feedback such as execution outcomes and reflective self-evaluation.

On top of this unsupervised test-time loop, AgentStream instantiates three configurable streaming scenarios (Isolated, Sequential, and Interleaved) to decouple within-domain learning from cross-domain transfer and interference. Crossing these scenarios with five representative self-evolving methods spanning context, memory, skill, and harness evolution and three frontier foundation models yields a controlled combinatorial evaluation matrix, complemented by cost and evolution-state diagnostics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["6 Heterogeneous Agentic Benchmarks<br/>(50 sampled tasks each)"] --> B["Three Streaming Scenarios<br/>Isolated / Sequential / Interleaved"]
    B --> C["Unsupervised Test-Time Evolution Loop<br/>Multi-step rollout -> self-reflection update"]
    C -->|experience coupling| D["Five Self-Evolving Methods<br/>Context-integrated vs. retrieval-based"]
    D --> E["Combinatorial Evaluation & Diagnostics<br/>Evolution gain Delta / cost / state dynamics"]
```

### Key Designs

**1. Unsupervised Test-Time Evolution Loop & Gain Metric: measuring net self-evolution benefit without ground-truth supervision**

Real-world deployments rarely provide ground-truth labels after each task, so AgentStream enforces a strict unsupervised test-time protocol. Each run initializes the evolution state to empty; on every task, the agent performs multi-step action-observation interaction conditioned on the current state, outputs a solution, and updates the state by reflecting on the trajectory and self-generated feedback alone. This prevents test-time label leakage while preserving realistic online adaptation.

To separate self-evolution gains from raw base-model strength, the framework measures the evolution gain relative to a stateless Vanilla baseline using the same model on the same task stream:

$$\Delta = \mathrm{Perf}(\mathcal{M}, \mathcal{Q}, S) - \mathrm{Perf}(\mathcal{M}, \mathcal{Q}, \varnothing)$$

A positive $\Delta$ indicates net positive transfer from accumulated experience, whereas a negative $\Delta$ signals interference. Each configuration is evaluated across three random seeds that shuffle global arrival order while holding within-benchmark relative task order constant across scenarios for fair comparison.

**2. Three Streaming Scenarios: decoupling within-domain learning, sequential transfer, and mixed-stream interference**

Single-benchmark streaming cannot distinguish within-domain accumulation from cross-domain interference. AgentStream organizes six benchmarks—AppWorld, BFCL, BrowseComp-Plus, HLE, SWE-bench Verified, and Tau2—into three distinct stream structures targeting different deployment regimes.

In **Isolated**, each benchmark runs an independent agent instance with its own evolution state, removing cross-domain effects to measure pure intra-domain evolution. In **Sequential**, a single agent processes all benchmarks in a fixed curriculum order (AppWorld → BFCL → BrowseComp+ → HLE → SWE → Tau2) while carrying its evolution state across domain boundaries, testing forward transfer and stale-domain carryover. In **Interleaved**, tasks from all six benchmarks are shuffled into one unified stream sharing a single evolution state, forcing the agent to retrieve domain-relevant experience while suppressing cross-domain noise without explicit domain boundaries.

**3. Five Self-Evolving Methods: organizing evolution components by context-coupling tightness**

Prior work evaluates individual evolution components on incompatible benchmarks, obscuring architectural trade-offs. AgentStream adapts five representative methods covering all major evolution targets to the same Exgentic interface: **ACE** (modular generation, reflection, and curation of structured prompt playbooks), **Harness** (jointly revising system prompts, skills, and experience memory), **A-Mem** (Zettelkasten-style indexed and linked dynamic memory), **ReasoningBank** (distilling generalizable reasoning strategies from both successful and failed trajectories), and **AutoSkill** (extracting, refining, and versioning reusable skills). All retrieval components use `all-MiniLM-L6-v2` embeddings, and all benchmark judges and user simulators are standardized to GPT-5.4.

Crucially, the analysis groups these methods along one architectural axis: how tightly experience is bound to the execution context. **Context-integrated methods** (ACE, Harness) fold accumulated experience directly into the active prompt, yielding sharp within-domain guidance but exposing the agent to prompt pollution under mixed domains. **Retrieval-based methods** (A-Mem, ReasoningBank, AutoSkill) keep experience in an external store and inject only task-retrieved entries, acting as a natural gating mechanism against cross-domain interference.

**4. Combinatorial Evaluation & Diagnostics: joint tracking of accuracy, inference cost, and evolution-state dynamics**

Accuracy alone hides whether self-evolution is economically viable or how different models actually use their evolution buffers. AgentStream runs a full factorial evaluation across three frontier models (GPT-5.4-medium, Gemini 3.1 Pro-medium, Claude Opus 4.7-high), five methods, and three streaming scenarios (45 configurations × 3 seeds, with 50 tasks per benchmark or 300 tasks per full stream).

Beyond per-benchmark accuracy, positive rate over Vanilla, and Top-1 scenario rate, the framework audits per-task API cost, average agent steps, and evolution-state accumulation and update dynamics (such as ACE bullet counts, ReasoningBank memory items, and Harness skill additions/edits versus prompt/memory revisions). This diagnostic layer links aggregate accuracy shifts to concrete behavioral differences across models.

## Key Experimental Results

### Main Results
The table below summarizes average accuracy (%) across all six benchmarks for each model, self-evolving method, and streaming scenario (3-seed mean from Table 1 / Table 4 / Table 6):

| Model | Vanilla | Method | Isolated | Sequential | Interleaved | 3-Scenario Avg |
|-------|---------|--------|----------|------------|-------------|----------------|
| GPT-5.4 | 45.8 | ACE | **47.1** | 44.5 | 42.4 | 44.6 |
| GPT-5.4 | 45.8 | A-Mem | 47.7 | 48.3 | **50.4** | **48.8** |
| GPT-5.4 | 45.8 | ReasoningBank | 44.2 | 44.4 | **45.4** | 44.7 |
| GPT-5.4 | 45.8 | AutoSkill | 42.8 | 43.7 | **43.9** | 43.5 |
| GPT-5.4 | 45.8 | Harness | **45.6** | 44.2 | 43.7 | 44.5 |
| Gemini 3.1 Pro | 56.6 | ACE | 59.1 | **62.0** | 58.3 | **59.8** |
| Gemini 3.1 Pro | 56.6 | A-Mem | **58.7** | 57.0 | 57.8 | 57.8 |
| Gemini 3.1 Pro | 56.6 | ReasoningBank | 58.9 | 59.0 | **60.1** | 59.4 |
| Gemini 3.1 Pro | 56.6 | AutoSkill | 58.6 | 58.5 | **59.1** | 58.8 |
| Gemini 3.1 Pro | 56.6 | Harness | **61.2** | 56.4 | 59.8 | 59.2 |
| Claude Opus 4.7 | 63.9 | ACE | **67.0** | 66.6 | 61.9 | 65.2 |
| Claude Opus 4.7 | 63.9 | A-Mem | 65.8 | **66.1** | 64.8 | **65.6** |
| Claude Opus 4.7 | 63.9 | ReasoningBank | 65.6 | 64.3 | **66.1** | 65.3 |
| Claude Opus 4.7 | 63.9 | AutoSkill | 64.7 | 64.6 | **65.4** | 64.9 |
| Claude Opus 4.7 | 63.9 | Harness | 65.3 | 63.1 | **65.8** | 64.7 |

(Note: Table 1 reports 47.7 for GPT-5.4 + A-Mem Isolated, 65.6 for Claude + ReasoningBank Isolated, and 65.3 for Claude + Harness Isolated, which appear rounded to 47.6, 65.5, and 65.2 in Table 6; Table 1 values are shown above.)

### Ablation Study
Rather than single-module ablations, AgentStream performs factorial marginalization along scenario, model, and method axes. The table below reports aggregate scenario reliability (Table 2) and per-method average evolution gain (%) across scenarios (Table 5):

| Factor / Config | Isolated | Sequential | Interleaved | Note |
|-----------------|----------|------------|-------------|------|
| Overall positive rate (> Vanilla) | **34/45 (75.6%)** | 28/45 (62.2%) | 28/45 (62.2%) | Isolated is the most reliable setting |
| Overall avg evolution gain $\Delta$ | **+1.37 ± 0.80** | +0.75 ± 0.48 | +0.90 ± 0.34 | Interleaved beats and stabilizes over Sequential |
| Overall Top-1 rate | **38%** | 29% | 33% | Interleaved beats Sequential in 10/15 pairs |
| ACE (context-integrated) | **+2.28** | +2.26 | -1.26 | Best in Isolated; sharp drop under mixed domains |
| Harness (context-integrated) | **+1.91** | -0.86 | +1.01 | Also peaks in Isolated; suffers on domain shifts |
| A-Mem (retrieval-based) | +1.93 | +1.71 | **+2.22** | Highest Interleaved gain, but 5.77× cost on GPT-5.4 |
| ReasoningBank (retrieval-based) | +0.78 | +0.46 | **+1.79** | Only method competitive across all 3 models & cost-saving |
| AutoSkill (retrieval-based) | -0.07 | +0.19 | **+0.72** | Peaks in Interleaved (beats Isolated in 7/9 cases) |

Marginalizing by model (Table 3) shows that GPT-5.4 records negative average gains across all scenarios (-0.35% Isolated, -0.78% Sequential, -0.62% Interleaved; only 4/15 configs beat Vanilla), Gemini 3.1 Pro is positive in 14/15 configs (+2.71% / +1.98% / +2.41%; +2.37% avg), and Claude Opus 4.7 is positive in 13/15 configs (+1.75% / +1.05% / +0.90%; +1.23% avg).

### Key Findings
- **Isolated is most reliable, yet Interleaved outperforms Sequential**: Contrary to the intuition that fully mixed streams should suffer maximal interference, Interleaved surpasses Sequential in average gain (+0.90% vs. +0.75%), lower variance (0.34 vs. 0.48), and pairwise wins (10 of 15 configurations), suggesting task diversity prevents over-specialization to earlier domains.
- **Self-evolution is capability-gated and non-monotonic in model strength**: Under the Exgentic setup, the weakest baseline model (GPT-5.4 at 45.8%) suffers net negative transfer because low solve rates fill its experience store with failed trajectories. Above the capability threshold, mid-strength Gemini 3.1 Pro (56.6% Vanilla) gains substantially more (+2.37% avg) than the strongest model, Claude Opus 4.7 (63.9% Vanilla, +1.23% avg), with the gap widening to 1.51% under Interleaved where headroom for cross-domain learning is larger.
- **Method sensitivity shrinks with model capability, but optimal methods do not transfer**: The best-to-worst method spread narrows monotonically from 5.3% on GPT-5.4 to 2.0% on Gemini 3.1 Pro and 0.9% on Claude Opus 4.7. However, the winning method flips across models: A-Mem ranks first on GPT-5.4 yet last on Gemini, ACE leads on Gemini yet ranks third on the other two models, and only ReasoningBank stays consistently competitive across all three.
- **Method architecture aligns cleanly with stream structure**: Context-integrated methods (ACE, Harness) peak in Isolated because prompt-level integration distills sharp within-domain rules, but ACE plunges from +2.28% to -1.26% in Interleaved due to cross-domain interference. Retrieval-based methods (A-Mem, ReasoningBank, AutoSkill) all peak in Interleaved because retrieval gating filters out irrelevant domains while diverse tasks consolidate transferable strategies.
- **Self-evolution can reduce cost on strong models, driven by distinct update dynamics**: On Gemini 3.1 Pro, four methods cut per-task cost below Vanilla (down to 64% for ReasoningBank and 71% for Harness) by reducing average agent steps, whereas on GPT-5.4 most methods inflate cost (up to 577% for A-Mem; only ReasoningBank drops to 92%). State diagnostics (Appendix B) reveal distinct model habits: GPT-5.4 is mostly append-only (only 5 Harness skill edits over 300 tasks), Gemini builds compact centralized states (209 ACE bullets; 29K chars of prompt+memory), and Claude aggressively refines skills (96% revision rate; 460 skill edits).

## Highlights & Insights
- **Context-coupling tightness unifies method–scenario interactions**: Framing five disparate evolution methods along the axis of context-integrated versus retrieval-based experience explains why ACE excels within-domain yet collapses under interleaving while retrieval-based methods thrive in mixed streams.
- **Empirical evidence of capability gating and non-monotonic returns**: Moving beyond single-model benchmarks reveals that self-evolution requires a base-model competence threshold to bootstrap positive trajectories and delivers the largest marginal lift to capable models that still have benchmark headroom.
- **Joint accuracy, cost, and state-dynamics profiling**: Auditing per-task dollar cost, step reduction, and state update behavior shows that self-evolution on capable models can simultaneously improve accuracy and lower inference cost, offering practical deployment criteria beyond raw scores.
- **Actionable deployment recipe**: Practitioners should first verify that their base model clears the positive-bootstrap threshold, prefer context-integrated evolution (e.g., ACE) for homogeneous single-domain streams, prefer retrieval-based evolution (e.g., ReasoningBank) for heterogeneous cross-domain streams, and select the method per model rather than assuming a universal winner.

## Limitations & Future Work
- **Setup-dependent model capability ordering**: As the authors acknowledge, the empirical model strength ordering reflects the Exgentic harness and chosen benchmark splits (e.g., GPT-5.4 scores 2.0% on HLE vs. 52.0% for Gemini 3.1 Pro), so alternative harnesses, prompts, or task suites could shift relative rankings and gating thresholds.
- **Limited stream length and single curriculum order**: Each benchmark contributes 50 tasks (300 tasks per full stream), and Sequential tests only one fixed benchmark ordering (AppWorld → BFCL → BrowseComp+ → HLE → SWE → Tau2), leaving order sensitivity, long-horizon memory bloat over thousands of tasks, and non-stationary drift unexamined.
- **Incomplete cost coverage and fixed retriever**: The cost analysis in Appendix A relies on a single run and omits Claude Opus 4.7, while all retrieval methods share a lightweight `all-MiniLM-L6-v2` embedder without testing whether stronger retrievers widen the advantage of retrieval-based methods.
- **Future directions**: Promising extensions include hybrid architectures that fold high-confidence within-domain rules into context while falling back to retrieval gating upon domain shift, as well as trajectory-quality filtering to prevent weaker models from bootstrapping on failed rollouts.

## Related Work & Insights
- **vs StreamBench / Evo-Memory**: Prior streaming benchmarks evaluate a single benchmark stream and a single evolution component (primarily memory); AgentStream unifies six heterogeneous benchmarks across three cross-domain stream structures and compares context, memory, skill, and harness evolution together.
- **vs ACE / ReasoningBank / A-Mem / AutoSkill**: Those methods individually demonstrate gains on isolated or single-domain evaluations; AgentStream places them under one unsupervised test-time streaming protocol, showing that no single method dominates and that architectural fit depends on stream composition and base model.
- **vs Misevolution studies**: Earlier analyses warn that self-evolving agents can degrade over time; AgentStream pins down two concrete empirical failure regimes—sub-threshold base models bootstrapping from failed trajectories, and context-integrated methods suffering prompt interference in interleaved streams.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First unified multi-benchmark streaming framework systematically decoupling stream structure, evolution architecture, and model capability with clear conceptual takeaways.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong 45-configuration × 3-seed factorial suite with cost and state diagnostics, though Sequential tests only one order and cost analysis omits Claude.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, clean visual and tabular progression, and candid discussion of scope limitations.
- Value: ⭐⭐⭐⭐⭐ High practical value for designing self-evolving agent benchmarks and choosing evolution methods in real deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?](servelearnbench_how_well_can_agents_self-improve_from_serving_experience.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] My Fault: Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning](my_fault_self-diagnosis_as_credit_assignment_in_self-evolving_agentic_reinforcem.md)
- [\[ICLR 2027\] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling](metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en.md)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](../../NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)

</div>

<!-- RELATED:END -->
