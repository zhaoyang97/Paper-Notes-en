---
title: >-
  [Paper Note] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?
description: >-
  [ICLR 2027][LLM Agent][Continual Agent Learning] Formalizes Evolving-Environment Streaming Datasets (EESD) and introduces ServeLearnBench across 53 windows and 7,718 tasks, revealing large adaptation gaps, 4-101x costs, regressions on fully specified tasks, and exploration bottlenecks across 28 model-harness pairs.
tags:
  - ICLR 2027
  - LLM Agent
  - Continual Learning
  - Self-Improving Agents
  - Evolving Environment Benchmark
date: 2026-12-19
content_hash: e45d0ee5864b4206
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/servelearnbench_how_well_can_agents_self-improve_from_serving_experience/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/servelearnbench_how_well_can_agents_self-improve_from_serving_experience/) for clean math rendering, diagrams, and cross-venue search.

# ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?

**Conference**: ICLR 2027  
**arXiv**: [2610.07792](https://arxiv.org/abs/2610.07792)  
**OpenReview**: [https://openreview.net/forum?id=ln32dm0b7b](https://openreview.net/forum?id=ln32dm0b7b)  
**Code**: [https://github.com/Infini-AI-Lab/ServeLearnBench](https://github.com/Infini-AI-Lab/ServeLearnBench)  
**Area**: LLM Agent  
**Keywords**: Continual Agent Learning, Evolving Environment Benchmark, Serving Experience, Memory & Skill Harnesses, Exploration & Knowledge Acquisition  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/servelearnbench_how_well_can_agents_self-improve_from_serving_experience/](https://en.papernotes.org/ICLR2027/llm_agent/servelearnbench_how_well_can_agents_self-improve_from_serving_experience/)  

## TL;DR
This paper formalizes the Evolving-Environment Streaming Dataset (EESD) paradigm and introduces ServeLearnBench (3 domains, 9 difficulty scenarios, 53 environment windows, 7,718 tasks) to evaluate 6 frontier models across 5 continual-learning harnesses under hidden, evolving policies, exposing major gaps in learning reliability, adaptation cost and collateral degradation, and behavioral exploration.

## Background & Motivation
Large language model (LLM) agents deployed in real-world workflows do not face a one-time static test; operational policies, risk thresholds, and customer preferences shift continuously over time, often without corresponding updates to the documentation visible to the agent. Recent continual-learning harnesses—including Mem0, SkillOpt, Continual Harness (CH), and Prime—seek to bridge this gap by updating persistent memories, skill documents, or sandboxed harness files directly from serving interactions and outcome feedback. Yet the mere ability to mutate persistent state does not guarantee that an agent actually acquires reusable environment knowledge, and the real-world effectiveness, cost, and failure modes of these systems remain poorly characterized.

Existing benchmarks fall short because each covers only a subset of the serving-time continual learning problem. Long-term memory benchmarks such as LoCoMo, LongMemEval, and RULER explicitly disclose the target knowledge in context, measuring retention and retrieval rather than rule induction from trial and failure. Rule-discovery benchmarks like IDEA and DiscoveryWorld hide the target rules but assume a static environment across the task stream. Meanwhile, dynamic continual-learning suites such as AgentCL, CL-Bench, and ContinualSkillBench remain limited in temporal span, scale, and diversity of latent knowledge types, and rarely isolate genuine learning gains from collateral damage to already-correct behavior.

Diagnosing whether agents can self-improve reliably from serving experience requires a controlled testbed that withholds hidden rules and corrective hints (returning only scalar outcome scores), evolves latent policies non-monotonically across windows (additions, revisions, removals, and re-entries), and scales across distinct knowledge structures while separating hidden-policy tasks from document-sufficient controls. **Core idea: formalize online serving adaptation as an Evolving-Environment Streaming Dataset (EESD), instantiate it in ServeLearnBench across retail support, banking review, and sales-pitch generation, and pair Blind/Oracle bounds with Hidden versus Fully Specified slices to diagnose learning speed, exploration diversity, knowledge consolidation, and API cost.**

## Method

### Overall Architecture
ServeLearnBench adopts the Evolving-Environment Streaming Dataset (EESD) as a unified protocol: each chronological task stream is partitioned into environment windows where a latent environment state stays fixed inside a window and may change at window boundaries via introduction, tightening, relaxation, scope migration, removal, or re-entry. Every window executes feedback-provided serving tasks followed by frozen-state, feedback-hidden test tasks that cover the exact same active rule components with disjoint task instances; orthogonally, tasks are split into Hidden-Dependent cases (requiring latent policy inference) and Fully Specified cases (solvable from visible documentation alone) to track both adaptation gains and regressions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Chronological Environment Windows<br/>(Retail / Banking / Pitch × L1-L3)"] --> B["Evolving-Environment Streaming Protocol (EESD)<br/>Fixed latent state per window, non-monotonic shifts across windows"]
    B --> C["Serving Phase (Serving)<br/>Interactive execution → scalar outcome score only"]
    C --> D["Learning Harness State Update<br/>RAG / Mem0 / SkillOpt / CH / Prime"]
    D -->|Freeze learned state| E["Dual-Slice Held-Out Evaluation (Test)<br/>Hidden-Dependent vs. Fully Specified"]
    E --> F["Deterministic DB Verification / Structured Rubric Judge"]
    F --> G["Learning-Dynamics & Cost Diagnostics<br/>AULC10 / Exploration AUC / Knowledge-Acquisition AUC / API Cost"]
```

### Key Designs

**1. Evolving-Environment Streaming Protocol (EESD): Testing Online Adaptation via Windowed Isolation**

To prevent agents from succeeding through instance memorization or leaked policy descriptions, ServeLearnBench models each domain-tier scenario as a temporally concatenated sequence of environment windows governed by a private latent state. The learner-visible interface remains stationary throughout the stream: neither active policy descriptions, rule-change notifications, nor corrective actions are ever disclosed.

Within each window, the serving split precedes the held-out test split, and the evaluator enforces matched active-component coverage over strictly disjoint task instances:

$$\operatorname{Cov}(\mathcal{D}^{\mathrm{serve}}_{s}) = \operatorname{Cov}(\mathcal{D}^{\mathrm{test}}_{s}) = \mathcal{C}(\theta_{s}), \qquad \mathcal{D}^{\mathrm{serve}}_{s} \cap \mathcal{D}^{\mathrm{test}}_{s} = \emptyset$$

Each serving task receives a single scored attempt with scalar outcome feedback, after which the harness may update its persistent state (or perform serving-side replays per its native design). Before testing, the evaluator freezes the learner's state and runs each test probe independently while discarding probe-local state and withholding all feedback. Orthogonally, Hidden-Dependent tasks measure latent knowledge acquisition, Fully Specified tasks measure preservation of already-correct behavior, and Blind (no learning) versus Oracle (window policy disclosed) baselines anchor the learnable headroom.

**2. Three-Domain Latent Knowledge & Three-Tier Evolution: Covering Rules, Thresholds, and Preferences**

Because real-world serving environments vary widely in both interaction format and knowledge structure, ServeLearnBench spans three distinct domains totaling 53 environment windows, 4,508 serving tasks, and 3,210 test tasks. Retail (21 windows) is a multi-turn tool-use support setting covering order cancellation, modification, returns, and exchanges, governed by categorical eligibility rules (such as blocking exchanges for electronics, audio items, or specific states, or permitting clearance and out-of-window returns). Banking (15 windows) is a database-backed case-review setting covering card authorizations, credit-limit increases, and outbound transfers, governed by numeric thresholds and scoped constraints (daily caps, instant-approval ceilings, restricted payee rosters, and new-payee review thresholds). Pitch (17 windows) is a single-turn constrained generation task (40-80 words from a factual product sheet) governed by six latent customer preference profiles (such as value-for-money, anti-marketing rationalist, and eco-conscious), where every task is Hidden-Dependent.

The three difficulty tiers scale temporal and compositional demands rather than merely lengthening prompts: L1 (initial acquisition) introduces unseen single-rule policies or non-repeating preference profiles; L2 (revision and composition) tightens, relaxes, or migrates earlier rules while adding multi-item retail requests, ranked alternatives or batched banking cases, and 10-attribute pitch profiles with limited revisits; L3 (non-monotonic evolution) adds rule reversals, removals back to manual behavior, and repeated re-entry of prior states to stress stale-belief removal and interference resistance.

**3. Deterministic Terminal-State Verification & Structured Preference Judge: Outcome-Only, Reproducible Scoring**

Retail and Banking rely on deterministic, rule-based verifiers with zero LLM judgment. For each task, the evaluator replays ground-truth actions on a clean database to obtain the reference terminal state, canonicalizes dictionaries and sets as order-independent while keeping lists order-sensitive, and compares SHA-256 hashes of the agent's and reference databases. Combining database state equality with a structured finish check (consistent state-change declaration, accepted refusal reason code, or exact typed value match) produces a binary reward $R_{n}^{\mathrm{tool}} = r_{n}^{\mathrm{state}} r_{n}^{\mathrm{answer}} \in \{0, 1\}$, preventing verbal guesses from masking broken database transitions.

Since Pitch has no mutable database, a fixed GLM-5.3 Flash judge (high reasoning effort) outputs a strict JSON checklist marking each product-sheet attribute as mentioned consistently (M), contradicted (C), or not addressed (N), alongside a list of unsupported claims. Deterministic code then computes weighted positive coverage $C_n$ (weight 2 for strongly positive attributes, 1 for positive) under the active customer profile and applies multiplicative penalties for negative attributes, red-line attributes, contradictions, and fabrications:

$$S_{n}^{\mathrm{raw}} = 100\, C_{n}\, (0.5)^{N_{\mathrm{neg}}}(0.3)^{N_{\mathrm{red}}}(0.5)^{N_{\mathrm{con}}}(0.5)^{N_{\mathrm{fab}}}$$

Pitches exceeding a 90-word grace limit are capped at $\min(S_n^{\mathrm{raw}}, 25)$. Separating structured attribute verification from deterministic scoring prevents free-form judge drift and cleanly penalizes fabricated marketing claims.

**4. Learning-Dynamics & Exploration Diagnostics: Decoupling Speed, Exploration, and Consolidation**

Held-out averages alone cannot explain why a harness fails to adapt. Using counterfactual decision engines, the authors attribute Retail and Banking serving tickets to individual active rules (31 Banking and 37 Retail policies) and introduce three diagnostic metrics: learning speed via $\mathrm{AULC}_{10} = \frac{1}{10}\sum_{k=0}^{9} a_k$ (mean correctness over the first 10 encounters with a new policy); behavioral exploration via $\mathrm{AUC}_{\mathrm{E}} = \frac{1}{8}\sum_{k=1}^{8}(c_k - 1)$ (accumulated distinct answers produced over the first 8 encounters regardless of correctness); and knowledge consolidation via $\mathrm{AUC}_{\mathrm{KA}} = \frac{1}{5}\sum_{j=1}^{5} r_j$ (mean correctness over the 5 tickets immediately following a policy's first successful response).

## Key Experimental Results

The benchmark evaluates 6 frontier models (Kimi K3, GLM-5.3, DeepSeek V4.1 Flash, GLM-5.3 Flash, Opus 5, and GPT-5.6 Terra) crossed with 5 continual-learning harnesses (RAG, Mem0, SkillOpt, Continual Harness [CH], and Prime) plus Blind and Oracle references, covering 28 model-harness pairs (Prime omitted on Opus 5 and GPT-5.6 Terra due to cost) and 252 learning runs under a unified high-effort regime (50 tool calls, 100-step guard).

### Main Results
The table below summarizes held-out test Hidden scores (Avg. H, equal-weighted mean over 9 settings), Fully Specified scores (Avg. F, equal-weighted mean over 6 Retail/Banking settings), and total API cost ($) across all 6 models.

| Model | Harness | Retail H (L1/L2/L3) | Banking H (L1/L2/L3) | Pitch H (L1/L2/L3) | Avg. H | Avg. F | Total Cost ($) |
|-------|---------|---------------------|----------------------|--------------------|--------|--------|----------------|
| **Kimi K3** | Oracle / Blind | 100.0 / 96.0 / 95.5 \| 1.7 / 0.0 / 2.2 | 100.0 / 98.9 / 98.7 \| 1.2 / 14.0 / 16.0 | 89.2 / 92.1 / 89.5 \| 31.7 / 25.9 / 18.3 | 95.5 / 12.3 | 99.8 / 98.0 | 102 / 120 |
| | RAG / Mem0 | 65.4 / 18.8 / 15.7 \| 20.4 / 14.4 / 23.8 | 69.0 / 60.8 / 35.8 \| 69.0 / 55.4 / 35.5 | 47.9 / 51.0 / 40.8 \| 34.4 / 48.1 / 38.0 | 45.0 / 37.7 | 89.4 / 93.3 | 1,073 / 829 |
| | SkillOpt / CH | 38.8 / 4.8 / 37.7 \| 100.0 / 54.2 / 33.6 | 46.4 / 68.8 / 59.7 \| 51.2 / 54.3 / 51.1 | 65.3 / 74.2 / 64.6 \| 68.4 / 56.0 / 51.4 | 51.1 / 57.8 | 84.3 / 84.2 | 605 / 1,335 |
| | **Prime** | **87.1 / 61.6 / 52.0** | **97.6 / 79.0 / 67.4** | 64.0 / 16.9 / 29.9 | **61.7** | **93.8** | 2,479 |
| **GLM-5.3** | Oracle / Blind | 100.0 / 95.2 / 92.4 \| 13.3 / 0.0 / 1.8 | 100.0 / 100.0 / 99.7 \| 0.0 / 16.7 / 15.7 | 79.4 / 90.1 / 85.7 \| 32.6 / 25.8 / 19.5 | 93.6 / 13.9 | 99.0 / 95.3 | 29.1 / 40.2 |
| | RAG / Mem0 / SkillOpt | 62.9 / 30.0 / 15.2 \| 20.8 / 12.4 / 17.5 \| 69.2 / 0.0 / 4.9 | 58.3 / 64.0 / 55.6 \| 66.7 / 69.4 / 58.1 \| 81.0 / 29.0 / 31.3 | 45.0 / 44.5 / 37.4 \| 51.3 / 52.0 / 45.0 \| 49.7 / 64.7 / 25.6 | 45.9 / 43.7 / 39.5 | 87.6 / 95.9 / 91.4 | 932 / 565 / 251 |
| | **CH** / Prime | **100.0 / 72.8 / 59.6** \| 90.8 / 61.4 / 39.5 | 88.1 / 89.2 / 59.4 \| **94.0 / 69.4 / 78.9** | 76.3 / 41.9 / 40.9 \| 73.8 / 41.4 / 24.0 | **69.8** / 63.7 | **96.7** / 95.6 | 1,077 / 2,930 |
| **DeepSeek V4.1 Flash** | Oracle / Blind | 100.0 / 99.6 / 93.7 \| 1.2 / 0.2 / 0.9 | 100.0 / 100.0 / 100.0 \| 0.0 / 19.4 / 15.7 | 91.4 / 90.6 / 85.1 \| 37.8 / 32.4 / 21.9 | 95.6 / 14.4 | 99.9 / 91.1 | 7.4 / 11.0 |
| | CH / **Prime** | 50.0 / 24.1 / 22.4 \| **80.0 / 64.1 / 25.1** | 83.3 / 61.8 / 73.8 \| 71.4 / 70.4 / 64.9 | 54.4 / 52.0 / 58.1 \| **76.1 / 50.9 / 40.2** | 53.3 / **60.3** | 91.3 / 92.4 | 52.0 / 429 |
| **GLM-5.3 Flash** | Oracle / Blind | 98.8 / 93.5 / 89.2 \| 14.6 / 0.4 / 4.5 | 100.0 / 98.9 / 99.4 \| 0.0 / 15.6 / 17.3 | 83.9 / 89.9 / 83.9 \| 33.8 / 25.4 / 20.2 | 93.1 / 14.6 | 98.5 / 96.7 | 5.0 / 6.8 |
| | CH / **Prime** | 75.8 / 29.7 / 28.7 \| **76.7 / 32.1 / 26.9** | 53.6 / 47.3 / 69.3 \| **94.0 / 84.4 / 78.6** | 48.2 / 57.6 / 36.7 \| **70.0 / 48.8 / 38.6** | 49.7 / **61.1** | 82.8 / **95.2** | 88.5 / 172 |
| **Opus 5** | Oracle / Blind | 100.0 / 99.6 / 99.6 \| 0.0 / 1.9 / 1.8 | 100.0 / 100.0 / 100.0 \| 0.0 / 23.7 / 18.8 | 90.8 / 91.0 / 93.3 \| 36.3 / 30.9 / 17.3 | 97.1 / 14.5 | 100.0 / 79.7 | 131 / 207 |
| | RAG / Mem0 / SkillOpt / **CH** | 64.2 / 23.8 / 17.5 \| 27.9 / 14.4 / 15.7 \| 69.2 / 1.1 / 17.0 \| **97.9 / 51.5 / 30.5** | 66.7 / 42.5 / 25.9 \| 58.3 / 67.2 / 55.0 \| 57.1 / 67.7 / 49.5 \| **82.1 / 80.1 / 76.0** | 48.6 / 43.0 / 35.7 \| 68.9 / 52.1 / 70.9 \| 57.6 / 72.6 / 61.9 \| **99.7 / 83.6 / 58.9** | 40.9 / 47.8 / 50.4 / **73.4** | 88.1 / 90.3 / 92.7 / **96.2** | 2,602 / 2,003 / 629 / 2,449 |
| **GPT-5.6 Terra** | Oracle / Blind | 99.6 / 95.1 / 91.9 \| 0.0 / 0.0 / 0.0 | 100.0 / 98.9 / 98.1 \| 0.0 / 14.5 / 16.6 | 98.5 / 98.1 / 98.6 \| 43.9 / 35.0 / 25.5 | 97.6 / 15.1 | 98.6 / 97.8 | 35.6 / 39.6 |
| | RAG / Mem0 / SkillOpt / **CH** | 27.9 / 11.4 / 13.9 \| 0.8 / 0.2 / 6.3 \| 34.2 / 0.2 / 26.9 \| **53.3 / 23.4 / 30.5** | 52.4 / 30.1 / 23.6 \| 56.0 / 15.1 / 30.4 \| 19.0 / 14.0 / 42.8 \| **86.9 / 57.0 / 69.6** | 59.7 / 55.9 / 39.6 \| 72.2 / 65.5 / 38.9 \| 55.0 / 42.7 / 31.2 \| **63.7 / 63.6 / 54.6** | 34.9 / 31.7 / 29.6 / **55.8** | 91.4 / 96.1 / 94.6 / 94.2 | 496 / 206 / 146 / 239 |

### Ablation Study
The table below aggregates phase-level costs, learning share, learning speed, exploration, and post-success knowledge acquisition across the four open-weight models (36 complete lanes per harness; Section 5, Table 3, and Figure 13).

| Harness | Serving Cost ($/task) | Test Cost ($/task) | Learning Share (API Cost) | Banking / Retail $\mathrm{AULC}_{10}$ | Exploration $\mathrm{AUC}_{\mathrm{E}}$ | Post-Success $\mathrm{AUC}_{\mathrm{KA}}$ | Mean Test Hidden (Adapt) |
|---------|-----------------------|--------------------|---------------------------|---------------------------------------|-----------------------------------------|---------------------------------------------|--------------------------|
| **Prime** | 0.2320 | 0.1423 | 30%–40% | **54.9 / 37.7** | **1.16** | **78%** | **61.7** |
| **CH** | 0.0891 | 0.0736 | 14%–31% | 49.9 / 36.2 | 1.02 | 76% | 57.7 |
| **RAG** | 0.0658 | 0.0832 | 0% (BM25 index) | Moderate (much slower in Retail) | 0.88 | 38% | 43.4 |
| **Mem0** | 0.0691 | 0.0213 | 48%–76% | Moderate (much slower in Retail) | 0.65 | 41% | 38.3 |
| **SkillOpt** | 0.0388 | 0.0180 | 56%–62% | 18.2 / 11.1 | 0.51 | 68% | 39.8 |

### Key Findings
- **Wide gap between task capability and experiential learning**: Across all six models, Oracle averages 95.4% on Hidden cases (versus 14.1% for Blind), proving that the base tasks are well within model capability once policies are known. Yet on Retail L3, the top model-harness pair reaches only 59.6% (GLM-5.3 + CH) and the median across 28 pairs is just 22.0%.
- **No free lunch in cost or capability preservation**: Inferring a hidden policy costs 4–101× as much as following a disclosed one (e.g., Prime spends $2,479 on Kimi K3 vs. $102 for Oracle). Averaged over the four open-weight models, every harness degrades Fully Specified accuracy relative to Blind in Retail (98.9 down to 89.5–95.5); on GLM-5.3 Flash, CH lifts Hidden score from 14.6 to 49.7 while dropping Fully Specified accuracy from 96.7 to 82.8.
- **Exploration and knowledge acquisition are distinct bottlenecks**: Across the five harnesses, exploration $\mathrm{AUC}_{\mathrm{E}}$ correlates perfectly with mean Hidden test reward ($\rho = 1.00$; $\rho = 0.75$ across 30 harness-domain-tier cells), whereas cross-model exploration varies narrowly (0.77–0.92), showing that effective exploration is primarily a harness property. By contrast, post-success consolidation $\mathrm{AUC}_{\mathrm{KA}}$ has only $\rho = 0.60$ correlation: SkillOpt consolidates well once it succeeds (68%) but rarely explores (0.51), while RAG explores more (0.88) yet fails to retain reliable rules (38%).
- **Dropping superseded rules is as hard as learning them, especially for append-only stores**: When a learned rule is withdrawn back to the documented manual, Prime and CH unlearn at roughly the same pace they learn and still act on stale rules on the first post-change ticket. Append-only stores drop rules even more slowly: Mem0 achieves only 43% on tickets 4–6 while dropping a policy versus 70% when learning it.
- **Knowing the policy does not always beat learning it**: On Pitch L1, Opus 5 + CH achieves 99.7 versus Oracle's 90.8. When explicitly told what a customer dislikes, Oracle sometimes invents claims that contradict the product sheet to appeal to those preferences, incurring fabrication/contradiction penalties, whereas CH learns to emphasize valued attributes and omit the rest.
- **Training-based adaptation stalls on trajectory collection**: Preliminary SFT and GRPO trials (Appendix D.5) show that 14B and 32B models rarely produce successful trajectories under sparse outcome rewards even with strong harnesses, starving success-filtered SFT of positive examples and leaving GRPO groups with zero reward contrast.

## Highlights & Insights
- **Orthogonal Hidden vs. Fully Specified slicing cleanly isolates gains from regressions**: Most agent benchmarks track only target-task improvements and miss memory-induced regressions; measuring document-sufficient controls inside the same stream immediately exposes double-digit collateral drops in harnesses like CH.
- **Counterfactual rule attribution turns a single leaderboard score into actionable diagnostics**: By attributing individual serving tickets to atomic hidden rules and aligning trajectories at activation and first success, the paper cleanly separates "fails to discover" (SkillOpt) from "fails to consolidate" (RAG).
- **Actionable engineering takeaway—exploration must be built into the harness**: Because behavioral diversity varies by more than 2× across harnesses but very little across frontier models, scaling base models alone is insufficient; future continual-learning harnesses need explicit post-failure hypothesis diversification and controlled exploration.

## Limitations & Future Work
- **Unaligned runtime and compute budgets across harnesses**: As candidly noted in Appendix B.2, Prime runs a sandboxed code interpreter with multi-call turns, SkillOpt leverages window boundaries for epoch scheduling and ~0.85 validation replays per served ticket, while RAG, Mem0, and CH share a single-call ReAct loop. Results therefore evaluate complete systems under native operating conditions rather than compute-matched algorithms.
- **Single-run variance and Pitch judge caveats**: Each cell reflects a single run without confidence intervals, Pitch L1 has only 6–8 effective attribute combinations per 24-item test window, and GLM-5.3 Flash serves as the fixed Pitch judge while also being one of the evaluated models.
- **Asymmetric reasoning-trace visibility across API providers**: GPT-5.6 Terra returns no chain of thought, Opus 5 returns a summary, and Fireworks endpoints expose full reasoning traces, introducing provider-level differences for trajectory-reflecting harnesses.
- **Promising future directions**: Designing conflict-aware memory revision and explicit forgetting for non-monotonic policy shifts; pairing controlled harness-level exploration with cheaper state distillation to cut the 4–101× serving cost; and bootstrapping informative trajectories for online RL/SFT on smaller open-weight models.

## Related Work & Insights
- **vs τ-bench / SWE-bench**: Classic interactive agent benchmarks verify tool execution and terminal states under fixed, disclosed policies. ServeLearnBench adopts τ-bench-style deterministic database verification but hides the active policy and evolves it over time, shifting the test from static execution to online induction and revision.
- **vs StreamBench / LLF-Bench**: Earlier streaming benchmarks introduced sequential feedback, but LLF-Bench supplies rich natural-language critiques and StreamBench focuses largely on static distributions. ServeLearnBench restricts feedback to scalar outcomes and introduces multi-window non-monotonic reversals and re-entries.
- **vs AgentCL / CL-Bench / StateMemBench**: Contemporary continual-learning and dynamic-memory benchmarks also study evolving states, but ServeLearnBench stands out in scale (53 windows, 7,718 tasks), heterogeneous latent knowledge (categorical rules, numeric thresholds, latent preferences), matched Hidden/Fully Specified controls, and counterfactual exploration/consolidation diagnostics.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formalizes the EESD protocol and systematically co-diagnoses evolving hidden policies, exploration bottlenecks, and collateral regressions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 6 models × 5 harnesses (252 runs) with learning-speed, unlearning, exploration-correlation, and phase-level cost breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, rigorous formalization, and admirably transparent disclosure of harness asymmetries and protocol boundaries.
- Value: ⭐⭐⭐⭐⭐ Provides a high-signal, reproducible diagnostic testbed for self-improving agents and continual-learning harnesses.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)
- [\[ICLR 2027\] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling](metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] AgentTime: Can Agents Estimate and Control Their Own Runtime?](agenttime_can_agents_estimate_and_control_their_own_runtime.md)
- [\[ICLR 2027\] The Red Queen Gödel Machine: Co-Evolving Agents and Their Evaluators](the_red_queen_gödel_machine_co-evolving_agents_and_their_evaluators.md)

</div>

<!-- RELATED:END -->
