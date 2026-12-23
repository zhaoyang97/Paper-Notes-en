---
title: >-
  [Paper Note] MemAudit: An Exact Package-Oracle Evaluation Protocol for Budgeted Long-Term LLM Memory Writing
description: >-
  [NeurIPS 2026][LLM (Other)][Memory Evaluation] Formalizes budgeted long-term memory writing as a package-oracle submodular optimization problem with a certified denominator, decoupling write-time semantic compression from downstream retrieval and reader reasoning.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Long-Term Memory
  - Memory Evaluation
  - Submodular Optimization
date: 2026-10-30
content_hash: a117adbd4c482611
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/memaudit_an_exact_package_oracle_evaluation_protocol_for_budgeted_long_term/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/memaudit_an_exact_package_oracle_evaluation_protocol_for_budgeted_long_term/) for clean math rendering, diagrams, and cross-venue search.

# MemAudit: An Exact Package-Oracle Evaluation Protocol for Budgeted Long-Term LLM Memory Writing

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02199](https://arxiv.org/abs/2605.02199)  
**Code**: [https://github.com/purdue-memaudit/memaudit](https://github.com/purdue-memaudit/memaudit)  
**Area**: LLM (Other)  
**Keywords**: long-term memory, memory evaluation, package oracle, submodular coverage, storage budget optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/memaudit_an_exact_package_oracle_evaluation_protocol_for_budgeted_long_term/](https://en.papernotes.org/NeurIPS2026/llm_nlp/memaudit_an_exact_package_oracle_evaluation_protocol_for_budgeted_long_term/)  

## TL;DR

MemAudit formalizes budgeted long-term memory writing as an exact finite submodular coverage problem across the intersection of a knapsack constraint and a partition matroid; by certifying package optima via branch-and-bound and MILP, it decouples write-time semantic compression from downstream retrieval and reader reasoning.

## Background & Motivation

Persistent memory is essential for long-term LLM agents navigating multi-session interactions, tool executions, code editing, and document analysis. Because infinite retention is prohibited by context window boundaries, agents must compile continuous experience streams into persistent storage before future query distributions are known. However, existing benchmarks—such as LongMemEval, LoCoMo, and MemSim—almost exclusively evaluate memory systems via end-to-end question-answering accuracy. This paradigm entangles memory writing with downstream vector retrieval, prompt formatting, and reader reasoning.

This entanglement creates a severe attribution blind spot in agent engineering: when an agent fails on a long-horizon question, it is impossible to determine whether the write layer dropped the critical fact, retained an obsolete or conflicting representation, the retriever failed to recall the stored entry, or the reader hallucinated despite seeing valid evidence. Crucially, when subjected to strict storage budgets, heuristic admission rules (such as recency-first or local density sorting) frequently suffer from premature budget exhaustion or excessive low-utility redundancy.

To resolve this limitation, MemAudit formalizes long-term memory writing as a budgeted semantic compression problem over a finite candidate set with certified package optima, freezing the experience stream, representation choices, storage costs, and query evidence requirements. **Core idea: frame budgeted memory writing as a finite package optimization problem under knapsack and partition matroid constraints with a concave-over-modular submodular objective, certify exact package optima (OPT) via branch-and-bound and MILP, and introduce a union denominator to isolate representation quality, validity-state preservation, and budget-aware selection effects.**

## Method

### Overall Architecture

MemAudit pre-evaluates persistent memory stores prior to retrieval and reader invocation. Given an experience stream $\mathcal{E} = (e_1, \dots, e_T)$, each experience $e_i$ can instantiate multiple candidate representations (raw span, atomic fact, entity summary, temporal graph edge, tombstone, or compound update). A frozen package defines the non-discard candidate universe $\mathcal{U}$, storage costs $c$, semantic evidence units $\mathcal{R}$, coverage matrix $A$, evidence weights $w$, and storage budget $B$.

The write-time selection is structured as a constrained combinatorial optimization problem over the intersection of a knapsack constraint and a partition matroid. The objective $F(X)$ employs a concave-over-modular submodular surrogate. For small packages, certified optima $\mathrm{OPT}_{\mathcal{P}}(B)$ are calculated using branch-and-bound verified independently against a MILP certificate. For external systems with proprietary formats, MemAudit computes a union ratio $\rho_{\mathrm{union}}(Y)$ alongside an analysis-only upper-pruned bound.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    E["Experience stream<br/>E = (e1, ..., eT)"] --> A["Candidate generation<br/>raw/fact/summary/tombstone/compound"]
    A --> B["Package constraints & utility<br/>knapsack + partition matroid + submodular"]
    B --> C["Certified package optimization<br/>branch-and-bound + MILP certified OPT"]
    B --> D["External system diagnosis<br/>union package + upper-pruned bound"]
    C --> O["Package-oracle ratio<br/>ρ = F(X) / OPT"]
    D --> O
```

### Key Designs

**1. Virtual Ground Set and Dual Feasibility Constraints: Explicit Representation Trade-offs**

Instead of treating memory stores as homogeneous text lists, MemAudit structures candidate choices for experience $i$ into a group $G_i$, forming the virtual ground set $\mathcal{U} = \{(i, j): i \in [T], j \in J_i \setminus \{\mathrm{discard}\}\}$. Each candidate $u = (i, j)$ incurs a storage cost $c_u$ (word-equivalent length by default, with byte-overhead rules analyzed in sensitivity checks). The feasible write domain $\mathcal{F}_B$ is:

$$\mathcal{F}_B = \left\{ X \subseteq \mathcal{U} : \sum_{u \in X} c_u \leq B, \quad |X \cap G_i| \leq 1 \quad \forall i \right\}$$

This formalization enforces the intersection of a knapsack constraint with a partition matroid. The condition $|X \cap G_i| \leq 1$ mandates that each experience retains at most one representation form (or is discarded), preventing solvers from trivially inflating coverage by retaining overlapping raw, summary, and atomic variants of the same event.

**2. Concave-over-Modular Semantic Coverage: Encoding Validity State as Monotone Utility**

To assess memory store utility without reader execution, MemAudit establishes a set of semantic evidence units $\mathcal{R} = \{r_1, \dots, r_M\}$ required by future queries, with non-negative importance weights $w_r$. Candidate $u$ covers unit $r$ by $a_{ur} \in [0, 1]$. Store utility is modeled via a concave-over-modular formulation:

$$F(X) = \sum_{r \in \mathcal{R}} w_r \, h_r \left( \sum_{u \in X} a_{ur} \right)$$

where $h_r(z) = \min(1, z)$ enforces diminishing marginal returns. Theorem 1 establishes that $F(X)$ is normalized, monotone non-decreasing, and submodular on $2^{\mathcal{U}}$. Crucially, to handle temporal updates and obsolete knowledge without violating monotonicity, invalidation, supersession, deletion, and abstention conditions are modeled as positive validity-state evidence units. For example, a tombstone candidate generates utility by covering the evidence unit indicating that an older preference has been superseded, seamlessly unifying validity tracking with monotone submodular optimization.

**3. Certified Solvers and Grouped Value-Threshold Baseline: Preventing Local Traps**

To guarantee an unimpeachable denominator, MemAudit avoids heuristic approximations for OPT. A dedicated branch-and-bound solver branches over experience groups, pruning subtrees using optimistic fractional upper bounds derived from marginal coverage. A companion MILP formulation across 1,200 audit instances verified 100% exact objective agreement with zero discrepancy.

Furthermore, Proposition 4 proves that pure density-based greedy selection (sorting by marginal gain over cost) can achieve an arbitrarily small fraction of OPT under mutual exclusion constraints. To supply a calibrated reference, MemAudit introduces Grouped Value-Threshold (GVT): upon arrival of an experience, GVT identifies candidates whose marginal density exceeds a grid threshold $\lambda$, selecting the representation with the highest raw marginal gain. Theorem 5 confirms that GVT achieves a constant-factor theoretical guarantee under bounded costs, establishing a robust calibration baseline.

**4. Union Denominator and Upper-Pruned Decomposition: Diagnosing Selection vs. Extraction**

External memory frameworks (such as Mem0, Letta, and A-Mem) export proprietary memory formats outside candidate set $\mathcal{U}$. MemAudit accommodates them via a finite union package $\mathcal{P}^+(Y)$, appending exported memories $Y$, their empirical costs $c_y$, and adjudicated coverage rows $a_{yr}$:

$$\rho_{\mathrm{union}}(Y) = \frac{F_{\mathcal{P}^+(Y)}(Y)}{\mathrm{OPT}_{\mathcal{P}^+(Y)}(B)}$$

To differentiate between extraction and selection failures, MemAudit computes an analysis-only upper-pruned bound: the optimal budget-feasible subset among the exported entries $Y$. A significant divergence between $\rho_{\mathrm{union}}(Y_{\mathrm{selected}})$ and $\rho_{\mathrm{union}}(Y_{\mathrm{upper\text{-}pruned}})$ definitively localizes the engineering bottleneck to admission and eviction policies rather than raw extraction capability.

## Key Experimental Results

### Main Results

Evaluations were performed across controlled synthetic packages (MemAudit-Small, 500 random seeds) and natural conversation support slices (Natural-87 adjudicated subset). Baseline writers include package-oracle GVT, non-oracle Estimated-GVT, pure density greedy, recency-based raw storage, single-representation bounds (Fact-only, Summary-only), and No-tombstone OPT.

The table below summarizes performance ratios relative to certified OPT across storage budgets $B$ on MemAudit-Small:

| Method / Strategy | B = 2 | B = 4 | B = 8 | B = 16 | Notes |
|---|---|---|---|---|---|
| **Certified OPT** | 1.000 | 1.000 | 1.000 | 1.000 | Ground-truth ceiling via B&B and MILP |
| **MemAudit-GVT (Oracle)** | 0.942 | 0.958 | 0.976 | 0.989 | Dynamic selection via marginal density threshold |
| **No-tombstone OPT** | 0.523 | 0.654 | 0.689 | 0.815 | Exact OPT excluding invalidation representations |
| **Fact-only OPT** | 0.441 | 0.582 | 0.615 | 0.730 | Restricted strictly to atomic facts |
| **Summary-only OPT** | 0.380 | 0.495 | 0.560 | 0.682 | Restricted strictly to entity summaries |
| **Density-only Greedy** | 0.264 | 0.312 | 0.361 | 0.518 | Vulnerable to cheap but uninformative candidates |
| **Recency Raw** | 0.185 | 0.240 | 0.310 | 0.445 | Retains recent raw turns, rapidly exhausting budget |

On the Natural-87 benchmark at budget $B=100$ word-equivalent storage, external memory systems were diagnosed using raw coverage $F(Y)$, package ratios, and union ratios:

| Diagnostic Configuration | Raw Utility F(Y) | Package Ratio | Union Ratio | Diagnostic Insights |
|---|---|---|---|---|
| **MemAudit-GVT (Oracle)** | 1.489 | 1.000 | 1.000 | Theoretical package ceiling |
| **Estimated-GVT (Non-oracle)** | 1.234 | 0.829 | 0.829 | Deployable baseline with estimated utilities |
| **Letta (Salience-pruned)** | 1.270 | 0.881 | 0.734 | Effective core + archival compaction |
| **Letta (Upper-pruned)** | 1.322 | 0.918 | 0.765 | Minimal gap between upper bound and pruned store |
| **Mem0 (Salience-pruned)** | 0.655 | 0.489 | 0.427 | Salience heuristic drops valuable memories |
| **Mem0 (Upper-pruned)** | 1.443 | 1.041 | 0.886 | High extraction ceiling; major selection bottleneck |
| **A-Mem (Metadata view)** | 0.282 | 0.218 | 0.180 | Viable only when compressed to metadata headers |
| **A-Mem (Full-store view)** | 0.000 | 0.000 | 0.000 | Full notes average 1,768 words, exceeding budget B=100 |

### Ablation Study

#### 1. Validity-State Stress Tests: Impact of Invalidation Candidates

Under the update-chain and temporal-interval stress distributions, the table evaluates the utility retention of No-tombstone OPT compared to Full OPT at budget $B=6$:

| Stress Distribution (B = 6) | Full OPT | No-tombstone OPT | Retention Ratio (No-tomb / Full) | Frontier Loss Analysis |
|---|---|---|---|---|
| **Base Distribution** | 2.450 | 1.982 | 0.809 | Minor degradation under sporadic updates |
| **Update-chain** | 3.120 | 1.601 | 0.513 | Severe 48.7% loss due to missing supersession markers |
| **Temporal-interval** | 2.890 | 2.023 | 0.700 | Inability to bound historical validity intervals |

#### 2. Annotation Reliability & Constraint Sensitivity Ablations

On Natural-87 across 1,975 coverage matrix cells, double-blind human annotations and multi-model audits were evaluated alongside structural relaxations ($k=2$) and alternative byte-overhead cost models:

| Dimension / Setting | Scope | Agreement / Metric | Value / Shift | Finding |
|---|---|---|---|---|
| **Human vs. Human Audit** | 1,975 cells | Raw agreement 91.8%, $\kappa = 0.831$ | — | High inter-annotator agreement on semantic atoms |
| **Human vs. Gemini Flash** | 1,813 cells | Raw agreement 93.4%, $\kappa = 0.863$ | MAD = 0.035 | Automated adjudication aligns closely with humans |
| **Sonnet 4.5 Audit** | Package pass | Raw agreement 84.5%, $\kappa = 0.649$ | Rank correlation $\rho = 1.000$ | Perfect ranking preservation across adjudicators |
| **Partition Relaxation (k=2)** | B = 30 / 60 / 100 | OPT change | +1.3% / +2.7% / +6.0% | Multi-representation relaxation has modest impact |
| **Byte-overhead Cost Rule** | B = 100 | System ranking | Stable ordering | Rankings are robust to serialization accounting rules |

### Key Findings

- **Validity-State Candidates Define the Pareto Frontier**: In update-heavy environments, omitting tombstone or compound-update representations cuts achievable package utility by nearly half (dropping to 0.513 on update-chains). This proves that memory degradation under knowledge drift stems primarily from candidate generation deficiencies rather than downstream retrieval bugs.
- **Pure Density Greedy Suffers from Catastrophic Suboptimality**: Selecting items purely by marginal value per cost unit causes solvers to be flooded by cheap, uninformative candidates, achieving only 0.264–0.361 of OPT at tight budgets ($B=2 \sim 8$).
- **Disentangling Systemic Engineering Bottlenecks**: MemAudit pinpoints divergent weaknesses in popular frameworks: Mem0 possesses rich extraction capabilities ($\rho_{\mathrm{union}} = 0.886$ under upper-pruning) but suffers from flawed budget-aware eviction ($\rho_{\mathrm{union}} = 0.427$). In contrast, A-Mem's verbose note architecture (averaging 1,768 words) cannot operate under small storage envelopes unless restructured into compact metadata views.

## Highlights & Insights

- **Rigorous Certified Benchmarking for Persistent Memory Writing**: First framework to isolate write-time memory compression from black-box downstream reader confounding, providing certified optimal baselines via branch-and-bound and MILP.
- **Union Denominator & Upper-Pruned Diagnostic Framework**: Enables rigorous, apples-to-apples evaluation of heterogeneous external memory formats, effectively separating extraction quality from budget-aware selection.
- **Monotone Submodular Formulation of Validity Drift**: Models supersession, invalidation, and abstention as positive evidence units, elegantly preserving submodularity while capturing knowledge staleness.

## Limitations & Future Work

- **Support Slices vs. Full-Haystack Contexts**: The Natural-87 suite relies on isolated conversation support slices; expanding to uncurated, noisy full-haystack streams remains ongoing work.
- **Dependence on Model Adjudication for Evidence Matrices**: Constructing coverage matrices for natural text depends on advanced LLMs (Gemini / Sonnet), which—while validated by human audits—can exhibit borderline entailment ambiguities.
- **Static Queries vs. Dynamic Agent Workloads**: MemAudit assumes a fixed query evidence distribution, whereas real-world agents experience non-stationary task demands requiring online adaptive budget allocations.

## Related Work & Insights

- **vs MemSim / MemDaily**: MemSim evaluates agents via simulated conversational QA accuracy; MemAudit evaluates the underlying physical memory store prior to retrieval and reader reasoning.
- **vs LongMemEval / LoCoMo**: Traditional long-context benchmarks conflate retrieval misses with generation hallucinations; MemAudit provides localized, auditable write-time attribution.
- **vs Submodular Context Selection (BumbleBee / Streaming Submodular)**: While classical submodular methods select context dynamically after queries are submitted, MemAudit addresses persistent offline stream compilation before future queries are revealed.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates memory writing as a package-oracle submodular optimization problem with certified denominators.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Combines synthetic budget sweeps, mathematical certification, human-audited natural slices, and open-source system exports.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly precise mathematical formulation, complete proofs, and clear conceptual taxonomy.
- Value: ⭐⭐⭐⭐⭐ Delivers an indispensable decoupled evaluation suite for engineering scalable agent memory architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents](../../ACL2025/llm_nlp/membench_towards_more_comprehensive_evaluation_on_the_memory_of_llm-based_agents.md)
- [\[NeurIPS 2026\] Language Model Memory and Memory Models for Language](https://en.papernotes.org/NeurIPS2026/llm_nlp/language_model_memory_and_memory_models_for_language/)
- [\[NeurIPS 2026\] MemReward: Graph-Based Experience Memory for LLM Reward Prediction with Limited Labels](https://en.papernotes.org/NeurIPS2026/llm_nlp/memreward_graph_based_experience_memory_for_llm_reward_prediction_with_limi/)
- [\[NeurIPS 2026\] Simulating Human Memory with Language Models](simulating_human_memory_with_language_models.md)
- [\[ACL 2025\] X-Turing: Towards an Enhanced and Efficient Turing Test for Long-Term Dialogue Agents](../../ACL2025/llm_nlp/xturing_enhanced_turing_test.md)

</div>

<!-- RELATED:END -->
