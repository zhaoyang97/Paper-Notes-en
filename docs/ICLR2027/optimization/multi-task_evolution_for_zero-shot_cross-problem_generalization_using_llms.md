---
title: >-
  [Paper Note] Multi-Task Evolution for Zero-Shot Cross-Problem Generalization using LLMs
description: >-
  [ICLR 2027][Optimization & Theory][Automated Heuristic Design] MECo uses transfer-gap-guided multi-task evolution and complementary set selection from source-only feedback to achieve strong zero-shot generalization across 32 VRP and FJSP variants.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Automated Heuristic Design
  - Multi-Task Evolution
  - Zero-Shot Generalization
  - Combinatorial Optimization
date: 2026-12-19
content_hash: 8e497c2dc9671b1a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/multi-task_evolution_for_zero-shot_cross-problem_generalization_using_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/multi-task_evolution_for_zero-shot_cross-problem_generalization_using_llms/) for clean math rendering, diagrams, and cross-venue search.

# Multi-Task Evolution for Zero-Shot Cross-Problem Generalization using LLMs

**Conference**: ICLR 2027  
**arXiv**: [2610.03316](https://arxiv.org/abs/2610.03316)  
**OpenReview**: [https://openreview.net/forum?id=LaiNhIg1kA](https://openreview.net/forum?id=LaiNhIg1kA)  
**Area**: Optimization & Theory  
**Keywords**: Combinatorial Optimization, Automated Heuristic Design, Multi-Task Evolution, Zero-Shot Cross-Problem Generalization, Large Language Models  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/multi-task_evolution_for_zero-shot_cross-problem_generalization_using_llms/](https://en.papernotes.org/ICLR2027/optimization/multi-task_evolution_for_zero-shot_cross-problem_generalization_using_llms/)  

## TL;DR
This paper introduces MECo, an LLM-driven multi-task evolutionary framework that relies solely on single-constraint source-task feedback—via transfer-gap-guided task pairing and complementary set selection—to outperform eight automated heuristic design baselines in zero-shot generalization across 32 VRP and FJSP problem variants.

## Background & Motivation
Combinatorial optimization problems (COPs) in logistics and manufacturing frequently evolve into new variants as operational requirements shift—for example, combining open routes, time windows, backhauls, or route-length limits in vehicle routing (VRP), or pairing release dates, assembly precedence, sequence-dependent setups, and transportation lags in flexible job-shop scheduling (FJSP). Large language model (LLM)-based automated heuristic design (AHD) has substantially lowered single-task engineering effort through population-based evolutionary search (EoH, FunSearch), reflective evolution (ReEvo), harmony-search refinement (HSEvo), and Monte Carlo tree search (MCTS-AHD). Yet these task-specific methods depend tightly on evaluation feedback from the target problem itself: every new constraint combination triggers another round of problem-specific search, causing total design cost to scale linearly with the number of variants.

Recent cross-task AHD approaches—such as MoH (co-evolving heuristics and optimizers), MTHS (jointly evolving general-purpose metaheuristics and task programs), and EMO-STA (sharing program archives before task-specific adaptation)—reuse knowledge across tasks, but still assume access to target evaluation data or an adaptation phase. In practice, operational constraints combine into large problem families where evaluation instances for unseen combinations may be unavailable or prohibitively expensive to search over one by one. This exposes the core tension: target problem definitions grow combinatorially without target-domain feedback, whereas existing LLM heuristic search struggles to generalize zero-shot once detached from target evaluation.

A motivating VRP control experiment in the paper shows that evolving two single-constraint source populations independently yields weaker heuristics on their combined problem than merging parent heuristics and evolving offspring jointly under both sources' feedback under the same proposal budget. Even without instances of the combined problem, explicitly constructing combined task specifications and guiding recombination with joint source feedback equips heuristics to handle multi-constraint interactions. **Core idea: propose MECo, a multi-task compositional evolution framework that starts from single-constraint source tasks, uses a population-level symmetric transfer gap to pair compatible parent tasks for progressive combined-task evolution, and greedily selects a compact complementary heuristic set frozen for zero-shot deployment on unseen target problems.**

## Method

### Overall Architecture
Within each problem family, MECo operates over a shared constructive decision interface (at each step, a heuristic ranks or selects among admissible actions filtered by task-specific feasibility masks) and decouples search into two levels: task-level search and program-level evolution. The inputs are single-constraint source tasks with fixed source datasets (e.g., the four single-constraint VRP tasks O, B, TW, and L), and the output is a frozen heuristic set $\mathcal{H}$ of size $K=4$ evaluated zero-shot without ever touching target-problem instances.

MECo first evolves an initial population for each single-constraint source task, then iteratively expands a directed acyclic task graph (DAG) of combined specifications. In the outer loop, symmetric transfer gaps select a compatible pair of existing populations whose attribute union defines a richer combined task. In the inner loop, the native champions of both parents seed local evolution driven by four cross-task prompt operators and Pareto-plus-behavior survival evaluated strictly on normalized source costs. Once the proposal budget is exhausted, MECo pools representatives across all explored populations, removes behavioral duplicates, and greedily selects a complementary set of four heuristics for zero-shot target evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Single-Constraint Source Tasks & Datasets<br/>Initialize source populations"] --> B["Symmetric Transfer-Gap Task Pairing<br/>Prefer unexplored unions, min G(A,B)"]
    B --> C["Four Cross-Task Prompt Evolution Operators<br/>c1 compose / c2 resolve / c3 explore / m1 mutate"]
    C --> D["Pareto & Behavior-Aware Population Survival<br/>Nondominated fronts + 32-state deduplication"]
    D -->|Budget remains: update DAG & merge populations| B
    D -->|Budget exhausted| E["Complementary Heuristic Set Selection<br/>Greedy minimization of J_comp over combinations"]
    E --> F["Frozen Heuristic Set H (K=4)<br/>Zero-shot evaluation on target variants"]
```

### Key Designs

**1. Symmetric Transfer-Gap Task Pairing: selecting compatible parent tasks via empirical transfer loss**

Randomly pairing task populations wastes limited LLM proposal budgets when parent heuristics rely on incompatible decision mechanisms. To quantify empirical compatibility across tasks, MECo first normalizes each heuristic's mean cost on source dataset $D_{T_j}$ by a fixed simple reference rule (such as nearest-feasible in VRP) to form a source score vector, and defines a heuristic's local quality $J_C(h)$ on a combined task $T_C$ as the average normalized cost over its constituent sources.

For any eligible pair of populations $\mathcal{P}_A, \mathcal{P}_B$ where each parent contributes at least one attribute absent from the other ($A \subsetneq C$ and $B \subsetneq C$ for $C = A \cup B$), MECo evaluates $\mathcal{P}_A$ directly on the sources of $T_B$ to obtain the transferred mean score $s(A \to B)$ and compares it against $\mathcal{P}_B$'s native mean score $s(B \to B)$. The directional relative deterioration and symmetric transfer gap are defined as:

$$g(A \to B) = \max\left\{0,\ \frac{s(A \to B) - s(B \to B)}{\max\{|s(B \to B)|, \epsilon\}}\right\}, \qquad G(A, B) = \frac{g(A \to B) + g(B \to A)}{2}$$

Directions with no performance degradation contribute zero. Outer task selection first prioritizes pairs leading to unexplored attribute unions to ensure broad task coverage, and breaks ties by choosing the smallest $G(A, B)$. Each completed parent pair is retired while both parent tasks remain eligible for other pairings; if multiple paths reach the same union $C$, their retained populations are merged. Unlike static text embeddings, this population-level metric dynamically updates as heuristics improve.

**2. Four Cross-Task Prompt Evolution Operators: covering mechanism composition, conflict resolution, and exploration**

Standard single-task AHD operators optimize a scalar objective and often produce naive rule concatenations or unresolved trade-offs when fusing heuristics from different constraints. Once a parent pair is chosen, MECo seeds the combined task $T_C$ with both parents' native champions, providing the LLM with parent programs, their task descriptions, source score vectors, and the combined-task specification, then applies four specialized prompt operators.

Mechanism composition ($\mathrm{c}_1$) samples two distinct parents weighted toward lower local cost $J_C$ and combines compatible decision rules. Conflict-resolving crossover ($\mathrm{c}_2$) also draws quality-weighted parents, but instructs the LLM to reconcile competing rules via conditional or hierarchical logic (such as balancing open-route end-node choices against tight time windows). Exploratory crossover ($\mathrm{c}_3$) picks the parent pair with the largest mean $L_1$ score discrepancy across constituent sources to propose a distinct decision principle for an under-covered source dimension. Transfer-oriented mutation ($\mathrm{m}_1$) preserves a strong local parent's backbone while revising a decision mechanism using its source feedback. Together, these four operators address compatible reuse, constraint conflict, and escape from homogeneous local optima.

**3. Pareto & Behavior-Aware Population Survival: balancing multi-source trade-offs and behavioral diversity**

Although a combined task lacks native training instances, its constituent sources induce a multi-objective evaluation space. Truncating the local population solely by scalar mean $J_C$ allows programs biased toward an easier source to crowd out balanced trade-offs; moreover, LLMs frequently generate syntactically distinct programs that take identical constructive actions.

MECo therefore applies a two-stage survival rule during both local evolution and same-specification population merging. First, candidates are ranked by nondominated fronts on their constituent source scores, using crowding distance within each front (NSGA-II style) to preserve sparse trade-off regions. Second, each heuristic is evaluated on a fixed set of construction states collected from reference trajectories (32 states per source) to record its action vector, and pairwise behavioral distance is measured as the action disagreement rate. Scanning candidates in quality order, any program within distance $\delta = 0.02$ of an existing representative is grouped as a repeated behavior; distinct representatives take priority over duplicates when filling the population cap ($N = 10$), maximizing genuine decision diversity.

**4. Complementary Heuristic Set Selection: freezing a zero-shot portfolio from source scores alone**

A single heuristic rarely excels across every unseen constraint combination, while selecting the top-$K$ programs by average source cost often yields redundant members. After evolution, MECo pools candidates from all explored task populations (both single-attribute roots and combined tasks), completes their full source score vectors, and retains the lowest-cost representative per behavioral group to form the eligible pool $\mathcal{E}$.

To align selection directly with cross-problem generalization, MECo defines a complementary coverage objective over all multi-attribute combinations $\mathcal{C}_{\geq 2} = \{C \subseteq \mathcal{C} \mid |C| \geq 2\}$:

$$J_{\mathrm{comp}}(\mathcal{H}) = \frac{1}{|\mathcal{C}_{\geq 2}|}\sum_{C \in \mathcal{C}_{\geq 2}} \min_{h \in \mathcal{H}} J_C(h)$$

Selection starts with the candidate achieving the lowest mean normalized source cost, then greedily adds the program giving the largest marginal reduction in $J_{\mathrm{comp}}(\mathcal{H})$ until $|\mathcal{H}| = K = 4$. The resulting set is frozen before target testing, encouraging members to specialize across distinct multi-constraint regimes using only source feedback.

### A Worked Example
In the VRP family, the four source tasks are open routes (O), backhauls (B), time windows (TW), and route-length limits (L), under a total budget of $Q = 2{,}000$ proposals. MECo first allocates 100 proposals to each source (400 total) on 10 training instances of size 50 to form four root populations of up to 10 programs each. It then executes 16 expansion rounds (100 proposals each, 1,600 total): initially prioritizing unexplored pairwise unions, it computes symmetric transfer gaps $G(A, B)$ across the 6 source pairs, picks the lowest-gap pair (e.g., O and TW), seeds O+TW with their native champions, evolves offspring via $\mathrm{c}_1/\mathrm{c}_2/\mathrm{c}_3/\mathrm{m}_1$, and retains 10 programs via two-objective nondominated sorting plus 32-state behavioral deduplication.

Once pairwise populations exist, the DAG allows pairing O+TW with L to expand the three-attribute task O+TW+L, and eventually the four-attribute task O+B+L+TW; if O+TW+L is later reached again via O+L and TW, both populations are pooled and pruned back to 10 members. After all 2,000 proposals are spent, MECo deduplicates representatives across all explored populations and greedily selects 4 complementary programs over the 11 multi-attribute combinations (6 depth-2, 4 depth-3, 1 depth-4), freezing them for zero-shot `Best4` evaluation across all 16 variants (4 ID + 12 OOD, 1,000 size-100 test instances each).

## Key Experimental Results

### Main Results
Experiments cover 16 VRP variants (total distance $\downarrow$) and 16 FJSP variants (makespan $\downarrow$). All AHD baselines use `GPT-4o-mini` with a matched budget of 2,000 new proposals per family and output 4 frozen heuristics; scores report mean $\pm$ sample SD of `Best4` over 3 independent searches (`Rank` and `Gap (%)` average per-variant rank and percentage excess over the best observed method mean across all 16 variants).

| Method | VRP All (#16) $\downarrow$ | VRP ID (#4) $\downarrow$ | VRP OOD (#12) $\downarrow$ | VRP Rank / Gap (%) | FJSP All (#16) $\downarrow$ | FJSP ID (#4) $\downarrow$ | FJSP OOD (#12) $\downarrow$ | FJSP Rank / Gap (%) |
|---|---|---|---|---|---|---|---|---|
| Nearest-feasible / ECT | 23.53 | 23.04 | 23.69 | 7.66 / 7.74 | 1486.8 | 1301.4 | 1548.6 | 8.44 / 5.88 |
| Savings-priority / MWKR-ECT | 24.51 | 22.48 | 25.19 | 7.75 / 14.64 | 1751.7 | 1436.3 | 1856.9 | 11.00 / 23.64 |
| EoH | 23.16 $\pm$ 0.80 | 22.14 $\pm$ 0.08 | 23.49 $\pm$ 1.04 | 7.12 / 7.52 | 1466.8 $\pm$ 33.5 | 1247.0 $\pm$ 37.6 | 1540.1 $\pm$ 32.2 | 7.50 / 4.00 |
| ReEvo | 23.20 $\pm$ 0.55 | 22.41 $\pm$ 0.46 | 23.46 $\pm$ 0.60 | 8.78 / 7.58 | 1446.0 $\pm$ 29.7 | 1229.2 $\pm$ 12.0 | 1518.2 $\pm$ 35.8 | 5.25 / 2.54 |
| MCTS-AHD | 22.54 $\pm$ 0.17 | 22.10 $\pm$ 0.05 | 22.69 $\pm$ 0.21 | 5.81 / 4.76 | 1456.8 $\pm$ 47.4 | 1239.7 $\pm$ 47.9 | 1529.2 $\pm$ 48.1 | 6.56 / 3.35 |
| EoH-S | 22.75 $\pm$ 0.10 | 22.18 $\pm$ 0.12 | 22.94 $\pm$ 0.12 | 6.94 / 5.64 | 1460.2 $\pm$ 45.7 | 1241.7 $\pm$ 45.3 | 1533.1 $\pm$ 47.3 | 6.91 / 3.58 |
| MEoH | 22.94 $\pm$ 0.03 | 22.53 $\pm$ 0.19 | 23.08 $\pm$ 0.08 | 6.22 / 5.83 | 1453.0 $\pm$ 36.7 | 1237.2 $\pm$ 26.2 | 1525.0 $\pm$ 42.1 | 6.00 / 3.06 |
| HSEvo | 22.47 $\pm$ 0.27 | 22.12 $\pm$ 0.11 | 22.58 $\pm$ 0.33 | 3.97 / 4.34 | 1443.3 $\pm$ 23.3 | 1225.2 $\pm$ 5.1 | 1516.0 $\pm$ 29.5 | 4.81 / 2.32 |
| EMO-STA | 23.01 $\pm$ 0.50 | 22.46 $\pm$ 0.68 | 23.20 $\pm$ 0.45 | 5.28 / 5.02 | 1447.6 $\pm$ 32.4 | 1255.7 $\pm$ 38.2 | 1511.5 $\pm$ 31.1 | 5.81 / 2.93 |
| MoH | 22.39 $\pm$ 0.62 | 21.88 $\pm$ 0.80 | 22.55 $\pm$ 0.57 | 4.16 / 2.82 | 1421.4 $\pm$ 12.2 | 1223.5 $\pm$ 13.0 | 1487.3 $\pm$ 11.9 | 2.59 / 0.95 |
| **MECo (Ours)** | **21.98 $\pm$ 0.50** | **21.60 $\pm$ 0.70** | **22.11 $\pm$ 0.43** | **2.31 / 1.40** | **1408.7 $\pm$ 1.1** | **1211.3 $\pm$ 3.5** | **1474.4 $\pm$ 1.1** | **1.12 / 0.02** |

### Ablation Study
The table below summarizes component ablations (replacing transfer-gap pairing with uniform random pairing or omitting each operator) and framework-integration results when plugging EoH, ReEvo, and HSEvo into MECo's task-search wrapper:

| Config | VRP All (#16) $\downarrow$ | VRP OOD (#12) $\downarrow$ | FJSP All (#16) $\downarrow$ | FJSP OOD (#12) $\downarrow$ | Note |
|---|---|---|---|---|---|
| **MECo (full model)** | **21.98 $\pm$ 0.50** | **22.11 $\pm$ 0.43** | **1408.7 $\pm$ 1.1** | **1474.4 $\pm$ 1.1** | Full pipeline, best in both families |
| w/o transfer gap | 22.35 $\pm$ 0.05 | 22.41 $\pm$ 0.05 | 1410.2 $\pm$ 7.8 | 1475.3 $\pm$ 6.6 | Random pairing; large VRP drop and higher FJSP variance |
| w/o $\mathrm{c}_1$ | 22.28 $\pm$ 0.16 | 22.34 $\pm$ 0.17 | 1418.4 $\pm$ 11.3 | 1482.3 $\pm$ 10.7 | Without mechanism composition |
| w/o $\mathrm{c}_2$ | 22.19 $\pm$ 0.09 | 22.34 $\pm$ 0.06 | 1411.9 $\pm$ 8.7 | 1477.0 $\pm$ 7.3 | Without conflict-resolving crossover |
| w/o $\mathrm{c}_3$ | 22.32 $\pm$ 0.11 | 22.46 $\pm$ 0.16 | 1424.0 $\pm$ 24.7 | 1490.7 $\pm$ 26.7 | Without exploratory crossover; worst FJSP drop & variance |
| w/o $\mathrm{m}_1$ | 22.37 $\pm$ 0.09 | 22.47 $\pm$ 0.10 | 1411.4 $\pm$ 4.9 | 1476.8 $\pm$ 5.2 | Without transfer-oriented mutation; worst VRP drop |
| EoH → **EoH-MECo** | 23.16 → **21.99** | 23.49 → **22.10** | 1466.8 → **1432.0** | 1540.1 → **1505.7** | >5% VRP OOD and >2% FJSP OOD reduction |
| ReEvo → **ReEvo-MECo** | 23.20 → **22.86** | 23.46 → **23.43** | 1446.0 → **1415.9** | 1518.2 → **1485.4** | Consistent ID/OOD gains on both families |
| HSEvo → **HSEvo-MECo** | 22.47 → **22.14** | 22.58 → **22.24** | 1443.3 → **1418.1** | 1516.0 → **1484.6** | Consistent ID/OOD gains on both families |

### Key Findings
- **Strong cross-problem generalization and low variance**: MECo achieves the lowest mean cost across All, ID, and OOD splits in both families. On FJSP, it reaches an average rank of 1.12 and a 0.02% mean relative gap while cutting OOD standard deviation from 11.9 (MoH) to 1.1. Across 10 independent FJSP runs, EoH-MECo and ReEvo-MECo achieve statistically significant ID and OOD gains under Holm-corrected exact permutation tests ($p \le 0.01146$).
- **Domain-specific component sensitivity**: On VRP, removing transfer-oriented mutation $\mathrm{m}_1$ (OOD 22.11 → 22.47) or transfer-gap guidance (→ 22.41) hurts most; on FJSP, removing exploratory crossover $\mathrm{c}_3$ causes the largest degradation (OOD 1474.4 → 1490.7, SD jumping to 26.7), showing that routing and scheduling benefit differently from local refinement versus diversity-seeking recombination.
- **Engine-agnostic gains and generator sensitivity**: Wrapping EoH, ReEvo, and HSEvo inside MECo improves both ID and OOD performance across both families. Swapping the generator model to `gemini-3.1-flash-lite` further lowers VRP OOD to 21.84 and FJSP OOD to 1435.8, while `gpt-4o-mini` and `gpt-5.4-nano` exhibit opposite domain preferences (the former stronger on VRP, the latter stronger on FJSP).
- **Scale extrapolation, target adaptation, and heterogeneous search**: On 1,000-customer VRP instances, frozen MECo heuristics achieve 106.60 mean distance (OOD 112.55) versus 137.05 (OOD 146.29) for MTNCO 8aug. When allowed to adapt on OB and BLTW, MECo attains the best average rank (2.00) using half the extra proposal budget of task-specific baselines (500 shared vs. 500+500). In joint search across heterogeneous TSP, VRP, and FJSP tasks, MECo beats EMO-STA and MoH on TSP and VRP at both sizes 50 and 100.

## Highlights & Insights
- **Bypassing missing target data with combined specifications plus source-feedback proxies**: Rather than synthesizing target instances, MECo prompts the LLM to write code for unseen constraint unions while grounding selection in real constituent-source evaluations and Pareto survival. This pairs LLM semantic compositionality with exact source-domain verification.
- **Empirical population transfer gap over static similarity**: Because program transferability depends on whether decision rules compose cleanly, measuring symmetric relative cost degradation $G(A, B)$ directly across populations—and updating it as populations evolve—aligns task pairing with actual transfer utility at minimal overhead.
- **Behavioral fingerprinting plus combinatorial coverage selection**: Comparing actions on 32 fixed construction states filters out syntactically different but behaviorally identical LLM programs, while greedy minimization of $J_{\mathrm{comp}}$ over $\mathcal{C}_{\geq 2}$ lets just 4 frozen programs cover 16 variants. This "behavioral deduplication + combinatorial portfolio selection" recipe transfers naturally to algorithm configuration and multi-task prompt portfolios.

## Limitations & Future Work
- **`Best4` evaluation assumes post-hoc member selection**: Reporting the best whole-dataset mean among the four frozen heuristics leaves open how a deployed system picks which member to run on a new target without a small validation pass or an online instance-level selector.
- **Reliance on a shared constructive interface and compositional attributes**: Cross-task evolution assumes a common state-action interface and feasibility masks within a problem family; extending MECo to non-constructive solvers (e.g., local search or branch-and-bound) or loosely aligned heterogeneous tasks (where MoH still leads on FJSP in the 3-task experiment) remains open.
- **Token and runtime overhead versus lightweight baselines**: One MECo run consumes 4.68M (VRP) to 5.68M (FJSP) tokens and 1.79–2.26 hours of training time—far below MCTS-AHD and EMO-STA, but higher than EoH and MoH. Adaptive per-expansion budget allocation and learned online selectors are natural next steps.

## Related Work & Insights
- **vs Task-specific AHD (EoH / ReEvo / HSEvo / MCTS-AHD)**: Prior methods innovate on single-task search operators (reflection, harmony search, tree search) but restart from scratch per problem; MECo sits above them as a task-orchestration layer that outperforms them standalone and consistently boosts them when used as local engines.
- **vs Cross-task AHD (MoH / EMO-STA / MTHS)**: MoH co-evolves optimizers and heuristics while EMO-STA uses shared islands plus source adaptation, but neither builds an explicit combined-task DAG or selects portfolios for combinatorial coverage. MECo surpasses both under matched budgets on VRP and FJSP, though MoH's edge on FJSP in the heterogeneous 3-task setting suggests combining task-composition evolution with meta-optimizer learning.
- **vs Neural multi-task combinatorial solvers (MTNCO / URS)**: Neural solvers require GPU training and degrade sharply when extrapolating to 1,000-customer VRP instances; MECo's explicit Python heuristics preserve interpretability and scale far more cleanly to large instances.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly integrates multi-task DAG evolution, empirical population transfer gaps, and combinatorial portfolio selection to tackle zero-shot cross-problem AHD.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 32 VRP/FJSP variants, 8 AHD baselines, 3 framework hybrids, 10-run permutation tests, ablations, multiple LLMs, 1,000-customer scaling, and heterogeneous 3-task search.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formalization, clear motivation, and thorough, transparent appendices including statistical protocols and resource accounting.
- Value: ⭐⭐⭐⭐☆ Delivers both a strong zero-shot heuristic-design framework for compositional COPs and a plug-and-play orchestration wrapper for existing AHD engines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Conformal Prediction for Zero-Shot Models](../../CVPR2025/optimization/conformal_prediction_for_zero-shot_models.md)
- [\[ICLR 2027\] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design](search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri.md)
- [\[ICLR 2027\] Multi-Objective Generative Optimization via Expected Hypervolume Fine-Tuning](multi-objective_generative_optimization_via_expected_hypervolume_fine-tuning.md)
- [\[ICLR 2026\] AutoEP: LLMs-Driven Automation of Hyperparameter Evolution for Metaheuristic Algorithms](../../ICLR2026/optimization/autoep_llms-driven_automation_of_hyperparameter_evolution_for_metaheuristic_algo.md)
- [\[NeurIPS 2025\] Verbalized Algorithms: Zero-shot Classical Algorithmic Reasoning for Correctness and Runtime Guarantees](../../NeurIPS2025/optimization/verbalized_algorithms.md)

</div>

<!-- RELATED:END -->
