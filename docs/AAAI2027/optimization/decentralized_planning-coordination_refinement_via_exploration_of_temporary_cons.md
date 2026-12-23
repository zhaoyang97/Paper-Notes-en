---
title: >-
  [Paper Note] Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations
description: >-
  [AAAI 2027][Robotics & Embodied AI][Decentralized Coordination] Compass refines local plans using feasible coordination outcomes and reduces preference costs at comparable system costs in scheduling and pathfinding benchmarks.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Decentralized Coordination
  - Combinatorial Optimization
  - Hard Constraints
content_hash: 66a493c52f16bd9e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons/) for clean math rendering, diagrams, and cross-venue search.

# Decentralized Planning-Coordination Refinement via Exploration of Temporary Constraint Violations

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2612.11549](https://arxiv.org/abs/2612.11549)  
**Area**: Optimization  
**Keywords**: decentralized coordination, discrete combinatorial optimization, alternative refinement, hard constraints  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons/](https://en.papernotes.org/AAAI2027/optimization/decentralized_planning-coordination_refinement_via_exploration_of_temporary_cons/)  

## TL;DR

Compass allows penalized intermediate conflicts during decentralized selection, then uses the best feasible solution found to refine each agent's alternatives, reducing preference costs at comparable system costs on scheduling and pathfinding benchmarks.

## Background & Motivation

In flexible job shop scheduling, several jobs can prefer the same machine; in multi-agent pathfinding, individually valid routes can collide when combined. A local planner can produce several inexpensive or diverse alternatives, but the coordinator can only choose one per agent from those finite sets. If generation ignores how plans fit together, even a strong coordinator cannot select a combination that is missing from those sets.

Using an existing feasible solution to guide generation narrows this gap, but it can also trap the search near its starting point. When two changes must occur together, a hard feasibility filter may reject either change on its own. Generating more similar alternatives or running further coordination iterations does not directly remove that barrier.

**Core Idea**: Let the search pass through infeasible combinations, but use only fully checked feasible solutions as references for subsequent alternative construction.

## Method

### Overall Architecture

Compass takes local preferences, shared resource constraints, and a feasible joint solution from an existing solver. It starts with reference-guided alternative construction and explores combinations with penalized tree selection. Feasible-solution feedback expands the working alternative sets; when the budget expires, Compass returns only the best feasible joint plan found.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial feasible joint solution"] --> B["Reference-guided<br/>alternative construction"]
    B --> C["Penalized tree selection"]
    C -->|Scheduled refinement| D["Feasible-solution feedback"]
    D -->|Expand working sets| C
    C -->|Budget expires| E["Best feasible joint solution"]
```

This is a search loop at solve time, not a model training procedure. Each agent selects one local plan, encoded as a nonnegative resource-time occupancy vector. Summing these vectors gives joint occupancy $g$. Individual plans enforce local requirements such as operation precedence and map validity; the joint check handles machine overlaps, vertex conflicts, and opposite-direction edge swaps.

$$
J_\beta(x)=(1-\beta)\hat f_G(g)+\beta\bar f_L(x).
$$

Here $x$ is the joint selection, $\hat f_G$ is the system cost normalized by the initial reference cost with a positive floor on the denominator, and $\bar f_L$ is the mean preference cost of the selected plans, called discomfort in the paper. A larger $\beta$ gives more weight to discomfort. Updating the working reference does not change the normalization baseline within the run.

### Key Designs

**1. Reference-guided alternative construction: keep a fallback and find compatible alternatives**

Each agent retains its initial reference plan and generates a larger pool of individually valid raw candidates. Scheduling candidates change eligible machines or operation start times; discomfort is the fraction of operations not assigned to their preferred machine. Pathfinding candidates include detours and waits. Their discomfort averages clipped, normalized distances from the preferred corridor, counting consecutive repetitions of a cell only once. Waiting can therefore increase arrival cost without increasing spatial discomfort.

To screen a candidate, the method first holds other agents fixed and asks whether the unilateral replacement stays feasible and by how much it increases normalized system cost; a cost reduction is not treated as a loss. For each performance-loss budget it takes the compatible candidate with the lowest discomfort, removing duplicates. If the set is not full, bounded neighborhood search lets only agents that conflict with the candidate change their plans and tests whether compatible replacements exist. The initial set is capped at 64 alternatives and the neighborhood at 4 agents. Raw-pool discomfort strata are distinct from admission budgets on system performance loss (Algorithm 1, Eqs. (8)–(10), Appendix A).

**2. Penalized tree selection: do not automatically discard the first conflicting change**

In the bottom-up pass, each node uses the previous joint occupancy and proposed changes from its child subtrees to decide which changes to retain, then selects its own plan. It reports aggregate occupancy and discomfort to its parent. Approvals propagate top-down; unapproved branches retain their old choices. Because node placement changes the visible updates and the decision order, the method tries multiple agent-to-tree mappings within the time budget (Appendix B, Fig. B.1).

I-EPOS+ ranks search proposals by $J_\beta(x)+\lambda V(g)$, but replaces the best feasible solution only with a joint plan that passes the complete feasibility check and strictly lowers $J_\beta$. $V$ measures total excess occupancy: scheduling sums usage above capacity 1 in machine-time slots, while pathfinding also checks simultaneous occupancy summed across both directions of an undirected edge. The local comparison in Appendix B uses marginal violation because, with the branch decisions fixed, the baseline penalty from the other plans is constant across candidates.

**3. Feasible-solution feedback: turn coordination outcomes into new alternatives**

At the scheduled refinement point, the best feasible solution found at the current weight becomes the working reference. A small change to one selected plan, such as moving an operation start time or removing a pathfinding wait, is evaluated with all other plans held fixed. The new plan enters the working set and updates the working reference only if the resulting joint solution stays feasible and the combined cost does not increase. Unlike updates during tree selection, this step permits ties (Algorithm 2).

Tree selection then resumes. The base sets are not overwritten, so runs with different preference weights can begin from the same initial sets. Feasibility follows from the initial solution and the complete checks, not from making the penalty large enough; conflicting search proposals are never executable outputs (Appendix B, Proposition 1).

### A Worked Example

In the scheduling example in Fig. 1, two jobs start on machines M1 and M2 respectively, with a makespan of 3 and neither on its preferred machine. When Job 1 moves to M2, the jobs temporarily overlap. That proposal can stay in the search but cannot be returned as a schedule.

When Job 2 moves to M1, the overlap disappears and both jobs get their preferred machines, still at a makespan of 3. Refinement then moves Job 1 earlier, reducing the makespan to 2. This illustrates the mechanism rather than a benchmark average.

## Key Experimental Results

### Main Results

Flexible job shop scheduling (FJSP) uses 200 instances per size; multi-agent pathfinding (MAPF) uses 1,000 per size on $21\times21$ mazes. The authors generate preferences and match instances and preferences within each comparison. The default 8-second coordination budget includes one 0.5-second refinement round at its midpoint. Reference solving and initial alternative construction are timed separately.

| Benchmark | Reference solver | Mean discomfort reduction vs. reference | End-to-end baseline | Reduction vs. end-to-end baseline |
|---|---|---:|---|---:|
| FJSP: 20 jobs, 5 machines | OR-Tools CP-SAT | 11.4% | DANIEL | 14.6% |
| FJSP: 40 jobs, 10 machines | OR-Tools CP-SAT | 2.4% | DANIEL | 1.6% |
| MAPF: 16 robots | LaGAT | 32.5% | LaCAM3 | At least 69.2% |
| MAPF: 32 robots | LaGAT | 15.5% | LaCAM3 | At least 18.2% |

These reductions come from linear interpolation between adjacent Compass points at comparable system costs, as reported in the text accompanying Fig. 2; they are not raw observations at a common $\beta$. The baselines do not optimize preferences. The system cost is the completion time of the last job in FJSP and the sum of arrival times in MAPF.

### Ablation Study

With the base alternatives fixed and refinement disabled, 8-second I-EPOS+ at preference weight 0.5 matched the 120-second OR-Tools selector's mean combined cost to the reported precision in all four primary settings.

| Benchmark | I-EPOS (8 seconds) | I-EPOS+ (8 seconds) | OR-Tools selector (120 seconds) |
|---|---:|---:|---:|
| FJSP: 20 jobs | 0.748 | 0.738 | 0.738 |
| FJSP: 40 jobs | 0.758 | 0.737 | 0.737 |
| MAPF: 16 robots | 0.588 | 0.585 | 0.585 |
| MAPF: 32 robots | 0.600 | 0.592 | 0.592 |

The metric is $J_\beta$ (lower is better; Table C.1). Here OR-Tools is a fixed-set selector minimizing the combined cost, not the initial reference solver used in the main comparison. Agreement to the reported precision does not establish per-instance equality or global optimality.

### Key Findings

- The fixed-set experiment reports an improvement rate of 89.38% for I-EPOS+ and 8.5% for I-EPOS. The denominator is the number of feasible outputs, and the numerator is the number of those outputs strictly better than the reference on the combined cost (Fig. 3, Appendix C).
- Within the same 8 seconds, allocating time to 2–3 refinement rounds reduced the combined cost by 3.18% compared with spending all the time on tree mappings. With temporary violations disabled, the main text reports no benefit from additional refinement rounds (Fig. 4).
- In the two larger primary settings, No-Search had an improvement rate of 0 in both, versus 0.97 and 0.99 for the full method (Table 1). The main text also claims the full method yields larger sets and lower mean discomfort than No-Ref, but the relevant Table 1 columns do not support either claim. That sentence is not used to assess alternative quality here.

## Highlights & Insights

- Separating search proposals from the best feasible solution is clearer than using one score for both exploration and delivery: the penalty steers the search, and the feasibility checker determines which states can be returned.
- Alternative construction uses jointly executable plans as context rather than aiming for individual optimality. Removing neighborhood search in Table 1 shows that keeping a feasible solution and finding a better one are distinct capabilities in these tests.
- Base alternatives are reusable, while working alternatives depend on the weight. This suits repeated cost–preference queries on the same fixed instance, but coordination time alone is not the first-query cost.

## Limitations & Future Work

- The experiments use fixed instances and synthetic preferences. They do not establish effectiveness under changing preferences or constraints, nor test sensitivity to the quality of the initial feasible solution. Future comparisons could stratify by reference cost and introduce controlled changes to available resources.
- Decentralization applies to subsequent coordination, not necessarily to initial reference solving. In the largest city setting in Table C.2, alternative construction takes 896.4 seconds. Reuse can amortize this cost on large maps but does not remove the initial delay.
- The cache includes Appendices A–C, but some chart text is corrupted in extraction. Table A.2 gives both five iterations per mapping and seven by default in the same entry, while Appendix B gives five. The improvement percentages in Table C.3 also disagree with the ranges in the text following it. These discrepancies are not treated as settled settings or results.

## Related Work & Insights

- **vs hard-constraint I-EPOS**: Both aggregate information on a tree. Compass's selector does not treat an intermediate conflict visible locally as an absolute rejection criterion, while still requiring full feasibility of returned plans.
- **vs MAPF-LNS2**: Both explore or repair incompatible routes. Compass uses improved feasible solutions to reconstruct local decision spaces for later rounds, and applies the same framework to job scheduling.

## Rating

- Novelty: 4/5 — Connects temporarily infeasible search and feasible-solution-guided refinement in a feedback loop.
- Experimental Thoroughness: 4/5 — Covers two tasks with matched budgets and mechanism ablations, but uses synthetic preferences and contains reporting discrepancies.
- Writing Quality: 3/5 — The workflow illustrates the two kinds of state, but conflicting settings and results complicate reproduction.
- Value: 4/5 — Offers a reusable design for discrete optimization problems with feasible warm starts and repeated trade-off queries.
