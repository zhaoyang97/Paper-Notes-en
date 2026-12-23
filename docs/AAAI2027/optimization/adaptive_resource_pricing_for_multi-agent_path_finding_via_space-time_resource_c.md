---
title: >-
  [Paper Note] Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition
description: >-
  [AAAI 2027][Others][Multi-agent path finding] MAPF-ARP prices overloaded space-time resources and replans affected paths, solving 745 of 750 MovingAI instances within 30 seconds.
tags:
  - AAAI 2027
  - Others
  - Multi-agent path finding
  - Space-time resource competition
  - Adaptive resource pricing
content_hash: 37e3301b331f83ab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c/) for clean math rendering, diagrams, and cross-venue search.

# Adaptive Resource Pricing for Multi-Agent Path Finding via Space-Time Resource Competition

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.01756](https://arxiv.org/abs/2612.01756)  
**Area**: Optimization  
**Keywords**: multi-agent path finding, space-time resource competition, adaptive pricing, space-time A*, large-neighborhood search  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c/](https://en.papernotes.org/AAAI2027/optimization/adaptive_resource_pricing_for_multi-agent_path_finding_via_space-time_resource_c/)  

## TL;DR

MAPF-ARP treats collisions between candidate paths as overloads of space-time resources and resolves them through price increases and local replanning. It solves 745 of 750 MovingAI instances within 30 seconds and achieves the lowest sum of costs among the compared methods on every instance it solves.

## Background & Motivation

Multi-Agent Path Finding (MAPF) tells each agent when to move and when to wait so that all reach their goals without occupying the same vertex at the same time or swapping positions head-on. Independent shortest paths do not suffice: individually optimal routes can still converge on a junction at the same instant. Search algorithms such as CBS and EECBS seek optimal or bounded-suboptimal solutions, but resolving conflicts can become expensive as interactions grow. Faster generators such as prioritized planning and LaCAM2 need not return low-cost first solutions.

An anytime solver can find a feasible solution first and then repeatedly remove and repair a subset of paths using large-neighborhood search (LNS). If widespread detours are already present in the first solution, a single local repair may struggle to change all paths responsible for the congestion. Conversely, forbidding every occupied resource when generating the first solution can lock in detours prematurely. A useful search signal should tolerate temporary conflicts while distinguishing incidental collisions from recurring bottlenecks.

**Core idea: instead of assigning fixed priorities to agents, raise the price of repeatedly overloaded space-time resources so that waiting, rerouting, or arriving later can be weighed directly against paying to compete for them.**

## Method

### Overall Architecture

The input is an undirected graph and each agent's start and goal. Agents can move along an edge or wait each step; goals are distinct, and agents stay at their goals after completion. The solver uses **space-time resource pricing** and **marginal-cost pathfinding** to construct paths sequentially, allowing conflicts, then applies **local price repair** to update contested resources and affected paths and **stagnation perturbation** when progress stalls. It returns a feasible path set only when no resource is overloaded. This is a search loop, not a training procedure.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Graph, starts, and goals"] --> B["Space-time resource pricing"]
    B --> C["Marginal-cost pathfinding<br/>Initialize or replan"]
    C --> D{"Any overload left?"}
    D -->|No| E["Conflict-free path set"]
    D -->|Yes| F["Local price repair"]
    F -->|Regular update| C
    F -->|Stagnation trigger| G["Stagnation perturbation"]
    G --> C
```

The feedback edges reuse the same single-agent pathfinder. In execution, the solver completes a local replanning round for the sampled resource before checking the resulting overload count to decide whether to perturb. Perturbation itself also calls the pathfinder.

### Key Designs

**1. Space-time resource pricing: put different conflicts in one objective**

A vertex resource represents a location at a particular time. An undirected edge resource represents traversal between consecutive times; each type has one slot without a surcharge. The edge is undirected so that a head-on swap uses the same resource. A separate target resource counts every visit by another agent after the goal owner arrives. In this case, delaying a visit by one step need not help, because the owner does not leave.

Let $o_S(r)$ be the overload of resource $r$ under path set $S$. For vertices and edges, this is the number of users minus one, floored at zero; for a target, it counts other agents' visits after the owner arrives. The resource price $c(r)$ is positive, and $\mathrm{SOC}$ sums the agents' completion times, counting waits en route but not occupancy after completion. Equation (2) separates the original objective from the surcharge:

$$
F_c(S)=\mathrm{SOC}(S)+\sum_{r\in R}o_S(r)c(r).
$$

At fixed prices, the search can weigh an extra step and an extra contested use on the same scale. The solver separately tracks $\nu(S)$, the number of overloaded resources, not total excess usage or its total price. Feasibility requires zero overload, not merely a low price-augmented objective.

**2. Marginal-cost pathfinding: reaching the goal is not enough to stop**

FindPath temporarily fixes the other paths and runs space-time A* over states $(v,t)$. A move or wait costs one time step plus the extra resource charges it creates relative to the existing paths. The heuristic is still the static shortest-path distance ignoring other agents, since the surcharges are nonnegative. Busy locations remain traversable, but all else being equal, the search prefers states that introduce no new conflicts.

At a goal state, FindPath includes future surcharges incurred by staying there from that time onward, then compares this total with the best termination cost found so far. The first arrival may block a later visitor, so the search continues until even the smallest estimate on the frontier cannot improve the best termination cost. Parent pointers then recover the path.

**3. Local price repair: target one overloaded resource at a time**

In each round, MAPF-ARP randomly picks one overloaded resource, removes the affected paths, raises the price of that resource, and replans and reinserts the paths one at a time in a shuffled order. Paths not involved in that contention stay fixed, and each path reinserted changes the marginal costs for the next search. Agents do not respond simultaneously or keep a fixed place in a priority order; repeated conflicts leave their mark in the resource prices.

Target conflicts have an accelerated branch. If an agent with a short route settles on a vertex that an agent with a longer route must cross, small price increases can take many rounds to outweigh the cost of arriving later. Once a target resource's price exceeds the hard-target threshold, the solver raises it to at least the maximum difference between the involved agents' shortest-path distances before applying the regular increase. This is a heuristic price jump, not a hard obstacle or a guarantee of resolution in one round (§4.3).

**4. Stagnation perturbation: restart progress with stronger prices and a different set of paths**

The solver tracks the lowest overload count seen since the last perturbation. After $\tau$ consecutive rounds without improvement, it multiplies all current prices and the size of subsequent increments by $\alpha$. The existing price order is preserved, but contention becomes more expensive relative to taking one extra step. It then samples a fraction $\rho$ of all agents involved in overloads, rounding the sample size up, removes their paths, replans in shuffled order, and resets the stagnation record.

The changes act on two things: the scale of prices and the set of paths released together. Even if repeatedly repairing one resource brings back a familiar conflict pattern, perturbation can explore a different combination. It does not promise that every round lowers the overload count; the stopping condition remains zero overload or the experimental time limit.

### A Worked Example

The left side of Figure 1 fixes the path of $a_1$ and plans for $a_2$. The direct path for $a_2$ takes 4 steps but visits C3 after $a_1$ has settled at that goal. The detour takes 6 steps and avoids the resource contention.

At a target price of 1, the direct route costs 5, less than the detour's 6. At a price of 3, the direct route costs 7, so the solver takes the 6-step detour. Neither candidate's completion time changed: the resource price, rather than a new hard constraint, changed the decision.

## Key Experimental Results

### Main Results

The experiments use 6 MovingAI maps, with 5 agent counts per map and 25 random scenarios at each count, for 750 instances. The solvers run on one thread; each stochastic method is run once per instance with a recorded seed. Success means passing vertex- and edge-conflict checks within 30 seconds. $Q_{\mathrm{SOC}}$ is $\mathrm{SOC}/\mathrm{LB}$, where $\mathrm{LB}$ sums individual shortest-path distances ignoring other agents. Closer to 1 is better, but the lower bound need not be attainable.

| Method (paper Table 2) | Success | Instances with best SOC | Mean runtime (s) | Solved-only median $Q_{\mathrm{SOC}}$ |
|---|---:|---:|---:|---:|
| LaCAM2 | 100.0% | 0 | 0.079 | 1.4260 |
| EECBS | 82.7% | 0 | 9.743 | 1.0247 |
| InitLNS | 100.0% | 3 | 0.795 | 1.2181 |
| PIBT | 65.1% | 2 | 10.588 | 1.1964 |
| PIBT+ | 98.7% | 2 | 0.524 | 1.3063 |
| PP | 82.5% | 1 | 6.310 | 1.1908 |
| MAPF-ARP | 99.3% | 745 | 5.775 | 1.0134 |

Mean runtime assigns 30 seconds to every unsolved instance. Best SOC is determined per instance among methods returning a feasible solution, counting all ties; the solved-only medians instead use each method's own successful subset. MAPF-ARP is neither the fastest nor the highest-coverage method, but the paper reports that it strictly beats all competitors that solved any of the same 745 instances.

### Ablation Study

The paper reports no component-wise ablation; Table 1 lists tuning candidates and the chosen values, not their measured effects. The following comparison from Table 3 analyzes initial solutions and refinement, not the independent effects of the hard-target price jump or perturbation. MAPF-ARP-P first generates a solution, then gives the remaining time to RWP-LNS with neighborhood size 8. Best LNS picks the lowest group-mean delay among 20 rule-based configurations for each map and agent count; it is not one deployable configuration.

| Map / agents | Standalone ARP delay | ARP runtime (s) | Best LNS 60 s | ARP-P 60 s | Best LNS 300 s | ARP-P 300 s |
|---|---:|---:|---:|---:|---:|---:|
| warehouse / 150 | 118.9 | 0.4 | 113.4 | 108.2 | 109.5 | 106.5 |
| ost003d / 600 | 1867.6 | 21.3 | 11724.6 | 1854.0 | 3741.8 | 1384.0 |
| den520d / 900 | 953.0 | 17.2 | 12224.6 | 912.8 | 2467.9 | 810.3 |
| Paris / 350 | 89.7 | 3.6 | 73.1 | 72.5 | 71.1 | 71.1 |
| Mean across all 30 groups | 899.7 | 5.8 | 2272.1 | 793.2 | 1103.8 | 731.3 |

Delay is the unnormalized difference $\mathrm{SOC}-\mathrm{LB}$; each map row averages 25 scenarios. The reported relative reductions average the percentage changes in each group with equal weight. Dividing the aggregate means in the final row does not reproduce those reductions. Unlike in the 30-second experiment, MAPF-ARP generates initial solutions for all 750 instances within 60 seconds under this protocol.

### Key Findings

- Standalone MAPF-ARP takes 5.8 seconds on average and reduces delay by a mean of 24.7% across groups relative to 60-second Best LNS, but only wins in 20 of 30 groups. The sparse warehouse and Paris examples show that its initial-solution advantage is not universal.
- With equal total budgets, ARP-P reduces delay relative to Best LNS by a mean of 35.3% across groups at 60 seconds and 20.3% at 300 seconds. It wins all 30 groups at the shorter budget and 29 at the longer budget, tying on Paris / 350. The margin shrinks with more time.
- In Figure 3, runtime still rises with agent count in congested settings, but less sharply than for EECBS over the tested range. The ranges are scenario minima and maxima, not confidence intervals from repeated seeds.

## Highlights & Insights

- Prices are attached to individual space-time resources rather than to agents with permanent priority. The search can penalize a recurring bottleneck without penalizing uncontested use of the same location.
- The cost of staying at a target changes when A* can terminate, not just how much a move costs. For scheduling tasks with persistent occupancy, the distinction is between arriving for the first time and beginning permanent occupation at that moment.
- Constructing a good first solution is not equivalent to spending the same compute trying to polish a rough one. The equal-budget comparison tests the combined value of initialization and refinement without treating initialization as free.

## Limitations & Future Work

- This is a heuristic. Neither the experiments nor the zero-overload stopping criterion guarantees feasibility within a general time limit, optimality, or a suboptimality bound. Under the 30-second protocol, 5 instances require extended runs to solve.
- The experiments assume static graphs, discrete time, and goal occupancy after completion. They do not establish performance for continuous motion, online arrivals, or physical deployments. A single seed per instance does not quantify variability across reruns.
- The authors propose price schedules better suited to heavy congestion and closer integration with LNS neighborhood selection. A controlled follow-up could disable the target price jump and perturbation separately and compare success and SOC on shared instances across multiple seeds.

## Related Work & Insights

- **vs EECBS**: EECBS offers a bounded-suboptimality guarantee. MAPF-ARP uses adjustable surcharges to search for low-cost feasible paths and achieves better empirical results on the tested instances, without offering a comparable guarantee.
- **vs MAPF-LNS2**: LNS begins by choosing a neighborhood to destroy and repair. MAPF-ARP begins with a specific overloaded resource whose price it updates before replanning. The methods can run in sequence, as Table 3 tests.
- **vs auction-based MAPF**: The method borrows the idea of pricing without taking bids on whole path bundles. Each price attaches to a resource, and single-agent shortest-path search adds the applicable charges.

## Rating

- Novelty: 4/5 — Combines resource pricing, persistent goal occupancy, and local repair in one solver.
- Experimental Thoroughness: 4/5 — Evaluates two budget protocols on varied maps but lacks component-wise ablations and repeat seeds.
- Writing Quality: 4/5 — The goal-conflict examples and pseudocode are clear; groupwise and aggregate statistics require careful distinction.
- Value: 4/5 — Offers a heuristic for supplying anytime MAPF with low-delay initial solutions.
