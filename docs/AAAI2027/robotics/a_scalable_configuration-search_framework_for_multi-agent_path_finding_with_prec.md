---
title: >-
  [Paper Note] A Scalable Configuration-Search Framework for Multi-Agent Path Finding with Precedence Constraints
description: >-
  [AAAI 2027 (as reported by the authors)][Robotics][multi-agent path finding] The paper adds task progress to the joint state, passes blocked agents’ priorities to agents responsible for prerequisite events, and uses lazy search and graph rewiring to recover from poor local choices, allowing LaCAM\*-PC to solve 91.7% of 5,020 standard instances in 30 seconds.
tags:
  - "AAAI 2027 (as reported by the authors)"
  - "Robotics"
  - "multi-agent path finding"
  - "precedence constraints"
  - "configuration search"
  - "priority propagation"
  - "temporal lower bounds"
content_hash: 9f37706593f1e0e5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec/) for clean math rendering, diagrams, and cross-venue search.

# A Scalable Configuration-Search Framework for Multi-Agent Path Finding with Precedence Constraints

**Conference**: AAAI 2027 (as reported by the authors)  
**arXiv**: [2612.10390](https://arxiv.org/abs/2612.10390)  
**Code**: [https://github.com/virajparimi/scalable-mapf-pc](https://github.com/virajparimi/scalable-mapf-pc)  
**Area**: Robotics  
**Keywords**: multi-agent path finding, precedence constraints, configuration search, priority propagation, temporal lower bounds  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec/](https://en.papernotes.org/AAAI2027/robotics/a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec/)  

## TL;DR

The paper adds task progress to the joint state, passes blocked agents’ priorities to agents responsible for prerequisite events, and uses lazy search and graph rewiring to recover from poor local choices, allowing LaCAM\*-PC to solve 91.7% of 5,020 standard instances in 30 seconds.

## Background & Motivation

In classical multi-agent path finding (MAPF), each agent must reach its destination without collisions. If transport and assembly tasks have already been assigned, the planner must also coordinate multi-stop routes and ensure upstream tasks finish first. Multi-agent path finding with precedence constraints (MAPF-PC) models this setting. Both CBS-PC and PBS-PC coordinate complete single-agent paths. Resolving a conflict can mean recomputing an entire path, an increasingly expensive operation as task chains and teams grow.

Constructing a joint move at a time avoids some of that work, but the states and priorities of classical MAPF do not transfer directly. Two teams at identical positions can be at different stages of their tasks. An agent already at its goal may still need another agent across the map to complete a prerequisite. Spatial priority inheritance can identify the neighbor occupying a desired vertex, but not the agent that can clear this kind of blockage.

The authors give the one-step generator both kinds of blocking information without committing the search to its preferred move. **Core idea: search over positions and task progress together, use precedence donation to choose which move to try first, and retain an action enumeration that can recover branches the heuristic skipped.**

## Method

### Overall Architecture

The input is a connected, undirected graph, each agent’s start and assigned goal sequence, and an acyclic set of event precedences. The output is a collision-free joint path that satisfies the precedences and ends with all agents at their final goals. Augmented configurations record positions and task progress, and precedence donation and one-step coordination propose the next move. This is PIBT-PC when run alone; lazy successor enumeration turns it into LaCAM-PC, which stops at the first solution. LaCAM\*-PC adds retained-graph rewiring and temporal pruning to improve the incumbent. None of the planners requires training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Map, starts, tasks, precedences"] --> A["Augmented configurations"]
    A --> B["Precedence donation<br/>and one-step coordination"]
    B -->|PIBT-PC commits each move| O["Joint path"]
    B -->|Preferred proposal| C["Lazy successor enumeration"]
    C -->|Partial move constraints| B
    C -->|LaCAM-PC first solution| O
    C --> D["Retained-graph rewiring<br/>and temporal pruning"]
    D -->|LaCAM*-PC incumbent| O
```

### Key Designs

**1. Augmented configurations: identical positions can hide different task progress**

Each high-level state $X=(Q,k)$ records the joint positions $Q$ and the length $k_i$ of agent $i$’s completed goal prefix. The next event in that sequence is the active event. An agent can wait or move along one edge, but agents cannot share a destination or swap positions across an edge. An agent’s completed prefix grows by one only if all prerequisites were complete in the parent state and the agent reaches or remains at the active goal in the child state. An event completed in a transition therefore cannot unlock another event in that same transition, and waiting at a goal need not mean the event is complete.

The objective is sum of loss: each agent pays 1 per transition, except when it has completed its final event and waits at its final goal. A completed agent may move out of the way, but leaving and returning both incur a cost, and the path must end with everyone back at their final goals. Positions and progress suffice to determine legality, valid continuations, and transition costs without storing the full event schedule. This is what makes it safe to merge search states.

**2. Precedence donation and one-step coordination: pass urgency to agents that can clear the blockage**

Precedence donation goes from each blocked agent to the owners of its unfinished prerequisite events and propagates the maximum priority rather than adding priorities together. If a prerequisite is not the event its owner is currently pursuing, that owner’s active event comes earlier in its own sequence. A donation edge between agents therefore corresponds to a precedence path in the opposite direction in the event graph, making the donation graph acyclic as well. A topological pass carries the greatest urgency to an agent that can act on its prerequisite work, without inflating priority along longer chains.

PIBT-PC compares donated priorities first, giving an agent with an enabled active event precedence only on a tie. It ranks candidate neighbors and waiting by distance to the active goal, or to the final goal for a completed agent, preferring currently empty vertices at equal distances. If a candidate is occupied by another agent that has no assigned destination, the planner recursively assigns that agent a move and tries another candidate if necessary. Precedence donation determines who tries first; spatial recursion handles collision avoidance in the current move. The standalone planner resets the waiting component of base priority when an agent completes an event or when a completed agent rests at its final goal. It can backtrack within the current move but cannot undo earlier joint moves, so it is incomplete.

**3. Lazy successor enumeration: a failed greedy completion does not invalidate a branch**

LaCAM-PC retains a constraint tree for each augmented configuration. The root fixes no next positions and lets PIBT-PC make the first proposal. Each level fixes one more agent, branching over all its adjacent-or-wait actions. The constrained generator checks and reserves forced destinations before assigning the remaining moves. Even if constrained PIBT-PC fails to fill out a partial move, its subtree remains available. When every next position is fixed, the search checks the joint move directly. Exhaustive enumeration thus covers all legal successors, not just moves the heuristic can complete.

The high-level search uses a last-in, first-out (LIFO) frontier. It pushes new states and reuses the existing node and tree when it encounters the same $X=(Q,k)$ again. A parent’s tree remains available until exhausted, so the search can return to an earlier decision and try a different way of coordinating the agents. The augmented state space and each action tree are finite. Without resource limits, LaCAM-PC finds a feasible path if one exists, but its first solution need not be optimal.

**4. Retained-graph rewiring and temporal pruning: reuse discovered transitions and test whether the remaining work can improve the incumbent**

LaCAM\*-PC continues after finding the first solution and retains valid transitions. When a new edge gives a cheaper route to a known state, it rewires the parent and propagates the decrease through retained outgoing edges. Identical positions and task progress allow the same suffix, so changing the prefix preserves the legality and cost of that suffix. The search still uses LIFO. When the known cost $g(X)$ plus a remaining-cost lower bound $h(X)$ is no better than the incumbent, it suspends expansion without discarding the constraint tree. If $g(X)$ later drops enough to allow an improvement, expansion can resume. The final parent chain is replayed to recover the path and event times; without time or memory limits, frontier exhaustion certifies optimal sum of loss.

The remaining-chain bound $h_{\mathrm{chain}}$ treats agents independently and adds the shortest-path lengths through their remaining goals, allowing at least one step per unfinished event even if the agent is already at its goal. The residual Simple Temporal Network (STN) adds external precedence edges between unfinished events, each requiring the successor event to finish at least one step later. A longest-path computation in topological order propagates earliest possible completion times to the final events. Both bounds also count the distance a completed agent must travel to return to its final goal. Since each unfinished agent pays for every step through completion of its final event, their earliest completion bounds can be summed: $h_{\mathrm{chain}}(X)\le h_{\mathrm{STN}}(X)\le J^*(X)$, where $J^*(X)$ is the optimal remaining loss. The bound does not account for collision avoidance, and a tighter bound need not make a time-limited run faster.

### A Worked Example

Suppose A, B, and C each have one final event left, requiring at least 2, 1, and 1 steps without considering interactions. B must wait for A, and C must wait for B. B can donate urgency to A, and C’s priority can reach A via B. Even if B is already at its goal, it cannot complete its event until a step after A completes, rather than updating its progress in the same step.

If the generator’s first move leaves A stuck in a narrow passage, PIBT-PC can only continue from that new state, whereas LaCAM-PC can revisit the decision and enumerate another way of making room. The remaining-chain bound for the original state is $2+1+1=4$. Precedence shifts B’s and C’s earliest completions to steps 3 and 4, strengthening the STN bound to $2+3+4=9$. LaCAM\*-PC uses it to test whether an unexplored route can beat the incumbent. This illustrates the mechanism, not the feasibility of the collision-free schedule (see Appendix Figure 7 for the bounds).

## Key Experimental Results

### Main Results

The benchmark has 5,200 fixed-assignment instances on 14 four-connected grid maps. The 5,020 standard instances span 12 maps, with up to 1,000 agents and 8 goals per agent; the stress suite adds 180 instances. Both baselines are adapted to the same sum-of-loss objective. Standard runs are limited to 30 seconds. LaCAM\*-PC’s search time is measured to its first solution, whereas quality uses its best solution at the deadline.

| Method | Standard-instance success rate | Excess loss vs. CBS-PC | Excess loss vs. PBS-PC |
|---|---:|---:|---:|
| CBS-PC | 2.6% | — | — |
| PBS-PC | 24.0% | — | — |
| PIBT-PC | 70.4% | +2.3% | +6.9% |
| LaCAM-PC | 89.3% | +1.8% | +2.2% |
| LaCAM\*-PC | 91.7% | +1.1% | +2.7% |

Sources: Figure 1 and Table 1. Quality columns report the excess geometric mean of per-instance loss ratios, restricted to instances solved by both the method and its reference. These subsets can differ across methods and columns, so the results do not establish an optimality gap across the full benchmark.

### Ablation Study

| Method | Donation off | Donation on | Metric |
|---|---:|---:|---|
| PIBT-PC | 1% | 75% | 30-second success rate |
| LaCAM-PC | 100% | 100% | 30-second success rate |
| LaCAM\*-PC | 100% | 100% | 30-second success rate |

Sources: Figure 5 (left) and Appendix D.3. This is a balanced sample of 100 instances, not the full standard benchmark. Disabling donation yields lower final loss on 69% and 70% of the shared successes for the two LaCAM variants, respectively. Donation changes the course of the search but does not guarantee better solution quality under a time limit.

### Key Findings

- In the 300-second stress test, LaCAM-PC solves all 5 warehouse instances with 6,000 agents and 12,000 goal events at the lower precedence density. The ratio of external precedence edges to total events there is $\rho=0.25$. With two goals per agent and $\rho=1$, no method solves an instance at any tested scale on any of the three maps (§5.5, Table 2).
- LaCAM\*-PC improves on its first solution in 79.0% of successful runs. Switching to the STN bound reduces the total number of generated successors and constraint-tree nodes by about 11% across paired runs, while leaving coverage essentially unchanged. Search effort increases for the serial precedence chain group (§5.6, Appendix D.5).
- Of the 130 instances with optima established by CBS-PC, LaCAM\*-PC matches 37 at 30 seconds and 44 at 300 seconds. Only 1 run exhausts its frontier to certify optimality independently (Appendix D.4). Matching a reference optimum and proving optimality are different outcomes.

## Highlights & Insights

- Precedence donation and spatial priority inheritance answer different questions: who owns the prerequisite, and who needs to move aside in the current step? Both affect action order, but the progress update remains responsible for enforcing precedence.
- The constraint tree separates fast proposals from successor coverage. A better proposal heuristic can accelerate search without a new completeness argument for the heuristic, so long as the search still checks every full assignment.
- A temporal network propagates wait time along dependencies between agents instead of considering only how far each agent has to travel. It gives a lower bound from the current state, not a complete schedule, so it can safely prune without having to resolve collisions.

## Limitations & Future Work

- The formulation assumes fixed task assignments, fixed goal order, discrete synchronized actions, and acyclic precedence. Scaling results on grids do not transfer directly to continuous dynamics, dynamic obstacles, or tasks that must be reassigned online.
- The stress suite uses only 5 instances per condition, and the warehouse result is not a scaling guarantee for other maps. Retaining the graph also costs memory: LaCAM\*-PC uses a median of 2.25 GiB on the stress suite, versus 1.00 GiB for LaCAM-PC (Appendix D.2).
- Future work could adapt successor order to bottleneck topology and task dependencies, or use the lower bound to order the frontier rather than always exploring in LIFO order. First-solution latency, search effort, and final loss under a budget should be measured separately.

## Related Work & Insights

- **vs CBS-PC / PBS-PC**: Both coordinate complete single-agent paths. This paper generates one joint move at a time and reuses states by position and progress. CBS-PC still supplies an optimal reference, while PBS-PC shows that giving up optimality does not by itself remove the cost of replanning long task chains.
- **vs PIBT / LaCAM / LaCAM\***: The paper retains spatial recursion, lazy enumeration, and graph rewiring. It adds precedence donation and explicit progress so that a goal whose prerequisites are pending is not treated as an ordinary destination. Unlike joint task-assignment methods, it does not decide which agents own tasks.

## Rating

- Novelty: 4/5. The contribution is translating precedence blocking into urgency that travels along event dependencies, not inventing a general search framework.
- Experimental Thoroughness: 4/5. The standard suite, stress suite, and ablations complement each other, though the evidence at the largest scale comes from few conditions.
- Writing Quality: 4/5. One-step proposal, complete enumeration, and optimality are argued separately, making the conditions of each claim clear.
- Value: 4/5. The three solvers give discrete multi-agent coordination a choice between quick first solutions, broader coverage, and continued refinement.
