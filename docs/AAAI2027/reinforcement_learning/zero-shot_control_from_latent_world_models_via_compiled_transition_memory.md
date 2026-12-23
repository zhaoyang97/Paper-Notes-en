---
title: >-
  [Paper Note] Zero-Shot Control from Latent World Models via Compiled Transition Memory
description: >-
  [AAAI2027][Reinforcement Learning][Zero-Shot Control] JEPA-CTS compiles reward-free trajectories into a shared empirical MDP and outperforms matched rollout planning in 16 in-trajectory simulator comparisons.
tags:
  - AAAI2027
  - Reinforcement Learning
  - Zero-Shot Control
  - Latent World Models
  - State Abstraction
content_hash: 1309bb5850cd5f01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory/) for clean math rendering, diagrams, and cross-venue search.

# Zero-Shot Control from Latent World Models via Compiled Transition Memory

**Conference**: AAAI2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.09657](https://arxiv.org/abs/2612.09657)  
**Code**: [https://github.com/fndrkanlayte/jepa_cts](https://github.com/fndrkanlayte/jepa_cts)  
**Area**: Reinforcement Learning  
**Keywords**: zero-shot control, latent world models, state abstraction, offline reinforcement learning, value iteration  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory/](https://en.papernotes.org/AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory/)  

## TL;DR

JEPA-CTS compiles reward-free trajectories into a shared empirical MDP and solves for a new policy on the graph when the reward changes; across four simulated pixel-control domains and four frozen backbones, it outperforms the matched cross-entropy method (CEM) planner in all 16 in-trajectory comparisons.

## Background & Motivation

Joint-embedding predictive architectures (JEPAs) learn latent dynamics from reward-free trajectories. A typical downstream planner uses the frozen predictor to roll out candidate action sequences and picks a high-scoring sequence under the given reward. A new reward triggers another search, and the planner does not explicitly check whether the dataset already contains a route. As prediction depth increases, accumulated error can also distort candidate scores.

Reusing recorded trajectories has a different obstacle: the same state rarely appears with identical pixels, so the representation must help decide where segments can be joined. But in a simulated maze, two observations on opposite sides of a wall can be close in latent space without admitting a one-step transition. The question is not simply how to find neighbors, but how to use the metric for state identity without also letting it decide which actions are available.

**Core idea: let latent geometry determine which observations belong to the same state, let recorded transitions determine connectivity, and solve each reward on the same graph.**

## Method

### Overall Architecture

Upstream self-supervised learning provides a frozen encoder and action-conditioned predictor; JEPA-CTS itself does not update parameters. It uses reward-free trajectories for **Transition Compilation** offline, performs a **Node-Reward Solve** for each task, and uses **Retrieval Execution** with current simulated observations. Changing rewards leaves the base transition graph intact, and environment feedback does not drive online training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Upstream self-supervised learning"] --> F["Frozen world model"]
    F -->|offline encoding and audits| B["Transition Compilation"]
    D["Reward-free trajectories"] --> B
    B -->|shared empirical MDP| C["Node-Reward Solve"]
    R["New task reward"] --> C
    C -->|policy and feasibility| E["Retrieval Execution"]
    F -.->|encoding and optional one-step prediction| E
    E --> O["Simulated action blocks"]
    O -.->|new observation| E
```

### Key Designs

**1. Transition Compilation: use latent distance to merge observations and records to define transitions**

State abstraction first builds an undirected neighborhood graph over encoded frames: it links two frames when their distance is at most the radius $\varepsilon$. Each connected component becomes one node represented by its centroid. The radius is a quantile of cross-trajectory nearest-neighbor distances, so short-term continuity within a trajectory does not masquerade as agreement between independent visits. With single-linkage merging, intermediate frames can chain two members into the same node even if their distance exceeds the radius; the authors separately audit the resulting within-node spread.

Latent distance only merges observations. Directed transition edges come only from recorded action blocks and their endpoints within a trajectory. Each edge is an action instance: different records at the same node offer different selectable edges, and selecting one takes the empirical MDP to that edge's recorded endpoint by construction, rather than estimating a transition distribution from neighbors. Recorded edges alone are not enough: a node whose members straddle a separation can still create spurious connectivity. Proposition 1 requires merges to respect the dynamical separation being tested; under that condition, following any recorded edge cannot take a path outside the true reachable set.

Offline audits distinguish representation quality, graph quality, and task feasibility. Representation checks include a position probe, the cross-trajectory nearest-neighbor scale, and a one-step predictor residual: forecast from the source centroid using the recorded action block and compare against the destination centroid. Graph checks include merge spread, a count of wall-straddling merges that uses simulator position labels, and the fraction of sampled start–goal pairs reachable on the directed graph within budget. The radius is selected once per task distribution, using the smallest candidate quantile with reachability of at least 90% and no wall-straddling merges; if none qualifies, the distribution is marked unsupported.

**2. Node-Reward Solve: reuse transitions, not a single policy**

A goal image rewards nodes whose centroids lie within the goal radius, with a terminal mask in the solver so arrival pays only once. Labeled samples use a weighted average of nearby labels, with soft nearest-neighbor propagation available for dense distance rewards. A programmatic reward is evaluated on the node representative. Each interface produces node rewards $\hat r$ without adding empirical edges. For the outgoing edge set $A(u)$ of node $u$, the arrival-reward Bellman update is (paper Eq. 5):

$$
V(u)=\max_{e\in A(u)}\left[\hat r(v(e))+\gamma V(v(e))\right].
$$

Here $v(e)$ is the recorded endpoint of edge $e$, and $\gamma$ is the discount factor. One solve takes multiple sparse sweeps, each linear in the number of edges, and produces a greedy edge policy for all starts. Proposition 2 relates its fixed point to the discounted occupancy-measure linear program on the empirical graph: the greedy policy's occupancy attains the program's optimum. A fixed policy's successor measure can be computed from its induced graph transition matrix, without fitting a measure predictor; it does not follow that different rewards share an optimal policy.

The task-level screen uses the finite-horizon value $V_H$ for budget $H$. For nonnegative sparse rewards, the graph value is zero if no path from the start can collect reward within budget, and the algorithm tests this with a numerical threshold. For penalized goal-reaching, it tests budgeted goal reachability instead so that positive and negative rewards cannot cancel and be mistaken for a missing route. This is a statement about the graph and reward, not a guarantee of simulated closed-loop success.

**3. Retrieval Execution: use new observations to correct localization on the graph**

At execution time, the encoded observation is matched to a nearby node with a planned outgoing edge; the distance to the centroid is logged as a localization residual. The executor follows the value-iteration policy to select a segment of recorded action blocks and retrieves again after executing it, instead of copying the continuation of one nearest demonstration. The default executor commits for several blocks to avoid switching back and forth at every relocalization.

For simulated tasks with partially observed velocity and deeper stitching, if the offline diagnostic permits it, the frozen predictor scores each candidate first edge with one step. Its output is never fed back into the predictor. Graph value propagation thus avoids a chain of multi-step prediction errors, but feedback can still depart from the plan if the current node member differs from the original start of a recorded action. Appendix A.4 separates merge error, coverage deficits, and localization error for new observations under Lipschitz conditions on reward and value; it does not bound closed-loop replay error from another node member.

### A Worked Example

In Appendix Fig. D.1, the TwoRoom cross-trajectory graph joins transitions from 6 demonstrations into a 12-hop graph route. Merged nodes supply the junctions, while value iteration picks the recorded edge to take from each junction rather than searching for one demonstration that covers the whole task. The figure illustrates how stitching works; it is not an additional success-rate experiment.

## Key Experimental Results

### Main Results

The table reports in-trajectory success rates from Table 1 (%, mean ± standard deviation over 3 seeds). Each matched comparison shares the representation, data, and predictor; scores quoted from other papers using their own planners are not these matched baselines.

| Simulated domain (LeWM backbone) | JEPA-CTS | Matched CEM | Gain (percentage points) |
| --- | ---: | ---: | ---: |
| TwoRoom | 99.3 ± 1.2 | 85.3 ± 2.5 | 14.0 |
| Reacher | 100.0 ± 0.0 | 82.7 ± 3.4 | 17.3 |
| Cube | 97.3 ± 3.1 | 69.3 ± 9.8 | 28.0 |
| PushT | 94.0 ± 2.0 | 89.3 ± 4.1 | 4.7 |

Under the in-trajectory protocol, JEPA-CTS outperforms CEM in all 16 matched comparisons across four frozen backbones and four simulated domains. The largest gap is on I-JEPA with Reacher: 100.0% versus 10.7%, a difference of 89.3 percentage points. Under the reward-interface protocol in Table 2, it wins only 12 of 16 comparisons overall and 8 of 12 with non-image rewards; these protocols support different conclusions.

### Ablation Study

Appendix Table D.5 varies the merge radius for 50 fixed cross-trajectory start–goal pairs in TwoRoom (one seed). Reachability is the fraction of pairs connected within budget on the directed graph, not closed-loop success.

| Quantile used to set the radius | Radius | Reachability at 1× budget | Reachability at 2× budget | Wall-straddling merges |
| --- | ---: | ---: | ---: | ---: |
| $q_{25}$ | 0.106 | 32% | 48% | 0 |
| $q_{50}$ | 0.153 | 56% | 82% | 0 |
| $q_{75}$ | 0.208 | 90% | 94% | 0 |
| $q_{90}$ | 0.266 | 92% | 92% | 1 |

### Key Findings

- In Appendix Table D.5, $q_{75}$ is the first candidate to pass both the coverage and geometry checks. Increasing the radius to $q_{90}$ does not improve reachability at 2× budget and introduces a wall-straddling merge.
- At 2× cross-trajectory budget in Table 4, TwoRoom and Reacher outperform the listed CEM comparisons, while Cube and PushT trail their strongest listed CEM baseline. The latter two do not pass graph radius selection and are included as diagnostic runs. At 1× cross-trajectory budget, CEM instead leads TwoRoom by 5.0 percentage points.
- Appendix B.3 distinguishes per-decision from end-to-end costs. One-off compilation for the four LeWM domains costs 38–159 minutes; over 50 tasks, end-to-end times are 76–115 seconds for JEPA-CTS and 48–95 seconds for CEM. Lower decision cost does not imply a shorter overall run.

## Highlights & Insights

- Separating geometric identity from dynamical connectivity helps distinguish an unsuitable merge scale from a lack of relevant transitions in the data. This is more directly informative about control failures than prediction loss alone.
- The reusable object is the base transition graph, not an optimal policy for a particular goal. Changing the reward requires a new solve, while changing the start can reuse existing values and the policy.

## Limitations & Future Work

- Deterministic empirical transitions do not describe distributions of outcomes in stochastic environments. Even with deterministic dynamics, merged states can omit information such as velocity that distinguishes action outcomes.
- The wall-straddle audit requires position labels from the simulated benchmarks, and the radius depends on the task distribution. A held-out split check on TwoRoom does not establish transfer to arbitrary new task distributions.
- Future work could independently test label-free separation diagnostics and quantify closed-loop replay error across node members in simulation. Higher graph reachability is not a substitute for either check.

## Related Work & Insights

- **vs LeWM with CEM planning**: Both can share a frozen model, but CEM repeatedly searches action sequences from new observations. JEPA-CTS uses one graph solve for multiple starts when the recorded data provides enough support.
- **vs Value Memory Graph (VMG)**: Both apply value iteration to recorded edges. JEPA-CTS emphasizes an audited latent radius for abstraction and reuses a reward-independent graph rather than building a controller for a single offline task.

## Rating

- Novelty: 4/5. The main contribution is an explicit separation of latent geometry and recorded connectivity, with a successor-measure interface on the shared graph.
- Experimental Thoroughness: 4/5. Includes matched baselines, reward-interface comparisons, and failure diagnostics, but evaluation is limited to simulation.
- Writing Quality: 4/5. The compile, solve, and execute stages are clear, though distinguishing some protocols requires the appendix.
- Value: 4/5. Provides a diagnosable zero-shot control baseline for simulated tasks with existing reward-free trajectories.
