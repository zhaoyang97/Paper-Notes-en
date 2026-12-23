---
title: >-
  [Paper Note] Learning What to Activate: Combinatorial Capability Allocation for Long-Horizon Multimodal Agents
description: >-
  [AAAI 2027][Reinforcement Learning][Capability Allocation] CoCA learns which capabilities to activate at each stage using conditional preferences, on-policy distillation, and trajectory rewards.
tags:
  - AAAI 2027
  - Reinforcement Learning
  - Capability Allocation
  - On-Policy Distillation
  - Multimodal Agents
content_hash: 09c19aa21a003901
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m/) for clean math rendering, diagrams, and cross-venue search.

# Learning What to Activate: Combinatorial Capability Allocation for Long-Horizon Multimodal Agents

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2609.27869](https://arxiv.org/abs/2609.27869)  
**Area**: Reinforcement Learning  
**Keywords**: multimodal agents, combinatorial capability allocation, conditional preferences, on-policy distillation, trajectory-level reinforcement learning  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m/](https://en.papernotes.org/AAAI2027/reinforcement_learning/learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m/)  

## TL;DR

CoCA learns a stage-wise capability activation policy from sparse conditional preferences, distills it on states and partial subsets the student encounters, and refines it with complete trajectory returns; the paper reports higher task scores and lower normalized inference cost on four benchmarks.

## Background & Motivation

Multimodal agents often have capabilities for perception, retrieval, reasoning, verification, and execution, but not every interaction needs all of them. A fixed workflow can do redundant work during simple stages. Single-choice routing can switch tools to suit the input, but it cannot express how capabilities complement or duplicate one another. A verifier, for instance, might be useful only when structured observations are available, whereas two extraction methods might do the same job. Scoring each capability in isolation misses those distinctions.

A second problem arises between stages: today's outputs become the next stage's observations. If training collects labels only along expert trajectories, the student can reach states at deployment for which it has received no guidance. Even in the same state, the student might make different early include-or-skip decisions, so subsequent candidates are evaluated against a different partial subset. Labeling the best complete subset for each state is also costly because the number of possible subsets grows exponentially with the library size.

**Core Idea: Compare the net value of adding one capability in the contexts the student encounters, turn those comparisons into a decision policy, and use complete trajectories to test whether the local guidance serves the task, cost, and stability objectives.**

## Method

### Overall Architecture

Given a task goal, current context, and the previous stage's active set, CoCA outputs a capability subset for the current stage rather than a new toolchain or execution order. Training uses conditional pairwise utility to turn teacher judgments into decision-level supervision, trains the autoregressive subset policy with dual-level on-policy distillation, and applies trajectory-level policy optimization to address long-term consequences that local preferences miss. Only the student allocator is retained at inference time; a shared executor runs the selected capabilities under a predefined dependency protocol, and feedback becomes part of the next stage's context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Student rollout states<br/>and partial subsets"] --> A["Conditional Pairwise Utility"]
    A --> B["Autoregressive Subset Policy"]
    B --> C["Dual-Level On-Policy Distillation"]
    C --> D["Trajectory-Level Policy Optimization"]
    D -.->|student parameters only| E["Inference: student selects a subset"]
    F["Current state and capability library"] --> E
    E --> G["Execute selected capabilities<br/>and feed observations to the next stage"]
```

### Key Designs

**1. Conditional Pairwise Utility: Calibrate net gain against skipping**

Comparisons share a state $s$ and an already selected partial subset $S$, with the continuation policy $\pi$ fixed for that collection round. The net value of adding capability $k$ is the incremental task value in the same context minus its activation cost. The teacher compares two candidates in the same task context and also compares a candidate against a null option representing no addition. Taking the null option does not clear $S$.

$$
U^\pi_{k,\lambda}(s,S)=Q^\pi_{\mathrm{task}}(s,S\cup\{k\})-Q^\pi_{\mathrm{task}}(s,S)-\lambda c_k.
$$

The conditional utility model uses a weighted Bradley–Terry objective with win, loss, and tie labels ($1$, $0$, and $0.5$). The sigmoid of a utility difference yields a preference probability. If only real capabilities are compared, adding the same constant to every score preserves the ranking but changes activation decisions referenced to zero. Fixing null utility at zero gives the resulting probabilities a reference point, but it cannot calibrate candidates with no chain of comparisons connecting them to the null option.

**2. Autoregressive Subset Policy: Make one binary decision per capability**

The authors linearize the predefined dependency partial order to obtain a canonical order shared by the teacher and student. At position $i$, the policy includes or skips the current candidate conditioned on the state and the selected prefix $S_{t,<i}$. Skipping one candidate does not terminate selection. Each subset corresponds to exactly one binary sequence, so its probability is the product of those conditionals. The policy need not choose a contiguous prefix or enumerate the subset space.

$$
\pi(G_t\mid s_t)=\prod_{i=1}^{K}\pi(z_{t,i}\mid s_t,S_{t,<i}).
$$

The utility-induced teacher uses the candidate's preference probability against null as the inclusion probability. The student encodes the state and candidate description and separately pools the current selected prefix and the previous active set to compute its own inclusion probability. This allows it to represent within-stage complementarity and redundancy while retaining information about allocation between stages. The construction order is neither an importance ranking nor a mandate for serial execution: the appendix allows independent selected capabilities to run in parallel.

**3. Dual-Level On-Policy Distillation: Supervise both contexts the student encounters**

CoCA first samples environment states along student rollouts, then generates capability prefixes within each state using a per-decision mixture of teacher and student. The first level addresses drift across stages: a poor allocation can affect later observations. The second addresses drift within a stage: skipping an early capability can make a later one useful that would otherwise be redundant. At each sampled prefix the local loss is still the forward KL from teacher to student; the mixture changes which prefixes are visited, not the target distribution.

The teacher mixture weight $\eta$ decreases from $1$ to $0$. At $\eta=1$, the sum of local KL terms averaged over teacher prefixes at a fixed state is exactly the chain-rule decomposition of the forward KL between the full subset distributions. As $\eta$ decreases, the terms are evaluated on prefixes closer to deployment; the resulting objective is no longer that same full-subset forward KL.

**4. Trajectory-Level Policy Optimization: Feed task outcomes and switching costs back to decisions**

The trajectory reward subtracts cumulative activation and switching penalties from task return. The activation penalty sums capability cost proxies over stages. The switching penalty sums the sizes of symmetric differences between adjacent active sets, counting both additions and removals.

$$
R(\xi)=R_{\mathrm{task}}(\xi)-\lambda C_A(\xi)-\mu C_S(\xi).
$$

The student uses the complete trajectory return minus a baseline as its policy-gradient signal. The subset log probability decomposes into a sum, so this signal reaches each include-or-skip decision. Comparing candidates at a fixed prefix can indicate whether an activation is worthwhile locally, but does not directly penalize repeatedly turning it on and off across stages. The trajectory objective handles that cost and optimizes complete execution outcomes rather than reproducing every teacher decision.

### A Worked Example

Consider a chart-reading assistant, as an illustration rather than a benchmark example. Given a screenshot, it considers chart parsing, source retrieval, and numerical verification in a fixed order. If parsing already provides the necessary numbers, retrieval may not add enough value to justify its cost. If two readings disagree, verification may be worth activating given the existing parse. The student constructs the subset containing parsing and verification, skipping retrieval in the middle.

If the user asks where the data came from at the next stage, the context changes and retrieval may now be worth activating. Retaining the previous active set helps account for switching without locking the policy into that set. A large enough task benefit still justifies a change.

### Loss & Training

Each round starts with student rollouts and their prefixes. After collecting teacher comparisons for those contexts, CoCA fits the utility model and induces the teacher policy, then updates the student using mixed-prefix distillation and policy gradients on sampled states. The utility model fits only the preference loss; the student minimizes the policy-gradient loss plus $\alpha$ times the distillation loss. The main implementation reports $K=8$ capabilities, GPT-5.5 as teacher, $\lambda=0.2$, $\mu=0.05$, and $\alpha=1.0$, with the prefix mixture weight annealed linearly to zero in the first half of training. Separate AdamW optimizers use learning rates of $10^{-4}$ and $5\times10^{-5}$, respectively, over $5$ outer iterations. The policy gradient uses the batch-mean return as baseline and standardizes advantages within each batch.

The main implementation sets the comparison weight to $w=1.0$, whereas the appendix describes weighting by the utility margin. The latter cannot be assumed to have produced the main results. The theoretical utility is defined under a fixed continuation policy, but the teacher prompt reproduced in the appendix asks for a comparison in the current state and subset without considering future allocation decisions. The labels should not be equated with the true long-term marginal value.

## Key Experimental Results

### Main Results

The table extracts CoCA and the strongest reported baseline in each setting, NaviAgent, from Table 1. OSWorld and VisualWebArena report execution success rates; GAIA and MMMU-Pro report quasi-exact-match accuracy. Scores are percentages. Cost is inference token use relative to the all-open baseline with the same executor, counting input and output tokens of activated capabilities across stages. It is not training cost or the per-capability cost proxy used in the reward. The main text describes normalizing average total tokens, while appendix Eq. (38) writes a ratio per trajectory. The table values are reproduced without assuming an aggregation rule.

| Executor | Benchmark | NaviAgent score / Cost | CoCA score / Cost |
|---|---|---:|---:|
| Qwen3.6-27B | OSWorld | 31.7 / 0.55 | 35.1 / 0.36 |
| Qwen3.6-27B | VisualWebArena | 23.1 / 0.51 | 26.8 / 0.33 |
| Qwen3.6-27B | GAIA | 46.2 / 0.53 | 51.9 / 0.35 |
| Qwen3.6-27B | MMMU-Pro | 52.3 / 0.57 | 53.8 / 0.46 |
| Kimi-K2.6 | OSWorld | 36.8 / 0.51 | 43.3 / 0.31 |
| Kimi-K2.6 | VisualWebArena | 32.5 / 0.47 | 35.6 / 0.29 |
| Kimi-K2.6 | GAIA | 57.4 / 0.49 | 60.9 / 0.31 |
| Kimi-K2.6 | MMMU-Pro | 60.5 / 0.53 | 62.5 / 0.42 |

### Ablation Study

The following results are selected from Table 3 under Kimi-K2.6. SwC is the mean size of the symmetric difference between adjacent active sets; lower is better. It is neither the Cost from the main table nor the cumulative, unaveraged switching penalty used in training.

| Config | OSWorld success (%) | OSWorld SwC | GAIA accuracy (%) | GAIA SwC |
|---|---:|---:|---:|---:|
| Full CoCA | 43.3 | 0.83 | 60.9 | 0.61 |
| Without subset conditioning | 39.6 | 0.97 | 56.4 | 0.74 |
| Without prefix-level on-policy distillation | 41.2 | 0.91 | 58.1 | 0.69 |
| Without stage-level on-policy distillation | 38.4 | 0.95 | 55.7 | 0.72 |
| Without trajectory-level reinforcement learning | 40.1 | 1.58 | 57.3 | 1.19 |
| Without the null anchor | 41.5 | 0.89 | 58.6 | 0.67 |

### Key Findings

- On OSWorld and GAIA with Kimi-K2.6, removing stage-level on-policy distillation produces the largest task-score drop, while removing trajectory-level reinforcement learning produces the largest switching-cost increase.
- Demand-shift adaptation accuracy (DSA) is the fraction of stages whose active set exactly matches the counterfactual optimum. The appendix enumerates subsets for $K=8$ at evaluation time and uses task value minus activation cost to obtain reference labels. That enumeration does not conflict with constructing subsets one decision at a time during training and inference. On GAIA with Kimi-K2.6, Table 2 reports 0.90 for CoCA and 0.74 for NaviAgent.
- The allocation diagnostics are not defined consistently throughout the paper. The appendix defines PPA as utility-model accuracy on held-out, non-tied comparisons; TAR as per-decision agreement between the student and the utility-induced teacher; and UGC as Spearman correlation between predicted utility and realized net gain. The main text instead describes PPA as agreement between realized include-or-skip decisions and oracle preferences, and TAR as agreement with counterfactual oracle decisions. These metrics do not independently establish policy optimality.

## Highlights & Insights

- Sparse comparisons are only as useful as their coverage. Under a correctly specified Bradley–Terry model, bounded utility differences, and a positive smallest eigenvalue of the anchored comparison graph, Theorem 1 relates teacher error to both the fitting residual and graph conditioning. Repeatedly comparing similar candidates need not calibrate their value relative to skipping.
- Theorem 2 relates local KL on student prefixes to total variation of the complete subset distributions. Theorem 3 additionally requires finite deployment-to-training density ratios for states and prefixes and bounded teacher advantage to control the return gap relative to the teacher. This motivates coverage of both distributions without promising to outperform the teacher or guaranteeing that the gap grows only linearly with the horizon.
- Considering a capability and executing it are different operations. The allocator still evaluates $K$ decisions per stage; savings come from not executing unselected capabilities. On GAIA with Qwen3.6-27B, appendix Table 7 reports 2.9 active capabilities per stage for CoCA versus 3.8 for NaviAgent, not the number of allocator decisions.

## Limitations & Future Work

- Both executors use a controlled library of $K=8$ capabilities. Sequential construction avoids enumeration, but prefix representations, comparison coverage, and teacher budget may become bottlenecks in larger libraries. These experiments do not establish scalability to large, changing tool catalogs.
- Capability dependencies and the execution protocol are predefined. The policy does not learn execution order or explicitly rule out all invalid combinations through hard constraints. Work with open tool libraries could test availability masks and how changing dependencies affect learning and coverage.
- Training cost is not part of normalized inference cost. On GAIA, the training-cost column in Table 4 reports 7.4 for CoCA and 5.8 for NaviAgent. Savings from an individual deployment run therefore do not establish savings over the system's lifetime.

## Related Work & Insights

- **vs NaviAgent**: Its bilevel toolchain planner organizes invocation sequences; CoCA learns stage-wise subsets and conditional marginal values under a given execution protocol. The shared-protocol experiment compares adapted baselines, not the original systems in their own best configurations.
- **vs Puppeteer**: Both can use trajectory feedback to learn allocation, but Puppeteer focuses on which agent acts next, whereas CoCA focuses on which capabilities should be active together in a stage. Fixing the execution protocol makes it easier to separate the impact of subset selection from the impact of ordering.

## Rating

- Novelty: 4/5 — Combines null anchoring, two forms of distribution alignment, and trajectory optimization for subset decisions.
- Experimental Thoroughness: 4/5 — Two executors, multiple benchmarks, and ablations, with limits on library scale and consistency of metric definitions.
- Writing Quality: 3/5 — The method and derivations are clearly organized, but some settings require checking the appendix against the main text.
- Value: 4/5 — Offers a transferable learning and evaluation approach for expensive, composable agent capabilities.
