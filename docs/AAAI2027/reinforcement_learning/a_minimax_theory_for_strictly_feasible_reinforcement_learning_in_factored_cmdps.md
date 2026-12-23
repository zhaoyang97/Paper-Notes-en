---
title: >-
  [Paper Note] A Minimax Theory for Strictly Feasible Reinforcement Learning in Factored CMDPs
description: >-
  [AAAI 2027 (acceptance as stated by the author)][Reinforcement Learning][constrained reinforcement learning] SCTL traces closed-loop dependencies under each base policy, estimates only cost-relevant transition rows at the precision dictated by the Slater margin, and then plans with tightened empirical constraints; matching bounds characterize the worst-case benefit of this allocation.
tags:
  - "AAAI 2027 (acceptance as stated by the author)"
  - "Reinforcement Learning"
  - "constrained reinforcement learning"
  - "factored CMDP"
  - "strict feasibility"
  - "Slater margin"
  - "sample complexity"
content_hash: 198cf3edd57aa390
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps/) for clean math rendering, diagrams, and cross-venue search.

# A Minimax Theory for Strictly Feasible Reinforcement Learning in Factored CMDPs

**Conference**: AAAI 2027 (acceptance as stated by the author)  
**arXiv**: [2612.09261](https://arxiv.org/abs/2612.09261)  
**Area**: Reinforcement Learning  
**Keywords**: constrained reinforcement learning, factored CMDP, strict feasibility, Slater margin, sample complexity  
**Web**: [https://en.papernotes.org/AAAI2027/reinforcement_learning/a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps/](https://en.papernotes.org/AAAI2027/reinforcement_learning/a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps/)  

## TL;DR

SCTL traces closed-loop dependencies under each base policy, estimates only cost-relevant transition rows at the precision dictated by the Slater margin, and then plans with tightened empirical constraints; matching bounds characterize the worst-case benefit of this allocation.

## Background & Motivation

In a constrained Markov decision process (CMDP), an agent must maximize discounted reward subject to budgets on expected discounted costs. Slightly exceeding a true cost budget is different from earning slightly less than the best feasible policy. The paper permits only the latter: reward may fall short by $\varepsilon$, but no tolerance is added to the original cost budgets. The guarantee concerns expected costs, not individual trajectories, and holds on a high-probability event.

With generative access, one can fit a transition model and then tighten the empirical constraints to allow for estimation error. When there is little room below the budgets, even modest tightening can rule out high-reward policies. Factoring the model replaces the joint state–action table with local tables, but a single precision target still makes every table as expensive to estimate as the hardest signal requires. For instance, a remote queue absent from the bottleneck cost formula may still affect congestion through later transitions or through the scheduler's decisions. If neither path exists, estimating that queue more precisely cannot improve the cost estimate.

**Core idea: trace the closed-loop dependencies of each signal under each controller and reserve finer estimation for the part of the transition model needed to certify the costs.**

## Method

### Overall Architecture

The inputs are the known state and action factors, transition and signal scopes, reward and cost tables, budgets, discount factor $\gamma$, initial distribution, and finite library of base policies. The numerical transition probabilities are unknown, but individual local rows can be queried. Slater-Cone Tightened Learning (SCTL) constructs closed-loop influence cones, performs two-scale sampling, and solves a tightened empirical planning problem. It returns time-zero mixture weights: at execution time, one base policy is drawn and followed for the whole trajectory. The proof assumes a known positive lower bound $\zeta$ on the Slater margin: some mixture stays at least $\zeta$ below every cost budget, but the learner need not know which mixture does so.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Known scopes and policy library"] --> B["Closed-Loop Influence Cones"]
    B --> C["Two-Scale Sampling"]
    C --> D["Tightened Empirical Planning"]
    D -->|Draw once at execution time| E["Base policy for the full trajectory"]
```

### Key Designs

**1. Closed-Loop Influence Cones: trace predecessors through dynamics and policy**

SCTL starts with the states the signal directly uses and the states each base policy observes when choosing actions used by the signal. It then adds the transition predecessors of each state factor already in the cone, again tracing any required actions back to the states the policy observes. At closure, the current projected state suffices to determine both the conditional mean of the signal and the law of the next projected state. Under a fixed base policy, the projection is therefore Markov. Changing transitions outside the cone, without changing the known signal or initial distribution, cannot change the corresponding discounted value (§3.1, Lemma 1; Appendix A.1).

Closure is computed separately for each base policy before taking the union. Pooling dependency edges first could splice together pieces of a path that no single policy uses. SCTL includes the entire local transition table of each factor in the cone. A row is the distribution of one next-state factor at one assignment to its transition scope, not a joint state–action pair. Structural relevance does not imply that every row is reachable under every policy or that every row has a large numerical effect.

**2. Two-Scale Sampling: turn value tolerances into local query counts**

The union of all cost-cone rows is the safety set, of size $D_{\mathrm{safe}}$. The reward cone minus that set contains $D_{\mathrm{perf}}$ rows. Each safety row is sampled at the stricter of the two targets; reward-only rows need only satisfy the reward target, and the remaining rows are not sampled. SCTL fixes the query counts in advance. The reward and cost targets are $\tau_r=\varepsilon/8$ and $\tau_c=\min\{\zeta/4,\varepsilon\zeta(1-\gamma)/8\}$, respectively.

For a signal with nonempty transition support, let $n_f$ be the smallest sample count among its rows. Proposition 1 gives a radius of the following form, with logarithmic factor $\iota$ and universal constant $C$:

$$
B_f=C\left(\sqrt{\frac{\iota}{(1-\gamma)^3 n_f}}+\frac{\iota}{(1-\gamma)^2 n_f}\right).
$$

Instead of summing worst-case errors from each factor, Appendix A.2 expresses the product of empirical laws as a conditional expectation of averages obtained by randomly pairing the observed samples. Jensen's inequality reduces concentration to an ordinary Bernstein bound; random subsampling handles unequal row counts. A discounted variance recursion in the projected model then yields the dependence on the discount factor. The confidence event covers signals, base policies, projected configurations, and recursion levels simultaneously, so it remains valid even when the mixture weights are chosen using the same data. An empty cone has no transition estimation error if the signal table is known.

**3. Tightened Empirical Planning: reserve room for value estimation error**

The algorithm fills active rows with empirical frequencies. By locality, it can fill unsampled rows with any valid distribution. After evaluating the discounted reward and costs of the base policies in the empirical model, it solves a linear program over their mixture weights: maximize weighted empirical reward, with each weighted empirical cost at most the original budget $b_i$ minus its radius $B_{c_i}$. Values are linear in the weights because randomization happens at time zero, not independently at each state. On the confidence event, adding at most one radius to the empirical cost of the selected mixture leaves the true cost within budget.

To bound the reward lost to tightening, the proof builds a comparator feasible for the tightened problem. It reallocates a fraction $2B_c/\zeta$ of the true optimal feasible mixture to a Slater policy, where $B_c=\max_i B_{c_i}$. The resulting cost slack covers both model error and tightening. The reward range is at most $(1-\gamma)^{-1}$, so the resulting reward-loss bound is $2B_r+2B_c/[\zeta(1-\gamma)]$ (Eq. 7). The comparator is a proof device, not a policy SCTL must identify. The extra term explains why costs generally require more accurate estimates than rewards.

### A Worked Example

In Figure 1, the cost uses only action $a_1$, which the illustrated base policy chooses using $s_2$. Tracing the transition of $s_2$ adds $s_3$; tracing the transition of $s_3$ adds $s_4$ through the policy inputs to $a_2$. With no other predecessors, the cost cone is $\{2,3,4\}$. The reward also uses $s_1$, so factor 1 is sampled at the reward scale and factors 2 through 4 at the safety scale in this example. If the policy for $a_1$ observes no state and the cost still uses only that action, its cone under that base policy is empty.

## Key Experimental Results

### Main Results

Theorem 1 gives a high-probability upper bound for a fixed specification. Theorem 2 constructs a matching worst case, up to logarithmic factors, for small $\varepsilon$ and $\zeta\le c_0/(1-\gamma)$; it does not claim that every fixed specification is hard. Both consider $\gamma\in[1/2,1)$. The upper bound guarantees success with probability at least $1-\delta$, while the lower bound requires the learner to succeed with probability at least $2/3$ on each model in the constructed family.

$$
\widetilde\Theta\left(\frac{D_{\mathrm{perf}}}{(1-\gamma)^3\varepsilon^2}+\frac{D_{\mathrm{safe}}}{(1-\gamma)^5\varepsilon^2\zeta^2}\right).
$$

Appendix B uses separate action coordinates to select reward and cost chains so that their hard rows do not fall in the same cone. Each alternative model changes one probability of moving from a waiting state to an absorbing state. On a reward chain, the change determines which candidate earns the most reward; on a cost chain, it determines whether a high-reward candidate just meets the budget. A feasible near-optimal output must assign more than half its weight to the reference policy in the base model and more than half to the affected candidate in an alternative. The output thus serves as a statistical test. The KL chain rule charges the learner enough expected queries in the base model for each hard row, even under adaptive querying, and the two sample costs add.

The IEEE-14 storage benchmark puts storage at bus 14 and weights remote factors using DC power-flow sensitivities on two lines. Safety rows account for $7/82$ of the total. Both methods use the same 289 threshold policies and tightening rule. Joint success means a cost of at most 0.55 and a reward gap of at most 0.03 relative to the best feasible mixture, evaluated using the true factor distributions. A row-equivalent budget charges each representative row's sample count four times per factor; it does not represent data from four independent row estimators.

| IEEE-14 row-equivalent budget | SCTL | Uniform factor sampling (same planner) |
|---|---|---|
| 124,000 | All 50 runs meet the cost budget but miss the reward target | No policy in any of the 50 runs |
| 248,000 | Not the first budget with joint success in all runs | No policy in any of the 50 runs |
| 496,000 | Joint success in 50/50; maximum reward gap 0.0292 | Joint success in 0/50; no policy returned |
| 992,000 | Maximum reward gap below 0.0198 | Feasible policies in all 50 runs, but none meet the reward target |

At 496,000 row-equivalent samples, Figure 2 reports pointwise 95% Wilson intervals of $[0.929,1]$ for SCTL and $[0,0.071]$ for uniform sampling. The independent one-sided cost audit draws 4,096 observations from each of the seven cost-relevant factors, for 28,672 observations outside the training budget. It uses monotonicity in load and price to propagate intervals for the means to policy costs. At that budget, the main text reports a maximum simultaneous 95% upper cost bound of 0.4879, whereas Appendix D.2 reports it as below 0.4879. Both are below 0.55.

The discounted product CMDP directly estimates unknown local transition rows. It uses $\gamma=0.85$, a cost budget of 3.0, and a reward tolerance of 0.20. The methods plan over the same time-zero mixtures of 16 base policies, and each joint transition sample for the tabular baseline costs two primitive factor draws.

| Primitive factor draws | SCTL joint successes | Uniform factor joint successes | Adapted tabular baseline joint successes |
|---|---|---|---|
| 3,200 | 15/50 | 14/50 | 25/50 |
| 12,800 | 50/50 | 50/50 | 48/50 |
| 51,200 | 50/50 | 50/50 | 47/50 |
| 204,800 | 50/50 | 50/50 | 49/50 |

### Ablation Study

| Config | Metric | Note |
|---|---|---|
| IEEE-14, cost uses only two local factors | The all-transition strict schedule uses 29.3 times as many samples as SCTL | Budget accounting in the single-policy cone ablation (Figure D.2) |
| IEEE-14, cost includes all 80 remote factors | Ratio of 1.0; identical outputs | The safety cone covers the full model, so allocations coincide (Figure D.2) |
| Queue network, cost includes 5 remote queues | 34,320 versus 580,800 row-equivalent samples | First tested budgets with feasible outputs in all 50 runs for the two strict schedules; paired runs use the same estimates (Table D.3) |

### Key Findings

- The matched-budget IEEE-14 comparison isolates the sampling allocation. At lower budgets, no output means the tightened empirical feasible set is empty, not that the method returned an infeasible policy.
- Half the rows in the product CMDP are safety rows. The factored methods tie at the three largest budgets. At the smallest budget, the tabular baseline has more joint successes but 2 cost violations, versus none for either factored method; the comparison does not support a universal advantage over uniform sampling.
- The queue result concerns the budget needed for feasible outputs, not the joint success rate of a benchmark that estimates actual transition rows. The storage and queue studies use $\lceil N_{\mathrm{reward}}/\zeta^2\rceil$ for safety sampling, so they do not directly test the discount-factor exponents in the theorem.

## Highlights & Insights

- Locality comes from both the model and the controller. Analyzing each closed loop in the library can produce a smaller support than closing a graph with pooled policy dependencies.
- The precision needed for tightening depends on what feasibility repair costs in reward. When falling back on a Slater policy is costly, certification alone is not enough: sharper cost estimates are needed to stay near optimal. The lower bound turns this into a statistical identification requirement.
- When the scopes are uncertain, sampling from a conservative superset still works at a higher sample cost (Corollary 1). In contrast, truncating predecessor search at a finite depth can miss long-range effects.

## Limitations & Future Work

- The main theorem requires known scopes and signal tables, individually queryable transition rows, and a valid lower bound on the Slater margin. Missing a cost predecessor can invalidate the certificate; approximate factorization needs separate one-sided control of the cost error.
- Optimality is relative to feasible mixtures of the given library. The weight-space linear program is simple to state, but evaluating every base policy can be expensive. The appendix allows evaluation within a prescribed error and extends the statistical bound to larger policy classes via a finite cover, still assuming access to an appropriate planner.
- The storage and queue studies are simplified benchmarks evaluated from true distribution means, not online exploration or full dynamic deployments. Further work could measure trajectories needed for feasibility with online access and assess planning time and policy-library expressiveness separately.

## Related Work & Insights

- **vs Vaswani, Yang, and Szepesvári (2022)**: Both approaches tighten empirical costs to ensure true feasibility, but the tabular strict-feasibility rate incurs the Slater-sensitive cost at every joint state–action pair. SCTL localizes that cost to rows in the cost cones and uses a different query unit.
- **vs Chen et al. (2021)**: Both exploit local dependencies to reduce dimension. Chen et al. study regret and knapsack-style constraints in factored MDPs; SCTL addresses the sample complexity of learning feasible policies under discounted budgets and the specified generative access.

## Rating

- Novelty: 5/5. The closed-loop influence cones and separated lower bound explain why only some rows need fine estimation.
- Experimental Thoroughness: 4/5. Matched budgets, an independent cost audit, and a counterexample to consistent gains help interpret the results; the simplified control benchmarks limit generalization.
- Writing Quality: 4/5. The main argument is clear, though the appendix is useful for distinguishing theoretical precision from experimental budget accounting.
- Value: 4/5. The analysis informs sample allocation when local transitions can be queried and cost dependencies are sparse.
