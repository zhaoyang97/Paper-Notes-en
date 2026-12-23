---
title: >-
  [Paper Note] Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm
description: >-
  [ICLR 2027][Reinforcement Learning][Contextual Queueing Bandits] Proposes WISE, an anytime horizon-free algorithm achieving rate-optimal O~(t^-1/2) queue length regret under capacity slack without covariance lower bounds, alongside sharpened minimax lower bounds.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Contextual Queueing Bandits
  - Logistic Bandits
  - Queue Length Regret
date: 2026-12-19
content_hash: 01383ee03231747c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/) for clean math rendering, diagrams, and cross-venue search.

# Learning While Scheduling Jobs under Context-Dependent Service Rates: An Anytime Rate-Optimal Algorithm

**Conference**: ICLR 2027  
**arXiv**: [2610.06006](https://arxiv.org/abs/2610.06006)  
**OpenReview**: [https://openreview.net/forum?id=ZZ2jyq4qFC](https://openreview.net/forum?id=ZZ2jyq4qFC)  
**Area**: Reinforcement Learning  
**Keywords**: contextual queueing bandits, logistic bandits, queue length regret, anytime rate-optimal algorithm, capacity slack  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/](https://en.papernotes.org/ICLR2027/reinforcement_learning/learning_while_scheduling_jobs_under_context-dependent_service_rates_an_anytime_/)  

## TL;DR
This paper introduces WISE, an anytime horizon-free algorithm for contextual queueing bandits that achieves rate-optimal $\widetilde{\mathcal{O}}(t^{-1/2})$ queue length regret under a weaker capacity slack condition and no feature covariance lower bound, while also proving sharpened minimax lower bounds including the first $\epsilon^{-2}$ capacity-slack lower bound.

## Background & Motivation
In cloud computing clusters, call centers, and large language model (LLM) routing services, incoming jobs carry heterogeneous contexts whose service success probabilities depend jointly on the job and the assigned server and must be learned online from binary service outcomes. Contextual queueing bandits (CQB) formalize this problem with a logistic service-rate model and evaluate algorithms via queue length regret $R_t = \mathbb{E}[Q(t) - Q^*(t)]$ against an oracle that knows the true service probabilities. Prior decaying-regret results for CQB—including CQB-Opt, CQB-$\epsilon$, ACQB, and CQB-$\eta$-2—suffer from three major limitations: they either achieve a suboptimal $\widetilde{\mathcal{O}}(t^{-1/4})$ decay rate or require advance knowledge of a fixed horizon $T$ to reach $\widetilde{\mathcal{O}}(t^{-1/2})$, and all of them rely on two restrictive assumptions: context-wise slack (requiring the best service rate to exceed the arrival rate $\lambda$ uniformly for every context) and a strictly positive minimum eigenvalue of the feature covariance matrix.

Both assumptions frequently break down in practice. A queueing system remains stable whenever its expected incoming workload under best-server service falls below capacity (classical traffic intensity $\rho < 1$), even if difficult job contexts have best service probabilities below $\lambda$ and induce positive single-step queue-length drift. Likewise, when job features live in a lower-dimensional subspace, the minimum eigenvalue of the covariance matrix vanishes, invalidating uniform estimation guarantees built on random exploration. Meanwhile, real scheduling systems run indefinitely without a known horizon or known slack parameter $\epsilon$, making an anytime horizon-free guarantee essential.

The authors tackle both stability and learning bottlenecks simultaneously by shifting from raw queue length to a workload potential based on expected service attempts, and replacing covariance-dependent random exploration with elliptical potential counting over active confidence widths. **Core idea: design WISE (Widest Interval Selection with Elimination), combining randomized epoch-based confidence interval intersections with elimination and widest-interval selection, and analyze it via workload-potential drift and post-empty-round arrival uncertainty to achieve anytime $\widetilde{\mathcal{O}}(t^{-1/2})$ queue length regret under capacity slack without any covariance lower bound.**

## Method

### Overall Architecture
The system consists of a single queue holding waiting job contexts $\mathcal{X}_t$ and $K$ servers $[K]$. On each nonempty round, the learner picks a job-server pair $(x_t, k_t) \in \mathcal{X}_t \times [K]$, observes a Bernoulli departure $D(t) \sim \text{Bern}(p(x_t, k_t))$ with logistic rate $p(x,k) = \mu(\langle \boldsymbol{\phi}(x,k), \boldsymbol{\theta}^* \rangle)$, and then observes a new arrival $A(t) \sim \text{Bern}(\lambda)$ with context $X_t \sim \mathcal{D}$. WISE operates in a closed loop across nonempty rounds: it updates regularized logistic MLE confidence intervals and intersects them within randomly shifted doubling epochs, eliminates provably suboptimal pairs, serves the surviving pair with the widest confidence interval, and updates the design matrix and parameter estimate from the observed service outcome.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Waiting Queue X_t & History"] --> B["Workload Potential & Capacity Slack<br/>Weight jobs by 1/p*(x)"]
    B --> C["Randomized Epoch Interval Intersection<br/>Monotone within epochs, reset at boundaries"]
    C --> D["Elimination & Widest Interval Selection<br/>Filter to Z_t and pick max width"]
    D --> E["Service Execution & MLE Update<br/>Observe D(t), update theta_hat and V_t"]
    E -->|Post-empty arrivals + elliptical potential count| F["Bound E[g_t] & Anytime Regret R_t"]
```

### Key Designs

**1. Workload Potential & Capacity Slack: Replacing Raw Queue Length with Expected Service Attempts**

Under capacity slack $\epsilon := 1 - \lambda \mathbb{E}_{X \sim \mathcal{D}}[1/p^*(X)] > 0$, individual contexts may satisfy $p^*(x) < \lambda$, causing the raw queue length $Q(t)$ to exhibit positive expected drift even under optimal service choices. To restore uniform negative drift, the paper defines a normalized workload potential summing the expected number of service attempts needed by each waiting job on its best server:

$$W(t) = \underline{p} \sum_{x \in \mathcal{X}_t} \frac{1}{p^*(x)}$$

where $\underline{p} = \mu(-S)$ bounds service rates from below and gives $\underline{p} Q(t) \le W(t)$. Because serving any job on its best server removes an expected workload of exactly $\underline{p}$ regardless of its context, every nonempty round satisfies the drift bound:

$$\mathbb{E}[W(t+1) - W(t) \mid \mathcal{F}_t] \le -\epsilon \underline{p} + g_t$$

where $g_t = \mu(\langle \boldsymbol{\phi}_t^*, \boldsymbol{\theta}^* \rangle) - \mu(\langle \boldsymbol{\phi}_t, \boldsymbol{\theta}^* \rangle)$ is the departure rate gap. Whenever $g_t < \epsilon \underline{p}$, workload drifts strictly downward, completely eliminating the need for context-wise slack.

**2. Randomized Epoch Interval Intersection: Enforcing Monotonicity Without Permanent Error Propagation**

Without a covariance lower bound, translating historical observations into a pointwise bound on $\mathbb{E}[g_t]$ requires both interval widths $w_i(x,k)$ and the arrival-uncertainty probability $z_i(r)$ (the probability that a fresh job $X \sim \mathcal{D}$ has a candidate server wider than $r$) to be nonincreasing over time. WISE enforces this within each epoch by sequentially intersecting the confidence interval $\mathcal{I}_i(x,k)$ with all prior intervals from the same epoch; if an intersection ever becomes empty, both endpoints are frozen at the midpoint of the last nonempty intersection until the epoch ends, preserving nestedness.

Intersecting forever would allow a single low-probability invalid confidence interval to corrupt all future decisions. WISE therefore restarts intersections at doubling epoch boundaries $\tau_m = \lceil 2^{m-1+U_0} \rceil$ while keeping all past samples in $\widehat{\boldsymbol{\theta}}_t$ and $\mathbf{V}_t$. Crucially, the single initial random shift $U_0 \sim \text{Unif}(0,1)$ ensures that for any target round $t$, the probability of an epoch reset occurring shortly before $t$ is small, enabling the anytime guarantee without knowing $t$.

**3. Elimination & Widest Interval Selection: Linking Service Errors to Countable Wide-Interval Observations**

On each nonempty round, WISE retains the candidate set $\mathcal{Z}_t$ of waiting job-server pairs whose upper confidence bound is at least the largest lower confidence bound in the queue, and then selects $(x_t, k_t) \in \arg\max_{(x,k) \in \mathcal{Z}_t} [\overline{p}_t(x,k) - \underline{p}_t(x,k)]$. Under valid confidence bounds, the optimal pair survives elimination, which immediately yields $g_t \le 2 w_t$ and ties large departure rate gaps directly to wide selected intervals.

This rule drives a two-stage learning analysis via the elliptical potential count, which caps the number of rounds with $w_i > r$ in an interval of length $\ell$ by $\frac{d\beta_{t_2}^2}{2r^2}\log(1+\ell/(d\kappa))$ without any covariance assumption. In the coarse stage, combining this count with workload negative drift proves that long busy periods are unlikely and bounds $W(t)$. In the fine stage, whenever a new job arrives after an empty round, it is alone in the next round, so having any candidate wider than $r$ forces a wide-interval observation; combining this with workload telescoping and interval nestedness bounds $\mathbb{E}[z_i(r)]$, which is then traced back to the arrival time of the job served at round $t$ and plugged into a three-interval coupling decomposition of $R_t \le \sum_{i=1}^{t-1} \mathbb{E}[g_i q_{i,t}]$ to establish $\widetilde{\mathcal{O}}(t^{-1/2})$ regret.

### Loss & Training
After each nonempty round, WISE updates its parameter estimate $\widehat{\boldsymbol{\theta}}_t \in \mathcal{B} = \{\boldsymbol{\theta} \in \mathbb{R}^d : \|\boldsymbol{\theta}\|_2 \le S\}$ via constrained $L_2$-regularized logistic maximum likelihood:

$$\widehat{\boldsymbol{\theta}}_t = \arg\min_{\boldsymbol{\theta} \in \mathcal{B}} \left\{ \sum_{i=1}^{t} \left[-D(i)\log\mu(\langle \boldsymbol{\phi}_i, \boldsymbol{\theta} \rangle) - (1-D(i))\log(1-\mu(\langle \boldsymbol{\phi}_i, \boldsymbol{\theta} \rangle))\right] + \frac{\|\boldsymbol{\theta}\|_2^2}{2} \right\}$$

The design matrix evolves as $\mathbf{V}_t = \kappa \mathbf{I} + \sum_{i=1}^{t} \boldsymbol{\phi}_i \boldsymbol{\phi}_i^\top$ (remaining unchanged on empty rounds), with confidence radius $\beta_t = (\kappa/2)\sqrt{d\log(1 + t/(d\kappa)) + 4\log(t+1)} + \sqrt{\kappa}S$ where $\kappa^{-1} = \dot{\mu}(-S) = \dot{\mu}(S)$. Neither the horizon $T$ nor the normalized capacity slack $\epsilon$ is required as input.

## Key Experimental Results

### Main Results
The paper pairs its main theoretical guarantees (Theorems 6, 7, and 8) with a 9-setting simulation benchmark. The table below summarizes how WISE compares against prior CQB algorithms in assumptions and regret rates:

| Algorithm | Slack Assumption | Covariance Lower Bound | Horizon-Free | Queue Length Regret Upper Bound |
|-----------|------------------|------------------------|--------------|---------------------------------|
| CQB-Opt / CQB-$\epsilon$ (Bae et al., 2026a) | Context-wise slack | Required | No | $\widetilde{\mathcal{O}}(t^{-1/4})$ |
| ACQB (Bae et al., 2026b) | Context-wise slack | Required | Yes | $\widetilde{\mathcal{O}}(t^{-1/4})$ |
| CQB-$\eta$-2 (Bae & Lee, 2026a) | Context-wise slack | Required | No | $\widetilde{\mathcal{O}}(t^{-1/2})$ |
| **WISE (Ours)** | **Capacity slack (weaker)** | **Not required** | **Yes** | **$\widetilde{\mathcal{O}}(\epsilon^{-9/2}\underline{p}^{-4} d \sqrt{\lambda / t})$** |

On the lower-bound side, Theorem 7 sharpens the $\Omega(\lambda t^{-1/2})$ bound of Bae & Lee (2026a) to $\Omega(\min\{\lambda, \min\{d, \log K\}\sqrt{\lambda/t}\})$, improving the arrival-rate scaling and making dimension $d$ and server count $K$ explicit. Theorem 8 establishes the first capacity-slack lower bound for CQB, $\Omega(\min\{\epsilon^{-2}, \min\{d, \log K\}/(\epsilon^2 \sqrt{t})\})$, capturing how service errors persist for $\Theta(\epsilon^{-2})$ rounds under small slack.

### Ablation Study
Simulations evaluate WISE against 7 baselines (CQB-Opt, CQB-$\epsilon$, CQB-$\eta$-2, ACQB, Q-UCB, Q-ThS, and Random) across 9 regimes formed by normalized capacity slack $\epsilon \in \{0.05, 0.10, 0.15\}$ and slow-job violation probability $q = \mathbb{P}_{X \sim \mathcal{D}}(p^*(X) < \lambda) \in \{0, 0.15, 0.50\}$ ($d=5, K=10, \lambda=0.6, T=2000, S=10, \beta=100, \mathbf{V}_0=5\mathbf{I}_5$, 10 runs each):

| Evaluation Regime / Config | Distribution Setup | Reported WISE Performance | Note |
|----------------------------|--------------------|---------------------------|------|
| All 9 settings ($q \in \{0, 0.15, 0.50\} \times \epsilon \in \{0.05, 0.10, 0.15\}$) | Matched $\lambda \mathbb{E}[1/p^*(X)] = 1-\epsilon$ per column | **Best** mean regret (rounds 1–2000) in **5/9 settings**; **2nd-best** in remaining **4/9 settings** | Consistently strong across all slack and violation levels |
| Late-horizon convergence (rounds 1500–2000) | Covers pointwise ($q=0$) and violating ($q=0.15, 0.50$) regimes | Average queue length regret **< 1 in all 9/9 settings** | Approaches oracle even when half of contexts violate context-wise slack |
| Violation severity ($q=0 \to 0.15 \to 0.50$) | Low intervals $[0.57, 0.59]$ ($q=0.15$) and $[0.54, 0.58]$ ($q=0.50$) | Regret grows modestly as $\epsilon$ shrinks or $q$ rises, while remaining small | Confirms robustness under capacity slack alone |

### Key Findings
- **Reliable convergence when context-wise slack fails**: Even when 15% or 50% of arriving jobs have optimal service probabilities strictly below $\lambda=0.6$, WISE drives average queue length regret below 1 during rounds 1500–2000 across all three slack levels.
- **Empirical alignment with the $\epsilon^{-2}$ slack penalty**: Reducing $\epsilon$ from $0.15$ to $0.05$ noticeably amplifies transient regret and variance across algorithms, mirroring Theorem 8's mechanism where mis-scheduled jobs linger for $\Theta(\epsilon^{-2})$ rounds.
- **Practical benefit of horizon-free design**: Unlike CQB-$\eta$-2 (which forces random exploration for $t \le 0.3T$) or CQB-$\epsilon$ (which scales exploration by $T^{-1/2}$), WISE adapts naturally without horizon tuning and ranks first or second in overall mean regret across every tested setting.

## Highlights & Insights
- **Synergy of workload potential and elliptical potential count**: Measuring queue backlog via expected service attempts $W(t) = \underline{p}\sum 1/p^*(x)$ unlocks negative drift under capacity slack alone, while elliptical potential counting removes the covariance eigenvalue floor, enabling learning even on low-dimensional feature subspaces.
- **Post-empty-round arrival tracing breaks queue-state dependence**: Standard contextual bandit elimination analyses (such as BLCE) rely on fresh i.i.d. contexts each round, which fails in CQB because waiting jobs depend on past scheduling decisions; conditioning on jobs arriving after empty rounds and tracing them forward via nested intervals and short busy periods is the paper's central technical breakthrough.
- **Randomly shifted doubling epochs for anytime intersection**: Sampling $U_0 \sim \text{Unif}(0,1)$ once to set epoch resets at $\tau_m = \lceil 2^{m-1+U_0} \rceil$ preserves interval monotonicity within epochs while bounding the chance of a reset right before any target time $t$—a clean, reusable trick for other anytime online learning algorithms.

## Limitations & Future Work
- **Gap in capacity-slack dependence**: Theorem 6 scales as $\epsilon^{-9/2}$ whereas Theorem 8's lower bound scales as $\epsilon^{-2}$, leaving an $\epsilon^{-5/2}$ gap; furthermore, the $\underline{p}^{-4}$ and curvature $\kappa$ factors can grow large when minimum service probabilities are small or $S$ is large.
- **Per-round computational overhead**: Intersecting historical epoch intervals for every waiting job-server pair and solving a constrained logistic MLE on each nonempty round can become costly in large queues or long horizons; incorporating online second-order updates (e.g., Faury et al., 2022) or lazy updates is a natural next step.
- **Limited empirical scope**: Experiments are restricted to synthetic benchmarks ($d=5, K=10, T=2000$) using a fixed $\beta=100$ rather than the theoretical $\beta_t$, and do not yet evaluate real-world LLM routing traces, multi-server parallel service, or non-stationary arrivals.

## Related Work & Insights
- **vs CQB-$\eta$-2 (Bae & Lee, 2026a)**: Both achieve rate-optimal $\widetilde{\mathcal{O}}(t^{-1/2})$ queue length regret in $t$, but CQB-$\eta$-2 requires a known horizon $T$, context-wise slack, and a covariance lower bound; WISE is fully anytime and removes both structural assumptions.
- **vs ACQB (Bae et al., 2026b)**: ACQB introduced the first anytime guarantee for CQB via posterior sampling and random exploration, but at a slower $\widetilde{\mathcal{O}}(t^{-1/4})$ rate under stronger assumptions; WISE upgrades anytime CQB to $\widetilde{\mathcal{O}}(t^{-1/2})$ via elimination and widest-interval selection.
- **vs BLCE (Yu & Oh, 2026)**: BLCE also picks the highest-uncertainty surviving candidate in contextual bandits, but its proof assumes i.i.d. candidate sets each round; this paper shows why queue-history coupling breaks that step and resolves it through post-empty-round observations and workload bounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Delivers simultaneous breakthroughs in anytime rate-optimality, assumption relaxation (capacity slack, no covariance floor), and the first $\epsilon^{-2}$ CQB lower bound.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers 9 well-designed slack/violation regimes and 7 baselines, though limited to small synthetic setups and lacking a per-setting numerical table.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition of technical barriers and proof intuition in Section 3 alongside rigorous proofs.
- Value: ⭐⭐⭐⭐☆ Sets a strong theoretical benchmark for contextual queueing bandits with transferable analysis tools for online scheduling and LLM routing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Rate-Optimal Algorithm for Learning Adversarial Linear CMDPs](rate-optimal_algorithm_for_learning_adversarial_linear_cmdps.md)
- [\[ICLR 2027\] Revealing After Overwriting: An Exponential POMDP OPE Lower Bound under History-Dependent Logging](revealing_after_overwriting_an_exponential_pomdp_ope_lower_bound_under_history-d.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ICLR 2027\] Near-Optimal Reinforcement Learning with Multi-Step Transition Lookahead](near-optimal_reinforcement_learning_with_multi-step_transition_lookahead.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)

</div>

<!-- RELATED:END -->
