---
title: >-
  [Paper Note] Regret Analysis of Retry-Based Bandits
description: >-
  [ICLR 2027][Reinforcement Learning][ReMax] First finite-time and asymptotic regret analysis of retry-based ReMax bandits, proving O(sqrt((M-1)KT log T)) regret and Lai-Robbins asymptotic optimality for M=2.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Multi-Armed Bandits
  - Regret Analysis
  - Retry-Based Exploration
date: 2026-12-19
content_hash: 08581cd2105ae012
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/) for clean math rendering, diagrams, and cross-venue search.

# Regret Analysis of Retry-Based Bandits

**Conference**: ICLR 2027  
**arXiv**: [2605.20854](https://arxiv.org/abs/2605.20854)  
**OpenReview**: [https://openreview.net/forum?id=sj9rADnnRU](https://openreview.net/forum?id=sj9rADnnRU)  
**Area**: Reinforcement Learning  
**Keywords**: multi-armed bandits, retry-based exploration, ReMax, regret analysis, asymptotic optimality  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/](https://en.papernotes.org/ICLR2027/reinforcement_learning/regret_analysis_of_retry-based_bandits/)  

## TL;DR
This paper presents the first frequentist regret analysis of the retry-based bandit algorithm ReMax, characterizing its optimal sampling distribution via an expected-improvement balance condition, proving an $O(\sqrt{(M-1)KT\log T})$ finite-time regret bound for any fixed retry budget $M \ge 2$, and establishing an asymptotic logarithmic bound within a factor of $M-1$ of the Lai–Robbins lower bound (and exact asymptotic optimality at $M=2$) on Gaussian instances with pairwise-distinct arm means.

## Background & Motivation
Classical stochastic multi-armed bandit algorithms balance exploration and exploitation by reasoning about the value of a single pull, as in optimism-based methods (UCB and KL-UCB), empirical divergence rules, and Thompson sampling (TS). A distinct exploration mechanism has recently gained traction in reinforcement learning and large language model reasoning: retry-based objectives such as ReMax, pass@$k$, and max@$k$, which evaluate the best outcome across multiple attempts rather than a single draw. Because taking the maximum over multiple trials rewards upper-tail upside, optimizing these objectives naturally encourages policies to allocate probability mass to uncertain actions.

Despite encouraging empirical evidence that ReMax adapts exploration to reward uncertainty in both reinforcement learning and bandit benchmarks, its theoretical regret properties have remained open. Prior analyses only showed that retry objectives induce exploration in deterministic-reward settings, leaving unclear whether posterior-based ReMax achieves sublinear or logarithmic regret under stochastic noise, how it compares asymptotically with TS and KL-UCB, and how the retry budget $M$ governs the exploration-exploitation trade-off.

To provide tractable theoretical insight into max@$k$-style optimization, the authors analyze posterior-based ReMax in Gaussian multi-armed bandits. **Core idea: exploit the concavity of the ReMax objective on the probability simplex to characterize its optimal sampling rule through an expected-improvement balance condition, decompose cumulative regret into a logarithmic saturation term and a dominant underestimation-recovery term, and show that when arm means are pairwise distinct, $M=2$ ReMax exactly matches the Lai–Robbins asymptotic lower bound.**

## Method

### Overall Architecture
The paper studies a $K$-armed Gaussian bandit with independent unit-variance rewards $\mathcal{N}(\mu_i, 1)$, uniquely optimal arm $\mu_1 > \mu_2 \ge \cdots \ge \mu_K$, and suboptimality gaps $\Delta_i := \mu_1 - \mu_i$. After pulling each arm once, the algorithm maintains the flat-prior Gaussian posterior $\Pi_{t-1} = \bigotimes_{i=1}^K \mathcal{N}(\hat{\mu}_i(t), 1/N_i(t))$. Given a fixed integer retry budget $M \ge 2$, ReMax solves a concave maximization over the simplex $\Delta^{K-1}$ to find a sampling distribution $\pi_t$ that maximizes the posterior expected maximum arm value over $M$ virtual draws, pulls $I(t) \sim \pi_t$, and updates the posterior. The paper builds a unified analysis connecting this sampling rule's KKT structure, posterior-variance adaptation, practical optimization, and finite-time/asymptotic regret bounds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Gaussian Posterior Π_{t-1}<br/>& Retry Budget M ≥ 2"] --> B["Expected-Improvement Balance Condition<br/>Maximize Expected Max of M Virtual Draws"]
    B --> C["Posterior-Variance Adaptation<br/>Marginal EI Captures Mean Gap & Upper Tail"]
    C --> D["ReMaxGrad & Exact M=2 Solver<br/>Compute Optimal π_t, Pull Arm & Update Posterior"]
    D -->|Next Round t+1| A
    D -->|Regret Analysis| E["Finite-Time & Asymptotic Regret Decomposition<br/>Saturation O(log T) + Underestimation Recovery"]
```

### Key Designs

**1. Expected-Improvement Balance Condition: Characterizing Optimal Sampling Distributions via Simplex KKT**

At each round, ReMax maximizes the expected best arm value over $M$ i.i.d. virtual draws $A_{1:M} \sim \pi$ under the current posterior:

$$J_{\mathrm{ReMax}}^{(M)}(\pi;\Pi_{t-1}) := \mathbb{E}_{\bm{\theta}\sim\Pi_{t-1}}\!\left[\mathbb{E}_{A_{1:M}\sim\pi}\!\left[\max_{m\in[M]}\theta_{A_m}\,\middle|\,\bm{\theta}\right]\right]$$

Crucially, if the same arm is drawn multiple times within $A_{1:M}$, it reuses the **same** posterior sample $\theta_i$ rather than resampling. Repeatedly selecting the same arm therefore yields zero marginal improvement over itself, structurally driving the optimizer to spread probability across distinct candidates. Using an order-statistic expansion, Proposition 1 proves that $J_{\mathrm{ReMax}}^{(M)}(\pi;\Pi_{t-1})$ is **concave** in $\pi$ on $\Delta^{K-1}$, making the simplex KKT conditions sufficient for global optimality. Defining the virtual baseline $W_{M-1} := \max_{m\in[M-1]}\theta_{A_m}$ and arm $i$'s posterior-averaged marginal expected improvement (EI) as $\bar{s}_{t,i} := \mathbb{E}_{\bm{\theta}, A_{1:M-1}}[(\theta_i - W_{M-1})_+]$, any optimal distribution $\pi_t$ equalizes $\bar{s}_{t,i}$ across all arms in $\mathrm{supp}(\pi_t)$, while every arm outside the support has $\bar{s}_{t,k}$ no larger than this common value. Unlike classical Bayesian optimization EI (which compares a new sample against the historical best across prior rounds), ReMax's EI measures how adding the $M$-th draw improves upon $M-1$ competing virtual draws within the *same* round.

**2. Posterior-Variance Adaptation: Accounting for Both Win Probability and Upper-Tail Magnitude**

For $M=2$, expanding the baseline draw reduces each arm's marginal EI to a weighted sum of pairwise improvements $\bar{s}_{t,i} = \sum_{j=1}^K \pi_{t,j} G_{ij}(t)$, where $G_{ii}(t)=0$ and, for $i \neq j$ under Gaussian posteriors,

$$G_{ij}(t) = \sigma_{ij}(t)\phi(\gamma_{ij}(t)) + \delta_{ij}(t)\Phi(\gamma_{ij}(t))$$

with $\delta_{ij}(t) = \hat{\mu}_i(t) - \hat{\mu}_j(t)$, $\sigma_{ij}^2(t) = 1/N_i(t) + 1/N_j(t)$, $\gamma_{ij}(t) = \delta_{ij}(t)/\sigma_{ij}(t)$, and standard normal density/CDF $\phi,\Phi$. Because the first term scales directly with the posterior standard deviation $\sigma_{ij}(t)$, an arm with a lower empirical mean can still retain substantial sampling probability if its posterior variance is large enough to offer upper-tail gains. Whereas Thompson sampling depends only on the posterior probability that an arm is optimal, ReMax weights arms by the *magnitude* of their potential improvement over the virtual maximum.

**3. ReMaxGrad & Exact $M=2$ Solver: Bridging Theoretical Policies and Practical Computation**

While the regret theorems assume exact maximization of $J_{\mathrm{ReMax}}^{(M)}$, general $M \ge 2$ requires a tractable numerical optimizer. ReMaxGrad parameterizes $\pi = \operatorname{softmax}(\bm{z})$ in logit space and runs up to $L$ inner Adam ascent steps per round. At each inner step, it draws $S$ independent posterior samples, computes the exact gradient of the inner virtual-action expectation for each sample (using Monte Carlo only for the posterior expectation), warm-starts logits from the previous round (while resetting Adam moments), and stops early when the sampled simplex KKT gap $\widehat{\mathcal{G}}_{t,\ell}(\pi) = \max_i \widehat{g}_{t,\ell,i} - \langle \pi, \widehat{\bm{g}}_{t,\ell} \rangle \le \xi$. For $M=2$, the objective simplifies to a concave quadratic program $J_t^{(2)}(\pi) = \pi^\top Q_t \pi$ with $Q_{t,ij} = \mathbb{E}[\max\{\theta_i,\theta_j\}]$ ($i\neq j$) and $Q_{t,ii} = \hat{\mu}_i(t)$. An active-set analytical solver computes $\pi_{t,\mathcal{A}}^\star = Q_{t,\mathcal{A}\mathcal{A}}^{-1}\mathbf{1} / (\mathbf{1}^\top Q_{t,\mathcal{A}\mathcal{A}}^{-1}\mathbf{1})$, providing an exact reference for recovery experiments and optimizer-error diagnostics.

**4. Finite-Time & Asymptotic Regret Decomposition: Explaining How Suboptimal-Arm Competition Delays Recovery**

Writing $r := M-1$, the finite-time proof (Theorem 1) splits rounds according to whether the optimal arm is underestimated ($\hat{\mu}_1(t) < \mu_1 - \varepsilon$). On non-underestimated rounds, once both arm 1 and a suboptimal arm $j$ exceed $O(\log T)$ pulls, EI balance suppresses $\pi_{t,j} \le 1/(2T)$, contributing only a logarithmic **saturation term**. The leading $O(\sqrt{(M-1)KT\log T})$ term comes from **underestimation recovery**: when suboptimal arms have equal or nearly equal means (e.g., $\mu_2 = \mu_3$), their mutual EI decays only at $t^{-1/2}$, sustaining their sampling probabilities and delaying the optimal arm's return to the support. Grouping underestimated rounds into blocks with fixed $N_1(t)=n$, the authors track the log-count potential $\Psi_t := \sum_{i=1}^K \log N_i(t)$, prove a conditional expected drift of at least $c e_n^2 / r$ (where $e_n$ is arm 1's posterior EI above $\mu_1-\varepsilon$), and cap block length via $\min\{T, B_T/e_n^2\} \le \sqrt{B_T T}/e_n$ before averaging over $\hat{\mu}_{1,n}$.

When all arm means are **pairwise distinct** ($\mu_1 > \mu_2 > \cdots > \mu_K$), Theorem 2 shows that mutual EI between well-sampled suboptimal arms decays *exponentially* instead of at $t^{-1/2}$. Integrating the Gaussian lower-tail density of $\hat{\mu}_{1,n}$ against the $1/\mathrm{EI}$ waiting-time bound proves that the total expected number of underestimated rounds is finite and independent of $T$ ($\mathbb{E}[\sum_{t=K+1}^\infty \mathbf{1}\{\hat{\mu}_1(t)\le b\}] < \infty$). Tightly controlling rounds where $N_1(t)$ is not yet much larger than $N_j(t)$ then yields the asymptotic bound:

$$\limsup_{T\to\infty}\frac{\mathbb{E}[N_j(T+1)]}{\log T} \le \frac{2(M-1)}{\Delta_j^2}, \qquad \limsup_{T\to\infty}\frac{\mathbb{E}[\mathrm{Reg}(T)]}{\log T} \le 2(M-1)\sum_{j=2}^K \frac{1}{\Delta_j}$$

Compared with the Lai–Robbins lower bound $2/\Delta_j^2$, ReMax's asymptotic coefficient is at most $M-1$ times optimal, and at $M=2$ it matches the lower bound exactly, establishing **asymptotic optimality**.

### Loss & Training
In the main experiments, ReMaxGrad uses a fixed inner budget with retry budgets $M \in \{2,3,4\}$, $S=50$ posterior samples per gradient step, $L=50$ maximum Adam steps per round, learning rate $\eta=0.02$, Adam parameters $(\beta_1,\beta_2,\epsilon_{\mathrm{Adam}})=(0.9, 0.999, 10^{-8})$, and sampled KKT tolerance $\xi=10^{-7}$. Posterior sampling and the gradient kernel run in `float32`, while posterior states, logits, Adam arithmetic, action probabilities, and regret diagnostics use `float64`.

## Key Experimental Results

### Main Results
The authors evaluate ReMaxGrad ($M \in \{2,3,4\}$) against Gaussian Thompson sampling (TS) and Gaussian KL-UCB on a fixed frequentist instance ($K=16$, evenly spaced means $\mu_i = 1.5 - 0.1(i-1)$, Lai–Robbins coefficient $C_{\mathrm{LR}} \approx 66.36$, $\varepsilon=0.02$, 100 trajectories) and 1,000 random $K=16$ instances ($\mu_i \stackrel{\mathrm{iid}}{\sim} \mathcal{N}(0,1)$, $\varepsilon=\min\{1,\Delta_{\min}/5\}$). The table below summarizes the reported comparisons and exact numerical diagnostics from the paper.

| Setting | Horizon / Protocol | ReMaxGrad ($M=2$) | ReMaxGrad ($M=3$) | ReMaxGrad ($M=4$) | Comparison vs. TS / KL-UCB |
|---|---|---|---|---|---|
| Fixed-instance total regret (Fig. 2a) | $K=16, t=20{,}000$ | Close to TS | Lowest mean cumulative regret | Higher than $M=3$ (non-monotonic) | $M=2,3$ competitive with TS |
| Fixed-instance log slope (Fig. 2c) | $5\times 10^7 \le t \le 10^8$ | Matches TS, KL-UCB, and $C_{\mathrm{LR}}\log t$ | Steeper slope (consistent with $M-1=2$) | Steepest slope (consistent with $M-1=3$) | TS largely overlaps ReMaxGrad ($M=2$) |
| Random-instance total regret (Fig. 3a) | 1,000 instances, $t=20{,}000$ | Comparable to TS, lower than KL-UCB | Comparable to TS, lower than KL-UCB | Similar to KL-UCB | $M=2,3$ outperform KL-UCB |
| Underestimation regret (Fig. 2b, 3b) | $t=20{,}000$ | Highest among ReMax | Lower than $M=2$ | Lowest (monotonically decreases with $M$) | Larger $M$ cuts underestimation but adds exploration cost |
| Exact vs. Approx. Solver (Fig. 6) | Fixed instance, 1,000 runs, $T=20{,}000$ | ReMaxGrad: **341.4** (median KKT gap $\approx 1.4\times 10^{-3}$) | — | — | Exact $M=2$: **309.4** (exact KKT gap $< 10^{-8}$) |

### Ablation Study
Two controlled three-arm experiments using the analytical $M=2$ solver isolate how suboptimal-arm separation $\delta$ and initial underestimation severity $q$ govern recovery, alongside the optimizer approximation study.

| Controlled Study | Configuration | Key Observation | Theoretical Link |
|---|---|---|---|
| Suboptimal separation (§4.4, Fig. 4) | $\bm{\mu}(\delta)=(1.5,1,1-\delta)$, $\delta \in \{0,0.05,0.1,0.2\}$, init $N_i=16$, $\hat{\mu}_1=0.8$, 10,000 runs/$\delta$ | Tied suboptimal arms ($\delta=0$) recover slowest; larger $\delta$ monotonically accelerates return to arm 1 | Confirms $t^{-1/2}$ mutual EI among tied suboptimal arms and the role of distinct means in Theorem 2 |
| Underestimation severity (§4.5, Fig. 5) | $\bm{\mu}=(1.0,0.9,0.8)$, $\sigma=0.1$, arm 1's first reward $x(q)=1+\sigma\Phi^{-1}(q)$, 31 log-spaced $q \in [10^{-7},10^{-2}]$, 1,000 runs/$q$ | Every trajectory returns before $10^8$ cap; mean waiting time $m(q)$ grows from tens to millions of rounds but slower than $1/q$ | Empirically supports $\int_0^1 m(q)\,dq < \infty$ (Eqs. 11–12) for finite expected waiting time |
| Optimizer approximation (App. D, Fig. 6) | Fixed instance, $T=20{,}000$, $L=50, S=50, \xi=10^{-7}$ | ReMaxGrad regret 341.4 vs. exact 309.4 (+32.0); median exact KKT gap drops to $1.4\times 10^{-3}$ | Fixed-budget SGD tracks exact ReMax closely with modest optimization overhead |

### Key Findings
- **Trade-off in retry budget $M$**: Increasing $M$ monotonically reduces underestimation regret $\mathrm{Reg}_{\mathrm{under},\varepsilon}(t)$, yet simultaneously amplifies the asymptotic logarithmic coefficient by $M-1$. Consequently, moderate $M$ (such as $M=3$ at $t=20{,}000$) can minimize finite-horizon regret, whereas $M=2$ is optimal at large horizons ($t \sim 10^8$).
- **Tied suboptimal arms prolong underestimation**: When suboptimal arms share the same mean ($\delta=0$), their slowly decaying mutual EI keeps them competing for probability mass, substantially delaying recovery of an underestimated optimal arm; separating their means speeds up recovery markedly.
- **Heavy delays under extreme initial underestimation**: Even with pairwise-distinct means and finite expected waiting time, pushing arm 1's initial draw deep into the lower tail (e.g., $q=10^{-7}$, vs. $x(0.01)\approx 0.767$) stretches the average return time from tens to millions of rounds, tracking close to the $1/q$ reference scale across the tested range.

## Highlights & Insights
- **Expected-improvement balance turns an implicit retry objective into an analyzable KKT law**: By proving simplex concavity of the nested best-of-$M$ objective, the paper reduces ReMax's sampling rule to equalizing marginal EI across the support—a structural characterization that can transfer directly to theoretical analyses of other best-of-$k$ and pass@$k$ policy-optimization methods.
- **Identifying mutual EI between suboptimal arms as the key recovery bottleneck**: Unlike Thompson sampling, ReMax's recovery speed depends not only on how severely the optimal arm is underestimated, but also on whether suboptimal arms are tied and sustain each other's sampling probabilities via $t^{-1/2}$ pairwise EI.
- **Proving Lai–Robbins asymptotic optimality for $M=2$**: Showing that a retry-based objective designed for multi-attempt performance achieves exact single-pull asymptotic optimality at $M=2$ provides a strong theoretical foundation for why max@$k$ and pass@$k$ objectives induce effective exploration in RL and LLM reasoning.

## Limitations & Future Work
- **Gap between finite-time and asymptotic bounds, plus the distinct-means assumption**: Theorem 1's $O(\sqrt{(M-1)KT\log T})$ bound is distribution-dependent (scaling as $\varepsilon^{-3}$, preventing direct conversion to a minimax bound), while the logarithmic bound in Theorem 2 requires pairwise-distinct arm means; whether ReMax retains $O(\log T)$ asymptotic regret when suboptimal arms tie remains open.
- **Exact-optimizer and Gaussian assumptions**: The theory assumes exact maximization of $\pi_t$ at every round and unit-variance Gaussian rewards, whereas ReMaxGrad uses a fixed $L=50$ inner budget (incurring 341.4 vs. 309.4 regret at $T=20{,}000$). Extending the analysis to approximate optimization error, sub-Gaussian or exponential-family rewards, and contextual/RL settings is a natural next step.
- **Practical mitigation of severe initial underestimation**: As shown in §4.5, extreme lower-tail draws can still trigger millions of rounds of delay despite finite expectation. Exploring variance inflation (noted in the author contributions) or annealing $M$ from a larger early budget down to $M=2$ could improve finite-time robustness while preserving asymptotic optimality.

## Related Work & Insights
- **vs. Thompson Sampling (Kaufmann et al., 2012; Agrawal & Goyal, 2017)**: TS samples arms according to their posterior probability of optimality and achieves asymptotic optimality without requiring pairwise-distinct suboptimal means; ReMax additionally incorporates the *magnitude* of upper-tail improvement over $M-1$ virtual draws, making its regret analysis substantially more coupled across arms and introducing an $M-1$ asymptotic factor for $M>2$.
- **vs. Classical Expected Improvement (Ryzhov, 2016; Snoek et al., 2012)**: Classical Bayesian optimization EI evaluates a single draw against the historical best across previous rounds and yields weaker bandit regret guarantees; ReMax's marginal EI compares the $M$-th draw against $M-1$ concurrent virtual draws in the same round, achieving Lai–Robbins optimality at $M=2$.
- **vs. Pass@$k$ / Max@$k$ LLM Reasoning Optimization (Tang et al., 2025; Chen et al., 2025; Walder & Karkhanis, 2025)**: Prior LLM reasoning studies empirically demonstrate that optimizing multi-attempt objectives improves exploration over pass@1, but lack regret guarantees; this paper formalizes the mechanism in a tractable bandit setting and clarifies the trade-off governed by the retry budget $M$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous finite-time and asymptotic regret analysis of retry-based ReMax bandits, proving exact Lai–Robbins optimality for $M=2$.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers fixed/random instances, $10^8$-round asymptotic slopes, suboptimal-arm separation, tail waiting times, and exact vs. ReMaxGrad diagnostics; adding non-Gaussian rewards or adaptive-$M$ schedules would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear structure, intuition, and proof sketch that spotlight the exact mechanism behind suboptimal-arm competition.
- Value: ⭐⭐⭐⭐ Provides a solid theoretical foundation and actionable budget trade-off insights for retry-based exploration in RL and LLM reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] An analysis of Mirror-Descent Soft Actor-Critic](an_analysis_of_mirror-descent_soft_actor-critic.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)
- [\[ICLR 2027\] Factorization Regret mediates compositional generalization in latent space](factorization_regret_mediates_compositional_generalization_in_latent_space.md)
- [\[ICLR 2027\] From Dueling Bandits to Episodic MDPs: Learning with Adversarial Preference Feedback](from_dueling_bandits_to_episodic_mdps_learning_with_adversarial_preference_feedb.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)

</div>

<!-- RELATED:END -->
