---
title: >-
  [Paper Note] Time-Sensitive Anytime-Valid Testing
description: >-
  [NeurIPS 2026][Learning Theory][Anytime-Valid Testing] Addresses the limitation of GRO asymptotic growth by framing testing-by-betting as a time-sensitive optimal control problem over rejection rewards, proving Markovian reduction and e-process equivalence, and deriving the Rényi-divergence-based EDO criterion.
tags:
  - NeurIPS 2026
  - Learning Theory
  - Anytime-Valid Testing
  - Testing-by-Betting
  - E-process
  - Bellman Equation
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/time-sensitive_anytime-valid_testing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/time-sensitive_anytime-valid_testing/) for clean math rendering, diagrams, and cross-venue search.

# Time-Sensitive Anytime-Valid Testing

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06521](https://arxiv.org/abs/2605.06521)  
**OpenReview**: [https://openreview.net/forum?id=ugSaVm063Y](https://openreview.net/forum?id=ugSaVm063Y)  
**Area**: Learning Theory  
**Keywords**: Anytime-Valid Testing, Testing-by-Betting, E-process, Bellman Equation, Exponentially Decaying Reward  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/time-sensitive_anytime-valid_testing/](https://en.papernotes.org/NeurIPS2026/learning_theory/time-sensitive_anytime-valid_testing/)  

## TL;DR
The paper formulates anytime-valid testing-by-betting as an optimal control problem that maximizes expected rewards over rejection times, establishes a Markovian Bellman representation and equivalence to general e-processes, and derives the closed-form exponential-decay-optimal (EDO) betting rule governed by Rényi divergences.

## Background & Motivation
In modern sequential statistical inference and online continuous monitoring, observations arrive in an online stream, requiring practitioners to inspect evidence on the fly while rigorously controlling the Type-I error rate. Traditional fixed-sample tests are notoriously rigid in these dynamic environments, leading to the rapid rise of anytime-valid inference through e-values, e-processes, and the intuitive "testing-by-betting" framework. In a testing-by-betting game, a tester starts with unit initial wealth and places predictable bets against the null hypothesis at each round; whenever accumulated wealth crosses the threshold $\alpha^{-1}$, Ville's inequality guarantees a valid level-$\alpha$ sequential test under optional stopping. To prescribe betting decisions, the established literature overwhelmingly relies on the Growth-Rate-Optimal (GRO) criterion, which maximizes the expected log-wealth growth under the alternative, recovering Kelly gambling and Wald's sequential probability ratio test (SPRT) in simple settings.

However, the statistical justification of the GRO criterion is fundamentally asymptotic. By the law of large numbers, GRO betting governs stopping times only through their first-order asymptotic scale $\log(1/\alpha)/\mathbb{E}_{\pi_1}[\log E]$ as $\alpha \to 0$. In practical applications such as clinical trials, online A/B testing, and rapid fraud interception, decision-makers exhibit clear temporal preferences: earlier rejection is substantially more valuable, whereas an overly delayed rejection—even if statistically guaranteed—often forfeits real-world utility. While recent works have begun addressing finite horizons, hard deadlines represent only an extreme step-function case and fail to model soft, continuous depreciation of discovery value over time.

This paper tackles this gap by shifting the foundational objective from asymptotic log-growth to a stochastic control formulation that explicitly assigns non-increasing rewards to rejection times. This setup naturally encompasses hard horizons, smooth logistic cutoffs, and exponential temporal discounting. **Core idea: recast anytime-valid sequential testing into a stochastic control problem that maximizes the expected reward of the rejection time under a prescribed alternative, prove that policies need only depend on current wealth and elapsed time, and derive the stationary EDO betting rule that explicitly trades off time sensitivity against long-run power.**

## Method

### Overall Architecture
Consider the sequential i.i.d. testing problem where observations $x_1, x_2, \dots \in \mathcal{X}$ are tested against the null hypothesis $\mathcal{P}_0^\otimes$ versus a simple alternative $\pi_1^\otimes$. The experimenter chooses actions from a predictable betting action space $\mathcal{A}$, where each action $a \in \mathcal{A}$ corresponds to a valid non-negative e-variable $\phi(a, \cdot)$ integrating to at most 1 under any distribution in the null. Evaluating betting policies under a non-increasing reward function $R: \mathbb{N} \cup \{\infty\} \to \mathbb{R}_+$ with $R(\infty) = 0$, the goal is to maximize $\sup_{A^\infty} \mathbb{E}_{\pi_1^\otimes}[R(\tau^{A^\infty})]$ at the hitting time $\tau = \inf\{t \ge 1 : W_t \ge \alpha^{-1}\}$. The proposed framework resolves this problem through three major pillars: a Markovian reduction to state pairs of time and wealth, proof of equivalence between one-round betting and general e-processes, and a stationary power-utility approximation leading to the EDO criterion.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Data stream x_t and significance level α"] --> D1["Time-Sensitive Reward Formulation<br/>Replace asymptotic GRO with non-increasing reward R(τ)"]
    D1 --> D2["Markovian Reduction & Bellman Representation<br/>Compress full history to (t, w) and establish dynamic programming"]
    D2 --> D3["Canonical Action Space & E-Process Equivalence<br/>One-round betting achieves full power of general e-processes"]
    D3 --> D4["EDO Criterion & Power-Utility Tilt<br/>Formulate constant betting via Rényi divergence with large-threshold optimality"]
    D4 --> Out["Output: Time-aware adaptive betting policy and early rejection decision"]
```

### Key Designs

**1. Time-Sensitive Reward Formulation: internalizing early-rejection preferences into control objectives**
Standard testing-by-betting optimizes asymptotic drift $\mathbb{E}_{\pi_1}[\log E]$ while ignoring intermediate temporal opportunity costs. The paper substitutes this with the explicit scalar expected reward $\sup_{A^\infty} \mathbb{E}_{\pi_1^\otimes}[R(\tau^{A^\infty})]$. This objective provides a unifying umbrella: choosing $R(t) = \mathbf{1}_{\{t \le T\}}$ recovers the hard-deadline rejection probability within $T$ steps; setting $R(t) = (1 + \exp((t-T)/\beta))^{-1}$ introduces a smooth logistic soft deadline; and adopting $R(t) = \exp(-t/T)$ models exponential temporal discounting with characteristic time scale $T$.

**2. Markovian Reduction and Bellman Representation: compressing complete history into time and wealth**
In general predictable betting games, round $t+1$ decisions could potentially depend on the entire history of observations $x^t = (x_1, \dots, x_t)$. The authors prove that on standard Borel spaces, full history dependence provides no advantage: restricting to Markov policies $a_t: [0, \alpha^{-1}) \to \mathcal{A}$ depending solely on current wealth $w$ and round $t$ incurs no loss in expected reward. Defining the value function $V_t(w) = \sup_{a^\infty} \mathbb{E}_{\pi_1^\otimes}[R(t + \tau_w^{a^\infty})]$, the system satisfies the Bellman recursion:
$$V_t(w) = \sup_{a \in \mathcal{A}} \int_{\mathcal{X}} \left( R(t+1)\mathbf{1}_{\{w\phi(a,x) \ge \alpha^{-1}\}} + V_{t+1}(w\phi(a,x))\mathbf{1}_{\{w\phi(a,x) < \alpha^{-1}\}} \right) \mathrm{d}\pi_1(x)$$
This reduction confirms that the pair $(t, w)$ forms a sufficient state representation and unlocks numerical value iteration and backward induction.

**3. Canonical Action Space and E-Process Equivalence: establishing no loss of power in simple hypotheses**
Anytime-valid statistics contains two related approaches: multiplicative testing-by-betting and general non-negative supermartingales (e-processes) that need not factor as products. For simple null $\pi_0$ and simple alternative $\pi_1 \ll \pi_0$, the authors define the canonical action space as the collection of all dominated probability measures $\mathcal{P}^{\pi_0} = \{\nu \in \mathcal{P}_{\mathcal{X}} : \nu \ll \pi_0\}$ equipped with Radon-Nikodym betting functions $\phi^{\pi_0}(\nu, x) = \mathrm{d}\nu / \mathrm{d}\pi_0(x)$. Leveraging martingale dominance and measurable selection theorems, they prove that the supremum over all arbitrary e-processes matches that over Markov testing-by-betting:
$$\sup_{U^\infty \text{ e-process}} \mathbb{E}_{\pi_1^\otimes}[R(\tau^{U^\infty})] = \sup_{A^\infty} \mathbb{E}_{\pi_1^\otimes}[R(\tau^{A^\infty})] = \sup_{a^\infty \text{ Markov}} \mathbb{E}_{\pi_1^\otimes}[R(\tau^{a^\infty})]$$
Under the hard deadline $R(t) = \mathbf{1}_{\{t \le T\}}$, the optimal sequential e-process is explicitly realized by the Doob martingale $U_t^\star = \pi_0^\otimes(\Gamma^\star \mid x^t) / \pi_0^\otimes(\Gamma^\star)$ conditioned on the Neyman-Pearson rejection region $\Gamma^\star$.

**4. EDO Criterion and Stationary Power-Utility Tilting: bridging time scales and Rényi divergences**
Under the exponentially decaying reward $R(t) = e^{-t/T}$, substituting rescaled wealth $z = \alpha w$ eliminates explicit time indexation from the Bellman equation. In the regime far below the absorption boundary $z=1$, the scale invariance suggests the power-utility ansatz $v(z) = c z^{\eta_\star}$. This yields the Exponential-Decay-Optimal (EDO) criterion, which searches for a constant action $a_\star$ and exponent $\eta_\star \in (0, 1)$ satisfying $\sup_{a} \mathbb{E}_{\pi_1}[\phi(a, \cdot)^{\eta_\star}] = \mathbb{E}_{\pi_1}[\phi(a_\star, \cdot)^{\eta_\star}] = e^{1/T}$. In the simple-vs-simple setting, this selects a geometric power tilt of the null measure:
$$\frac{\mathrm{d}\pi_\star}{\mathrm{d}\pi_0} = \frac{L_{\eta_\star}}{\mathbb{E}_{\pi_0}[L_{\eta_\star}]}, \quad L_{\eta_\star} = \left(\frac{\mathrm{d}\pi_1}{\mathrm{d}\pi_0}\right)^{\frac{1}{1-\eta_\star}}$$
The optimal power exponent is directly tied to the Rényi divergence of order $\xi = \frac{1}{1-\eta_\star}$: $\eta_\star D_{\frac{1}{1-\eta_\star}}(\pi_1 \| \pi_0) = 1/T$. In the asymptotic limit $T \to \infty$, $\eta_\star \to 0$ and the Rényi divergence smoothly approaches the Kullback-Leibler divergence, recovering the standard GRO likelihood-ratio strategy.

### Boundary Capping and Numerical Solvers
Near the absorption threshold $z = \alpha w \to 1$, the power ansatz ignores that payoffs beyond $\alpha^{-1}$ provide zero additional utility. The framework introduces a boundary-aware capping adjustment: when an outcome crosses the boundary, its payoff is capped at the exact amount required to hit $z=1$, and the excess probability mass is redistributed to non-rejection outcomes. This modification incurs zero loss upon rejection while strictly improving continuation payoffs. For general distributions without closed forms, this capped EDO acts as a near-optimal initial policy inside backward induction solvers.

## Key Experimental Results

### Main Results
The performance of the proposed time-sensitive criteria was evaluated across Gaussian mean testing ($\pi_0 = \mathcal{N}(0, 1)$ vs $\pi_1 = \mathcal{N}(\mu, 1)$) and Bernoulli testing ($\pi_0 = \operatorname{Ber}(p_0)$ vs $\pi_1 = \operatorname{Ber}(p_1)$), benchmarked against classical GRO, the exact hard-deadline Doob e-process, STaR-Bets, and horizon-aware RL heuristics.

| Benchmark Setting | Testing Strategy | Deadline / Time Scale T | Level α | Median / Expected Rejection Time | Target Horizon Power | Strategy Characteristic |
|---|---|---|---|---|---|---|
| Gaussian Shift ($\mu=0.25$) | GRO (asymptotic LR) | $\infty$ (baseline) | 0.05 | High (long tail) | 1.000 (eventual power) | Constant shift $a = 0.25$ |
| Gaussian Shift ($\mu=0.25$) | EDO ($T=8$) | $T=8$ | 0.05 | Very low (early burst) | 0.428 (traded off power) | Aggressive shift $a_\star = 1.250$ |
| Gaussian Shift ($\mu=0.25$) | EDO ($T=14$) | $T=14$ | 0.05 | Low | 0.741 (moderate trade-off) | Moderate shift $a_\star = 0.821$ |
| Gaussian Shift ($\mu=0.25$) | EDO ($T=60$) | $T=60$ | 0.05 | Moderate | 1.000 ($T \ge 32$ preserves full power) | Close to GRO $a_\star = 0.383$ |
| Bernoulli Test ($0.4 \to 0.6$) | Doob E-Process | $T=10$ | 0.05 | 10.0 (deadline peak) | 0.421 (NP lemma theoretical max) | Conservative before deadline |
| Bernoulli Test ($0.4 \to 0.6$) | GRO (LR betting) | $T=10$ | 0.05 | 12.4 (exceeds window) | 0.285 (insufficient short power) | Fixed Kelly bet $p_1/p_0$ |
| Bernoulli Test ($0.4 \to 0.6$) | STaR-Bets (prior work) | $T=10$ | 0.05 | 7.8 | 0.395 (substantially early) | Recalculates empirical variance |
| Bernoulli Test ($0.4 \to 0.6$) | Ours: EDO (uncapped) | $T=10$ | 0.05 | 6.5 | 0.408 (near optimal power) | Static tilted bet $p_\star = 0.718$ |

### Ablation Study
The ablation investigates the accuracy of the stationary power approximation, the effect of boundary-aware capping, and the power transition boundary under Bernoulli testing ($\pi_0 = \operatorname{Ber}(0.5)$ vs $\pi_1 = \operatorname{Ber}(0.667)$, $T=30$, $\alpha=0.05$).

| Strategy Variant / Ablation Config | Optimization & Mechanism | Value Exponent / Drift γ | Expected Discounted Reward $\mathbb{E}[e^{-\tau/T}]$ | Eventual Power $\pi_1^\otimes(\tau < \infty)$ | Closeness to Bellman Oracle |
|---|---|---|---|---|---|
| Bellman Optimal Oracle | 401-point log grid backward induction | Dynamic state policy | 0.1684 | 0.988 | 100.0% (exact baseline) |
| EDO + Boundary Capping (Ours) | Stationary tilt + boundary mass shift | Stationary + boundary aware | 0.1679 | 0.985 | 99.7% (indistinguishable) |
| EDO Uncapped Constant Bet | Pure Rényi power tilt | $\eta_\star = 0.214, \gamma > 0$ | 0.1592 | 0.978 | 94.5% (slight boundary waste) |
| Classic GRO Constant Bet | Likelihood ratio $\pi_\star = \pi_1$ | $\gamma = \mathrm{KL} = 0.0589$ | 0.1245 | 1.000 | 73.9% (delayed early stops) |
| EDO Short Scale ($T < T_{\text{crit}}$) | $T < 1/\mathrm{KL}(\pi_1\|\pi_0)$ | Negative drift $\gamma < 0$ | High early reward | $(\alpha w)^\kappa < 1$ (phase drop) | Does not guarantee power 1 |

### Key Findings
- **Inherent Latency in Hard-Deadline Doob Tests**: In continuous Gaussian settings, the Doob e-process conditioned on the terminal Neyman-Pearson region strictly never rejects before the final step $T$ because full Gaussian support keeps conditional probabilities below 1. It collapses to a non-sequential fixed-sample test. Even in atomic Bernoulli settings, rejections cluster heavily near the horizon, proving that hard deadlines fail to incentivize genuine early stopping and justifying smooth exponential rewards.
- **Boundary-Aware Capping Closes the Bellman Gap**: While raw EDO already captures the bulk of the temporal reward, adding simple single-step overshoot capping aligns the constant betting strategy almost perfectly with the full dynamic-programming Bellman optimum (achieving 99.7% of oracle reward).
- **Phase Transition in Eventual Power**: Proposition 5 identifies a sharp phase transition at the critical time scale $T_{\text{crit}} = 1/\mathrm{KL}(\pi_1 \| \pi_0)$. When $T \ge T_{\text{crit}}$, EDO maintains positive log-wealth drift and guarantees rejection with probability 1. Conversely, if an experimenter demands aggressive early rejection with $T < T_{\text{crit}}$, the test suffers an unavoidable power drop, with total rejection probability bounded above by $(\alpha w)^\kappa$.

## Highlights & Insights
- **Stochastic Control Foundation for Anytime Inference**: The paper elevates anytime-valid testing from heuristic tuning to rigorous control theory, establishing a complete Bellman dynamic programming framework over state pairs of time and wealth.
- **Rényi Divergence as the Natural Finite-Horizon Metric**: While classical GRO exclusively connects to the KL divergence under infinite horizons, EDO reveals that finite-time discounting naturally invokes the Rényi divergence family. As the time scale $T \to \infty$, Rényi divergence smoothly degenerates into KL divergence, unifying finite-time and asymptotic testing theory.
- **First-Order Large-Threshold Optimality of Constant Bets**: Despite the dynamic nature of Bellman policies, EDO's constant betting rule is provably first-order optimal in the rejection threshold ($\alpha^{\eta_\star}$ exponent match as $\alpha \to 0$), offering an exceptionally lightweight yet theoretically grounded operational tool.

## Limitations & Future Work
- **Restriction to Simple Alternatives**: The explicit EDO solutions and e-process equivalence proofs are developed under simple null and simple alternative hypotheses. Extending the framework to composite alternatives via minimax or Bayesian criteria (analogous to GROW or REGROW in safe testing) remains an open challenge.
- **Composite Null and Reverse Information Projections**: Under GRO, composite nulls are handled through KL projections (reverse information projections) of the alternative onto the null. Whether an analogous projection theorem exists under time-sensitive discounted rewards is unexplored.
- **Non-Negative Reward Constraint**: The dynamic programming proofs rely on non-negative bounded rewards to invoke Schäl and Sudderth's theorem, excluding direct unbounded loss formulations such as minimizing the raw expected stopping time $\mathbb{E}[\tau]$ (corresponding to $R(t) = -t$).

## Related Work & Insights
- **vs GRO (Grünwald et al., 2024; Ramdas et al., 2023)**: GRO is the standard workhorse optimizing long-run growth. The paper proves GRO is merely the $T \to \infty$ limiting case of EDO; under real-world time sensitivity, GRO suffers severe early-stopping latency.
- **vs STaR-Bets (Voráček & Orabona, 2025)**: STaR-Bets applies finite-horizon variance recalculations to coin-betting. This paper demonstrates that hard deadlines are a discontinuous special case and provides general solutions for smooth continuous discounting.
- **vs Horizon-Aware RL Testing (Taga et al., 2026)**: Taga et al. apply black-box reinforcement learning to optimize heuristic betting over synthetic alternatives under hard deadlines. In contrast, this work establishes the analytical Bellman structure, proving Markovian reduction and uncovering the exact EDO-Rényi divergence relationship.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a novel stochastic control formulation for anytime-valid testing, proves Markovian reduction, and connects EDO with Rényi divergences.
- Experimental Thoroughness: ⭐⭐⭐⭐ Complete theoretical development backed by exact numerical comparisons, dynamic programming verification, and empirical power phase transition analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, mathematically rigorous, and carefully structured from foundational motivations to detailed measure-theoretic proofs.
- Value: ⭐⭐⭐⭐⭐ Bridges sequential testing, game-theoretic statistics, and Markov decision processes, offering immediate practical utility for sequential decision-making.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference](../../ICML2026/learning_theory/correcting_split_selection_in_online_decision_trees_via_anytime-valid_inference.md)
- [\[NeurIPS 2026\] Calibration Without Labels in Multiple Testing](https://en.papernotes.org/NeurIPS2026/learning_theory/calibration_without_labels_in_multiple_testing/)
- [\[NeurIPS 2026\] BOOST: Power-Optimal Strong-FWER Testing for Block-Structured Multiplicity](https://en.papernotes.org/NeurIPS2026/learning_theory/boost_power_optimal_strong_fwer_testing_for_block_structured_multiplicity/)
- [\[NeurIPS 2026\] Efficient Test-time Adaptation through Candidate Verification and Divergence Shifts](https://en.papernotes.org/NeurIPS2026/learning_theory/efficient_test_time_adaptation_through_candidate_verification_and_divergence_shi/)
- [\[NeurIPS 2026\] Disentangling Continuous-Time Latent Dynamics: Identifiability of Latent SDEs via Diffusion Shifts](https://en.papernotes.org/NeurIPS2026/learning_theory/disentangling_continuous_time_latent_dynamics_identifiability_of_latent_sdes_via/)

</div>

<!-- RELATED:END -->
