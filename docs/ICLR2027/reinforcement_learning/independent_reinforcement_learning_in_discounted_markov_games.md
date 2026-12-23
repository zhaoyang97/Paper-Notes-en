---
title: >-
  [Paper Note] Independent Reinforcement Learning in Discounted Markov Games
description: >-
  [ICLR 2027][Reinforcement Learning][Independent RL] Proves no polynomial-time algorithm computes inverse-polynomially accurate sparse discounted CCE under ETH for PPAD and introduces Layered OOMD with quasi-polynomial convergence guarantees for full and partial feedback.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Independent Reinforcement Learning
  - Discounted Markov Games
  - Coarse Correlated Equilibrium
date: 2026-12-19
content_hash: 260d3e218a4a7778
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/) for clean math rendering, diagrams, and cross-venue search.

# Independent Reinforcement Learning in Discounted Markov Games

**Conference**: ICLR 2027  
**arXiv**: [2609.00504](https://arxiv.org/abs/2609.00504)  
**OpenReview**: [https://openreview.net/forum?id=vgtizm0RIC](https://openreview.net/forum?id=vgtizm0RIC)  
**Area**: Reinforcement Learning  
**Keywords**: Independent Reinforcement Learning, Discounted Markov Games, Coarse Correlated Equilibrium, Optimistic Online Mirror Descent, Computational Lower Bound  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/](https://en.papernotes.org/ICLR2027/reinforcement_learning/independent_reinforcement_learning_in_discounted_markov_games/)  

## TL;DR
For radically uncoupled learning in discounted general-sum Markov games, this paper proves under ETH for PPAD that no polynomial-time algorithm can compute inverse-polynomially accurate sparse coarse correlated equilibria (CCE), and complements this lower bound with Layered Optimistic Online Mirror Descent (Layered OOMD), the first structure-free independent algorithm achieving quasi-polynomial time and sample complexity under both full and trajectory-level partial feedback.

## Background & Motivation
Markov games are the standard mathematical framework for multi-agent reinforcement learning (MARL), where multiple agents interact over shared states and jointly influence both rewards and state transitions. In large-scale decentralized systems constrained by bandwidth, latency, or privacy, agents must often learn in a **radically uncoupled (independent)** fashion: each agent observes only its own local feedback without access to opponents' policies, losses, value functions, communication channels, or shared randomness. While external no-regret learning directly yields coarse correlated equilibria (CCE) in normal-form games, transferring this connection to general-sum Markov games breaks down because unilateral deviations alter future state and history occupancies, and those induced occupancy weights drift over time as opponents update their policies.

Existing positive guarantees for general-sum Markov games largely sidestep the radically uncoupled online-regret setting. Sample-based methods such as V-learning are decentralized during interaction, yet their equilibrium output relies on post-processing over the learning history and sampling a shared historical index during execution, providing no online regret guarantee during play. Similarly, SPoCMAR relies on shared random bits and restricts deviations to Markov policies, while the closest independent self-play precursor (Erez et al., 2025) handles only finite horizons, Markov deviations, and games where actions do not affect transition dynamics. On the hardness side, computing stationary Markov-CCEs in discounted stochastic games and achieving no-regret independent learning in finite-horizon general-sum Markov games are already known to be $\mathsf{PPAD}$-hard. Thus, whether (quasi-)efficient radically uncoupled algorithms exist for approximating CCE against **history-dependent (non-Markov) deviations** in general-sum discounted Markov games with action-dependent transitions—and where the true computational frontier lies—remained open.

The authors attack both sides of this question simultaneously by exploiting the geometric decay of discounting to truncate long- or infinite-horizon games to an effective logarithmic horizon $L_\varepsilon = O(\log(1/\varepsilon))$ and designing a time-scale-separated independent dynamic that stabilizes unknown history weights. **Core idea: combine a smoothed-entropy regularizer with a layer-wise increasing step-size schedule in Layered OOMD (plus a blocked exploration-floor variant for trajectory feedback) to obtain the first quasi-polynomial CCE guarantees in discounted general-sum Markov games via a horizon-truncation transfer principle, and match this barrier with an ETH-for-PPAD lower bound ruling out polynomial-time sparse discounted CCE computation.**

## Method

### Overall Architecture
The paper develops a unified pipeline that first solves undiscounted finite-horizon Markov games via independent self-play, transfers those guarantees to discounted games through horizon truncation, and matches the resulting complexity with a computational lower bound. Given target accuracy $\varepsilon$ and discount factor $\gamma \in (0,1)$, players construct an $L_\varepsilon$-step truncated discounted game $G_{\gamma,\bar{H}}^{[L_\varepsilon]}$ with $L_\varepsilon = \min\{\bar{H}, \lceil \log(\frac{2}{(1-\gamma)\varepsilon}) / \log(1/\gamma) \rceil\}$ and discounted stage costs $\gamma^{h-1}\ell_h^i$. On this truncated game, agents run independent self-play: Layered OOMD (Algorithm 1) when exact $Q$-functions are observed after each episode, or Blocked Layered OOMD (Algorithm 2) when only private trajectories are observed. Finally, each learned $L_\varepsilon$-step product Markov policy is extended beyond layer $L_\varepsilon$ by a fixed uniform reference policy $\bm{\pi}^{L_\varepsilon,\mathrm{ref}}$, yielding a sparse empirical distribution $\widehat{\Pi}$ that is an $\varepsilon$-approximate discounted CCE.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Discounted General-Sum Markov Game<br/>discount factor γ & accuracy ε"] --> B["Discounted Truncation & Transfer Principle<br/>L_ε-step truncated game, tail error ≤ ε/2"]
    B -->|Full feedback: exact Q| C["Layered Optimistic Online Mirror Descent<br/>smoothed entropy + layer-wise increasing steps"]
    B -->|Partial feedback: own trajectory| D["Blocked Estimation & Exploration Floor<br/>restricted simplex Δ_i^ζ + B-episode Q̂ blocks"]
    C --> E["Tail Policy Extension<br/>append uniform reference policy after L_ε"]
    D --> E
    E --> F["Output: Sparse Empirical Distribution<br/>ε-approximate discounted CCE (quasi-polynomial)"]
```

### Key Designs

**1. Discounted Truncation & Transfer Principle: Compressing Exponential Horizon Dependence into Quasi-Polynomial Complexity**

In infinite-horizon discounted Markov games, non-Markov nonstationary policies consist of infinitely many decision rules and cannot be output directly, while restricting to stationary policies hits $\mathsf{PPAD}$-hardness. Because future costs decay geometrically with $\gamma \in (0,1)$, truncating $G_{\gamma,\bar{H}}$ (covering both $\bar{H} < \infty$ and $\bar{H} = \infty$) to its first $L$ layers with stage costs $c_h^i(s,\bm{a}) = \gamma^{h-1}\ell_h^i(s,\bm{a})$ incurs a bounded tail error:

$$\tau_{L,\bar{H}}(\gamma) := \sum_{h=L+1}^{\bar{H}} \gamma^{h-1} \leq \frac{\gamma^L}{1-\gamma}.$$

Setting $L_\varepsilon = \min\{\bar{H}, \lceil \frac{\log(2/((1-\gamma)\varepsilon))}{\log(1/\gamma)} \rceil\} = O(\log(1/\varepsilon))$ guarantees $\tau_{L_\varepsilon,\bar{H}}(\gamma) \leq \varepsilon/2$. Theorem 3 establishes a feedback-agnostic transfer principle: any sequence of $L_\varepsilon$-step product Markov policies achieving $\varepsilon_{\mathrm{alg}}$ average external regret against history-dependent deviations on $G_{\gamma,\bar{H}}^{[L_\varepsilon]}$, once extended beyond layer $L_\varepsilon$ by a fixed uniform reference continuation $\bm{\pi}^{L_\varepsilon,\mathrm{ref}}$, forms an $(\varepsilon_{\mathrm{alg}} + \tau_{L_\varepsilon,\bar{H}}(\gamma))$-approximate discounted CCE over horizon $\bar{H}$. Because the finite-horizon regret bound's exponential dependence acts only on $L_\varepsilon = O(\log(1/\varepsilon))$, the overall episode and sample complexities become quasi-polynomial in $1/\varepsilon$ for every fixed $\gamma < 1$.

**2. Layered Optimistic Online Mirror Descent: Stabilizing Drifting History Weights via Smoothed Entropy and Time-Scale Separation**

By the weighted value-difference decomposition (Lemma 12), a player's regret against any history-dependent deviation $\mu^i \in \Pi_i^{\mathrm{gen}}$ equals the sum over layers $h \in [H]$ of local regrets weighted by the history-occupancy distribution $d_{t,h}^{i,\mu}(\tau_h)$ induced by $\mu^i$ and opponents' policies $\bm{\pi}_t^{-i}$. Since these weights are unknown and drift with opponents' updates, standard normal-form OOMD fails without explicit control of weight variation.

Algorithm 1 runs independent two-step optimistic mirror descent at every tuple $(i,h,s)$—predicting the played policy $x_{t,h}^{i,s}$ with $Q_{t-1,h}^i$ and updating the hidden iterate $\widetilde{x}_{t,h}^{i,s}$ after observing $Q_{t,h}^i$—equipped with two synergistic mechanisms. First, it uses a **smoothed negative-entropy regularizer** with shift $\lambda_i = 1/|A_i|$:

$$\Psi_i(x) := \sum_{a \in A_i} (x(a) + \lambda_i)\log(x(a) + \lambda_i), \quad D_i(x,y) = \sum_{a \in A_i} (x(a)+\lambda_i)\log\frac{x(a)+\lambda_i}{y(a)+\lambda_i}.$$

Unlike standard negative entropy, this shift yields a uniformly bounded Bregman diameter $B_i = O(\log(|A_i|+1))$ across the entire simplex $\Delta(A_i)$ together with $L_1$ strong convexity, enabling unbiased comparison against arbitrary pure or history-dependent policies while guaranteeing proximal Lipschitz policy stability $\|\pi_{t+1,h}^i(\cdot|s) - \pi_{t,h}^i(\cdot|s)\|_1 \leq 3\rho_i H \eta_h$. Second, it introduces a **layer-wise increasing step-size schedule**:

$$\alpha_h := \frac{3(H-h)+1}{3H+1}, \qquad \eta_h := \eta_0 T^{-\alpha_h}, \qquad h \in [H].$$

Because layer-$h$ history weights depend only on policy movement in earlier layers ($\mathrm{TV}_{i,h}^\mu \leq 3m\bar{\rho}HT\sum_{\ell < h}\eta_\ell$), assigning smaller step sizes to earlier layers and larger step sizes to deeper layers creates nested time-scale separation across the horizon. Combined with optimism—which replaces $Q$-magnitude penalties with consecutive differences $\|Q_t - Q_{t-1}\|_\infty^2 \propto \eta_H^2$—all error terms balance at $O(T^{(3H-2)/(3H+1)})$, yielding an $O(T^{-3/(3H+1)})$ approximate CCE rate (Theorem 1).

**3. Blocked Estimation & Exploration Floor: Extending Convergence Guarantees to Trajectory-Level Partial Feedback**

Under partial feedback, each player observes only its own sequence of states, actions, and scalar costs rather than exact $Q$-functions. Updating policies every episode would inject sampling noise that breaks optimistic stability, while rarely visited state-action pairs would suffer uncontrolled estimation variance.

Algorithm 2 (Blocked Layered OOMD) resolves both issues with two targeted modifications. First, mirror-descent steps are constrained to an exploration-floored simplex $\Delta_i^\zeta := \{x \in \Delta(A_i) : x(a_i) \geq \zeta/|A_i|\}$ with $\zeta_\varepsilon = \varepsilon/(8H^2)$. Under $(\kappa,\zeta_\varepsilon)$-reachability (Definition 7, requiring every state to be visited with probability at least $\kappa$ under any floored Markov profile), every $(s,a_i)$ pair is sampled reliably, while smoothing an arbitrary history-dependent comparator against the uniform policy adds at most $2\zeta H^2 \leq \varepsilon/4$ bias. Second, play is organized into $K$ blocks of $B$ episodes each: players hold their product Markov profile fixed across a block, form empirical Monte Carlo tail-cost averages $\widehat{Q}_{k,h}^i(s,a_i)$, and perform a single optimistic update at the end of the block. Choosing $B_\varepsilon = \lceil \frac{8A_{\max}}{\kappa\zeta_\varepsilon}(n_\varepsilon + u_\varepsilon) \rceil$ guarantees uniform $Q$-estimation accuracy $\xi_\varepsilon$ across all blocks with probability at least $1-\delta$, preserving the exact $(3H+1)/3$ horizon exponent with only polynomial sampling overhead (Theorem 2 and Corollary 2).

**4. Computational Lower Bound for Sparse Discounted CCE: Anchoring Quasi-Polynomial Optimality via Bimatrix Reduction**

To show that quasi-polynomial complexity is inherent rather than an artifact of Layered OOMD, Section 5 formalizes the search problem $(T,\varepsilon)\text{-}\mathsf{DiscSparseMarkovCCE}_\gamma^{\mathrm{gen}}$—which relaxes online independent learning and even permits centralized algorithms that output a $T$-element list of product Markov profiles—and proves that it admits no polynomial-time algorithm under ETH for PPAD (Theorem 5 and Corollary 3).

The reduction proceeds in two polynomial-time stages. First, Lemma 1 (building on Foster et al., 2023) encodes any $n \times n$ bimatrix game $\widehat{M}$ into a finite-horizon two-player Markov game $F_H(\widehat{M})$ of horizon $H = \Theta(\log n)$ such that a sparse CCE of $F_H(\widehat{M})$ recovers an approximate Nash equilibrium of $\widehat{M}$ in polynomial time. Second, Lemma 2 appends a zero-cost absorbing state after layer $H$ with discount factor $\gamma$ to form an infinite-horizon discounted game $\widetilde{F}_{H,\gamma}(\widehat{M})$, so that truncating any $\varepsilon$-approximate discounted CCE to the first $H$ layers yields an $(\varepsilon/\gamma^{H-1})$-approximate CCE of $F_H(\widehat{M})$. Because $H = \Theta(\log n)$, the inflation factor $\gamma^{-H+1}$ is polynomial in $n$ and is absorbed by choosing an inverse-polynomial accuracy $N^{-K}$. Consequently, any polynomial-time solver for sparse discounted CCE would compute an $\varepsilon_\star$-approximate Nash equilibrium of Rubinstein's (2016) hard bimatrix instances in polynomial time, contradicting the $n^{\log^{1-o(1)} n}$ lower bound under ETH for PPAD.

### Loss & Training
Both algorithms are tabular, model-free online learning dynamics governed by two-step optimistic mirror descent with smoothed negative-entropy Bregman divergence:

$$x_{t,h}^{i,s} = \operatorname*{argmin}_{x \in \mathcal{X}_i}\left\{\eta_h \langle \widetilde{Q}_{t-1,h}^i(s,\cdot), x \rangle + D_i(x, \widetilde{x}_{t-1,h}^{i,s})\right\}, \quad \widetilde{x}_{t,h}^{i,s} = \operatorname*{argmin}_{x \in \mathcal{X}_i}\left\{\eta_h \langle \widetilde{Q}_{t,h}^i(s,\cdot), x \rangle + D_i(x, \widetilde{x}_{t-1,h}^{i,s})\right\},$$

where $\mathcal{X}_i = \Delta(A_i), \widetilde{Q} = Q$ in full feedback (Algorithm 1), and $\mathcal{X}_i = \Delta_i^\zeta, \widetilde{Q} = \widehat{Q}$ indexed by block $k$ in partial feedback (Algorithm 2). Key hyperparameters follow the theoretical schedules: smoothing shift $\lambda_i = 1/|A_i|$, layer-wise step size $\eta_h = \eta_0 T^{-(3(H-h)+1)/(3H+1)}$ (with $T$ replaced by $K$ in blocks), exploration floor $\zeta_\varepsilon = \varepsilon/(8H^2)$, and effective truncation horizon $L_\varepsilon = \min\{\bar{H}, \lceil \log(2/((1-\gamma)\varepsilon))/\log(1/\gamma) \rceil\}$.

## Key Experimental Results

### Main Results
As a primarily theoretical contribution, the paper anchors its main results in complexity upper and lower bounds, complemented by numerical convergence curves (Figures 1 and 2; exact terminal numbers are not tabulated in the paper). The table below summarizes how the proposed algorithms and lower bounds compare against representative prior work:

| Setting / Method | Information Model | Deviation Class | Action-Dependent Transitions | Complexity / Convergence Guarantee |
|---|---|---|---|---|
| V-learning (Jin et al., 2023) | Decentralized (shared history index at execution) | Non-Markov | Yes | Polynomial sample complexity (no online regret guarantee) |
| SPoCMAR (Daskalakis et al., 2023) | Decentralized (shared random bits) | Markov | Yes | Polynomial sample and computational complexity |
| Erez et al. (2025) | Radically uncoupled | Markov | No (losses only) | Sublinear finite-horizon regret |
| Ours: Algorithm 1 (Full Feedback) | Radically uncoupled (no shared randomness) | History-dependent (non-Markov) | Yes | Finite-horizon $O(T^{-3/(3H+1)})$; discounted quasi-polynomial $T_\varepsilon \leq \mathrm{poly}(m, A_{\log}, L_\varepsilon, 1/\varepsilon)^{O(L_\varepsilon)}$ |
| Ours: Algorithm 2 (Partial Feedback) | Radically uncoupled (own trajectory only) | History-dependent (non-Markov) | Yes | High-probability quasi-polynomial samples $N_{\varepsilon,\bar{H},\delta}$ under $(\kappa,\zeta)$-reachability (same $O(L_\varepsilon)$ exponent + poly overhead) |
| Ours: Theorem 5 / Corollary 3 | Allows centralized sparse-list output | History-dependent (non-Markov) | Yes | Under ETH for PPAD, for every fixed $\gamma \in (0,1)\cap\mathbb{Q}$, no poly-time algorithm solves $(N^C, N^{-K})$-sparse discounted CCE |

### Ablation Study
Rather than neural module ablations, the paper validates its theoretical guarantees across four finite-horizon general-sum Markov games (varying player count, horizon, and strategic dynamics) under both feedback models, plus an infinite-horizon discounted linear-quadratic (LQ) zero-sum benchmark with a closed-form saddle-point value:

| Benchmark | Game Structure (Players / Actions / Horizon) | Feedback & Hyperparameters | Evaluation Metric & Observation |
|---|---|---|---|
| Markov Battle-of-the-Sexes Chain | $m=2, |A_i|=2, H=2$ ($\kappa=0.05$) | Full: $T=1000, \eta_0=0.5$; Partial: $K=1000, B=500, \zeta=0.05, \eta_0=0.1$ (20 runs) | History-dependent CCE Gap decreases smoothly under both feedback models with tight empirical std bands |
| Routing / Congestion Game | $m=2, |A_i|=2, H=3$ ($\kappa=0.05$) | Same as above | Congestion externalities handled cleanly; consistent CCE Gap decay for Algorithms 1 and 2 |
| Three-Player Public-Goods Game | $m=3, |A_i|=2, H=2$ ($\kappa=0.05$) | Same as above | Scales to 3-player general-sum interaction with steady CCE Gap reduction under both feedback regimes |
| Transition-Trap Game | $m=2, |A_i|=2, H=3$ ($\kappa=0.05$) | Same as above | Shortcut actions strongly shift transition probabilities toward trap states; layered schedule remains stable and convergent |
| Discounted LQ Zero-Sum Benchmark | $m=2$, 2 states, continuous actions on 9-point grid, $\gamma=0.90$ | Algorithm 1 on truncated horizon $H=20, T=1000, \eta_0=1.0$ | Value error $\mathrm{Err}_{T'}$ relative to closed-form infinite-horizon saddle-point value $J_0^\star(s_0)$ drops rapidly, validating Corollary 1 |

### Key Findings
- Across all four finite-horizon general-sum benchmarks—including games with strong action-dependent transition traps and three-player strategic coupling—both Algorithm 1 (evaluated every 50 episodes) and Algorithm 2 (evaluated every 50 blocks, i.e., 25,000 episodes, averaged over 20 seeds with $\pm 1$ std shading) show consistent monotonic decay of the history-dependent CCE gap, corroborating Theorems 1 and 2.
- Partial feedback requires substantially more raw episodes ($5 \times 10^5$ vs. $1000$) because each block freezes policies for $B=500$ episodes to control Monte Carlo $Q$-estimation variance, yet its block-wise convergence trajectory closely tracks full-feedback behavior with modest variance across runs.
- On the infinite-horizon discounted LQ zero-sum benchmark ($\gamma=0.90$), running Layered OOMD with a modest truncation horizon $H=20$ drives the time-averaged value close to the closed-form Bellman-Isaacs saddle-point value $J_0^\star(s_0)$, demonstrating the practical effectiveness of the discounted truncation principle.

## Highlights & Insights
- **Tight conceptual closure between upper and lower bounds**: Pairing the first structure-free quasi-polynomial independent learning algorithm for discounted general-sum Markov games with an ETH-for-PPAD lower bound ruling out polynomial-time algorithms establishes that quasi-polynomial complexity is essentially the fundamental barrier for decentralized discounted CCE computation.
- **Horizon-wise time-scale separation**: Unlike classical online learning schemes that increase step sizes across episodes to forget early variance, Layered OOMD increases step sizes across game layers $h$ (slow early layers, fast deep layers) to suppress upstream drift in unknown history-occupancy weights, while smoothed entropy supplies a uniformly bounded Bregman diameter without sacrificing unbiased comparison.
- **Modular discounted transfer principle**: Theorem 3 cleanly decouples finite-horizon regret analysis from infinite-horizon discounting using only geometric tail decay $\gamma^L/(1-\gamma)$ and a uniform tail continuation, so any future improvement to finite-horizon independent regret exponents automatically yields sharper quasi-polynomial bounds in discounted games.

## Limitations & Future Work
- **Quantitative gap between upper and lower bounds**: While the paper establishes quasi-polynomial upper bounds and rules out polynomial-time algorithms, the exact exponent dependence remains loose; pinning down the tight complexity of sparse discounted CCE is left open.
- **Reachability assumption and tabular scaling in partial feedback**: Algorithm 2 relies on $(\kappa,\zeta_\varepsilon)$-reachability across all states and tabular Monte Carlo estimation over long blocks $B_\varepsilon$, which is difficult to satisfy in large or continuous state spaces with sparse reachable branches.
- **Markov deviations and intermediate information models**: The hardness and algorithms target arbitrary history-dependent deviations under strict radical uncoupling; whether restricting to Markov deviations or allowing coordination weaker than shared randomness enables polynomial-time independent online learning remains an open direction.

## Related Work & Insights
- **vs Foster et al. (2023)**: They established $\mathsf{PPAD}$-hardness for sparse CCE and no-regret independent learning in undiscounted finite-horizon general-sum Markov games; this paper extends that reduction to fixed-discount infinite- and finite-horizon Markov games via absorbing-state padding and $\gamma^{-H+1}$ scaling, and supplies matching positive quasi-polynomial algorithms.
- **vs Erez et al. (2025)**: They also study radically uncoupled self-play, but only for finite horizons, Markov deviations, and games where actions do not affect transitions; this paper removes the transition-independence restriction, upgrades to history-dependent deviations, and covers discounted infinite horizons and partial feedback.
- **vs V-learning (Jin et al., 2023) & SPoCMAR (Daskalakis et al., 2023)**: Those methods achieve polynomial complexity by relying on shared historical index sampling or shared random bits and lack online regret guarantees for independently played product policies; this paper strictly enforces radical uncoupling at the cost of quasi-polynomial complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First work to simultaneously establish quasi-polynomial independent learning upper bounds and ETH-for-PPAD non-polynomial lower bounds for structure-free discounted general-sum Markov games.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Appropriate numerical validation for a theory paper across four episodic games and a closed-form discounted LQ benchmark, though exact numeric tables and baseline comparisons are absent.
- Writing Quality: ⭐⭐⭐⭐☆ Crisp formal definitions and an exceptionally clear three-step proof overview in the main text, with only minor notational typos (such as $\bar{L}$ in Corollary 2).
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational complexity landmark for decentralized MARL, with reusable stability tools (layered step-size separation and smoothed entropy) for multi-agent online optimization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Normal-Form Correlation in Markov Games](normal-form_correlation_in_markov_games.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)
- [\[ICML 2025\] Solving Zero-Sum Convex Markov Games](../../ICML2025/reinforcement_learning/solving_zero-sum_convex_markov_games.md)
- [\[ICLR 2027\] Mastering Atari 2600 Games With Discovered Options](mastering_atari_2600_games_with_discovered_options.md)
- [\[ICLR 2027\] Solving Robust POMDPs with Omega-regular Objectives via Partially Observable Stochastic Games](solving_robust_pomdps_with_omega-regular_objectives_via_partially_observable_sto.md)

</div>

<!-- RELATED:END -->
