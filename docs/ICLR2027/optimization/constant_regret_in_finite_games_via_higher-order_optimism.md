---
title: >-
  [Paper Note] Constant Regret in Finite Games via Higher-Order Optimism
description: >-
  [ICLR 2027][Optimization & Theory][Higher-Order Optimism] Proposes HOOD, an uncoupled, horizon-free OFTRL variant combining a discounted (N+1)-th order predictor with lifted entropic regularization to achieve O(N^3 log^2 K) constant individual regret in arbitrary finite games.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Higher-Order Optimism
  - Learning in Games
  - Constant Regret
date: 2026-12-19
content_hash: cd2ad4866a4ea923
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/) for clean math rendering, diagrams, and cross-venue search.

# Constant Regret in Finite Games via Higher-Order Optimism

**Conference**: ICLR 2027  
**arXiv**: [2609.04113](https://arxiv.org/abs/2609.04113)  
**OpenReview**: [https://openreview.net/forum?id=3LkAAAp6uA](https://openreview.net/forum?id=3LkAAAp6uA)  
**Area**: Optimization & Theory  
**Keywords**: learning in games, higher-order optimism, constant regret, lifted entropic regularization, OFTRL  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/](https://en.papernotes.org/ICLR2027/optimization/constant_regret_in_finite_games_via_higher-order_optimism/)  

## TL;DR
This paper introduces HOOD, an uncoupled and horizon-free full-information learning rule that pairs a geometrically discounted $(N+1)$-th order optimistic predictor with a custom lifted entropic regularizer to guarantee $\mathcal{O}(N^3\log^2 K)$ individual regret uniformly over time in any $N$-player, $K$-action finite normal-form game, yielding $\mathcal{O}(1/T)$ convergence to coarse correlated equilibria.

## Background & Motivation
In adversarial online learning against Nature, no algorithm can beat the $\mathcal{O}(\sqrt{T})$ external regret lower bound. When all players in a repeated normal-form game follow smooth iterative learning rules, however, their strategies evolve gradually and the resulting payoff sequences become predictable. Extrapolation-based rules such as Optimistic Follow-The-Regularized-Leader (OFTRL) exploit this predictability to obtain $\mathcal{O}(1)$ regret in two-player zero-sum games, and later works extended constant regret to structured classes including variationally stable, potential, and harmonic games. In arbitrary multiplayer general-sum games, where no variational structure is available, small updates by one player can amplify oscillations in others through multilinear payoff couplings. Over the past decade, individual regret guarantees for uncoupled learning in general games progressed from $\mathcal{O}(T^{1/4})$ (Syrgkanis et al.) to $\mathcal{O}(\mathrm{polylog}(T))$ (Daskalakis et al.) and $\mathcal{O}(\log T)$ (Farina et al.; Soleymani et al.), leaving open whether the final logarithmic horizon dependence can be eliminated altogether.

Two tightly coupled obstacles stood in the way of constant regret in arbitrary games. First, while the classical RVU (Regret bounded by Variation in Utilities) inequality provides a negative Bregman movement term, individual external regret can be negative; summing across players allows large negative regrets of some players to mask positive regrets of others, preventing the RVU inequality from bounding total Bregman movement. Lifting the strategy space to include the origin resolves the sign issue by replacing external regret with its nonnegative positive part $[\mathrm{Reg}_i(T)]_+$, yet a naive lift breaks the delicate cancellation between the choice map's Jacobian and local Bregman coercivity as the lifted mass $\lambda \to 0$. Second, fully absorbing multiplayer payoff couplings requires expanding temporal differences up to order $N+1$, but ordinary finite differences $\Delta^{N+1}$ incur an exponential $2^{N+1}$ operator norm blowup in the number of players.

Rather than analyzing an existing first-order algorithm post hoc, this paper co-designs the optimistic predictor and the lifted regularizer around a finite-termination expansion. **Core idea: embed a geometrically discounted $(N+1)$-th order finite difference $e_i = \sigma^{N+1}\Delta^{N+1}g_i$ directly into the optimistic predictor to avoid $2^{N+1}$ blowup, and pair it with a lifted entropic regularizer containing $\sqrt{\lambda}h(x)$ and $-3L\sqrt{\lambda(1-\lambda)}$ so that the mass factor $\lambda$ cancels exactly in repeated-player terms, closing the prediction-error-versus-Bregman-movement loop uniformly in $T$.**

## Method

### Overall Architecture
HOOD (Higher-Order Optimism with Discounting) operates in the deterministic full-information setting for any $N$-player finite game with up to $K$ pure actions per player and payoffs normalized to $[-1, 1]$. Each player maintains only its own centered payoff vectors $g_{i,s} = v_{i,s} - u_i(x_s)\mathbf{1}$ and past predictions $m_{i,s}$, using a static step size $\eta$ and discount factor $\delta = N/(N+1)$ with no dependence on the horizon $T$. At every round, the Discounted Higher-Order Optimistic Predictor forms the extrapolation $m_{i,t}$ and adds it to the cumulative score; Lifted Entropic Regularization maps the optimistic score to a mixed strategy $x_{i,t} = Q(\eta y_{i,t-1/2})$ via a 1D mass optimization and temperature-scaled softmax; after playing and observing $v_{i,t}$, an optional Adversarially Robust Switching Rule checks whether realized regret exceeds the theoretical constant cap and permanently switches to an adversarial no-regret rule if opponents deviate.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Centered Payoff & Prediction History<br/>Cumulative Score y_{i,t-1}"] --> B["Discounted Higher-Order Optimistic Predictor<br/>(N+1)-th Order Recurrence for m_{i,t}"]
    B --> C["Lifted Entropic Regularization<br/>1D Mass Solve + Scaled Softmax Q(.)"]
    C --> D["Play x_{i,t}, Observe v_{i,t}<br/>Update g_{i,t} and y_{i,t}"]
    D --> E["Adversarially Robust Switching Rule<br/>Check Reg_i(t) vs Constant Cap B"]
    E -->|Within Cap: Next Round| A
    E -->|Exceeded: Permanent Switch| F["Adversarial No-Regret Rule<br/>e.g. Hedge"]
```

### Key Designs

**1. Discounted Higher-Order Optimistic Predictor: finite-depth termination without exponential blowup**

Standard OFTRL predicts using only the previous payoff, leaving a first-order prediction error that cannot absorb higher-order multiplayer couplings in general-sum games. Simply switching to an ordinary $(N+1)$-th order finite difference $\Delta^{N+1}$ solves termination at the cost of a $2^{N+1}$ sequence-norm blowup. HOOD instead defines its prediction at round $t$ via a discounted $(N+1)$-th order binomial recurrence with discount factor $\delta = \frac{N}{N+1}$ (zero-padded for $k \le 0$):

$$m_{i,t} = \sum_{k=1}^{N+1}(-1)^{k+1}\binom{N+1}{k}\left[(1-\delta^k)g_{i,t-k}+\delta^k m_{i,t-k}\right]$$

Letting $e_{i,t} = g_{i,t} - m_{i,t}$ denote the prediction error and $(\sigma w)_t = \sum_{k=0}^\infty \delta^k w_{t-k}$ the discounted sum operator, this recurrence satisfies the exact identity $e_i = \sigma^{N+1}\Delta^{N+1}g_i$. In the analysis, the authors define $\kappa_p = \sigma^{N+1}\Delta^{N+1-p}$ so that $\kappa_p = \kappa_{p+1}\Delta$ peels off one ordinary time difference per level. Because payoffs are multilinear, each difference exposes strategy variations $\Delta x_j = r_j + J_j g_j - J_j \Delta e_j$: Taylor remainders $r_j$ and error terms $J_j \Delta e_j$ are immediately controlled by Bregman movement or total prediction error energy $E(T)$, leaving only $J_j g_j$ to continue. Crucially, whenever a newly exposed variation belongs to a player whose Jacobian already appears in the product, the repeated-player bound absorbs it immediately. Every continuing branch must therefore introduce a fresh player label; since there are only $N$ players, the expansion terminates completely after at most $N$ levels. Meanwhile, discounting keeps the sequence operator norm of $(\sigma\Delta)^q$ bounded by $4(N+1)$ rather than $2^q$, so $\|\kappa_p w\|_{\ell_2} \le 4(N+1)^{p+1}\|w\|_{\ell_2}$. Because each continuing level adds at most $3p(N-p)$ branches while gaining a Jacobian of norm at most $2\eta$, choosing $0 < \eta \le \frac{1}{60(N+1)^3}$ forces geometric contraction across levels and bounds $\sqrt{E(T)}$ in terms of $\sqrt{P(T)+G(T)}$.

**2. Lifted Entropic Regularization: enforcing nonnegative regret while preserving mass cancellation**

On the standard probability simplex, external regret can be negative, blocking the RVU inequality from bounding the aggregate Bregman movements $P(T)+G(T)$. Following Farina et al., HOOD lifts the feasible set to $\mathcal{K} = \{z \in \mathbb{R}_+^K : \langle \mathbf{1}, z \rangle \le 1\}$, representing every nonzero $z \in \mathcal{K}$ uniquely as $z = \lambda x$ with mass $\lambda \in (0, 1]$ and mixed strategy $x \in \mathcal{X}_K$. Because centered payoffs satisfy $\langle x_{i,t}, g_{i,t} \rangle = 0$, the lifted comparator regret equals $[\mathrm{Reg}_i(T)]_+ \ge 0$, immediately yielding $P(T)+G(T) \le \frac{N\Omega}{\eta} + \eta E(T)$. However, a naive lift $\psi_0(\lambda x) = \lambda h(x) + \varphi(\lambda)$ leaves the normalized choice map as an unscaled softmax whose Jacobian does not shrink as $\lambda \to 0$, whereas its Bregman coercivity bound degrades as $1/\lambda$, causing repeated-player terms to blow up as $\eta^3/\lambda$.

HOOD resolves this singularity with a tailored lifted entropic regularizer (where $h(x)=\sum_\alpha x_\alpha \log x_\alpha$ is negative entropy, $L = 4 + \log K + \frac{1}{4}\log^2 K$, and $\psi(0)=0$):

$$\psi(\lambda x) = (\lambda + \sqrt{\lambda})h(x) - 3L\sqrt{\lambda(1-\lambda)}$$

Conditional on the optimal mass $\lambda$, maximizing over $x$ yields the closed-form temperature-scaled choice map $Q(y) = \mathrm{softmax}\!\left(\frac{\sqrt{\lambda}}{1+\sqrt{\lambda}}y\right)$, so each iteration requires only a simple 1D scalar maximization to find $\lambda$. Analytically, the extra $\sqrt{\lambda}h(x)$ term scales the choice-map Jacobian down by $\sqrt{\lambda}$ ($\|J_{i,t'}\|_{\infty\to 1}^2 \lesssim \eta^2 \lambda_{i,t-1}$). Simultaneously, the $-3L\sqrt{\lambda(1-\lambda)}$ term paired with the logarithmic moment bound $\mathrm{Var}_x(\log x) \le L-2$ ensures $1$-strong convexity in $\ell_1$ on $\mathcal{K}$ and tightly controls mass sensitivity ($|D\lambda(y)[q]| \lesssim \lambda^{3/2}\|q\|_\infty$ and $|D\log\lambda(y)[q]| \le \frac{1}{4}\|q\|_\infty$), making masses comparable across the $N+1$ steps of the expansion. As a result, the $\eta/\lambda_{i,t-1}$ factor from strategy movement and the $\eta^2\lambda_{i,t-1}$ factor from the existing Jacobian cancel cleanly to $\eta^3$. Jacobian differences and Taylor remainders are likewise bounded by lifted Bregman divergence, allowing the prediction error bound and lifted RVU inequality to close into the horizon-free bounds $E(T) < 62^2(N+1)^6 L$ and $[\mathrm{Reg}_i(T)]_+ < \frac{3L}{\eta}$.

**3. Adversarially Robust Switching Rule: achieving adversarial no-regret without sacrificing self-play constant regret**

Higher-order optimism relies on all players following smooth dynamics and can incur linear regret against arbitrary adversaries. Exploiting the fact that HOOD's self-play regret is bounded uniformly in $T$ by the explicit constant $B = \frac{3}{\eta}\left(4 + \log K + \frac{1}{4}\log^2 K\right)$, the authors wrap Algorithm 1 in a one-time switching rule: player $i$ monitors its realized regret $\mathrm{Reg}_i(t)$ and, at the first round $\tau_i$ where $\mathrm{Reg}_i(\tau_i) > B$, permanently switches to a freshly initialized adversarial no-regret rule (such as Hedge) from round $\tau_i+1$ onward.

When all players adopt this wrapper, no switch can ever occur: if some player switched, letting $\tau = \min_j \tau_j$ be the earliest switching round, the trajectory up to round $\tau$ coincides with unswitched HOOD self-play, where Theorem 1 guarantees $\mathrm{Reg}_j(\tau) \le B$ for every player, contradicting the trigger condition. Against arbitrary deviations by opponents, regret prior to $\tau_i$ is at most $B+2$ and post-switch regret grows as $o(T)$, delivering both $\mathcal{O}(1)$ self-play regret and $\limsup_{T\to\infty}\mathrm{Reg}_i(T)/T \le 0$ adversarial robustness.

## Key Experimental Results

Note: This is a purely theoretical paper without empirical simulations. The tables below summarize the paper's main theoretical comparison across uncoupled learning algorithms in arbitrary finite games (Table 1) and a structural ablation of HOOD's core design ingredients (Sections 4.1, 4.3, 4.5, and Appendix D).

### Main Results

| Algorithm / Work | Individual Regret Bound | Parameter Tuning | CCE Convergence Rate |
|---|---|---|---|
| Syrgkanis et al. (2015) | $\mathcal{O}(\sqrt{N}\log K \cdot T^{1/4})$ | static, depends on $N$ and $T$ | $\mathcal{O}(T^{-3/4})$ |
| Daskalakis et al. (2021) | $\mathcal{O}(N\log K \cdot \log^4 T)$ | static, depends on $N$ and $T$ | $\mathcal{O}(\log^4 T / T)$ |
| Farina et al. (2022) | $\mathcal{O}(NK\log T)$ | static, depends on $N$ only | $\mathcal{O}(\log T / T)$ |
| Soleymani et al. (2025) | $\mathcal{O}(N\log^2 K \cdot \log T)$ | adaptive, depends on $N$ and $K$ | $\mathcal{O}(\log T / T)$ |
| Liu et al. (2026) [ECHO-OFTRL] | $\mathcal{O}(N^{21}\log^4 K)$ (uniform in $T$) | static, depends on $N$ and $K$ | $\mathcal{O}(1/T)$ |
| **HOOD (Ours)** | **$\mathcal{O}(N^3\log^2 K)$ (uniform in $T$)** | **static, depends on $N$ and $K$** | **$\mathcal{O}(1/T)$** |

### Ablation Study

| Config | Theoretical Outcome | Note |
|---|---|---|
| Full HOOD ($\eta = \frac{1}{60(N+1)^3}$, $\delta = \frac{N}{N+1}$) | $\sup_{T\ge 1}\mathrm{Reg}_i(T) \le 45(N+1)^3[16+4\log K+\log^2 K]$ | full algorithm; horizon-free constant regret and $\mathcal{O}(1/T)$ CCE rate |
| w/o Lifting (standard simplex $\mathcal{X}_K$) | Cannot bound $P(T)+G(T)$ from RVU | signed external regret can be negative, allowing cross-player cancellation |
| Naive lift $\psi_0(\lambda x)=\lambda h(x)+\varphi(\lambda)$ | Repeated-player bound degrades to $\eta^3/\lambda$ | diverges as $\lambda\to 0$ without $\sqrt{\lambda}h(x)$ Jacobian damping |
| w/o Discounting (plain difference $\Delta^{N+1}$) | Operator norm blows up to $\|\Delta^{N+1}w\|_{\ell_2} \le 2^{N+1}\|w\|_{\ell_2}$ | introduces exponential $N$-dependence in step size and regret |
| w/o Switching Rule (Algorithm 1 only) | Self-play $\mathcal{O}(1)$ only; no adversarial guarantee | adding the cap-$B$ switch preserves self-play $\mathcal{O}(1)$ and adds $o(T)$ adversarial regret |

### Key Findings
- The main guarantee is fully explicit with concrete constants: for any static step size $0 < \eta \le \frac{1}{60(N+1)^3}$, every player incurs regret at most $\frac{3L}{\eta}$ uniformly over all $T \ge 1$; setting $\eta = \frac{1}{60(N+1)^3}$ yields $45(N+1)^3[16+4\log K+\log^2 K] = \mathcal{O}(N^3\log^2 K)$, where the step size itself depends only on $N$ (while $K$ enters through $L$ in the regularizer).
- Compared to the prior state of the art $\mathcal{O}(N\log^2 K \log T)$ (Soleymani et al., 2025), HOOD removes the last $\log T$ factor completely while retaining $\log^2 K$ action dependence, at the cost of an extra $N^2$ factor in the number of players.
- Against the concurrent independent work ECHO-OFTRL (Liu et al., 2026), which obtains $\mathcal{O}(N^{21}\log^4 K)$ via an $N$-stage EMA filter cascade and recursive weighted variation analysis, HOOD sharpens the player dependence by 18 powers of $N$ (to $N^3$) and halves the log-action exponent (to $\log^2 K$) through its direct $(N+1)$-th order recurrence and fresh-label algebraic expansion.
- The regularizer range satisfies $\Omega \le \frac{13}{6}L = \mathcal{O}(\log^2 K)$, and computing the lifted mirror map reduces to a single smooth 1D optimization over $\lambda \in (0, 1)$ followed by a closed-form softmax.

## Highlights & Insights
- **Combinatorial termination via fresh player labels**: Encoding $N+1$ discounted differences directly into the prediction error forces every uncontrolled expansion branch to introduce a previously unseen player index; because there are only $N$ players, the expansion terminates cleanly in $N$ steps without asymptotic approximation.
- **Exact $\lambda$-cancellation in lifted regularization**: Adding $\sqrt{\lambda}h(x)$ scales the choice-map Jacobian by $\sqrt{\lambda}$, while $-3L\sqrt{\lambda(1-\lambda)}$ stabilizes the mass derivative ($|D\log\lambda| \le \frac{1}{4}\|\cdot\|_\infty$); together they make $\eta^2\lambda \cdot \eta/\lambda = \eta^3$ cancel identically, offering a reusable blueprint for boundary-safe lifted mirror maps.
- **Discounted difference operators beat $2^N$ blowup**: Pairing $\Delta$ with geometric discounting $\delta = N/(N+1)$ compresses the $\ell_2$ norm of $(N+1)$-fold differences from exponential $2^{N+1}$ to polynomial $\mathcal{O}((N+1)^{p+1})$, a technique directly applicable to higher-order smoothness proofs in multi-agent dynamics.
- **Zero-overhead adversarial hardening**: Because self-play regret has an explicit horizon-free ceiling $B$, a single threshold-triggered permanent switch upgrades HOOD to adversarial $o(T)$ robustness without ever triggering under self-play.

## Limitations & Future Work
- **Step-size scaling and $N^3$ dependence**: The admissible step size $\eta \le \frac{1}{60(N+1)^3}$ is small for large $N$, producing an $\mathcal{O}(N^3\log^2 K)$ regret bound with leading constant $45(N+1)^3$; closing the gap toward $\mathcal{O}(N\log K)$ remains an open problem.
- **Restricted to deterministic full-information finite games**: The guarantee requires exact mixed payoff vector feedback in finite normal-form games and does not directly cover bandit/noisy feedback, general convex games, or stronger notions like swap regret.
- **Higher per-step complexity than classical OFTRL**: HOOD requires storing an $(N+1)$-step history window and solving a 1D mass optimization each round; whether simpler first-order OFTRL updates can achieve constant regret under a suitable regularizer remains open.
- **No numerical experiments**: The paper does not include empirical evaluations to test whether much larger step sizes work in practice or how HOOD compares empirically against Optimistic Hedge and ECHO-OFTRL on benchmark games.

## Related Work & Insights
- **vs Liu et al. (2026) [ECHO-OFTRL]**: Both concurrent, independent papers combine lifted simplex regularization with geometrically stabilized higher-order differences to achieve constant individual regret in arbitrary finite games. ECHO-OFTRL builds an $N$-stage EMA cascade analyzed via time-domain filters and recursive weighted variation ($\mathcal{O}(N^{21}\log^4 K)$), whereas HOOD uses a direct $(N+1)$-th order recurrence and an explicit term-by-term fresh-label expansion to obtain a much tighter $\mathcal{O}(N^3\log^2 K)$ bound.
- **vs Daskalakis et al. (2021), Farina et al. (2022), and Soleymani et al. (2025)**: These works established the higher-order smoothness and lifted-simplex toolkit that brought general-game regret down to $\mathcal{O}(\mathrm{polylog}(T))$ and $\mathcal{O}(N\log^2 K \log T)$. HOOD builds directly on both ideas but shifts higher-order differences from a post-hoc trajectory property into the predictor itself, eliminating the final $\log T$ factor.
- **vs Rakhlin & Sridharan (2013) [Classical OFTRL]**: Classical first-order OFTRL achieves $\mathcal{O}(1)$ regret in zero-sum, potential, and harmonic games, but lacks the higher-order damping needed for general multiplayer couplings; HOOD generalizes the OFTRL blueprint to higher-order discounted prediction with mass-compensated lifting.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a long-standing open question in game-theoretic learning by achieving horizon-free constant regret in arbitrary finite games through an elegant co-design of higher-order discounted optimism and lifted regularization.
- Experimental Thoroughness: ⭐⭐⭐☆☆ As a pure theory paper, the proofs are complete with explicit constants and clear comparative tables, though numerical experiments illustrating practical step sizes and empirical trajectories are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Section 4 provides an exceptionally clear roadmap of the four proof pillars before deferring technical lemmas to the appendices.
- Value: ⭐⭐⭐⭐⭐ Completes the $\sqrt{T} \to T^{1/4} \to \mathrm{polylog}(T) \to \log T \to \mathcal{O}(1)$ progression for uncoupled learning in general games and establishes a clean analytical framework for future tightenings.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] A Single-Loop, Constant-Batch First-Order Penalty Method for Stochastic Bilevel Optimization](a_single-loop_constant-batch_first-order_penalty_method_for_stochastic_bilevel_o.md)
- [\[ICLR 2027\] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences](from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence.md)
- [\[ICLR 2027\] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games](altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
