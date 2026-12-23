---
title: >-
  [Paper Note] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps
description: >-
  [ICLR 2027][Optimization & Theory][Halpern Iteration] Develops Markovian PAGE-Halpern along a single trajectory, cutting sample complexity from O~(eps^-5) to O(eps^-3) in Hilbert spaces and O~(eps^-3) in general Banach spaces with high-probability guarantees.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Halpern Iteration
  - Non-Expansive Operators
  - Markovian Stochastic Approximation
  - Variance Reduction
date: 2026-12-19
content_hash: 7611a9027d78512c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/) for clean math rendering, diagrams, and cross-venue search.

# A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps

**Conference**: ICLR 2027  
**arXiv**: [2608.15966](https://arxiv.org/abs/2608.15966)  
**OpenReview**: [https://openreview.net/forum?id=yDXgQtI0tf](https://openreview.net/forum?id=yDXgQtI0tf)  
**Area**: Optimization  
**Keywords**: Halpern iteration, non-expansive maps, Markovian stochastic approximation, Banach spaces, variance reduction  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/](https://en.papernotes.org/ICLR2027/optimization/a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps/)  

## TL;DR
This paper develops Markovian PAGE-Halpern for approximating fixed points of non-expansive operators along a single continuing Markov trajectory, reducing sample complexity from $\tilde{O}(\epsilon^{-5})$ for a direct block baseline to $O(\epsilon^{-3})$ in Hilbert spaces and $\tilde{O}(\epsilon^{-3})$ in general finite-dimensional Banach spaces, alongside matching high-probability guarantees via an auxiliary smooth norm.

## Background & Motivation
Many stochastic approximation (SA) algorithms reduce to fixed-point iterations for an operator observed only through noisy samples. While contractive operators enjoy a mature finite-sample theory because every exact update strictly shrinks the distance to a unique fixed point, non-expansive operators—ubiquitous in average-reward and distributional reinforcement learning (RL)—lack strict contraction drift and may admit multiple fixed points, allowing sampling errors to persist without geometric attenuation. Deterministic Halpern iteration addresses this regime by anchoring every update to an initial point $x_0$, achieving an $O(1/N)$ last-iterate residual in Hilbert spaces while selecting a specific fixed point.

Extending Halpern iteration to samples drawn from a single continuing Markov chain exposes two core obstacles. First, oracle errors do not have zero conditional mean at block boundaries, and consecutive blocks remain coupled through the chain state; a naive block-minibatch scheme that re-estimates the operator from scratch at every step must grow its block sizes as $k_n = n^4$ to keep the weighted perturbation sum $O(\log N)$, incurring an $\tilde{O}(\epsilon^{-5})$ sample complexity. Second, although recursive variance reduction such as PAGE can be paired with the $1/2$-cocoercivity of $F = I - T$ in Hilbert spaces to reach $O(\epsilon^{-3})$, the sup and block-sup norms standard in RL have no inner-product structure, rendering cocoercive quadratic potentials unavailable.

The authors sidestep inner-product geometry by shifting recursive estimation back from the residual map $F = I - T$ to the non-expansive operator $T$ itself, while using the Poisson equation at predictable stopping times to control Markovian bias and variance without discarding burn-in segments. **Core idea: pair same-state recursive variance reduction (Markovian PAGE) along one uninterrupted trajectory with a displacement-level Halpern residual bound, achieving $\tilde{O}(\epsilon^{-3})$ last-iterate sample complexity directly in the original Banach norm and matching high-probability bounds through an auxiliary smooth norm.**

## Method

### Overall Architecture
The algorithm targets fixed points of a non-expansive operator $Tx := \sum_{y \in \mathcal{Y}} \pi(y) H(x,y)$ in a finite-dimensional normed space $(\mathbb{R}^d, \|\cdot\|)$, using observations from one uninterrupted ergodic Markov chain $(Y_t)_{t \ge 0}$. At each step, the iterate $x_n$ is updated via the anchored Halpern recursion, after which a coin flip with probability $p_n = \min\{1, 2/(n+1)\}$ selects either a refresh block or a same-state difference block on the continuing trajectory to recursively update the operator estimator $v_n$. On the analysis side, a stopping-time Poisson decomposition, a displacement-level Halpern bound, and smooth-norm martingale concentration sequentially establish expected Hilbert-space, expected Banach-space, and high-probability Banach-space guarantees.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuing Markov Trajectory Y_t<br/>and Anchor x_0"] --> B["Halpern Anchored Update<br/>x_n = (1-β_n)x_0 + β_n v_{n-1}"]
    B -->|with prob p_n| C["Markovian PAGE Refresh Block<br/>length S_{1,n} single-point avg"]
    B -->|with prob 1-p_n| D["Markovian PAGE Difference Block<br/>length S_{2,n} same-state diff"]
    C --> E["Stopping-Time Poisson Decomposition<br/>bounds conditional bias & 2nd moment"]
    D --> E
    E --> F["Displacement-Level Halpern Bound<br/>converges in original Banach norm"]
    F -->|high-probability path| G["Auxiliary Smooth-Norm Concentration<br/>yields 1-η confidence guarantee"]
```

### Key Designs

**1. Markovian PAGE Refresh and Same-State Difference Blocks: Shrinking $O(n^4)$ Block Costs via Iterate Displacement**

A direct block-minibatch baseline treats operator errors at consecutive iterates as unrelated, forcing block lengths $k_n = n^4$ to drive single-step errors to $O(n^{-2})$ and resulting in $\tilde{O}(\epsilon^{-5})$ total samples. Exploiting multi-point oracle access—where a single observed Markov state $Y$ can be evaluated at two query points $x_n$ and $x_{n-1}$ (as in Bellman backups on an observed transition)—the estimator alternates between two consecutive trajectory blocks: with probability $p_n = \min\{1, 2/(n+1)\}$ it averages $H(x_n, Y_{\tau+i})$ over a refresh block of length $S_{1,n}$, and with probability $1 - p_n$ it updates recursively via $v_{n-1} + \frac{1}{S_{2,n}}\sum_{i=1}^{S_{2,n}}[H(x_n, Y_{\tau+i}) - H(x_{n-1}, Y_{\tau+i})]$ over a difference block of length $S_{2,n}$.

In Hilbert spaces, applying this recursive estimator to $F = I - T$ plugs directly into the $1/2$-cocoercive residual potential, improving complexity from $\tilde{O}(\epsilon^{-5})$ to $O(\epsilon^{-3})$. Crucially, the difference-block length $S_{2,n}$ scales with $\|x_n - x_{n-1}\|^2$; as Halpern anchoring shrinks consecutive displacements at rate $O(1/n)$, most iterations require short difference blocks while maintaining $\mathbb{E}[\|v_n - Tx_n\|_2^2] \le 100\delta^2/(n+1)$.

**2. Stopping-Time Poisson Decomposition: Handling Continuing-Trajectory Dependence Without Burn-In**

Because every block begins at the exact state left by the previous PAGE update, samples within a block are neither stationary nor independent of prior coin flips and iterates, and block lengths $S_{1,n}, S_{2,n}$ are random variables measurable with respect to the stopping time $\tau$. Classical mixing-time arguments discard burn-in segments at each block boundary to suppress bias, which wastes transitions and complicates coupling with adaptive block lengths.

Instead, the authors apply a stopping-time Poisson-equation decomposition to any zero-stationary-mean function $g$, splitting the block sum into a martingale difference sum and a boundary term depending only on the first and last states. This yields a conditional second moment bounded by $C_{\mathrm{V}}\|g\|_{2,\pi}^2 / S$ and a conditional bias bounded by $C_{\mathrm{B}}\|g\|_{2,\pi} / S$. Blocks can therefore start immediately at $\tau$ with zero burn-in; temporal dependence contributes only a lower-order $O(\epsilon^{-5/2})$ boundary term and mixing-dependent constants without degrading the leading $\epsilon^{-3}$ exponent.

**3. Displacement-Level Halpern Residual Bound: Replacing Cocoercivity in General Banach Spaces**

In sup and block-sup norms common to RL, $F = I - T$ is no longer cocoercive and Hilbert quadratic potentials break down. The authors therefore redirect the PAGE estimator $v_n$ to track $Tx_n$ directly under the inexact Halpern recursion $x_n = (1-\beta_n)x_0 + \beta_n v_{n-1}$ with $\beta_n = n/(n+1)$, and prove a displacement-level residual bound (Theorem 2.5) valid in any finite-dimensional Banach space under only non-expansiveness and iterate stability:

$$
\mathbb{E}\bigl[\|x_N - Tx_N\|\bigr] \le \frac{\kappa_1(1 + \log(N+1))}{N+1} + \frac{1}{N+1}\sum_{n=1}^{N} n\sqrt{q_n} + r
$$

where $\Delta_n := \beta_n U_n - \beta_{n-1}U_{n-1}$ is the increment of the scaled estimation error, $\mathbb{E}[\|\Delta_n\|^2] \le q_n$, and $r \ge \mathbb{E}[\|U_N\|]$. Unlike perturbation-level bounds that demand pointwise control of $\sum_{n=1}^N n\mathbb{E}[\|U_n\|]$, this inequality only requires controlling error *increments*, matching the structure of recursive PAGE updates. Converting Euclidean estimator bounds to the working norm introduces only the norm ratio $\mu_{\|\cdot\|} := \sup_{z\neq 0}\|z\|/\|z\|_2$, which satisfies $\mu_{\|\cdot\|} \le 1$ for sup and block-sup norms and thus incurs no dimension-dependent penalty. The resulting Banach-space complexity is $\tilde{O}(\epsilon^{-3})$, with the sole logarithmic overhead coming from the deterministic Halpern harmonic term.

**4. Auxiliary Smooth-Norm Concentration: High-Probability Guarantees for Non-Smooth Geometries**

Upgrading expected bounds to a $1-\eta$ high-probability guarantee requires vector-valued martingale concentration, which relies on $\kappa_s$-smoothness of the norm and cannot be applied directly to non-smooth geometries such as $\|\cdot\|_\infty$. Without altering the operator's native non-expansiveness norm, the authors measure the recursive estimator in an auxiliary $\kappa_s$-smooth norm $\|\cdot\|_s$ satisfying $\|z\| \le \alpha_s\|z\|_s$, establish simultaneous high-probability bounds on all block errors and increments via a smooth-norm Poisson decomposition, and map the result back through $\alpha_s$ into a deterministic pathwise displacement bound.

For the sup norm $\|\cdot\|_\infty$, choosing $\|\cdot\|_s = \|\cdot\|_q$ with $q = \max\{2, \lceil \log(\max\{e, d\}) \rceil\}$ gives $\alpha_s = 1$, $\|z\|_q \le e\|z\|_\infty$, and smoothness constant $\kappa_s = q - 1 = O(\log d)$. Under pathwise stability, the algorithm achieves $\|x_N - Tx_N\| \le \epsilon$ with probability at least $1-\eta$ using $\tilde{O}(\epsilon^{-3})$ Markovian samples, where both dimension $d$ and confidence $1/\eta$ enter only logarithmically.

### Loss & Training
Banach-space Markovian PAGE-Halpern uses fixed anchoring weights $\beta_n = n/(n+1)$ and refresh probabilities $p_n = \min\{1, 2/(n+1)\}$. For a target estimator accuracy $\delta > 0$, the block-size schedule is:

$$
S_{1,n} \ge \frac{C_{\mathrm{V}}\sigma_T^2}{p_n \delta^2}, \qquad S_{2,n} \ge \max\left\{\frac{C_{\mathrm{V}} L_T^2 \|x_n - x_{n-1}\|^2}{p_n^2 \delta^2},\; \frac{C_{\mathrm{B}} L_T \|x_n - x_{n-1}\|}{p_n^{3/2}\delta},\; 1\right\}
$$

To reach an expected residual $\epsilon$, the Hilbert scheme sets $\delta = \epsilon/(20C_1)$ and $N = \lceil 2C_0 L^* R / \epsilon \rceil$ for $O(\epsilon^{-3})$ samples, while the Banach scheme sets $\delta = \epsilon/(2C\mu_{\|\cdot\|})$ and $N = \Theta((\kappa/\epsilon)\log(\kappa/\epsilon))$ for $\tilde{O}(\epsilon^{-3})$ samples. The high-probability schedule inflates block lengths by $\Lambda_{N,\eta} = \kappa_s + \log(32(N+1)/\eta)$ and $\ell_N = 1 + \log(N+1)$ to control all steps $0 \le n \le N$ simultaneously.

## Key Experimental Results

### Main Results
The authors evaluate two 8-state cyclic average-reward RL problems driven by a single continuing lazy random walk initialized at $S_0 = 0$: (1) policy evaluation with linear Bellman map $Bh = \bar{r} + Ph$ (non-expansive in $\|\cdot\|_2$, testing Hilbert PAGE-Halpern), and (2) two-action control with nonlinear optimality map $\mathcal{T}Q = \bar{r} + P\max_a Q(\cdot, a)$ (non-expansive in $\|\cdot\|_\infty$ but not in any inner-product norm, testing Banach PAGE-Halpern). Both fast-mixing ($q = 0.24$, second-largest eigenvalue modulus $0.859$) and slow-mixing ($q = 0.04$, modulus $0.977$) chains are run for 20 repetitions up to budget $B_{12} = 2{,}048{,}000$ transitions. The table reports median observed transitions to hit normalized residual targets (parentheses indicate how many of 20 runs succeeded when fewer than 20 did):

| Problem & Norm | Mixing | Method | $\epsilon = 0.20$ | $\epsilon = 0.10$ | $\epsilon = 0.05$ |
|----------------|--------|--------|-------------------|-------------------|-------------------|
| Policy Evaluation ($\|\cdot\|_2$) | Fast ($q=0.24$) | Block Halpern | 585 | 1,238 | 8,839 |
| Policy Evaluation ($\|\cdot\|_2$) | Fast ($q=0.24$) | Hilbert PAGE-Halpern | 4,567 | 9,001 | 14,684 |
| Policy Evaluation ($\|\cdot\|_2$) | Slow ($q=0.04$) | Block Halpern | 68,885 | 1,923,959 | >2,048,000 (0/20) |
| Policy Evaluation ($\|\cdot\|_2$) | Slow ($q=0.04$) | Hilbert PAGE-Halpern | **25,705** | **62,611** | **107,374** |
| Average-Reward Control ($\|\cdot\|_\infty$) | Fast ($q=0.24$) | Block Halpern | 6,205 | 21,021 | 63,081 |
| Average-Reward Control ($\|\cdot\|_\infty$) | Fast ($q=0.24$) | Banach PAGE-Halpern | **3,302** | **8,606** | **20,749** |
| Average-Reward Control ($\|\cdot\|_\infty$) | Slow ($q=0.04$) | Block Halpern | 51,481 (19/20) | 289,018 (17/20) | >2,048,000 (8/20) |
| Average-Reward Control ($\|\cdot\|_\infty$) | Slow ($q=0.04$) | Banach PAGE-Halpern | **13,430** | **46,415** | **80,000** |

### Ablation Study
As a theory-first paper, the work does not include a modular component ablation table; the table below summarizes the paper's theoretical regimes and fixed-budget empirical comparison across variance reduction, geometry, and confidence guarantees:

| Algorithm / Regime | Geometry | Guarantee | Iterations $N$ | Sample Complexity | Note |
|--------------------|----------|-----------|----------------|-------------------|------|
| Block Halpern (baseline) | Finite-dim Banach | Expectation | $O(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-5})$ | Block size $k_n=n^4$; no multi-point reuse |
| Hilbert PAGE-Halpern | Hilbert ($\|\cdot\|_2$) | Expectation | $O(\epsilon^{-1})$ | $O(\epsilon^{-3})$ | Uses cocoercivity of $I-T$; 128k-step fast-chain median residual 0.00515 vs 0.0290 |
| Banach PAGE-Halpern | Finite-dim Banach | Expectation | $\Theta(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-3})$ | Displacement bound replaces cocoercivity; $\mu_{\|\cdot\|}\le 1$ in sup norm |
| High-Prob Banach PAGE-Halpern | Finite-dim Banach | High prob ($1-\eta$) | $\Theta(\epsilon^{-1}\log\epsilon^{-1})$ | $\tilde{O}(\epsilon^{-3})$ | Smooth auxiliary norm adds only $\log(d)$ and $\log(1/\eta)$ factors |

### Key Findings
- On fast-mixing policy evaluation, Block Halpern initially crosses loose tolerances faster due to tiny early blocks ($k_n = \lceil 0.01 n^4 \rceil$), but once PAGE's initialization refresh cost is amortized, Hilbert PAGE-Halpern pulls decisively ahead—reaching a median residual of 0.00515 at 128,000 transitions versus 0.0290 for Block Halpern (a 5.6x reduction).
- Slower mixing ($q = 0.04$) and tighter tolerances dramatically widen the gap: on slow policy evaluation, Hilbert PAGE-Halpern reaches $\epsilon = 0.05$ in a median of 107,374 transitions across all 20 runs while Block Halpern fails in all 20 runs (0/20 within 2,048,000 steps); on slow control, Banach PAGE-Halpern hits $\epsilon = 0.05$ in 80,000 transitions (20/20) compared with only 8/20 for Block Halpern.
- On the nonlinear $\|\cdot\|_\infty$ control problem, Banach PAGE-Halpern consistently outperforms Block Halpern across both mixing regimes and every residual target, confirming that removing cocoercivity preserves strong empirical efficiency.

## Highlights & Insights
- **Replacing cocoercivity with a displacement-level Halpern bound**: By moving recursive estimation from $F = I - T$ back to $T$ and bounding residuals through scaled error increments $\Delta_n = \beta_n U_n - \beta_{n-1}U_{n-1}$, the analysis naturally couples Halpern's $O(1/n)$ displacement decay with PAGE's displacement-scaled variance without smoothing the operator via Moreau envelopes.
- **Burn-in-free Markovian blocks via stopping-time Poisson decomposition**: Even when block lengths adapt randomly to past iterate displacements, the Poisson equation cleanly isolates non-stationary bias into an $O(1/S)$ boundary term and correlation variance into an $O(1/S)$ martingale term, enabling seamless online execution on one trajectory.
- **Clean norm separation for high-probability bounds**: Keeping the fixed-point analysis in the native Banach norm and introducing an auxiliary smooth norm only for estimator concentration limits dimension dependence to $O(\log d)$ in sup norms—a technique readily transferable to distributional RL (e.g., Cramér or Wasserstein Bellman operators) and non-Euclidean variational inequalities.

## Limitations & Future Work
- **Requires multi-point same-state oracle access**: PAGE difference blocks assume a single observed Markov state can be evaluated at two query points $x_n$ and $x_{n-1}$. While natural for tabular or model-based Bellman updates, this assumption does not hold in single-point bandit or black-box feedback settings.
- **Relies on iterate stability and finite-state ergodicity**: Expected bounds assume bounded iterate moments (Assumption 2.4), high-probability bounds require almost-sure pathwise stability (Condition 5.2), and the chain is restricted to a finite ergodic state space; extending to continuous state spaces or function approximation will require explicit stabilization or projection mechanisms.
- **Small-scale synthetic validation**: Experiments are restricted to two 8-state cyclic MDPs and replace unknown chain-dependent constants ($C_{\mathrm{V}}, C_{\mathrm{B}}$) with a single tuned multiplier $c = 0.15$; testing adaptive constant estimation on larger average-reward or distributional RL benchmarks remains open.

## Related Work & Insights
- **vs Cai et al. (2022) (i.i.d. Hilbert-space variance-reduced Halpern)**: They combine recursive variance reduction with Halpern iteration under independent sampling using Hilbert-space cocoercivity; this paper extends the framework simultaneously to a single continuing Markov trajectory and general finite-dimensional Banach spaces, adding high-probability guarantees.
- **vs Bravo & Contreras (2026) (i.i.d. normed-space stochastic Halpern)**: They establish an $O(\epsilon^{-5})$ minibatch upper bound and an $\Omega(\epsilon^{-3})$ lower bound for single-point linear-span oracles in normed spaces; this paper achieves $\tilde{O}(\epsilon^{-3})$ under Markovian noise via same-state two-point differences, while carefully noting that multi-point access is stronger than the lower-bound oracle model.
- **vs Blaser & Zhang (2026) (Markovian Krasnosel'skiĭ–Mann iteration)**: They analyze non-expansive Markovian SA via KM iteration and Poisson equations on a single trajectory; this paper replaces KM averaging with Halpern anchoring and PAGE recursion to obtain faster last-iterate convergence and $\tilde{O}(\epsilon^{-3})$ sample complexity.
- **vs Lee et al. (2026) (single-trajectory anchored value iteration for average-reward MDPs)**: Concurrent work attains $\tilde{O}(\epsilon^{-2})$ policy-finding complexity on weakly communicating average-reward MDPs by extracting state-conditional i.i.d. samples via return times and exploiting exact Bellman structure; this paper instead handles general non-expansive Banach-space operators directly through consecutive Markovian blocks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean synthesis of a displacement-level Halpern bound with stopping-time Poisson decomposition to unlock single-trajectory variance reduction in non-Euclidean Banach spaces.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Two 8-state average-reward benchmarks cleanly validate both Hilbert and sup-norm Banach regimes, though larger-scale RL tests are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, disciplined notation, seamless linkage between main-text intuition and appendix proofs, and honest scoping of oracle assumptions.
- Value: ⭐⭐⭐⭐☆ Provides a solid finite-sample and high-probability theoretical foundation for single-trajectory non-expansive SA in average-reward and distributional RL.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[ICLR 2027\] Transformers Can Implement Preconditioned Richardson Iteration for In-Context Gaussian Kernel Regression](transformers_can_implement_preconditioned_richardson_iteration_for_in-context_ga.md)
- [\[ICLR 2027\] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz.md)
- [\[ICLR 2027\] Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning](learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)

</div>

<!-- RELATED:END -->
