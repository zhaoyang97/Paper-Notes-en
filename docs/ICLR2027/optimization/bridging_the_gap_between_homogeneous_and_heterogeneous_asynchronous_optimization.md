---
title: >-
  [Paper Note] Bridging the Gap Between Homogeneous and Heterogeneous Asynchronous Optimization Is Surprisingly Difficult
description: >-
  [ICLR 2027][Optimization & Theory][Asynchronous Optimization] Proves first/second-order similarity and weak interpolation cannot beat the heterogeneous arithmetic-mean time complexity lower bound, while strong interpolation plus local PŁ restores harmonic-like guarantees for Rennala SGD.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Asynchronous Optimization
  - Data Heterogeneity
  - Strong Interpolation
  - Polyak-Łojasiewicz Condition
date: 2026-12-19
content_hash: 08672b7ae8bf324d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/bridging_the_gap_between_homogeneous_and_heterogeneous_asynchronous_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/bridging_the_gap_between_homogeneous_and_heterogeneous_asynchronous_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Bridging the Gap Between Homogeneous and Heterogeneous Asynchronous Optimization Is Surprisingly Difficult

**Conference**: ICLR 2027  
**arXiv**: [2609.17483](https://arxiv.org/abs/2609.17483)  
**OpenReview**: [https://openreview.net/forum?id=XsOXBiKamY](https://openreview.net/forum?id=XsOXBiKamY)  
**Area**: Optimization & Theory  
**Keywords**: asynchronous stochastic optimization, data heterogeneity, time complexity lower bounds, strong interpolation, local PŁ condition  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/bridging_the_gap_between_homogeneous_and_heterogeneous_asynchronous_optimization/](https://en.papernotes.org/ICLR2027/optimization/bridging_the_gap_between_homogeneous_and_heterogeneous_asynchronous_optimization/)  

## TL;DR
Under the fixed computation model for asynchronous stochastic optimization, this paper proves that neither first-/second-order similarity nor weak interpolation can break the pessimistic arithmetic-mean time complexity lower bound of heterogeneous optimization, and identifies strong interpolation paired with the local Polyak-Łojasiewicz (PŁ) condition as an irreducible minimal assumption set under which biased Rennala SGD recovers harmonic-like homogeneous time complexity without identical local functions.

## Background & Motivation
Large-scale distributed training and federated learning rely on many workers (GPUs, CPUs, or clients) computing stochastic gradients asynchronously under widely varying hardware speeds and network delays. To evaluate algorithms by wall-clock time rather than oracle call counts, Mishchenko et al. and Tyurin & Richtárik formalized the fixed computation model, where $n$ workers take $\tau_1 \le \dots \le \tau_n$ seconds per stochastic gradient. In the homogeneous setting (all workers share the same objective $f_i \equiv f$), the optimal Rennala SGD achieves a harmonic-mean-like dependence on $\{\tau_i\}$: it is naturally immune to stragglers ($\tau_n \to \infty$) and scales arbitrarily well as the fastest worker speeds up ($\tau_1 \to 0$). In the heterogeneous setting (arbitrarily different local functions $f_i$), the optimal Malenia SGD suffers from $\tau_n$ and the arithmetic mean $\frac{1}{n}\sum_{i=1}^n \tau_i$, meaning a single straggler blows up total runtime and even an infinitely fast worker yields at most a 2x speedup.

This stark separation stems from a bias-variance trade-off in asynchronous gradient aggregation. Rennala SGD averages all collected gradients uniformly across workers, reducing variance at the rate of the arithmetic mean of worker batch counts $B_i^k$, but introduces systematic bias whenever $\{f_i\}$ differ. Malenia SGD averages each worker's gradients locally before averaging across workers, preserving unbiasedness at the cost of variance governed by the harmonic mean of $B_i^k$. Because Malenia SGD is already minimax optimal in the unrestricted heterogeneous regime, a natural expectation in distributed optimization is that imposing standard similarity assumptions—such as bounded gradient/Hessian dissimilarity or interpolation in over-parameterized models—should shrink or eliminate this gap.

Rather than proposing a heuristic intermediate scheme, the paper systematically audits which structural assumptions can and cannot surpass the arithmetic-mean barrier for any randomized algorithm. **Core idea: establish information-theoretic wall-clock lower bounds proving that first-/second-order similarity and weak interpolation fail to improve upon Malenia SGD in small-$\varepsilon$ regimes, then isolate strong interpolation plus the local Polyak-Łojasiewicz condition as an irreducible pair of assumptions that enables biased Rennala SGD—analyzed via squared distance to the solution set—to recover harmonic-like worker-time dependence on heterogeneous objectives.**

## Method

### Overall Architecture
The paper studies distributed stochastic optimization $\min_{x \in \mathbb{R}^d} \{ f(x) := \frac{1}{n} \sum_{i=1}^n \mathbb{E}_{\xi_i \sim \mathcal{D}_i}[f_i(x; \xi_i)] \}$ under the squared-distance convergence criterion $\mathbb{E}[\|\bar{x} - x_*\|^2] \le \varepsilon$ (where $x_*$ is the closest minimizer to $\bar{x}$), working with standard global/local smoothness ($L$ and $L_{\max} := \max_i L_i$), convexity, unbiased $\sigma^2$-bounded stochastic gradients, and the global $\mu$-PŁ condition. Algorithm 1 unifies Rennala SGD and Malenia SGD in a single asynchronous template: at iteration $k$, all workers evaluate stochastic gradients at $x^k$ in parallel; once worker $i$ has accumulated $B_i^k$ gradients, the server aggregates $g_w^k := \frac{1}{n}\sum_{i=1}^n w_i^k \sum_{j=1}^{B_i^k} \nabla f_i(x^k; \xi_{ij}^k)$ as soon as the variance threshold $\left(\frac{1}{n}\sum_{i=1}^n (w_i^k)^2 B_i^k\right)^{-1} > S/n$ is crossed. Setting $w_i^k = n / \sum_j B_j^k$ yields low-variance, biased Rennala SGD, whereas $w_i^k = 1 / B_i^k$ yields unbiased, higher-variance Malenia SGD.

To chart the exact boundary between the two regimes, the analysis follows a tight progression: (1) construct statistical lower bounds showing that arbitrarily tight first- and second-order similarity still enforces the arithmetic-mean lower bound; (2) shift to interpolation assumptions and prove via adversarial constructions that weak interpolation alone, weak interpolation with local PŁ, and strong interpolation without local PŁ all fail to break the same barrier; (3) combine strong interpolation with local PŁ to prove a harmonic-like upper bound for unmodified Rennala SGD using a distance-to-solution Lyapunov recursion; and (4) extend the positive guarantee to arbitrary time-varying computation dynamics while completing the missing heterogeneous convex lower bound.

### Key Designs

**1. Impossibility Under First- and Second-Order Similarity: Arbitrarily Small Gradient Differences Still Enforce the Arithmetic-Mean Barrier**

First-order similarity ($\max_{i,j}\|\nabla f_i(x) - \nabla f_j(x)\|^2 \le \delta_1$) and second-order similarity ($\max_{i,j}\|\nabla^2 f_i(x) - \nabla^2 f_j(x)\|^2 \le \delta_2$) are the standard tools for interpolating between homogeneous and heterogeneous distributed optimization. Counterintuitively, Theorem 2.3 proves that for any $\delta_1 > 0$—no matter how close to zero—and even with identical Hessians ($\delta_2 = 0$), no randomized algorithm can achieve $\mathbb{E}[\|\bar{x} - x_*\|^2] \le \varepsilon$ in small-$\varepsilon$ regimes faster than:

$$t = \Omega\!\left(\left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\mu^2\varepsilon}\right)$$

The hard instance places each worker on an $n$-dimensional quadratic $f_i(x) = \frac{\mu}{2}\|x\|^2 - \beta \varphi_i \langle x, e_i \rangle$ with adversarial parameters $\varphi_i \in [-1, 1]$ and coordinate-aligned Gaussian gradient noise $\xi_i e_i$. Every worker shares the exact Hessian $\mu\mathbf{I}$ ($\delta_2 = 0$) and has pairwise gradient difference bounded by $\delta_1 = 2\beta^2$, yet the unique global minimizer satisfies $x_i^* = \frac{\beta \varphi_i}{\mu n}$. Within time $t$, worker $i$ supplies at most $N_i(t) = \lfloor t/\tau_i \rfloor$ independent Gaussian observations of $\varphi_i$, decoupling the optimization task into $n$ separate Gaussian mean-estimation problems. Standard minimax lower bounds force the algorithm to wait long enough to resolve the coordinates held by slow workers, locking in the arithmetic-mean dependence on $\{\tau_i\}$. Remark 2.4 further notes that this construction satisfies $\|\nabla f_i(x)\|^2 \le 2\|\nabla f(x)\|^2 + 2\beta^2 d$, coming arbitrarily close to ruling out improvements under the $\rho$-strong growth condition as well.

**2. Irreducible Necessity of Strong Interpolation and Local PŁ: Dropping Either Collapses Back to Malenia SGD**

Because Theorem 2.3 exploits misaligned local minimizers, the paper next investigates interpolation conditions motivated by over-parameterized learning. Standard weak interpolation (Assumption 3.1: every global minimizer $x^*$ also minimizes each $f_i$) turns out to be insufficient—even when strengthened with the local $\mu$-PŁ condition on every $f_i$ (Assumption 3.4). In Theorems 3.2 and 3.6, the paper constructs $f_i(x) = \frac{n\mu}{2}\langle x - \varphi, e_i \rangle^2$. Although $\varphi$ minimizes every $f_i$ and each $f_i$ satisfies local PŁ, worker $i$'s minimizer set is the entire hyperplane $\{x : x_i = \varphi_i\}$, so worker $i$'s gradients still reveal information only about coordinate $i$, reproducing the arithmetic-mean lower bound.

Conversely, strengthening weak interpolation to strong interpolation (Assumption 3.3: $\arg\min f_i = \arg\min f$ for all $i$) while dropping local PŁ (retaining only global $\mu$-PŁ) also fails to yield any speedup. Theorem 3.7 proves this using 1D quadratics $f_i(x) = \frac{a_i}{2}(x - \varphi)^2$ with curvature proportional to computation time, $a_i = \frac{n\mu\tau_i}{\sum_j \tau_j}$. All workers share the exact minimizer $\varphi$ and average to $\frac{\mu}{2}(x-\varphi)^2$, but fast workers have tiny curvature and low signal-to-noise ratio while slow workers carry the informative curvature. Combining the KL-divergence chain rule for Gaussians, Pinsker's inequality, and Le Cam's two-point method on $\varphi \in \{-4\sqrt{\varepsilon}, 4\sqrt{\varepsilon}\}$ shows that no randomized algorithm can beat the arithmetic-mean bound. Together, Theorems 3.6 and 3.7 prove that strong interpolation and local PŁ form an irreducible minimal pair.

**3. Harmonic-Like Upper Bound for Biased Rennala SGD: Taming Estimator Bias via Distance-to-Solution Analysis**

When both strong interpolation (Assumption 3.3) and local $\mu$-PŁ (Assumption 3.4) hold alongside convexity, local $L_i$-smoothness, and bounded variance, Theorem 3.8 proves that unmodified, biased Rennala SGD (with step size $\gamma = 1/L_{\max}$ and batch threshold $S = \frac{4\sigma^2}{\mu L_{\max}\varepsilon}$) achieves $\mathbb{E}[\|x^{k+1} - x_*^{k+1}\|^2] \le \varepsilon$ in wall-clock time:

$$\mathcal{O}\!\left(\min_{m \in [n]} \left[\left(\frac{1}{m}\sum_{i=1}^m \frac{1}{\tau_i}\right)^{-1}\left(\frac{L_{\max}}{\mu} + \frac{\sigma^2}{m\varepsilon\mu^2}\right)\right] \log \frac{R^2}{\varepsilon}\right)$$

This matches the harmonic-like dependence on $\{\tau_i\}$ of the homogeneous optimum without requiring identical local functions—for instance, heterogeneous least-squares problems $f_i(x) = \frac{1}{2}\|\mathbf{A}_i(x - x^\star)\|^2$ with distinct matrices $\mathbf{A}_i$ sharing a common kernel satisfy all assumptions (Remark 3.9). The crucial proof technique is switching the Lyapunov potential from function suboptimality $f(x^k) - f^*$ or gradient norm $\|\nabla f(x^k)\|^2$ to squared distance to the solution set $\|x^{k+1} - x_*^{k+1}\|^2$. Because strong interpolation guarantees that every $f_i$ shares the exact same solution set and projection $x_*^k$, expanding one update step and applying Jensen's inequality, convex $L_i$-smooth co-coercivity, and each $f_i$'s local PŁ inequality shows that every worker's inner product $\langle x^k - x_*^k, \nabla f_i(x^k) \rangle$ independently drives contraction by at least $\frac{\mu}{2}\|x^k - x_*^k\|^2$. Even though the worker-weighted gradient $\frac{1}{\sum B_i^k}\sum B_i^k \nabla f_i(x^k)$ is biased relative to $\nabla f(x^k)$, the squared distance still contracts linearly at rate $(1 - \gamma\mu/2)$ per iteration.

**4. Extension to Arbitrary Computation Dynamics and Heterogeneous Convex Lower Bounds**

To move beyond constant worker speeds, Theorem A.1 in Appendix A extends Theorem 3.8 directly to the universal computation model of Tyurin (2025), where worker $i$'s instantaneous speed follows an arbitrary nonnegative power function $v_i(\tau)$ and produces $\lfloor \int_{t_0}^{t_1} v_i(\tau)d\tau \rfloor$ gradients over $[t_0, t_1]$, yielding a recursive convergence-time bound under arbitrary slowdowns and dropouts. Additionally, Theorems E.4 and E.5 in Appendix E supply the missing heterogeneous general-convex time complexity lower bound $\Theta\!\left(\tau_n \frac{\sqrt{L}R}{\sqrt{\varepsilon}} + \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2 R^2}{n\varepsilon^2}\right)$, placing Nesterov's hard quadratic on the slowest worker for the deterministic term and distributing Woodworth et al.'s 1D linear hard instances across coordinates with radii $R_i = R\sqrt{\tau_i / \sum_j \tau_j}$ for the stochastic term. Section 3.3 further outlines how the impossibility constructions carry over to general convex function-value and nonconvex gradient-norm criteria.

## Key Experimental Results

### Main Results
The paper's core contribution is theoretical. The table below summarizes time complexity upper and lower bounds (ignoring logarithmic factors) for achieving $\mathbb{E}[\|\bar{x} - x_*\|^2] \le \varepsilon$ under the fixed computation model ($\tau_1 \le \dots \le \tau_n$) and standard Assumptions 1.1–1.5 (compiled from Table 1 of the paper):

| Method / Theorem | Time Complexity (up to log factors) | Additional Assumptions | Bound Type |
|---------|--------|------|------|
| Minibatch SGD | $\tau_n\left(\frac{L}{\mu} + \frac{\sigma^2}{n\varepsilon\mu^2}\right)$ | None | Upper bound (sync baseline) |
| Asynchronous SGD (Mishchenko et al., 2022) | $\left(\frac{1}{n}\sum_{i=1}^n \frac{1}{\tau_i}\right)^{-1}\left(\frac{L}{\mu} + \frac{\sigma^2}{n\varepsilon\mu^2}\right)$ | Equal $\{f_i\}$ + $\mu$-strong convexity | Upper bound (homogeneous) |
| Malenia SGD (Theorem F.2) | $\tau_n\frac{L}{\mu} + \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\varepsilon\mu^2}$ | None | Upper bound (heterogeneous optimal) |
| Rennala SGD (Theorem F.1) | $\min_{m\in[n]}\left[\left(\frac{1}{m}\sum_{i=1}^m \frac{1}{\tau_i}\right)^{-1}\left(\frac{L}{\mu} + \frac{\sigma^2}{m\varepsilon\mu^2}\right)\right]$ | Equal $\{f_i\}$ | Upper bound (homogeneous optimal) |
| Any randomized method (Theorem 2.3) | $\ge \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\varepsilon\mu^2}$ | 1st- & 2nd-order similarity (Assum. 2.1, 2.2) | Lower bound (no speedup) |
| Any randomized method (Theorem 3.2) | $\ge \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\varepsilon\mu^2}$ | Weak interpolation (Assum. 3.1) | Lower bound (no speedup) |
| Any randomized method (Theorem 3.6) | $\ge \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\varepsilon\mu^2}$ | Weak interpolation + local PŁ (Assum. 3.1, 3.4) | Lower bound (no speedup) |
| Any randomized method (Theorem 3.7) | $\ge \left(\frac{1}{n}\sum_{i=1}^n \tau_i\right)\frac{\sigma^2}{n\varepsilon\mu^2}$ | Strong interpolation (Assum. 3.3) | Lower bound (no speedup) |
| **Rennala SGD (Theorem 3.8, Ours)** | $\min_{m\in[n]}\left[\left(\frac{1}{m}\sum_{i=1}^m \frac{1}{\tau_i}\right)^{-1}\left(\frac{L_{\max}}{\mu} + \frac{\sigma^2}{m\varepsilon\mu^2}\right)\right]$ | **Strong interpolation + local PŁ (Assum. 3.3, 3.4)** | **New upper bound (harmonic-like)** |

### Ablation Study
Appendices H and I validate the theory via asynchronous simulations with $n=100$ workers comparing Rennala SGD against Malenia SGD across interpolation regimes, worker speed diversity, and deep learning (reported as convergence curves in Figs. 1–4 without final numeric tables):

| Config | Data & Speed Setup | Rennala SGD vs. Malenia SGD Outcome | Theoretical Claim Verified |
|--------|--------|------|------|
| Synthetic quadratic, no interpolation (Fig. 1) | $n=100, d=100, \lambda=0.001, s=3, \tau_i=i^2$, grid-searched $(\gamma, S)$ | Rennala SGD stalls at a suboptimal floor due to gradient bias; Malenia SGD converges steadily | Without interpolation, biased aggregation cannot overcome heterogeneity |
| Synthetic quadratic, interpolation + mild speed diversity (Fig. 2) | $b_i=\mathbf{A}_i \bar{x}_*$ (distinct $\mathbf{A}_i$); $\tau_i=\sqrt{i}$ or $\tau_1=0.01, \tau_{2..n}=1$ | Rennala SGD outperforms Malenia SGD in both settings with a moderate gap | Harmonic-like speedup holds under interpolation; modest gain when speeds are close |
| Synthetic quadratic, interpolation + high speed diversity (Fig. 3) | $b_i=\mathbf{A}_i \bar{x}_*$ (distinct $\mathbf{A}_i$); $\tau_i=i^2$ or $\tau_1=0.001, \tau_{2..n}=1$ | Rennala SGD converges dramatically faster to lower objective values | Larger speed heterogeneity amplifies the variance gap between harmonic and arithmetic means |
| ResNet-18 on CIFAR-10 (Fig. 4) | $\gamma=0.25$, batch size 128, $\tau_i=i^2$, dataset partitioned across workers | Rennala SGD reaches higher top-1 accuracy substantially faster than Malenia SGD | Empirically aligns with over-parameterized neural networks operating near interpolation |

### Key Findings
- **Interpolation acts as a sharp phase transition for Rennala SGD**: Without interpolation, even grid-searched Rennala SGD fails to converge to the quadratic optimum because heterogeneous worker-frequency weighting introduces an irreducible bias floor.
- **Worker speed heterogeneity directly magnifies the algorithmic gap**: Increasing time disparity from $\tau_i=\sqrt{i}$ to $\tau_i=i^2$ (or accelerating the fastest worker from $\tau_1=0.01$ to $\tau_1=0.001$) sharply widens Rennala SGD's lead over Malenia SGD, matching the asymptotic separation between harmonic and arithmetic means.
- **Nonconvex deep networks mirror the convex interpolation theory**: On partitioned CIFAR-10 with ResNet-18, biased Rennala SGD consistently outpaces unbiased Malenia SGD in top-1 accuracy, suggesting that practical over-parameterized models may exhibit effective interpolation behavior.

## Highlights & Insights
- **Disproves the widespread intuition that gradient similarity closes the asynchronous gap**: By constructing decoupled quadratics with identical Hessians ($\delta_2=0$) and arbitrarily small gradient dissimilarity ($\delta_1=2\beta^2$), the paper shows that any misalignment of local minimizers locks in the arithmetic-mean lower bound for small $\varepsilon$.
- **Clean "irreducible assumption ablation" methodology**: Rather than merely presenting sufficient conditions for a new upper bound, Theorems 3.6 and 3.7 formally prove that removing either strong interpolation or local PŁ collapses the problem back to Malenia SGD's lower bound, establishing exact necessity.
- **Switching to squared distance unlocks biased asynchronous analysis**: Analyzing biased Rennala SGD via function values or gradient norms runs into uncontrollable bias terms, whereas tracking $\|x^k - x_*^k\|^2$ lets every worker's local gradient contract toward the shared solution set independently. This Lyapunov choice is directly reusable for other biased asynchronous or non-uniformly sampled federated methods.

## Limitations & Future Work
- **Strong interpolation is restrictive in practice**: Requiring every local objective to share the exact same set of minimizers rarely holds strictly in non-IID federated learning or noisy-label settings, as the authors explicitly acknowledge.
- **Lower bounds are tight only up to log factors and in small-$\varepsilon$ regimes**: The impossibility results focus on $\mathbb{E}[\|\bar{x}-x_*\|^2] \le \varepsilon$ when the stochastic variance term dominates; characterizing tight boundaries in large-$\varepsilon$ (deterministic-dominated) regimes remains open.
- **Tight nonconvex and general-convex theories remain open**: While Section 3.3 sketches extensions and CIFAR-10 experiments show encouraging empirical trends, rigorous nonconvex upper bounds and lower bounds with tight dependence on $L$ and $\varepsilon$ are left for future work.
- **Intermediate regimes between Rennala and Malenia SGD are still elusive**: The authors note they did not observe any regime where a third strategy strictly outperforms both methods, leaving open whether approximate interpolation or novel structural assumptions can yield smooth trade-offs.

## Related Work & Insights
- **vs Tyurin & Richtárik (2023) (Rennala SGD & Malenia SGD)**: The prior work formalized the fixed computation model and proved optimality of Rennala SGD (homogeneous) and Malenia SGD (heterogeneous), exposing the harmonic-vs-arithmetic gap while leaving the heterogeneous convex lower bound open; this paper completes that convex lower bound and systematically determines which assumptions can or cannot bridge the gap.
- **vs Mishchenko et al. (2022) / Koloskova et al. (2022) (Asynchronous SGD)**: Earlier analyses proved Asynchronous SGD beats synchronous Minibatch SGD via harmonic-mean dependence in homogeneous settings; this paper demonstrates that in heterogeneous settings, even standard first- and second-order similarity cannot recover harmonic dependence without entering the strong interpolation + local PŁ regime.
- **vs Maranjyan et al. (2025) / Maranjyan & Richtárik (2026) (Ringmaster & Ringleader ASGD)**: Those works upgrade classical asynchronous SGD to match the optimal time complexities of Rennala SGD and Malenia SGD in their respective regimes; this paper instead characterizes the problem-class boundary governing when the heterogeneous ceiling itself can be lowered to the homogeneous one.
- **vs Vaswani et al. (2019) (Fast SGD under Interpolation)**: Prior work established faster convergence under interpolation and strong growth in single-worker/synchronous optimization; this paper brings interpolation into heterogeneous asynchronous wall-clock complexity and reveals that weak interpolation alone is powerless against slow workers unless paired with strong interpolation and local PŁ.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic investigation of what bridges the homogeneous-vs-heterogeneous asynchronous time complexity gap, with striking impossibility results for first-/second-order similarity and weak interpolation.
- Experimental Thoroughness: ⭐⭐⭐⭐ Cleanly validates the theory across synthetic quadratics (with/without interpolation and varying speed diversity) and ResNet-18/CIFAR-10, though quantitative summary tables and broader nonconvex benchmarks are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from motivation to adversarial lower bounds and minimal-assumption upper bounds, with Table 1 providing an immediately scannable roadmap.
- Value: ⭐⭐⭐⭐⭐ Establishes sharp theoretical boundaries for distributed and federated asynchronous optimization, preventing futile efforts under insufficient similarity assumptions and guiding future research toward interpolation-aware regimes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Characterizing the Separability Gap in Prior-Data Fitted Networks](characterizing_the_separability_gap_in_prior-data_fitted_networks.md)
- [\[NeurIPS 2026\] AsyncMesh: Fully Asynchronous Optimization for Data and Pipeline Parallelism](../../NeurIPS2026/optimization/asyncmesh_fully_asynchronous_optimization_for_data_and_pipeline_parallelism.md)
- [\[ICLR 2027\] DCEmbed: Scalable Optimization over Neural Surrogates](dcembed_scalable_optimization_over_neural_surrogates.md)
- [\[ICLR 2027\] Efficient Long-Horizon Learning for Learned Optimization](efficient_long-horizon_learning_for_learned_optimization.md)
- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)

</div>

<!-- RELATED:END -->
