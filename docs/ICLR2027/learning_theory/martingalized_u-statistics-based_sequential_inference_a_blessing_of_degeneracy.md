---
title: >-
  [Paper Note] Martingalized U-statistics-based sequential inference: a blessing of degeneracy
description: >-
  [ICLR 2027][Learning Theory][Degenerate U-Statistics] Row normalization turns degenerate degree-two U-statistics into harmonic-clock martingales with strong Gaussian approximation, enabling spectrum-free confidence sequences, sequential tests, and Mahalanobis ellipsoids.
tags:
  - ICLR 2027
  - Learning Theory
  - Degenerate U-Statistics
  - Sequential Inference
  - Confidence Sequences
date: 2026-12-19
content_hash: 5cf39a7d83799697
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/) for clean math rendering, diagrams, and cross-venue search.

# Martingalized U-statistics-based sequential inference: a blessing of degeneracy

**Conference**: ICLR 2027  
**arXiv**: [2611.00753](https://arxiv.org/abs/2611.00753)  
**OpenReview**: [https://openreview.net/forum?id=3AaAwSvSXV](https://openreview.net/forum?id=3AaAwSvSXV)  
**Area**: Learning Theory  
**Keywords**: degenerate U-statistics, sequential inference, confidence sequences, martingalization, kernel testing  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/](https://en.papernotes.org/ICLR2027/learning_theory/martingalized_u-statistics-based_sequential_inference_a_blessing_of_degeneracy/)  

## TL;DR
By row-normalizing degenerate degree-two U-statistics into a martingale on a harmonic variance clock, this paper establishes a strong Gaussian approximation with online variance/covariance estimation to deliver spectrum-free asymptotic confidence sequences, one-sided sequential tests, and multivariate Mahalanobis confidence ellipsoids.

## Background & Motivation
Many classic nonparametric kernel and distance tests—including maximum mean discrepancy (MMD), the Hilbert–Schmidt independence criterion (HSIC), energy statistics, and distance covariance—rely on degree-two U-statistics that become first-order degenerate (canonical) under the null hypothesis. Unlike the nondegenerate regime where a Gaussian limit holds, an ordinary degenerate degree-two U-statistic converges to a quadratic Gaussian chaos whose law depends on the eigenvalues of the underlying kernel integral operator. Under sequential monitoring, where inference is updated after every incoming observation, this spectral dependence becomes a severe bottleneck: direct chaos-based methods such as SAGE (Cai et al., 2026) require repeated eigendecompositions of empirical Gram matrices, which are computationally expensive under dense monitoring and overly conservative in finite samples, whereas multiplier-bootstrap approaches such as Boot-AVT (Liu et al., 2026) incur an $O(BN^2)$ cost across $B$ trajectories and can suffer empirical undercoverage.

The core tension is that degeneracy has traditionally been treated as the main obstacle to tractable sequential calibration, forcing methods to either pay for repeated spectral estimation or compromise coverage accuracy. Recovering Gaussian boundary calibration without spectral estimation requires imparting a clean sequential stochastic structure while preserving the target parameter and maintaining nearly the $O(n^{-1})$ rate of degenerate U-statistics. While Chatterjee and Ramdas (2026) recently introduced a row-weighted MMD statistic that restores asymptotic normality in fixed-sample testing, fixed-sample limits do not yield time-uniform error control across unbounded monitoring horizons.

This paper turns degeneracy itself into an advantage: when pairwise kernel evaluations for each new observation are averaged over all preceding observations and then accumulated across rows, first-order degeneracy makes the centered row averages a martingale-difference sequence whose variance grows on the harmonic clock $T_n = H_{n-1} \asymp \log n$. **Core idea: apply row normalization to general degenerate degree-two kernels to construct a harmonic-clock martingale, trading only a logarithmic variance inflation for a strong Gaussian approximation and online scalar/matrix variance estimation that enable spectrum-free, asymptotically time-uniform confidence sequences, one-sided sequential tests, and multivariate Mahalanobis ellipsoids.**

## Method

### Overall Architecture
Given an i.i.d. data stream $X_1, X_2, \dots$ and a symmetric degree-two kernel $h$ (or a $d$-dimensional vector kernel $\bm{h}$) whose centered version is first-order degenerate at $\theta = \mathbb{E}h(X_1, X_2)$, each arriving observation $X_n$ triggers a single row average $a_n$ against all past observations. Online Welford-style recursions then update the row-normalized statistic $\widetilde{U}_n$, the harmonic variance clock $T_n = \sum_{r=1}^{n-1} r^{-1}$, and the rowwise plug-in variance estimate $\widehat{\tau}_n^2$ (or covariance matrix $\widehat{\bm{\Omega}}_n$ in the vector setting). Starting from a deterministic monitoring time $m$, the estimated scale is plugged directly into standard Brownian motion boundaries—Gaussian-mixture (GM) or stitched law-of-the-iterated-logarithm (LIL) boundaries, and their radial counterparts in $\mathbb{R}^d$—to output scalar confidence sequences, one-sided sequential rejection decisions, or Mahalanobis confidence ellipsoids at every $n \ge m$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Incoming sample Xn<br/>with symmetric degenerate kernel h"] --> B["Row-Normalized Martingalization<br/>compute row average an and harmonic clock Tn"]
    B --> C["Online Plug-In Variance & Covariance Estimation<br/>Welford recursion for Un and scale estimator"]
    C --> D["Strong Gaussian Approximation on Harmonic Clock<br/>couple to standard Brownian motion W(Tn)"]
    D -->|scalar two-sided or one-sided| E["GM & Stitched LIL Boundary Calibration<br/>output confidence sequences or sequential tests"]
    D -->|d-dimensional vector kernel| F["Multivariate Extension & Radial Boundaries<br/>output Mahalanobis confidence ellipsoids"]
```

### Key Designs

**1. Row-Normalized Martingalization: turning degeneracy into a harmonic-clock martingale**

An ordinary degree-two U-statistic weights all pairs equally, producing a spectrum-dependent quadratic chaos limit under degeneracy. To preserve the target parameter $\theta$ while restoring Gaussian tractability, the method first averages the kernel evaluations of each new observation $X_i$ against all earlier observations $j < i$, and then averages these row means across $i = 2, \dots, n$:

$$\widetilde{U}_n = \frac{1}{n-1}\sum_{i=2}^{n}\frac{1}{i-1}\sum_{j<i} h(X_i, X_j) = \frac{M_n}{n-1} + \theta$$

Under the canonical degeneracy condition $\mathbb{E}\{h_0(X_1, x)\} = 0$ for $h_0(x,y) = h(x,y) - \theta$, the centered row averages $Y_i = (i-1)^{-1}\sum_{j<i} h_0(X_i, X_j)$ have zero conditional mean given $\mathcal{F}_{i-1} = \sigma(X_1,\dots,X_{i-1})$, so $M_n = \sum_{i=2}^n Y_i$ is a martingale. Because $\mathbb{E}Y_i^2 = \tau^2/(i-1)$, orthogonality yields $\operatorname{Var}(\widetilde{U}_n) = \tau^2 T_n / (n-1)^2$ with $T_n = H_{n-1} = \sum_{r=1}^{n-1} r^{-1} \asymp \log n$, compared to $2\tau^2 / (n(n-1))$ for the ordinary U-statistic. This logarithmic variance inflation collapses the entire infinite-dimensional spectral nuisance into a single scalar variance $\tau^2$.

**2. Online Plug-In Variance & Covariance Estimation: exact $O(1)$ / $O(d^2)$ updates without storing kernel matrices**

Feasible sequential calibration requires consistently estimating $\tau^2 = \mathbb{E}h_0^2(X_1, X_2)$ online without the computational burden of eigendecompositions or resampling. Upon computing the new uncentered row average $a_n$, Algorithm 1 forms $\Delta = a_n - \widetilde{U}_{n-1}$ and recursively maintains both $\widetilde{U}_n$ and the centered sum of squares $S_n = S_{n-1} + \frac{n-2}{n-1}\Delta^2$, setting $\widehat{\tau}_n^2 = S_n / T_n$. This Welford-style recursion computes the exact rowwise plug-in estimator in $O(1)$ arithmetic per step (and $O(d^2)$ for the vector covariance estimator) without storing past kernel entries or subtracting large raw second moments.

Under the fourth-moment and non-vanishing variance assumption $\mathbb{E}|h_0(X_1, X_2)|^4 < \infty$ and $\tau^2 > 0$ (Condition A1), Theorem 1 shows that both the predictable quadratic variation $\langle M \rangle_n$ and the optional quadratic variation $[M]_n$, divided by $T_n$, converge almost surely to $\tau^2$, with the sharper rate $\langle M \rangle_n - \tau^2 T_n = o_{a.s.}(T_n / \log T_n)$. This directly yields strong consistency $\widehat{\tau}_n^2 \xrightarrow{\mathrm{a.s.}} \tau^2$, while total runtime through time $N$ remains $O(N^2)$ driven purely by the $n-1$ kernel evaluations per step.

**3. Strong Gaussian Approximation on Harmonic Clock and GM & Stitched LIL Boundary Calibration: time-uniform scalar inference**

To transfer Brownian boundary-crossing guarantees uniformly over $n \ge m$, Theorem 2 applies martingale Skorokhod embedding together with the variance-clock control from Theorem 1 to establish a strong Gaussian approximation on an enriched probability space: $M_n = \tau W(T_n) + o_{a.s.}(\sqrt{T_n})$, or equivalently $\widetilde{U}_n - \theta = \tau W(T_n)/(n-1) + o_{a.s.}(\sqrt{T_n}/n)$. Controlling both the coupling error and the variance-estimation error uniformly over the tail allows plugging $\widehat{\tau}_n$ into any valid two-sided Brownian boundary $u_{\alpha, T_m}(T_n)$:

$$C_{m,n}^{\mathrm{MG}}(\alpha) = \left[\widetilde{U}_n \pm \widehat{\tau}_n \frac{u_{\alpha, T_m}(T_n)}{n-1}\right], \qquad n \ge m$$

The paper instantiates two boundaries: the Robbins Gaussian-mixture boundary (GM), giving radii of order $O_{a.s.}(\sqrt{\log n \log\log n}/n)$, and the stitched LIL boundary, giving the asymptotically sharper order $O_{a.s.}(\sqrt{\log n \log\log\log n}/n)$—both nearly $n^{-1}$. Theorem 3 proves asymptotic time-uniform $(1-\alpha)$-coverage as $m \to \infty$, and Remark 1 shows that for every fixed $m \ge 2$ the intervals are also asymptotic confidence sequences in the sense of Waudby-Smith et al. (2024). For nonnegative discrepancies such as MMD and HSIC, Remark 2 and Corollary 1 provide one-sided upper boundaries $u_{\alpha, t_0}^{+,\mathrm{GM}}$ and $u_{\alpha, t_0}^{+,\mathrm{LIL}}$, while Proposition 1 guarantees almost-sure finite-time rejection under any fixed alternative $\theta > \theta_0$ without requiring degeneracy under the alternative.

**4. Multivariate Extension & Radial Boundaries: Mahalanobis confidence ellipsoids for vector kernels**

Many testing problems, such as multi-sample homogeneity testing, naturally involve a $d$-dimensional symmetric kernel $\bm{h}: \mathcal{X}^2 \to \mathbb{R}^d$ that is componentwise degenerate under the null. Under fourth-moment integrability and a positive-definite covariance matrix $\bm{\Omega} = \mathbb{E}\{\bm{h}_0\bm{h}_0^\mathsf{T}\}$ (Condition A2), the vector martingale $\bm{M}_n$ is paired with the online plug-in covariance estimator $\widehat{\bm{\Omega}}_n = \mathbf{S}_n / T_n$, which is strongly consistent by Lemma 5. Proposition 2 establishes a vector strong Gaussian approximation $\|\bm{M}_n - \bm{\Omega}^{1/2}\bm{W}(T_n)\|_2 = O_{a.s.}(T_n^{1/2-\kappa})$ for some $\kappa > 0$.

Combining this approximation with radial Brownian motion boundaries $b_{d,\alpha,T_m}(T_n)$—specifically the Gaussian-mixture radial boundary of de la Peña et al. (2007) and the LIL-type radial boundary of Whitehouse et al. (2026)—yields Mahalanobis confidence ellipsoids:

$$C_{m,n}^{\mathrm{ell}}(\alpha) = \left\{\bm{\vartheta} \in \mathbb{R}^d : (n-1)^2 (\widetilde{\bm{U}}_n - \bm{\vartheta})^\mathsf{T} \widehat{\bm{\Omega}}_n^{-1} (\widetilde{\bm{U}}_n - \bm{\vartheta}) \le \{b_{d,\alpha,T_m}(T_n)\}^2 \right\}$$

The ellipsoid defaults to $\mathbb{R}^d$ if $\widehat{\bm{\Omega}}_n$ is singular and is evaluated via an $O(d^3)$ Cholesky solve when positive definite. Theorem 4 establishes asymptotic time-uniform coverage, and Remark 3 proves asymptotic equivalence to a nonasymptotic confidence sequence in terms of normalized Lebesgue symmetric difference.

## Key Experimental Results

### Main Results
All experiments use nominal level $\alpha = 0.05$. Scalar one-sided sequential tests are evaluated on RBF-MMD mean-shift detection and population-centered HSIC correlation detection over the grid $\mathcal{G}=\{400, \dots, 2000\}$ (2000 null replications, 500 alternative replications), compared against spectral SAGE-GM and SAGE-LIL (Cai et al., 2026). Per-update median runtimes are measured on an Apple M4 across 10 independent paths.

| Task & Metric | MG-GM (Ours) | SAGE-GM | MG-LIL (Ours) | SAGE-LIL |
|---------------|--------------|---------|---------------|----------|
| RBF-MMD cumulative type-I error ($\delta=0$) | 0.0100 | 0.0000 | 0.0015 | 0.0000 |
| HSIC cumulative type-I error ($\rho=0$) | 0.0100 | 0.0000 | 0.0025 | 0.0000 |
| RBF-MMD rejection probability ($\delta=0.15$) | **0.754** | 0.512 | 0.648 | 0.356 |
| RBF-MMD mean capped rejection time ($\delta=0.15$) | **1239.8** | 1606.9 | 1460.6 | 1766.1 |
| HSIC rejection probability ($\rho=0.15$) | **0.952** | 0.546 | 0.912 | 0.292 |
| HSIC mean capped rejection time ($\rho=0.15$) | **881.9** | 1675.6 | 1068.8 | 1847.9 |
| Median per-update time (MMD, $n=2000$, ms) | **0.043** | 19.197 | **0.043** | 19.197 |
| Median per-update time (HSIC, $n=2000$, ms) | **0.035** | 33.734 | **0.035** | 33.734 |

Note: Table 1 timings for both MG and SAGE reflect jointly updating both the GM and LIL decisions at each checkpoint.

### Ablation Study
For multivariate inference, the paper evaluates simultaneous coverage up to $N=2000$ across monitoring starts $m \in \{20, 30, 40\}$ (2000 replications), comparing radial GM (VEC-GM), radial LIL (VEC-WWR-LIL), and the multi-kernel bootstrap baseline Boot-AVT-Multi (Liu et al., 2026) on three-sample homogeneity testing ($d=3$ pairwise MMD vector kernel) and a vector product kernel under Gaussian and heavy-tailed standardized $t_5$ observations.

| Setting | Start $m$ | VEC-GM (Ours) | VEC-WWR-LIL (Ours) | Boot-AVT |
|---------|-----------|---------------|--------------------|----------|
| Three-sample homogeneity ($H_0: P_1=P_2=P_3$) | 20 | 0.9620 | 1.0000 | 0.8750 |
| Three-sample homogeneity ($H_0: P_1=P_2=P_3$) | 30 | 0.9780 | 1.0000 | 0.8980 |
| Three-sample homogeneity ($H_0: P_1=P_2=P_3$) | 40 | 0.9810 | 1.0000 | 0.9125 |
| Vector product kernel (Gaussian) | 20 | 0.9640 | 1.0000 | 0.8705 |
| Vector product kernel (Gaussian) | 30 | 0.9795 | 1.0000 | 0.8895 |
| Vector product kernel (Gaussian) | 40 | 0.9875 | 1.0000 | 0.9065 |
| Vector product kernel (standardized $t_5$) | 20 | 0.9750 | 1.0000 | 0.8660 |
| Vector product kernel (standardized $t_5$) | 30 | 0.9855 | 1.0000 | 0.8855 |
| Vector product kernel (standardized $t_5$) | 40 | 0.9885 | 1.0000 | 0.9005 |

### Key Findings
- **Less conservatism translates into substantially higher power and faster detection**: While SAGE exhibits zero null rejections (0.0000) under both MMD and HSIC, MG-GM and MG-LIL keep type-I error well below 0.05 yet boost power at effect size 0.15 from 0.512 to 0.754 on MMD (cutting mean capped rejection time by ~367 observations) and from 0.546 to 0.952 on HSIC (cutting mean capped time by ~794 observations); by effect size 0.25, all four methods reach power near 1.
- **Orders-of-magnitude speedup in online monitoring**: Avoiding Gram-matrix eigendecomposition reduces per-update median time at $n=2000$ to 0.043 ms (MMD) and 0.035 ms (HSIC), compared to 19.197 ms and 33.734 ms for warm-started SAGE—roughly a 450x to 960x speedup.
- **Radial GM dominates radial LIL in finite horizons, while Boot-AVT undercovers**: Despite LIL's tighter asymptotic rate, at $n=2000$ the radial LIL boundary is ~42.76 versus ~10.65 for radial GM, causing VEC-WWR-LIL to rarely reject through $\delta=0.4$ while VEC-GM rejects almost all paths by $\delta=0.2$. Meanwhile, Boot-AVT-Multi consistently undercovers (0.8660–0.9125) across all monitoring starts and both Gaussian and $t_5$ distributions.

## Highlights & Insights
- **Reframing degeneracy as a structural asset**: Rather than fighting the non-Gaussian chaos limit of degenerate U-statistics, row normalization exploits canonical degeneracy to induce a martingale-difference sequence, trading a mere logarithmic variance factor for spectrum-free calibration.
- **Harmonic-clock strong approximation bridges fixed-sample and anytime-valid inference**: Proving the $o_{a.s.}(T_n / \log T_n)$ variance-clock convergence rate couples the martingalized statistic to standard Brownian motion, allowing off-the-shelf scalar and radial Brownian boundaries to transfer directly with time-uniform coverage guarantees.
- **Numerically stable single-pass recursion**: The Welford-style centered sum-of-squares update computes exact plug-in variance and covariance estimates in $O(1)$ / $O(d^2)$ arithmetic without storing an $O(n^2)$ kernel matrix, making it straightforward to deploy in streaming drift and independence monitors.

## Limitations & Future Work
- **Restricted to fixed kernels without empirical centering**: As noted in Section 7, the HSIC experiments rely on analytically population-centered kernels $\widetilde{k}$; practical empirical centering introduces estimation error that requires additional time-uniform control outside the current analysis.
- **Fixed dimension $d$ and positive-definite covariance assumption**: The vector strong approximation and plug-in covariance estimator assume fixed $d$ and non-singular $\bm{\Omega}$; extending to high-dimensional vector kernels will require dimension-explicit martingale couplings (e.g., Cattaneo et al., 2025) and regularized covariance estimation.
- **Asymptotic guarantees and full-history retention**: Coverage is asymptotic as $m \to \infty$ rather than nonasymptotic, so choosing an appropriate start $m$ matters in finite samples; furthermore, although kernel matrices are not stored, computing $a_n$ still requires retaining all past observations and performing $n-1$ kernel evaluations per step.

## Related Work & Insights
- **vs SAGE (Cai et al., 2026)**: SAGE directly couples ordinary degenerate U-statistics to quadratic Gaussian chaos and estimates kernel eigenvalues, avoiding logarithmic variance inflation in theory; this paper instead row-normalizes to obtain a Gaussian martingale limit without spectral estimation, achieving higher power, faster detection, and hundreds-fold faster updates in moderate-alternative regimes.
- **vs Boot-AVT (Liu et al., 2026)**: Boot-AVT avoids explicit eigendecomposition via $B$ quadratic multiplier bootstrap trajectories at $O(BN^2)$ cost, but falls short of nominal 0.95 coverage in the paper's multivariate homogeneity and product-kernel benchmarks; the martingalized approach eliminates resampling altogether and preserves above-nominal simultaneous coverage in $O(N^2)$ time.
- **vs Row-Weighted MMD (Chatterjee and Ramdas, 2026) and Cross U-Statistics (Kim and Ramdas, 2024)**: Both prior lines restore asymptotic normality in fixed-sample testing via row weighting or sample splitting; this work generalizes row-weighted martingalization to arbitrary scalar and vector degenerate degree-two kernels with full process-level strong approximations for sequential inference.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly elevates row-weighted martingalization to harmonic-clock strong Gaussian approximations and multivariate Mahalanobis confidence ellipsoids for general degenerate kernels.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers scalar MMD/HSIC, per-update runtimes, three-sample homogeneity, and Gaussian/$t_5$ product kernels, though real-world streams and empirically centered kernels are not evaluated.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition where theory, online algorithms, simulations, and limitations align tightly.
- Value: ⭐⭐⭐⭐☆ Offers a practical, sub-millisecond-update framework for streaming two-sample drift detection, independence testing, and multi-sample monitoring.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Limitations on Autoregressive Token Generation via Sequential Sampling](limitations_on_autoregressive_token_generation_via_sequential_sampling.md)
- [\[ICLR 2027\] Tight Mistake–Abstention Tradeoffs for Sequential Prediction under Adversarial Injections](tight_mistakeabstention_tradeoffs_for_sequential_prediction_under_adversarial_in.md)
- [\[ICLR 2027\] Beyond Point Predictions: Distribution-Informed Prediction-Powered Inference](beyond_point_predictions_distribution-informed_prediction-powered_inference.md)
- [\[ICLR 2026\] Memory-Statistics Tradeoff in Continual Learning with Structural Regularization](../../ICLR2026/learning_theory/memory-statistics_tradeoff_in_continual_learning_with_structural_regularization.md)
- [\[ICLR 2026\] Variational Inference for Cyclic Learning](../../ICLR2026/learning_theory/variational_inference_for_cyclic_learning.md)

</div>

<!-- RELATED:END -->
