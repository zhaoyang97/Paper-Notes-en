---
title: >-
  [Paper Note] Learnability and Competition in High-Dimensional Multi-Component ICA
description: >-
  [ICLR 2027][Learning Theory][Independent Component Analysis] Asymptotically exact mean-field PDE and overlap ODE theory for high-dimensional multi-component online ICA, uncovering decoupled vs. competition phases and learning-rate staircase transitions.
tags:
  - ICLR 2027
  - Learning Theory
  - Independent Component Analysis
  - Mean-Field Theory
  - High-Dimensional Online SGD
date: 2026-12-19
content_hash: 02bb0f0f83001e17
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/learnability_and_competition_in_high-dimensional_multi-component_ica/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/learnability_and_competition_in_high-dimensional_multi-component_ica/) for clean math rendering, diagrams, and cross-venue search.

# Learnability and Competition in High-Dimensional Multi-Component ICA

**Conference**: ICLR 2027  
**arXiv**: [2605.08552](https://arxiv.org/abs/2605.08552)  
**OpenReview**: [https://openreview.net/forum?id=e3DQlvGOYa](https://openreview.net/forum?id=e3DQlvGOYa)  
**Area**: Learning Theory  
**Keywords**: Independent Component Analysis, Mean-Field Theory, High-Dimensional Online SGD, Orthogonalization Competition, Learnability Boundaries  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/learnability_and_competition_in_high-dimensional_multi-component_ica/](https://en.papernotes.org/ICLR2027/learning_theory/learnability_and_competition_in_high-dimensional_multi-component_ica/)  

## TL;DR
This paper develops an asymptotically exact mean-field theory for high-dimensional multi-component online Independent Component Analysis (ICA), deriving a deterministic joint empirical-measure PDE and a closed overlap-matrix ODE system that characterize initialization-driven decoupled and competition phases, explicit learnability boundaries, and a discrete staircase transition in the number of recoverable components with respect to the learning rate.

## Background & Motivation
Independent Component Analysis (ICA) is a foundational unsupervised representation learning framework for recovering latent independent non-Gaussian sources from linear mixtures. Once observations are whitened (centered and decorrelated), second-order statistics collapse to the identity matrix and carry no directional information, forcing learning rules to rely on nonlinear score functions that extract higher-order moments. In streaming regimes, ICA is naturally implemented via single-sample projected stochastic gradient descent (SGD). Yet rigorous high-dimensional theory for online ICA has remained largely confined to single-component recovery: prior diffusion limits, finite-sample guarantees, uncoupled scaling limits, and recent FastICA/online-SGD analyses track only a single non-Gaussian direction, while the closest multi-component dynamical study examined only local metastable trapping in a specific Hebbian rule rather than a full-trajectory limit.

Moving from one component to multiple components is not a trivial parallel extension. Practical ICA estimates several directions simultaneously, and enforcing orthogonality after each gradient step tightly couples every estimate to the others. This introduces a central tension: orthogonalization is necessary to prevent estimates from collapsing onto the same latent source, yet under overlapping initializations it triggers direct conflicts, forced unlearning, and slow reorientation. As a result, high-dimensional learning trajectories are governed jointly by initialization geometry, step size, and higher-order data moments (fourth and sixth moments)—collective effects that single-component analyses cannot capture.

This paper approaches the problem from the mean-field perspective of interacting particle systems, tracking the coordinate-wise joint empirical measure of all learned estimates and ground-truth components while explicitly retaining the Gram–Schmidt orthogonalization coupling as ambient dimension diverges. **Core idea: prove that the joint empirical measure of multi-component online projected SGD converges in the high-dimensional limit to a deterministic nonlinear PDE, and close it into a finite-dimensional ODE system for the overlap matrix to analytically characterize decoupled vs. competition phases, explicit learnability boundaries, competition separatrices, and the learning-rate staircase phenomenon.**

## Method

### Overall Architecture
The analysis studies a high-dimensional whitened linear mixture model with diverging ambient dimension $n \to \infty$ and a finite number $p$ of latent components learned by single-sample projected SGD. The theoretical pipeline proceeds in four stages: starting from the whitened data model and Gram–Schmidt projected SGD updates, the authors define a coordinate-wise joint empirical measure and prove its convergence to a deterministic nonlinear PDE; next, in the unregularized setting, linear test functions close the infinite-dimensional PDE into a $p \times p$ overlap-matrix ODE system; finally, steady-state and phase-plane analyses of this ODE yield explicit learnability boundaries and the learning-rate staircase in the decoupled regime, alongside the competition separatrix and step-size instability tradeoff in the coupled regime.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Whitened High-Dim Mixture<br/>& Projected SGD Updates"] --> B["Joint Empirical Measure<br/>& Mean-Field PDE Limit"]
    B --> C["Closed Overlap-Matrix ODE<br/>& Two-Phase Structure"]
    C -->|Decoupled Init| D["Learnability Boundaries<br/>& Learning-Rate Staircase"]
    C -->|Overlapping Init| E["Competition Separatrix<br/>& Instability Tradeoff"]
```

### Key Designs

**1. Joint Empirical Measure & Mean-Field PDE Limit: turning orthogonality-coupled high-dimensional SGD into deterministic density evolution**

At each iteration $k$, the learner receives a single $n$-dimensional observation $\bm{y}_k = \frac{1}{\sqrt{n}}\bm{U}\bm{c}_k + \bm{a}_k$, where the $p$ columns of $\bm{U}\in\mathbb{R}^{n\times p}$ are mutually orthogonal with norm $\sqrt{n}$, the latent coefficients $\bm{c}_k$ are independent, zero-mean, unit-variance, and non-Gaussian, and the Gaussian term $\bm{a}_k$ lives in the orthogonal complement of the signal subspace so that $\mathbb{E}[\bm{y}_k\bm{y}_k^\top]=\bm{I}$. Maintaining row-orthogonal estimates $\bm{X}_k \in \mathbb{R}^{p\times n}$ of norm $\sqrt{n}$, the algorithm applies a row-wise nonlinear score update and regularizer gradient $\tilde{\bm{X}}_k = \bm{X}_k + \frac{\tau}{\sqrt{n}} f(\frac{1}{\sqrt{n}}\bm{X}_k \bm{y}_k)\bm{y}_k^\top - \frac{\tau}{n}\phi(\bm{X}_k)$ with learning rate $\tau$, followed by orthogonalization $\bm{X}_{k+1} = \mathrm{Orthogonalize}(\tilde{\bm{X}}_k)$ (analyzed concretely via Gram–Schmidt). Although the gradient step acts independently on each row, orthogonalization couples all estimates sequentially.

To capture this coupling exactly as $n\to\infty$, the authors define the coordinate-wise joint empirical measure $\mu_k^n(\bm{x}, \bm{u}) = \frac{1}{n}\sum_{\alpha=1}^n \delta(\bm{x}-\bar{\bm{x}}_k^{(\alpha)}, \bm{u}-\bar{\bm{u}}^{(\alpha)})$ on $\mathbb{R}^{2p}$. Under the time rescaling $k=\lfloor tn \rfloor$, Theorem 4.1 proves that whenever $\mu_0^n$ converges weakly, $f$ and $f'$ have at most polynomial growth, $\phi$ is Lipschitz, and all moments are bounded, the random measure process converges weakly to a deterministic limiting process $\mu_t$. When $\mu_t$ admits a density $P_t(\bm{x},\bm{u})$, it satisfies the strong-form Fokker–Planck-type nonlinear PDE:

$$\frac{\partial P_t}{\partial t} = -\nabla_{\bm{x}}(\bm{\omega}_t P_t) + \frac{1}{2}\mathrm{Tr}\big(\bm{\Lambda}_t \nabla_{\bm{x}}^2 P_t\big)$$

with diffusion matrix $\bm{\Lambda}_t = \tau^2 \bm{C}_t$ and drift $\bm{\omega}_t = -\frac{\tau^2}{2}\mathcal{T}(\bm{C}_t)\bm{x} - \tau\mathcal{T}(\bm{M}_t)\bm{x} + \tau\mathcal{T}(\bm{R}_t)\bm{x} + \tau\bm{\Psi}_t^\top\bm{u} - \tau\phi(\bm{x})$. The lower-triangular operator $\mathcal{T}(\bm{A}) = \mathrm{tril}(\bm{A}+\bm{A}^\top) - \mathrm{diag}(\bm{A})$ cleanly encapsulates sequential Gram–Schmidt projection: the $l$-th estimate experiences both self-normalization and first-order ($O(\tau)$) and second-order ($O(\tau^2)$) orthogonalization pullbacks from all preceding estimates $i<l$. This formulation tracks full coordinate distributions—including sparse $L_1$ regularization ($\phi(x)=0.1\,\mathrm{sgn}(x)$)—via deterministic macroscopic order parameters.

**2. Closed Overlap-Matrix ODE & Two-Phase Structure: uncovering initialization-driven collective regimes invisible to single-component theory**

To determine which estimated row recovers which latent component, the central macroscopic observable is the overlap matrix $\bm{Q}_t = \int \bm{x}\bm{u}^\top \mu_t\,\mathrm{d}\bm{x}\,\mathrm{d}\bm{u} \in \mathbb{R}^{p\times p}$. Without regularization ($\phi=0$), testing the weak PDE against linear functions $\varphi_{l,m}(\bm{x},\bm{u}) = x_l u_m$ eliminates the second-order diffusion term and yields a closed $p \times p$ ODE system (Corollary 4.3):

$$\frac{d\bm{Q}_t}{dt} = -\frac{\tau^2}{2}\mathcal{T}(\bm{C}_t)\bm{Q}_t - \tau\mathcal{T}(\bm{M}_t)\bm{Q}_t + \tau\bm{\Psi}_t^\top$$

where the effective projection variable is $\bm{\upsilon}_t = \bm{Q}_t \bm{c}_t + (\mathrm{diag}(\bm{I}-\bm{Q}_t\bm{Q}_t^\top))^{1/2}\bm{e}$ with $\bm{e}\sim\mathcal{N}(\bm{0},\bm{I})$, and $\bm{\Psi}_t = \mathbb{E}[\bm{c}_t f(\bm{\upsilon}_t)^\top - \bm{Q}_t^\top \mathrm{diag}(f'(\bm{\upsilon}_t))]$, $\bm{M}_t = \bm{Q}_t\bm{\Psi}_t$, $\bm{C}_t = \mathbb{E}[f(\bm{\upsilon}_t)f(\bm{\upsilon}_t)^\top]$ depend on the state solely through $\bm{Q}_t$.

Inspecting the initial overlap $\bm{Q}_0$ separates the trajectories into two qualitatively distinct regimes. In **Regime I (decoupled dynamics)**, each row and column of $\bm{Q}_0$ has a single dominant $O(1)$ entry and negligible off-target entries; $\bm{Q}_t$ remains permutationally diagonal, the lower-triangular coupling becomes inactive at leading order, and the dynamics reduce to $p$ independent 1D ODEs. In **Regime II (competition dynamics)**, multiple $O(1)$ entries in a row or column keep orthogonalization active at leading order: either multiple estimates pursue the same strongly non-Gaussian source until the winner forces the other to unlearn and slowly reorient, or a single estimate temporarily tracks multiple components before specializing. Appendix F confirms that this two-phase behavior is not an artifact of Gram–Schmidt—it persists under Householder QR, symmetric Löwdin (polar) orthogonalization, and $f(x)=\tanh(x)$.

**3. Learnability Boundaries & Learning-Rate Staircase: quantifying how higher-order moments and step size jointly bound recovery**

Setting $d\bm{Q}/dt = 0$ characterizes when nontrivial fixed points exist. In the decoupled regime, the steady-state condition simplifies to the diagonal equation $\tau\bm{\Psi}(\bm{I}-\bm{Q}_s^2) - \frac{\tau^2}{2}\mathrm{diag}(\mathbb{E}[f^2(\bm{\upsilon})])\bm{Q}_s = 0$. For the canonical cubic score $f(x) = -x^3$, substituting $q = Q_{j,j}^2$ reduces the seventh-order equilibrium equation to a cubic polynomial $P(q) = \xi q^3 + \eta q^2 + \zeta q + \varpi = 0$, where $\varpi=15$, $\xi = (m_6-15)-15(m_4-3)$, $\eta = (m_4-3)(15-2/\tau)$, and $\zeta = 2(m_4-3)/\tau$ in terms of the component's fourth and sixth moments $m_4, m_6$. Analyzing the cubic discriminant and reciprocal polynomial (while ruling out the unphysical $\xi<0$ branch that implies $m_6<0$) yields the exact necessary and sufficient learnability boundary for a root in $(0,1)$:

$$\eta^2\zeta^2 - 4\xi\zeta^3 - 4\eta^3\varpi - 27\xi^2\varpi^2 + 18\xi\eta\zeta\varpi > 0 \quad \text{and} \quad 3\varpi + 2\zeta + \eta < 0$$

This closed-form boundary maps the learnable region in $(\tau, m_4, m_6)$ space. As $\tau \to 0$, the boundary relaxes to the vertical asymptote $m_4 = 3$, meaning recovery depends solely on the sign of the fourth cumulant $\kappa_4 = m_4 - 3$. As $\tau$ grows, however, $O(\tau^2)$ stochastic gradient variance amplified by higher-order moments shrinks the learnable region. When $p$ components possess distinct $(m_4, m_6)$ pairs, increasing $\tau$ causes components to cross the boundary one by one, producing a discrete **staircase phenomenon** in the number of recoverable components.

**4. Competition Separatrix & Instability Tradeoff: explaining how coupled initialization shrinks stable step sizes and slows convergence**

Under coupled initialization for $p=2$, which source the first estimate captures dictates the competition dynamics of the second estimate. Taking the difference of logarithmic derivatives $\frac{d}{dt}\ln(Q_{1,2}/Q_{1,1})$ cancels shared normalization and noise damping terms, yielding the general separatrix condition $\frac{\mathbb{E}[c_1 f(\upsilon_1)]}{Q_{1,1}} = \frac{\mathbb{E}[c_2 f(\upsilon_1)]}{Q_{1,2}}$. For cubic nonlinearities $f(x)=\pm x^3$, this simplifies to an explicit cross-shaped separatrix in the $(Q_{1,1}, Q_{1,2})$ phase plane:

$$Q_{1,2} = \pm \sqrt{\frac{m_{1,4}-3}{m_{2,4}-3}}\, Q_{1,1}$$

Components with larger fourth-order excess kurtosis command wider basins of attraction. As the first estimate aligns with the winning source, it progressively tilts the vector field of the second estimate, forcing it to unlearn the contested direction before converging to the remaining component. This coupling imposes a sharp initialization-induced tradeoff: increasing the off-diagonal-to-diagonal ratio in $\bm{Q}_0$ significantly lowers the maximum stable learning rate $\tau_{\max}$ for full recovery (shifting the staircase curve leftward) and causes a steep nonlinear surge in convergence time.

### Loss & Training
The analyzed algorithm is strictly single-sample online projected SGD without mini-batching: each iteration processes one whitened $n$-dimensional vector $\bm{y}_k$ with constant learning rate $\tau$ via Eq. (2), followed by orthogonalization onto the norm-$\sqrt{n}$ Stiefel-like row constraint in Eq. (3). Across theoretical examples and simulations, latent coefficients follow a one-parameter controllable moment family $c_{k,i} = \beta_i \varepsilon_{k,1} + \sqrt{1-\beta_i^2}\,\varepsilon_{k,2}$ with $\varepsilon_{k,1}\sim\mathrm{Rademacher}$, $\varepsilon_{k,2}\sim\mathcal{U}(-\sqrt{3},\sqrt{3})$, and $\beta_i\in[0,1]$, allowing independent tuning of $m_4$ and $m_6$ while preserving zero mean and unit variance.

## Key Experimental Results
Because this is a theoretical and numerical-validation paper, experiments compare deterministic mean-field PDE/ODE predictions against Monte Carlo (MC) simulations and hyperspectral recovery rather than supervised SOTA tables; the core validation suite is summarized below.

### Main Results

| Experiment | Dimension & Components | Key Configuration | Target Validated | Theory vs. Empirical Match |
|------------|------------------------|-------------------|------------------|----------------------------|
| Joint & marginal density evolution (Fig. 1, 6–8) | $n=5000$ ($n=1000$ for $\phi=0$), $p=2$ | $\tau=0.01$, $\beta_1=1,\beta_2=0$; sparse truth $\rho_1=0.5,\rho_2=0.3$; $\phi(x)=0.1\,\mathrm{sgn}(x)$ and $\phi=0$ | Strong-form PDE density $P_t(x_1,x_2,u_1,u_2)$ | PDE contours match MC heatmaps closely at $t=0,100,200$ as estimates converge to three distinct sparse clusters |
| Decoupled & competition trajectories (Fig. 2–3) | $p=2$ (20 MC runs, $\pm 2\sigma$) | Decoupled: $Q_{0,i,i}=0.3,\tau=0.01,\beta=(0.95,1)$; Comp. (b): $Q_{0,i,j}=0.3,\tau=0.001,\beta=(0.2,1)$; Comp. (c): $\beta=(0.95,1)$ | Closed overlap ODE & phase-plane separatrix | ODE curves stay within MC $2\sigma$ bands; accurately reproduces source contention, unlearning, reorientation, and cross separatrix |
| Multi-component staircase transition (Fig. 4(a)–(b)) | $p=10$, decreasing $(m_4,m_6)$ with index | Sweep learning rate $\tau$ for decoupled vs. competition initializations | Recoverable component count predicted by Eq. (12) | Component count drops in discrete steps matching theoretical boundary crossings; competition shifts the staircase leftward |
| Indian Pines hyperspectral data (Fig. 5) | $n=200$ spectral bands, $p=2$ (Class 6 Grass Trees & Class 13 Wheat) | SVD whitening + QR-orthogonalized class centroids; $\tau=0.01,\beta_1=1,\beta_2=0.6$ (20 MC runs) | Moderate-dimension ODE trajectory & spatial masks | Empirical cosine similarities track within theoretical shaded regions; recovered spatial activation maps align cleanly with ground-truth masks |

### Ablation Study

| Configuration Variant | Setup | Key Observation & Note |
|-----------------------|-------|------------------------|
| Initial coupling strength (off-diag/diag ratio, Fig. 4(c)) | Gradually increase off-diagonal-to-diagonal ratio of $\bm{Q}_0$ | Maximum full-recovery learning rate $\tau_{\max}$ drops sharply while convergence time increases nonlinearly |
| Alternative nonlinearity: $\tanh(x)$ (Fig. 9(a)) | $f(x)=\tanh(x)$ with Gram–Schmidt, $n=1000,\tau=0.01,\beta=(0.2,1)$ (10 MC runs) | Overlap ODE matches MC simulations closely; competition and unlearning dynamics remain intact |
| Orthogonalization: Householder QR (Fig. 9(b)) | Sequential QR via Householder, $n=1000,\tau=0.001,Q_{0,i,j}=0.3,\beta=(0.2,1)$ | Exhibits clear component competition and forced unlearning, confirming independence from Gram–Schmidt |
| Orthogonalization: symmetric Löwdin (Fig. 9(c)) | Concurrent polar orthogonalization, $n=1000,\tau=0.001,Q_0=(0.35,0.45;0.4,0.5)$ | Same competition, unlearning, and reorientation pattern persists under symmetric orthogonalization |
| Non-Lipschitz $L_1$ regularizer (Fig. 1 vs. Fig. 7) | $\phi(x)=0.1\,\mathrm{sgn}(x)$ vs. $\phi(x)=0$ | Although Theorem 4.1 assumes Lipschitz $\phi$, PDE predictions remain accurate even for non-Lipschitz $L_1$ sign gradients |

### Key Findings
- **Initialization geometry directly dictates optimization cost**: Under the same source moments, switching from diagonal (decoupled) to uniform (coupled) initialization forces an order-of-magnitude reduction in step size (from $\tau=0.01$ to $\tau=0.001$) and introduces prolonged unlearning-and-reorientation transients.
- **Higher-order moments are a double-edged sword**: Under cubic scores, learnability depends jointly on $m_4$ and $m_6$; while larger non-Gaussian moments provide signal, they also amplify $O(\tau^2)$ stochastic gradient variance, causing components to lose stability earlier as $\tau$ increases and driving the discrete staircase drop.
- **Asymptotic predictions hold at moderate dimension**: Despite being derived in the $n\to\infty$ limit, the closed overlap ODE accurately tracks 20-run empirical dynamics on the $n=200$ Indian Pines hyperspectral scene, supporting practical relevance beyond ultra-high-dimensional asymptotics.

## Highlights & Insights
- **Compact encoding of orthogonalization via $\mathcal{T}(\cdot)$**: Packaging both first-order ($O(\tau)$) drift and second-order ($O(\tau^2)$) noise cross-terms of Gram–Schmidt into the lower-triangular operator $\mathcal{T}(\bm{M}_t)$ and $\mathcal{T}(\bm{C}_t)$ keeps the PDE and overlap ODE remarkably clean and directly generalizable to arbitrary finite $p$.
- **Actionable tuning insight from the learning-rate staircase**: Oversized learning rates in multi-component online ICA do not necessarily trigger global divergence—they selectively drop components whose $(m_4, m_6)$ profiles cross the stability boundary, providing a theoretical rationale for decaying step-size schedules when sources have heterogeneous higher-order moments.
- **Transferable analytical blueprint**: The recipe of combining a coordinate-wise joint empirical measure with linear test-function closure onto an overlap ODE can be transferred to streaming subspace tracking, Stiefel-constrained online dictionary learning, and multi-neuron competitive representation dynamics.

## Limitations & Future Work
- **Finite-$p$ scaling regime**: The theory assumes $p$ remains fixed as $n\to\infty$, leaving the extensive-rank regime where $p = \Theta(n)$ outside the current mean-field limit.
- **Closed-form boundaries restricted to cubic scores and $p=2$ competition**: While Theorem 4.1 and Corollary 4.3 hold for general polynomial-growth $f$ and finite $p$, the explicit learnability criterion (12) relies on finite-moment closure of $f(x)=-x^3$, and the competition separatrix (14) is solved only for $p=2$; non-polynomial nonlinearities like $\tanh$ involve all higher-order moments and resist closed-form boundaries.
- **Semi-synthetic real-data setup and proof scope**: The Indian Pines experiment constructs observations by taking QR-orthogonalized class centroids and synthetically remixing them with controllable coefficients $c_{k,i}$ per Eq. (1), rather than running directly on raw unmixed pixel streams; additionally, rigorous PDE proofs are given for Gram–Schmidt, whereas symmetric Löwdin orthogonalization is verified only numerically.
- **Future directions**: Extending the formal mean-field proof to symmetric orthogonalization, analyzing adaptive or decaying learning-rate schedules to mitigate competition slowdowns, and tackling extensive-$p$ multi-component limits are natural next steps.

## Related Work & Insights
- **vs. Single-component high-dimensional online ICA (Wang & Lu 2017; Li et al. 2016; Ricci et al. 2025)**: Prior works derive scaling limits, diffusion approximations, or finite-sample guarantees for recovering a single non-Gaussian direction without inter-component coupling; this paper generalizes the empirical-measure limit to $\mathbb{R}^{2p}$ with orthogonalization, revealing competition phases, separatrices, and staircase transitions that cannot exist in single-component theory.
- **vs. Basalyga & Rattray (2003) on multi-component online Hebbian ICA**: That earlier analysis examined local transient trapping near metastable fixed points for a specific Hebbian rule; this paper establishes a full-trajectory asymptotically exact PDE/ODE limit capturing global transients and explicit steady-state boundaries.
- **vs. Mean-field high-dimensional SGD (streaming PCA, two-layer nets, contrastive learning)**: Unlike streaming PCA driven by second-order covariance eigengaps, whitened ICA has degenerate second-order statistics and evolves purely through higher-order cumulants; this paper extends interacting-particle mean-field techniques to higher-order, orthogonality-constrained unsupervised learning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First full-trajectory mean-field PDE/ODE theory for orthogonality-coupled multi-component online ICA, uncovering the decoupled/competition phase structure and learning-rate staircase.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Thorough synthetic validation across densities, trajectories, staircases, nonlinearities, and orthogonalization schemes, though the hyperspectral test is semi-synthetic and limited to $p=2$.
- Writing Quality: ⭐⭐⭐⭐☆ Well-structured progression from problem setup and main theorems to phase portraits and steady-state boundaries, backed by detailed appendix derivations.
- Value: ⭐⭐⭐⭐☆ Provides concrete theoretical guidance on step-size stability, higher-order moment tradeoffs, and initialization geometry in high-dimensional multi-component representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When do data mixtures improve scaling laws? Insights from high-dimensional regression.](when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres.md)
- [\[ICLR 2026\] High-dimensional Analysis of Synthetic Data Selection](../../ICLR2026/learning_theory/high-dimensional_analysis_of_synthetic_data_selection.md)
- [\[NeurIPS 2025\] A High-Dimensional Statistical Method for Optimizing Transfer Quantities in Multi-Source Transfer Learning](../../NeurIPS2025/learning_theory/a_highdimensional_statistical_method_for_optimizing_transfer.md)
- [\[ICLR 2026\] Learning under Quantization for High-Dimensional Linear Regression](../../ICLR2026/learning_theory/learning_under_quantization_for_high-dimensional_linear_regression.md)
- [\[ICML 2026\] Asymptotic Optimality of the High-Dimensional Gaussian Mechanism and Improved Low-Dimensional Mechanisms for Differential Privacy](../../ICML2026/learning_theory/asymptotic_optimality_of_the_high-dimensional_gaussian_mechanism_and_improved_lo.md)

</div>

<!-- RELATED:END -->
