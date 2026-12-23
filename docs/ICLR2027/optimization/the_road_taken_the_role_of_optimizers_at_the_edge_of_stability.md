---
title: >-
  [Paper Note] The Road Taken: The Role of Optimizers at the Edge of Stability
description: >-
  [ICLR 2027][Optimization & Theory][Edge of Stability] Reformulates the edge of stability via learning impedance along the actual optimizer update direction, removing optimizer-dependent offsets up to 21.1x while cutting diagnostic compute by 95.3%.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Edge of Stability
  - Learning Impedance
  - First-Order Optimizers
date: 2026-12-19
content_hash: 83aeefc0251c7c9f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/) for clean math rendering, diagrams, and cross-venue search.

# The Road Taken: The Role of Optimizers at the Edge of Stability

**Conference**: ICLR 2027  
**arXiv**: [2608.18415](https://arxiv.org/abs/2608.18415)  
**OpenReview**: [https://openreview.net/forum?id=jEb5mFuMoP](https://openreview.net/forum?id=jEb5mFuMoP)  
**Area**: Optimization & Theory  
**Keywords**: Edge of Stability, Learning Impedance, First-Order Optimizers, Directional Smoothness, Root Locus Analysis  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/](https://en.papernotes.org/ICLR2027/optimization/the_road_taken_the_role_of_optimizers_at_the_edge_of_stability/)  

## TL;DR
This paper shows that classical edge-of-stability (EoS) bounds suffer systematic, optimizer-dependent offsets up to $\times 21.1$ because they assume updates always occupy the worst-case Hessian eigenmode, and introduces *learning impedance* $\zeta$ and the *realized edge of stability* $\hat{\zeta}$ along the actual update direction to eliminate these offsets while cutting diagnostic compute by 95.3%.

## Background & Motivation
One of the most striking phenomena in deep learning optimization is the edge of stability (EoS): on nonconvex loss landscapes, gradient descent (GD) does not stay strictly below the classical descent-lemma bound $\eta \lambda_{\max}(\mathbf{H}) \le 2$, but instead drives the top Hessian eigenvalue toward $2/\eta$ and hovers there. Follow-up studies (such as Cohen et al., 2023) extended this characterization to stateful optimizers with preconditioner $\mathbf{P}$ and momentum $\beta$, summarizing the stability limit as a separable relative edge $\chi := \eta S \Gamma / 2 \le 1$, where $S = \lambda_{\max}(\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2})$ is the preconditioned maximum sharpness and $\Gamma$ is a momentum-induced gain factor.

Yet when the authors systematically evaluate 14 full-batch first-order optimizers across five learning rates on CIFAR-10, the empirical hovering edge deviates dramatically and systematically from $\chi = 1$, spanning from $0.79$ to $21.07$. Even vanilla GD ($\mathbf{P}=I, Q\equiv 1, \Gamma=1$) climbs to a median $\chi$ of $1.624$ at larger step sizes; pole-zero QHM and Grokfast-style cascaded two-pole filters reach $1.576$ and $2.646$; and AdaGrad surges to $21.070$. These persistent violations expose an unstated *occupation hypothesis* buried inside prior EoS formulations: they implicitly assume the optimizer's actual update $\mathbf{u}_t$ continually occupies the worst-case eigenmode $\mathbf{v}_{\max}$, conflating an available worst-case spectral bound with the realized dynamical boundary.

Resolving this mismatch requires shifting focus from the static maximum curvature of the landscape to the local geometry along the actual step taken by the optimizer. **Core idea: define *learning impedance* $\zeta = B/A$ as the ratio of secant curvature dissipation to gradient-update alignment along the executed update ray, factorize it identically as $\zeta = \chi \varsigma / \tau$ into classical EoS, spatial participation, and temporal calibration, and use its running median $\hat{\zeta}$ as an offset-free *realized edge of stability*.**

## Method

### Overall Architecture
The authors model any stateful first-order optimizer as a discrete-time dynamical system driven by an input-dependent preconditioner $\mathbf{P}_t$ and a causal gradient filter $Q_t$: $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{u}_t$ with $\mathbf{u}_t = \mathbf{P}_t^{-1}(Q_t * \mathbf{g}_{\le t})_t$. Built on this unified formulation, the framework proceeds in four steps: it first generalizes the worst-case boundary $\chi$ to arbitrary causal filters via $z$-domain root-locus analysis; it next defines learning impedance $\zeta$ directly along the realized update ray without Hessian-vector products (HVPs); it then bridges $\zeta$ and $\chi$ through an exact three-factor log decomposition for online diagnostics; and finally, it characterizes oscillatory dynamics through Cauchy statistics to define the realized edge of stability $\hat{\zeta}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Input: gradient history g≤t, update u_t<br/>step size η, and loss change ΔL"]
    D1["Generalized EoS for Stateful Optimizers<br/>Root-locus escape gain Γ → worst-case χ"]
    D2["Learning Impedance Along the Actual Update<br/>Curvature load B / alignment A → ζ = B/A"]
    D3["Exact Three-Factor Decomposition & Diagnostics<br/>log|ζ| = log χ + log|ς| - log|τ|"]
    D4["Realized Edge of Stability Under Oscillation<br/>51-step running median ζ̂ & Cauchy IQR"]
    OUT["Output: offset-free dynamic boundary ζ̂ ≈ 1<br/>& online spatial/temporal budget diagnostics"]

    IN --> D1
    IN --> D2
    D1 --> D3
    D2 --> D3
    D3 --> D4
    D4 --> OUT
```

### Key Designs

**1. Generalized EoS for Stateful Optimizers: extending momentum factors to arbitrary causal filters via root-locus escape gain**

Prior EoS formulas derive $\Gamma(\beta)$ only for specific one-pole momentum schemes (Heavy Ball and Nesterov) and assume instability always occurs at the Nyquist frequency $z = -1$ (period-2 oscillation). For more general filters such as QHM, parallel dual momentum, or cascaded two-pole filters (e.g., Grokfast), the Nyquist formula can severely overestimate the true stability threshold when cumulative phase lag causes an interior-frequency escape.

Under a frozen quadratic objective with whitened eigenbasis decoupling, each eigenmode obeys the $z$-domain characteristic equation $z - 1 + \eta \lambda Q(z) = 0$ (assuming dc normalization $Q(1)=1$). By discrete-time control theory, stability holds iff all roots lie inside the unit circle. The smallest positive gain $k_\star(Q)$ at which the root locus first crosses the unit circle defines the general filter gauge $\Gamma := 2 / k_\star(Q)$:

$$k_\star(Q) = \min_{\omega \in \Omega_+(Q)} \left| \frac{1 - e^{i\omega}}{Q(e^{i\omega})} \right|, \quad \Omega_+(Q) := \left\{ \omega \in (0, \pi] : \frac{1 - e^{i\omega}}{Q(e^{i\omega})} \in \mathbb{R}_{>0} \right\}$$

This yields the exact frozen-quadratic stability condition $\chi := \eta S \Gamma / 2 \le 1$ for any stateful optimizer. The authors prove (Lemma B.3) that every positive mixture of one-pole filters—covering GD, Heavy Ball, Nesterov, the Adam family, QHM, and parallel dual momentum—always exits at the Nyquist frequency $\omega_\star = \pi$ with $\Gamma = Q(-1)$. In contrast, cascaded two-pole filters add phase lags across stages and detach from $\omega = \pi$ whenever $\beta > 1/3$, requiring the full root-locus gauge $\Gamma \neq Q(-1)$.

**2. Learning Impedance Along the Actual Update: measuring curvature dissipation relative to learning power on the executed ray**

Even with the exact root-locus gauge $\Gamma$, the spectral quantity $\chi \le 1$ remains a worst-case certificate tied to the top eigenvector $\mathbf{v}_{\max}$. Whenever the optimizer takes a step $\mathbf{u}_t$ that does not saturate this sharpest direction, $\chi$ systematically mispredicts the actual stability threshold.

Instead of probing $\mathbf{v}_{\max}$, the paper expands the loss along the executed update ray $\boldsymbol{\theta}(s) = \boldsymbol{\theta} - s\mathbf{u}$ using the weighted secant Hessian $\bar{\mathbf{H}}_{\eta,\mathbf{u}} := 2\int_0^1 (1-r)\nabla_{\boldsymbol{\theta}}^2 \mathcal{L}(\boldsymbol{\theta} - r\eta\mathbf{u})\mathrm{d}r$, giving the exact single-step identity $\Delta\mathcal{L} = -\eta A + \eta B$. Here, the gradient-update alignment score $A := \mathbf{g}^\top \mathbf{u} = -\mathrm{d}\mathcal{L}/\mathrm{d}s$ acts as the optimizer's *learning power*, while the curvature load $B := \frac{\eta}{2}\mathbf{u}^\top \bar{\mathbf{H}}_{\eta,\mathbf{u}}\mathbf{u}$ represents *power dissipation* caused by landscape curvature along $\mathbf{u}$. Their dimensionless ratio defines the *learning impedance*:

$$\zeta := \frac{B}{A} = \frac{A + \Delta\mathcal{L}/\eta}{A} = 1 + \frac{\Delta\mathcal{L}}{\eta \mathbf{g}^\top \mathbf{u}}$$

Physically, $\zeta$ measures the fraction of potential first-order loss reduction lost to second- and higher-order curvature ($\zeta < 1$ implies strict loss decrease, while $\zeta = 1$ marks the break-even boundary). Practically, because $\zeta$ is computed solely from the current gradient $\mathbf{g}$, executed update $\mathbf{u}$, and scalar loss difference $\Delta\mathcal{L}$, it is exact in full-batch training and requires zero Hessian-vector products.

**3. Exact Three-Factor Decomposition & Diagnostics: separating optimizer offsets into spatial participation and temporal calibration**

To explain why different optimizer families exhibit vastly different offsets in $\chi$, the authors factorize learning impedance $\zeta$ into an exact identity linking it to classical EoS:

$$\zeta = \frac{\eta S \Gamma}{2} \cdot \frac{\mathbf{u}^\top \bar{\mathbf{H}}_{\eta,\mathbf{u}} \mathbf{u}}{S \|\mathbf{u}\|_{\mathbf{P}}^2} \cdot \frac{\|\mathbf{u}\|_{\mathbf{P}}^2}{\Gamma \mathbf{g}^\top \mathbf{u}} = \chi \frac{\varsigma}{\tau}$$

The *spatial participation factor* $\varsigma := D^{\|\cdot\|_{\mathbf{P}}}/S$ measures what fraction of the maximum preconditioned sharpness $S$ is actually actuated by the directional smoothness along $\mathbf{u}$ ($\varsigma = 1$ only when $\mathbf{u}$ aligns with $\mathbf{v}_{\max}$). The *temporal calibration factor* $\tau := \Gamma A / \|\mathbf{u}\|_{\mathbf{P}}^2$ measures how closely the filtered gradient stream matches the escape-mode power prediction ($\tau \equiv 1$ identically for memoryless GD).

This yields the Coincidence Corollary (Corollary 5.1): $\zeta = \chi$ if and only if $\varsigma = \tau$, whereas structural coincidence $\varsigma = \tau = 1$ requires all four frozen mode-locked quadratic assumptions (Q1–Q4: local quadratic loss, frozen preconditioner, top-eigenmode lock, and Nyquist period-2 oscillation). The identity immediately demystifies the empirical offsets: for GD ($\tau \equiv 1$), $\chi > 1$ directly reflects incomplete spatial occupation ($\varsigma < 1$); AdaGrad's extreme $\chi \approx 21.1$ is almost entirely absorbed by tiny $\varsigma$; and Adam/AdamW/Heavy Ball hover near $\chi \approx \zeta \approx 1$ not because $\varsigma = 1$, but because $\varsigma$ and $\tau$ roughly cancel ($\varsigma \approx \tau$). Taking logarithms gives the additive diagnostic $\log|\zeta| = \log\chi + \log|\varsigma| - \log|\tau|$, enabling an online *impedance stack plot* that tracks how an optimizer balances spatial and temporal budgets step by step.

**4. Realized Edge of Stability Under Oscillation: recovering dynamic marginality via Cauchy median statistics**

Near the stability boundary, trajectories exhibit high-frequency oscillations and occasional negative gradient-update alignment ($A_t < 0 \Rightarrow \zeta_t < 0$), making instantaneous $\zeta_t$ too noisy to serve directly as a stability threshold.

Analyzing an oscillatory eigenmode $x_t = C r^t \cos(\phi_0 + t\omega)$ driven by conjugate roots $r e^{\pm i\omega}$ on a frozen quadratic, Theorem 6.1 proves that when phases $\phi_t \bmod \pi$ are equidistributed, $\zeta_t = \frac{1 - r\cos\omega}{2} + \frac{r\sin\omega}{2}\tan\phi_t$ converges weakly to a Cauchy distribution with location $m = (1 - r\cos\omega)/2$ and scale $\gamma = (r\sin\omega)/2$. This shows that transient negative alignment ($A_t < 0$) is not an optimization pathology, but the natural negative tail of the phase-induced Cauchy law with probability $(\pi - \omega)/(2\pi)$. Moreover, the median and interquartile range (IQR) exactly recover the modal spectral radius $r$:

$$\bigl(1 - 2\operatorname{Med}(\zeta)\bigr)^2 + \operatorname{IQR}(\zeta)^2 = r^2$$

For all Nyquist-escaping optimizers ($\omega = \pi$), the distribution collapses to a point mass $\zeta_t = (1+r)/2$, so spectral marginality $r = 1$ corresponds exactly to $\hat{\zeta} := \operatorname{Med}(\zeta) = 1$. Proposition 6.2 further establishes finite-window robustness under phase discrepancy and adversarial corruption. In practice, the authors adopt the 51-step running median $\hat{\zeta}_t^{51}$ as the standard *realized edge of stability* (with $\mathcal{R}(\zeta)$ incorporating IQR for off-Nyquist two-pole filters).

### Loss & Training
All primary neural network experiments follow the full-batch benchmark of Cohen et al. (2023): a 5-layer fully connected MLP (width 200 per layer, $\tanh$ activations, 777k parameters) trained with mean cross-entropy loss on the full deterministic 50,000-example CIFAR-10 training set without shuffling. The suite evaluates 14 optimizers (collapsing to 8 distinct causal filters $Q$), each swept over a geometrically spaced grid of 5 learning rates (e.g., $0.02\text{--}0.2$ for GD, $3\times 10^{-5}\text{--}10^{-3}$ for Adam/AdamW, and $10^{-2}\text{--}10^{-1}$ for AdaGrad). Per-run summary medians are computed over the interval from the first entry above $\chi > 0.75$ to the final exit below $\chi < 0.75$.

## Key Experimental Results

### Main Results
On full-batch CIFAR-10 training (5×200 $\tanh$ MLP), the classical relative edge $\chi = \eta S \Gamma / 2$ exhibits severe optimizer-dependent offsets up to $\times 21.1$, whereas the realized learning impedance $\zeta$ and its 51-step running median $\hat{\zeta}_{51}$ remain tightly bounded near $1.0$ across optimizer families (from Sections 3 & 6 and Appendix Table 6):

| Optimizer Family | Median $\chi$ Range ($\eta_1$–$\eta_5$) | $\chi$ Family Center | $\zeta$ Range | $\hat{\zeta}_{51}$ (Representative) | Dominant Offset Mechanism (Corollary 5.2) |
|------------------|-----------------------------------------|----------------------|---------------|-------------------------------------|-------------------------------------------|
| GD | 0.904–1.624 | 1.124 | 0.0001–0.9911 | 0.983 | (Q3) $\tau \equiv 1$, compensated by $\varsigma < 1$ |
| Heavy Ball | 0.820–0.964 | 0.949 | 0.0003–0.8870 | 0.983 | Near coincidence ($\varsigma \approx \tau$) after $\Gamma$ scaling |
| Nesterov | 0.836–1.123 | 1.060 | -0.00002–0.9780 | — | Mild $\varsigma/\tau$ mismatch |
| Adam | 0.927–0.980 | 0.960 | 0.1777–0.9487 | 0.964 | Near coincidence ($\varsigma \approx \tau$) after $\Gamma$ scaling |
| AdamW | 0.956–1.023 | 0.971 | 0.1158–0.9368 | 0.919 | Matches Adam; not a weight-decay artifact |
| RMSProp | 1.349–1.646 | 1.222* | 0.9782–1.0119 | — | (Q2)–(Q3) drifting preconditioner + non-maximal step |
| AdaGrad | **1.424–21.070** | 1.248* | 0.9822–1.0112 | 1.002 | (Q2)–(Q3) extreme $\chi$ absorbed by tiny $\varsigma$ |
| QHM (0.9, 0.7) | 0.961–1.576 | 1.100 | 0.0003–1.0016 | 1.000 | Moderate $\chi$ offset; Nyquist escape |
| Grokfast (0.4/0.7) | 0.982–2.646 | 1.021 | 0.0002–0.9646 | — | (Q4) off-Nyquist escape ($\omega_\star = 0.263\pi$) |
| Grokfast (0.7/0.85) | 0.988–2.049 | 1.040 | 0.0004–0.4766 | — | (Q4) off-Nyquist escape ($\omega_\star = 0.088\pi$) |

To verify the exactness of the root-locus gauge (Proposition 2.1) on a frozen quadratic $f(x) = \frac{1}{2}x^2$ (605 sweep runs, Appendix Table 3), the authors compare the root-locus prediction $2/\Gamma_{\mathrm{exp}}$ against the naive Nyquist bound $2/Q(-1)$ and the empirically observed stability boundary:

| Filter | Root-Locus $2/\Gamma_{\mathrm{exp}}$ | Naive Nyquist $2/Q(-1)$ | Escape Freq. $\omega_\star/\pi$ | Observed Stable/Unstable $\eta$ |
|--------|--------------------------------------|-------------------------|---------------------------------|---------------------------------|
| GD | 2.000 | 2.000 | 1.000 | [2.000, 2.010] |
| EMA-HB ($\beta=0.9$) | 38.000 | 38.000 | 1.000 | [37.81, 38.00] |
| QHM ($\beta=0.9, \nu=0.7$) | 5.9375 | 5.9375 | 1.000 | [5.908, 5.938] |
| two-pole (0.4/0.7) | **2.571** | 26.44 | 0.263 | **[2.571, 2.584]** |
| two-pole (0.7/0.85) | **0.681** | 139.8 | 0.088 | **[0.681, 0.684]** |

### Ablation Study
Table 1 compares the computational and memory overhead of each diagnostic component for a single full-batch Adam step (777k params, batch=50k, 8-step Lanczos, 1× RTX 5090):

| Component | Computation Method | HVPs | Time (ms) | Peak Mem. (MiB) | Note |
|-----------|--------------------|------|-----------|-----------------|------|
| $\chi = \eta S \Gamma / 2$ | $k$-step Lanczos sharpness | 8 | 110.15 ± 2.56 | 767.3 | Classical EoS; approximate and costly |
| $\varsigma = 2B/(\eta S \|\mathbf{u}\|_{\mathbf{P}}^2)$ | $k$-step Lanczos sharpness | 8 | 114.84 ± 1.15 | 767.3 | Only needed for offline spatial attribution |
| $\tau = \Gamma A / \|\mathbf{u}\|_{\mathbf{P}}^2$ | Gradient contractions | 0 | 5.22 ± 0.00 | 305.4 | Zero HVPs, negligible overhead |
| $\zeta = B/A$ | Gradient contractions + $\Delta\mathcal{L}$ | **0** | **5.20 ± 0.01** | **305.4** | **95.3% faster, 60.2% less memory, exact** |

Two additional analyses isolate higher-order geometry and window statistics. Comparing full spatial participation $\varsigma$ against its second-order-only counterpart $\varsigma_2 := \mathbf{u}^\top \mathbf{H} \mathbf{u}/(S\|\mathbf{u}\|_{\mathbf{P}}^2)$ (Figure 5) shows that while higher-order terms enable self-stabilization past the edge, their direct contribution to the magnitude of $\hat{\zeta}$ is small. Comparing running statistics across window sizes (Appendix E.2) shows that the running median stabilizes much faster than the IQR or the combined radius estimator $\mathcal{R}(\zeta)$, motivating $N = 51$ as the default window.

### Key Findings
- **The worst-mode occupation hypothesis fails even for vanilla GD**: Because GD has $\tau \equiv 1$ identically, its systematic rise from $\chi = 0.904$ to $1.624$ with increasing learning rate proves that updates do not stay locked to $\mathbf{v}_{\max}$ ($\varsigma < 1$), whereas $\hat{\zeta}_{51} = 0.983$ tracks the true dynamical edge.
- **Adam's apparent match to $\chi \approx 1$ is a cancellation effect**: Impedance stack plots show that both $\log|\varsigma|$ and $\log|\tau|$ are negative and comparable in magnitude for Adam, cancelling in $\varsigma/\tau$ rather than satisfying $\varsigma = 1$. Nearly identical centers for Adam (0.960) and AdamW (0.971) also rule out decoupled weight decay as a cause.
- **Cascaded two-pole filters break Nyquist predictions by two orders of magnitude**: On a frozen quadratic, the naive Nyquist limit $2/Q(-1) = 139.8$ for two-pole (0.7/0.85) overshoots the actual instability onset ($0.681$) by over $200\times$, whereas the root-locus gauge $2/\Gamma_{\mathrm{exp}} = 0.681$ hits it exactly.

## Highlights & Insights
- **Replacing the worst-case direction with "the road taken"**: Framing single-step progress via learning power $A$, curvature dissipation $B$, and learning impedance $\zeta = B/A$ turns an expensive approximate spectral proxy into an exact, zero-HVP diagnostic that is 95.3% faster to compute.
- **Additive log-impedance decomposition as an online debugging tool**: The exact identity $\log|\zeta| = \log\chi + \log|\varsigma| - \log|\tau|$ cleanly separates spectral sharpening ($\chi$), spatial rotation into flatter subspaces ($\varsigma$), and filter phase mismatch ($\tau$). This decomposition can be directly reused to diagnose custom optimizers or design adaptive step-size and momentum schedulers.
- **A statistical explanation for negative gradient-update alignment**: Proving that oscillatory modes induce a Cauchy distribution on $\zeta_t$ reframes sporadic negative alignment ($\mathbf{g}_t^\top \mathbf{u}_t < 0$) as an expected phase-tail artifact of off-Nyquist oscillation rather than a broken optimizer state.

## Limitations & Future Work
- **Restricted to deterministic full-batch optimization**: The exactness of $\zeta = 1 + \Delta\mathcal{L}/(\eta \mathbf{g}^\top \mathbf{u})$ relies on evaluating $\Delta\mathcal{L}$ on a fixed full-batch loss surface. In mini-batch training, stochastic batch shifts inject noise into $A$, $B$, and $\Delta\mathcal{L}$, leaving the extension to the Edge of Stochastic Stability (EoSS) as open future work.
- **Narrow empirical architecture scope**: Neural network experiments are limited to the 5×200 $\tanh$ MLP on CIFAR-10 (following Cohen et al., 2023) plus 1D/2D quadratics; verifying how $\hat{\zeta}$ and impedance stack plots behave in modern Transformers with normalization layers, residual connections, and ReLU/GELU activations remains to be explored.
- **Closed-loop optimizer control**: Because $\zeta_t$ is cheap and exact, a natural next step is turning $\hat{\zeta}_t^N$ from a passive diagnostic into an active feedback signal that adapts learning rates or filter coefficients online to keep training near optimal learning efficiency.

## Related Work & Insights
- **vs Cohen et al. (2021, 2023)**: Cohen et al. established the classical EoS formulation $\eta S \Gamma \le 2$ for GD and one-pole momentum/adaptive optimizers; this paper generalizes $\Gamma$ to arbitrary causal filters via root-locus analysis and proves that $\chi$ coincides with the realized dynamical edge only under four strict conditions (Q1–Q4).
- **vs Directional Smoothness Works (Lee & Jang, 2023; Mishkin et al., 2024; Islamov et al., 2026)**: Prior directional smoothness analyses moved beyond global $L$-smoothness to curvature along the step direction, but did not unify it with stateful filter gains $\Gamma$ or oscillatory statistics; this paper absorbs directional smoothness into $\varsigma$ and completes the picture with temporal calibration $\tau$ and Cauchy median estimation.
- **vs Control-Theoretic Optimizer Analyses (Lessard et al., 2016; Lee et al., 2024; Lee & Lee, 2026)**: Building on the LTI-filter perspective of momentum, this work connects root-locus frequency responses directly to EoS hovering behavior, explaining why cascaded two-pole filters like Grokfast escape off Nyquist.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing EoS around the executed update ray with an exact three-factor decomposition and Cauchy oscillation statistics is deeply original.
- Experimental Thoroughness: ⭐⭐⭐⭐ Comprehensive across 14 optimizers, 5-point LR grids, and 605 quadratic sweeps, though limited to a single full-batch MLP architecture.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from empirical paradox to control-theoretic derivation, exact counterexamples, and intuitive stack-plot diagnostics.
- Value: ⭐⭐⭐⭐⭐ Resolves a major theoretical gap in EoS while delivering a practical, zero-HVP diagnostic that cuts runtime by 95.3%.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Generalization Below the Edge of Stability: The Role of Data Geometry](../../ICLR2026/optimization/generalization_below_the_edge_of_stability_the_role_of_data_geometry.md)
- [\[ICLR 2027\] On the Stability and Convergence of Flow Map Training](on_the_stability_and_convergence_of_flow_map_training.md)
- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[NeurIPS 2026\] Edge of Stochastic Stability: Revisiting the Edge of Stability for SGD](../../NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd.md)
- [\[ICML 2026\] Conflicting Biases at the Edge of Stability: Norm versus Sharpness Regularization](../../ICML2026/optimization/conflicting_biases_at_the_edge_of_stability_norm_versus_sharpness_regularization.md)

</div>

<!-- RELATED:END -->
