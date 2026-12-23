---
title: >-
  [Paper Note] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis
description: >-
  [ICLR 2027][Optimization & Theory][Diffusion Models] Establishes sharp non-asymptotic 2-Wasserstein bounds and matching first-order asymptotics for Gaussian targets, proving that diffusion removes Langevin's condition-number penalty during sampling while noise offers no analogous gain in score learning.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Diffusion Models
  - Langevin Dynamics
  - Condition Number
date: 2026-12-19
content_hash: 4dae9a91f4d8488c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/) for clean math rendering, diagrams, and cross-venue search.

# Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis

**Conference**: ICLR 2027  
**arXiv**: [2610.12052](https://arxiv.org/abs/2610.12052)  
**OpenReview**: [https://openreview.net/forum?id=RXeO3Tz7GR](https://openreview.net/forum?id=RXeO3Tz7GR)  
**Code**: [https://github.com/aperbost/diffusion-vs-Langevin](https://github.com/aperbost/diffusion-vs-Langevin)  
**Area**: Optimization  
**Keywords**: Diffusion Models, Langevin Dynamics, Condition Number, 2-Wasserstein Convergence, Implicit Bias  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/](https://en.papernotes.org/ICLR2027/optimization/diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis/)  

## TL;DR
This paper derives sharp non-asymptotic 2-Wasserstein bounds and matching first-order asymptotics for centered Gaussian targets under optimized hyperparameters, proving that diffusion removes both the $\sqrt{\kappa}$ rate penalty and the $\Theta(\kappa\log\kappa)$ burn-in of unadjusted and underdamped Langevin samplers, while showing that noise injection during score learning is essentially equivalent to early-stopped gradient descent.

## Background & Motivation
Diffusion models have become the dominant generative paradigm across images, audio, and molecular structures by learning the scores of progressively noised versions of a target distribution and reversing the process to sample. Yet iterative score-based sampling long predates modern diffusion models, exemplified by the unadjusted Langevin algorithm (ULA) and momentum-augmented underdamped Langevin dynamics (ULD). A fundamental theoretical question remains unresolved: what exact advantage does the forward noising process provide over classical Langevin samplers, and does that benefit originate in the sampling dynamics or in the score-learning phase?

Prior theory leaves two major gaps when trying to establish a clean separation. Under general log-concave assumptions, discretization bias from Euler-Maruyama schemes yields loose condition-number bounds (such as $\kappa^{3/2}$ in standard ULD complexity analyses), making tight algorithmic comparisons impossible. Meanwhile, existing Gaussian analyses of diffusion models either remain numerical without optimizing hyperparameters or condition-number scaling (Pierret & Galerne, 2025), or hold only in the small-step asymptotic limit (Hurault et al., 2025; 2026), missing the non-asymptotic interaction among step-size, horizon, and early-stopping threshold as well as any direct comparison with the learning phase.

To isolate the mechanism cleanly, the authors use centered Gaussian targets $\mathbb{P}=\mathcal{N}(0,\Sigma)$ as an analytically tractable testbed and separate the sampling phase (assuming exact scores) from the learning phase (finite-sample linear score matching). **Core idea: by diagonalizing all three samplers in the eigenbasis of $\Sigma$ to obtain closed-form covariance eigenvalues, the paper proves that diffusion eliminates condition-number dependence exclusively during sampling through a time-dependent score trajectory whose conditioning $\kappa_t \to 1$, whereas in score learning, noise injection reduces to isotropic ridge regularization that closely matches the implicit bias of gradient descent on the unnoised loss.**

## Method

### Overall Architecture
The analysis is structured around a centered Gaussian target $\mathbb{P}=\mathcal{N}(0,\Sigma)$ with condition number $\kappa=\lambda_{\max}/\lambda_{\min}$ and splits into two parallel investigations: sampling and learning. In the sampling phase, ULA, ULD, and the reverse-time diffusion sampler are cast into a unified linear Gaussian recursion whose matrices commute with $\Sigma$. Projecting onto the orthonormal eigenbasis of $\Sigma$ decouples the $d$-dimensional dynamics into $d$ independent scalar recursions, yielding closed-form eigenvalues for the $N$-th iterate, tight 2-Wasserstein error decompositions, optimized hyperparameters, and matching $N\to\infty$ asymptotics. In the learning phase, the paper compares zero-initialized gradient descent on unnoised score matching $L$ versus noised denoising score matching $L_\sigma$ in the overparameterized regime ($m<d$), characterizing the estimated covariance matrices in closed form.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Centered Gaussian Target N(0, Σ)<br/>Condition number κ = λ_max / λ_min"] --> B["Unified Eigenbasis Decoupling &<br/>Closed-Form Eigenvalues"]
    B -->|Time-homogeneous score s(x)=-Σ⁻¹x| C["Langevin Error Decomposition &<br/>Dual κ Penalty (Rate + Burn-in)"]
    B -->|Time-dependent score s_t(x)=-(Σ+tI)⁻¹x| D["Diffusion Three-Term Trade-off &<br/>κ-Free Geometric Grid"]
    A --> E["Score Learning Comparison<br/>Unnoised GD Implicit Bias vs Noise Ridge"]
    C --> F["Matching First-Order Asymptotics &<br/>ε-Complexity Separation"]
    D --> F
    E --> G["Takeaway: Noising Helps Sampling, Not Learning"]
```

### Key Designs

**1. Unified Eigenbasis Decoupling & Closed-Form Eigenvalues: reducing high-dimensional samplers to independent scalar recursions**

On general targets, bounding discretization bias and mixing time simultaneously is notoriously loose, obscuring the true dependence on $\kappa$. The paper establishes a unified structural lemma (Lemma A.1): whenever the initial covariance and all update matrices lie in the commuting class $\mathcal{A}(\Sigma)$ of matrices diagonal in the eigenbasis $P$ of $\Sigma=P\Lambda P^\top$, the joint position-velocity iterates $(X_k, V_k)$ remain centered Gaussian and decouple into $d$ mutually independent scalar pairs $(x_k^{(i)}, v_k^{(i)})$.

ULA, ULD, and the diffusion sampler initialized at $\mathcal{N}(0, TI)$ all fall into this class. Consequently, the eigenvalues $\lambda_i^{(N)}$ of the $N$-th iterate covariance are simply scalar variances, and Gelbrich's formula reduces the 2-Wasserstein error directly to the Euclidean distance between square-rooted spectra:

$$W_2(\mathbb{P}_N, \mathbb{P}) = \left(\sum_{i=1}^{d} \left(\sqrt{\lambda_i^{(N)}} - \sqrt{\lambda_i}\right)^2\right)^{1/2}$$

Bypassing functional inequalities altogether allows exact closed-form expressions for $\lambda_i^{(N)}$, enabling both sharp non-asymptotic upper bounds and matching first-order asymptotics.

**2. Langevin Error Decomposition & Dual $\kappa$ Penalty: exposing why time-homogeneous scores fail under anisotropy**

Both ULA and ULD rely solely on the fixed target score $s(x)=-\Sigma^{-1}x$, operating throughout sampling under the fixed anisotropy $\kappa$. Using the triangle inequality, the authors split the error into an early-stopping term $W_2(\mathbb{P}_N, \mathbb{P}_\infty)$ measuring distance to the biased discrete invariant law $\mathbb{P}_\infty$, and a discretization bias $W_2(\mathbb{P}_\infty, \mathbb{P})$ caused by Euler-Maruyama integration. Within the admissible stability range, the early-stopping term decays exponentially as $\exp(-c\eta N/\lambda_{\max})$, while the discretization bias grows linearly with the effective step-size as $\sqrt{\mathrm{Tr}(\Sigma^{-1})}\,\eta$.

Optimizing this convex trade-off gives $\eta = \frac{1}{2}\lambda_{\max}\frac{\log N}{N}$ for ULA, and an identical effective step-size $\phi=\eta/\gamma$ for ULD in the large-friction regime $\gamma=\sqrt{8/\lambda_{\min}}$ (the small-friction regime yields the exact same rate, confirming that Euler-Maruyama ULD offers no conditioning acceleration). Crucially, admissibility requires $\eta \le \lambda_{\min}$ for ULA and $\eta\gamma \le 1$ for ULD, imposing a mandatory burn-in of $N_\star = \Theta(\kappa\log\kappa)$ iterations before the optimized step-size is even valid. Even after burn-in, the stiffest eigendirection caps the step-size while the flattest slows mixing, leaving a rate of $\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N} = \Theta(\sqrt{d\kappa\lambda_{\max}}\log N/N)$ that pays an unavoidable $\sqrt{\kappa}$ factor.

**3. Diffusion Three-Term Trade-off & $\kappa$-Free Geometric Grid: annealing geometry via time-dependent scores**

The authors analyze the pure Brownian forward process $\mathrm{d}X_t=\mathrm{d}W_t$ paired with the reverse SDE $\mathrm{d}Y_t = s_{T-t}(Y_t)\mathrm{d}t + \mathrm{d}W_t$ on $[\delta, T]$. This convention is specifically chosen because the per-step variance contraction factor $(1-\eta_{k+1}/(\lambda+\tau_k))^2 = (\frac{\lambda+\tau_{k+1}}{\lambda+\tau_k})^2$ telescopes cleanly, yielding a compact closed-form expression for the $N$-th covariance eigenvalue:

$$\lambda_i^{(N)} = \left(\frac{\lambda_i+\delta}{\lambda_i+T}\right)^2 T + (\lambda_i+\delta)^2 \sum_{j=1}^{N} \frac{\eta_j}{(\lambda_i+\tau_j)^2}$$

Geometrically, the noised score $s_t(x)=-(\Sigma+tI)^{-1}x$ has condition number $\kappa_t = (t+\lambda_{\max})/(t+\lambda_{\min}) \to 1$ as $t\to\infty$, so sampling begins in a nearly isotropic regime and only encounters the target's ill-conditioning as $t\to\delta$. Using a geometric time grid $\tau_k = T(\delta/T)^{k/N}$ that takes coarse steps far from the data and fine steps near $\delta$, the error splits into three terms: initialization error from starting at $\mathcal{N}(0, TI)$ instead of $\mathcal{N}(0, \Sigma+TI)$ ($O(T^{-2})$), quadrature discretization error approximating $\int_\delta^T (\lambda+\tau)^{-2}\mathrm{d}\tau$ ($O(\frac{\sqrt{\mathrm{Tr}\Sigma}}{N}\log(T/\delta))$), and early-stopping error at $\delta$ ($O(\sqrt{d\delta})$).

Setting $T\propto\sqrt{N}$ and $\delta\propto N^{-2}$ pushes initialization and early-stopping errors to $O(1/N)$, leaving a discretization-dominated bound valid for all $N\ge 1$ with no burn-in and no dependence on $\kappa$ or $\lambda_{\min}$. Its asymptotic equivalent is $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$ with an asymptotically exact bound-to-error ratio of 1. Furthermore, both the spectrum-adaptive schedule (Theorem 3) and the spectrum-agnostic schedule using only $\lambda_{\max}$ (Proposition 4) achieve the exact same first-order asymptotics.

**4. Score Learning Comparison: proving unnoised GD implicit bias and noised ridge regularization nearly coincide**

To test whether noise injection also helps during training, the paper studies linear score estimation $s_A(x)=-Ax$ from $m$ samples with empirical covariance $\hat{\Sigma}$, comparing zero-initialized gradient descent on the standard score-matching objective $L(A)$ against the noised denoising objective $L_\sigma(A)$. Direct computation shows $L_\sigma(A) = L(A) + \frac{\sigma^2}{2}\|A\|_F^2$, proving that adding Gaussian noise of variance $\sigma^2$ is algebraically identical to explicit Frobenius ridge regularization.

In the overparameterized regime ($m<d$, where $\hat{\Sigma}$ is singular), Theorem 7 characterizes the inverse iterates in closed form: unnoised GD produces $A_K^{-1} = \hat{\Sigma} + \frac{1}{K\alpha}\Pi_{\mathrm{Ker}\hat{\Sigma}} + O(\rho_1^K)$, whereas noised GD produces $(A_K^\sigma)^{-1} = \hat{\Sigma} + \sigma^2 I + O(\rho_2^K)$. Both recover $\hat{\Sigma}$ exponentially fast on its range and differ only in regularization support: GD's implicit bias regularizes exclusively the unseen nullspace $\mathrm{Ker}\hat{\Sigma}$, whereas noise shifts all directions uniformly by $\sigma^2 I$. In the regime required to faithfully recover the true covariance ($\sigma^2, (K\alpha)^{-1} \ll \hat{\lambda}_{\min}^+$), the two estimators are essentially indistinguishable, indicating that noising provides no unique regularization advantage in the learning phase.

## Key Experimental Results

Because this is a theoretical paper, all numerical experiments evaluate $W_2(\mathbb{P}_N, \mathbb{P})$ exactly in closed form using the derived eigenvalue formulas (with zero Monte Carlo variance) to verify the tightness of the bounds, asymptotic constants, and $\varepsilon$-complexity scaling laws.

### Main Results

The table below summarizes the core theoretical guarantees for centered Gaussian targets $\mathcal{N}(0,\Sigma)$ (corresponding to Table 1, Theorem 1, Theorem 3, and Corollary 5 in the paper), with $\kappa=\lambda_{\max}/\lambda_{\min}$.

| Algorithm | Leading Non-Asymptotic Bound | Exact First-Order Asymptotic ($N\to\infty$) | $\varepsilon$-Complexity ($\tilde{O}$) | Burn-in Requirement $N_\star$ |
|-----------|------------------------------|---------------------------------------------|----------------------------------------|-------------------------------|
| ULA | $\frac{1}{4}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\frac{1}{8}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\tilde{O}\!\left(\kappa + \frac{\sqrt{d\kappa\lambda_{\max}}}{\varepsilon}\right)$ | $\Theta(\kappa\log\kappa)$ |
| ULD (EM) | $\frac{3}{7}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\frac{1}{4}\lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})}\frac{\log N}{N}$ | $\tilde{O}\!\left(\kappa + \frac{\sqrt{d\kappa\lambda_{\max}}}{\varepsilon}\right)$ | $\Theta(\kappa\log\kappa)$ |
| Diffusion (Theorem 3) | $\frac{5}{8}a_N\rho^{1/N}\sqrt{\mathrm{Tr}\Sigma}\frac{\log(\rho^{2/5}N)}{N}$ | $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$ | $\tilde{O}\!\left(\frac{\sqrt{d\lambda_{\max}}}{\varepsilon}\right)$ | None ($N \ge 1$) |

### Ablation Study

The authors evaluate four spectral families in dimension $d=1000$ ($\lambda_{\max}=1$, $\kappa\in\{10, 10^2, \dots, 10^8\}$) and compare spectrum-adaptive versus spectrum-agnostic diffusion schedules, testing the universal collapse against effective conditioning $\kappa_{\mathrm{eff}} := \lambda_{\max}\sqrt{\mathrm{Tr}(\Sigma^{-1})/\mathrm{Tr}\Sigma}$ (Figures 1 and 2).

| Config / Spectral Family | Observed Behavior & Accuracy | Note |
|--------------------------|------------------------------|------|
| Log-uniform spectrum ($\lambda_i=\kappa^{-(i-1)/(d-1)}$, $d=1000$, $\kappa=10^6$) | Diffusion tracks its asymptote from $N\approx 10^2$; ULA/ULD stall near $\sqrt{\mathrm{Tr}\Sigma}$ for $N<N_\star$ | Confirms Langevin is pinned to max admissible step $\eta=\lambda_{\min}$ until $N\gtrsim \kappa\log\kappa$ |
| Four spectral families (log-uniform, power law, two-block $1/2$, two-block $1/d$) at $N=10^{12}$ | Ratio $W_2^{\mathrm{Langevin}}/W_2^{\mathrm{diffusion}}$ collapses onto $\frac{1}{5}\kappa_{\mathrm{eff}}$ (ULA) and $\frac{2}{5}\kappa_{\mathrm{eff}}$ (ULD) within 3.4% | Zero fitted constants; 3.4% deviation matches finite-$N$ correction $1/\log N \approx 3.6\%$ |
| $\varepsilon$-complexity at $\varepsilon = 10^{-3}\sqrt{\mathrm{Tr}\Sigma}$ across $\kappa$ | Diffusion budget $N_\varepsilon$ is completely flat in $\kappa$; Corollary 5 sufficient bounds stay within $3\times$ of observed budgets | Langevin scales as $\sqrt{\kappa}$ initially, then transitions to linear $\kappa$ burn-in once $\varepsilon \gtrsim \lambda_{\min}\sqrt{\mathrm{Tr}(\Sigma^{-1})}$ |
| Spectrum-adaptive (Theorem 3) vs spectrum-agnostic (Proposition 4, $T=\sqrt{N}, \delta=1/N^2$) | Finite-$N$ upper bounds differ by $\sqrt{\rho}\in[1,\sqrt{d}]$, while $N\to\infty$ asymptotics are identical | Confirms knowing only $\lambda_{\max}$ suffices to reach the exact asymptotic constant $\frac{5}{8}\sqrt{\mathrm{Tr}\Sigma}\frac{\log N}{N}$ |

### Key Findings
- **Dual conditioning penalty and two-regime scaling**: Ill-conditioning hurts Langevin samplers twice—via a $\sqrt{\kappa}$ rate multiplier and a $\Theta(\kappa\log\kappa)$ burn-in. At fixed relative tolerance $\varepsilon$, increasing $\kappa$ pushes Langevin from $\sqrt{\kappa}$ scaling into a linear-in-$\kappa$ burn-in regime, whereas diffusion's step budget remains invariant to $\kappa$.
- **No conditioning speedup for Euler-Maruyama ULD**: In both large-friction and small-friction regimes, Euler-Maruyama ULD exhibits the exact same asymptotic order as ULA (with a slightly larger constant, $1/4$ vs. $1/8$), showing that momentum alone does not remove conditioning dependence under basic EM discretization.
- **Asymptotic exactness and schedule robustness**: Theorem 3's non-asymptotic bound approaches a ratio of 1 relative to the true error as $N\to\infty$, and Proposition C.7 proves that any geometric schedule with $T=A\sqrt{N}$ and $\delta=B/N^2$ achieves the same leading constant independent of $A$ and $B$.

## Highlights & Insights
- **Telescoping forward convention**: Choosing pure Brownian noising $\mathrm{d}X_t=\mathrm{d}W_t$ causes consecutive reverse-step contraction factors to telescope cleanly, turning a messy product of matrices into a Riemann sum quadrature error. This algebraic choice exposes the exact balance among initialization, discretization, and early stopping without loose bounding artifacts.
- **Decoupling sampling from learning**: The sharpest "aha" moment is not just proving diffusion samples faster, but directly testing whether noise helps score estimation and finding that it does not (Theorem 7). Showing that noised score matching merely replaces GD's nullspace implicit bias with uniform ridge regularization cleanly attributes diffusion's advantage to geometric annealing during sampling.
- **Robust spectrum-agnostic schedules**: Proving that any geometric grid with $T\propto\sqrt{N}$ and $\delta\propto N^{-2}$ hits the exact same asymptotics as the spectrum-optimal schedule suggests a general principle for designing low-tuning diffusion schedules when the data covariance spectrum is unknown.

## Limitations & Future Work
- **Restricted to centered Gaussian targets**: The entire proof relies on simultaneous diagonalization in a fixed eigenbasis; for multimodal or general log-concave distributions whose score eigenvectors rotate across noise scales, establishing equally sharp condition-number separations remains an open problem.
- **Exact score assumed during sampling**: Sampling (Section 2) and learning (Section 3) are analyzed separately without propagating finite-sample score estimation error—especially variance blow-up near $t\to\delta$—into the end-to-end sampling complexity.
- **Standard Euler-Maruyama integrator for ULD**: Higher-order or randomized integrators (such as splitting schemes or randomized midpoint methods, e.g. Apers et al., 2024) are known to improve ULD's conditioning dependence on Gaussians; comparing higher-order diffusion ODE/SDE solvers against higher-order kinetic Langevin schemes is a natural next step.

## Related Work & Insights
- **vs Pedregosa (2023) / Durmus et al. (2019)**: Prior work established two-term error decompositions for ULA on Gaussian and log-concave targets; this paper optimizes hyperparameters explicitly, derives matching first-order asymptotics, and provides the first tight bias analysis of Euler-Maruyama ULD on Gaussians.
- **vs Hurault et al. (2025; 2026) / Pierret & Galerne (2025)**: While these concurrent works also analyze Gaussian diffusion in Wasserstein distance, Pierret & Galerne focus on numerical evaluation without optimal conditioning rates and Hurault et al. work in the small-step asymptotic limit; this paper provides fully non-asymptotic bounds with asymptotic ratio 1 alongside a direct Langevin and score-learning comparison.
- **vs Ali et al. (2020)**: Extends the classical equivalence between gradient-flow implicit regularization and explicit ridge regularization paths from least squares to linear score matching ($L$ vs. $L_\sigma$), giving a clean theoretical lens on early stopping versus noise injection in diffusion training.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First rigorous separation of diffusion vs. ULA/ULD condition-number dependence with matching asymptotics, paired with a sharp learning-phase implicit bias contrast.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Closed-form numerical checks span four spectral families and $\kappa$ up to $10^8$ to validate constants and scaling laws precisely, though no non-Gaussian synthetic tests are included.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clean theorem progression, and transparent geometric intuition ($\kappa_t\to 1$ and burn-in mechanics).
- Value: ⭐⭐⭐⭐⭐ Serves as a textbook theoretical benchmark explaining why diffusion models outperform classical Langevin samplers on ill-conditioned high-dimensional distributions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)
- [\[ICLR 2027\] LatentFlow: A General Framework for Conditioning Stochastic Processes](latentflow_a_general_framework_for_conditioning_stochastic_processes.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICLR 2027\] Acceleration and its Limits in Gaussian Variational Inference](acceleration_and_its_limits_in_gaussian_variational_inference.md)
- [\[ICLR 2027\] Moment-Accurate Gaussian Mixtures for Constant-Step Stochastic Approximation](moment-accurate_gaussian_mixtures_for_constant-step_stochastic_approximation.md)

</div>

<!-- RELATED:END -->
