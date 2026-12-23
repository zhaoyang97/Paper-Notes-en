---
title: >-
  [Paper Note] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming
description: >-
  [ICLR 2027][Optimization & Theory][Chance-Constrained Programming] D3Opt learns a reusable risk-conditioned feasible diffusion prior once from constraint-only data and optimizes arbitrary post-specified non-convex, non-smooth objectives via annealed derivative-free Feynman-Kac particle correction.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Chance-Constrained Programming
  - Diffusion Models
  - Derivative-Free Optimization
  - Feynman-Kac Correction
date: 2026-12-19
content_hash: 8a8243b25bf417c5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_/) for clean math rendering, diagrams, and cross-venue search.

# Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming

**Conference**: ICLR 2027  
**arXiv**: [2610.03071](https://arxiv.org/abs/2610.03071)  
**OpenReview**: [https://openreview.net/forum?id=lWpHQ7sBfm](https://openreview.net/forum?id=lWpHQ7sBfm)  
**Area**: Optimization  
**Keywords**: Chance-Constrained Programming, Diffusion Models, Derivative-Free Optimization, Feynman-Kac Correction, Objective Transfer  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_/](https://en.papernotes.org/ICLR2027/optimization/learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_/)  

## TL;DR
This paper proposes D3Opt, a derivative-free diffusion framework that decouples chance-constraint modeling from objective optimization: a risk-conditioned diffusion prior is trained once on constraint-filtered decisions and frozen, while an annealed particle-based Feynman-Kac correction optimizes arbitrary post-specified non-convex and non-smooth objectives using only function evaluations.

## Background & Motivation
Chance-constrained programming (CCP) enforces that uncertain constraints hold with probability at least $1-\rho$, underpinning applications such as economic dispatch, optimal power flow, vehicle routing, and production planning. Classical solvers rely on deterministic reformulations, conservative convex approximations, or sample average approximation (SAA), yet empirical chance constraints are typically non-convex and discontinuous, and every new objective requires re-solving from scratch. Recent diffusion-based solvers such as GGDOpt and DiffOPT model constrained decision regions as data distributions, but GGDOpt trains on solutions of objective-dependent restricted problems—tying its dataset to one specific objective—and relies on first- or second-order objective gradients at inference, which fails on non-smooth, non-convex, or black-box objectives such as valve-point generation costs.

The core tension is that in many operational settings the uncertainty model and reliability requirements remain fixed while objectives shift frequently and may lack usable derivatives, yet existing learning-based solvers entangle objective preferences with prior training or gradient guidance. On the other hand, applying naive importance weighting to a frozen prior at inference (as in derivative-free DiffOPT) suffers from severe weight degeneracy when concentrating probability mass toward sharp low-temperature optima.

This paper separates learning where feasible decisions lie from selecting which feasible decisions are preferred. Training never touches any objective function, using only two-set scenario filtering to learn a risk-conditioned diffusion prior; at inference, the frozen reverse diffusion serves as a baseline transport while particle-based Feynman-Kac correction gradually tilts the trajectory measure toward low-objective regions. **Core idea: learn and freeze an objective-free, risk-conditioned feasible diffusion prior once, then apply annealed particle-based Feynman-Kac correction along the frozen reverse diffusion to perform derivative-free optimization across arbitrary post-specified objectives.**

## Method

### Overall Architecture
D3Opt consists of an offline constraint-learning phase and an online derivative-free optimization phase. Offline, candidate decisions and risk levels $\rho$ are sampled from objective-independent proposals, filtered through two independent scenario sets for empirical chance feasibility, and used to train a risk-conditioned DDPM that is then permanently frozen. Online, given a post-specified objective $f$ and target risk $\rho$, D3Opt propagates $M$ interacting particles through the frozen reverse diffusion kernels, reweights them at every step using an annealed incremental Feynman-Kac potential evaluated only on denoised decision predictions, triggers adaptive resampling when effective sample size drops, and returns the terminal particle with the lowest objective value.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Decision Domain + Chance Constraints<br/>Objective-Independent"] --> B["Objective-Free Constraint Filtering &<br/>Risk-Conditioned Diffusion Prior"]
    B --> C["Frozen Reverse Diffusion Kernels<br/>Post-Specified Objective f & Risk ρ"]
    C --> D["Annealed Derivative-Free<br/>Feynman-Kac Particle Correction"]
    D --> E["Adaptive ESS Resampling<br/>Iterate to Terminal Step t_K"]
    E -->|Theoretical Guarantee| F["Feasibility Preservation &<br/>Three-Term Error Decomposition"]
    E --> G["Output Lowest-Objective Particle"]
```

### Key Designs

**1. Objective-Free Constraint Filtering & Risk-Conditioned Diffusion Prior: Learn Feasibility Once for Reuse Across Objectives and Risk Levels**

To eliminate the objective-specific data dependency of methods like GGDOpt, D3Opt builds its training dataset without evaluating any objective function or solving auxiliary optimization subproblems. Candidate decisions are drawn from an objective-independent proposal distribution over the deterministic decision domain, paired with target risk levels $\rho$ sampled uniformly over $[\rho_{\min}, \rho_{\max}]$. Each candidate is evaluated on two independent uncertainty scenario sets (a labeling set and a validation set) to compute empirical constraint-satisfaction probabilities, and a pair $(X, \rho)$ is retained only if both estimates meet or exceed $1-\rho$. This dual-set filter curbs finite-scenario overfitting while keeping the data distribution strictly objective-agnostic.

Using the filtered dataset, D3Opt trains a variance-preserving DDPM noise predictor conditioned on $\rho$ to approximate the chance-feasible distribution across risk levels. Because the objective function is absent from data generation, training loss, and checkpoint selection, the resulting conditional reverse diffusion kernels can be frozen once and reused across entirely new post-specified objectives as well as different risk requirements within the training interval.

**2. Annealed Derivative-Free Feynman-Kac Particle Correction: Tilt the Frozen Prior to Low-Temperature Optima via Function Values Alone**

Under the optimization-as-sampling view, approaching the global feasible minimum corresponds to the low-temperature limit $\beta \to \infty$ of the Boltzmann-tilted target $\pi_{\theta,\beta}(x \mid \rho) \propto p_\theta(x \mid \rho)\exp[-\beta f(x)]$. One-shot importance reweighting at the terminal step collapses at large $\beta$, while gradient guidance requires differentiability. D3Opt resolves both issues by introducing a prescribed annealing schedule $\beta_k = \beta_{\max}(k/K)^\nu$ (with $\beta_0 = 0$ and $\beta_K = \beta_{\max}$) synchronized with reverse-diffusion steps $k = 1, \dots, K$. At each step, the frozen model computes a denoised terminal prediction $\widehat{X}_k$ from the current particle state $X_k$, defining the incremental Feynman-Kac potential:

$$G_k(X_{k-1}, X_k; \rho) = \exp\bigl[\beta_{k-1} f(\widehat{X}_{k-1}) - \beta_k f(\widehat{X}_k)\bigr]$$

This construction has two decisive advantages. First, it requires only scalar evaluations $f(\widehat{X}_k)$—no gradients or Hessians—making it directly applicable to non-convex, non-smooth, and black-box objectives. Second, the incremental potentials telescope along the reverse trajectory so their product equals $\exp[-\beta_K f(X_K)]$ exactly; intermediate denoised predictions smoothly steer particle mass during generation without distorting the desired terminal Boltzmann tilt. Meanwhile, chance constraints never enter as explicit penalty terms and are carried solely by the frozen diffusion prior.

Practically, D3Opt approximates the Feynman-Kac flow via Sequential Monte Carlo (SMC) with $M$ interacting particles (default $M=512$). Particles propagate independently through the frozen reverse kernels and update their normalized weights multiplicatively by $G_k$. To avoid premature diversity collapse, systematic resampling is triggered adaptively only when the effective sample size $\mathrm{ESS}_k = 1 / \sum_{m=1}^M (w_k^{(m)})^2$ falls below $\tau_{\mathrm{res}} M$, resetting weights to $1/M$ upon resampling.

**3. Feasibility Preservation & Three-Term Error Decomposition: Measure-Theoretic Guarantees for Decoupled Optimization**

Because objective-only Feynman-Kac correction applies nonnegative multiplicative path reweighting without altering the baseline diffusion drift, the tilted path law and terminal marginal remain absolutely continuous with respect to the frozen prior ($\pi_{\theta,\beta_K}(\cdot \mid \rho) \ll p_\theta(\cdot \mid \rho)$). Proposition 1 establishes that whenever the frozen diffusion prior is almost surely chance-feasible ($p_\theta(\mathcal{X}_\rho \mid \rho) = 1$), the Feynman-Kac correction cannot create mass outside $\mathcal{X}_\rho$ and thus strictly preserves almost-sure feasibility.

To characterize optimization accuracy, Proposition 2 assumes a standard $O(M^{-1/2})$ fixed-horizon SMC particle rate and decomposes the expected objective error into three interpretable terms without requiring smoothness or differentiability of $f$:

$$\left|\mathbb{E}[\eta_K^M(f)] - f_\rho^\star\right| \le \Delta_{\theta,\rho} + \frac{C_{K,f}}{\sqrt{M}} + \inf_{\epsilon > 0}\left\{\epsilon + \frac{1}{\beta_K}\log\frac{1}{a_{\theta,\epsilon}}\right\}$$

Here $\Delta_{\theta,\rho} = f_{\theta,\rho}^\star - f_\rho^\star$ is the learned-prior coverage gap between the prior's essential infimum and the true feasible optimum, $C_{K,f}/\sqrt{M}$ is the finite-particle Monte Carlo error, and the third term captures the finite-temperature gap governed by $\beta_K$ and the prior's near-optimal mass $a_{\theta,\epsilon}$. Taking $M \to \infty$ followed by $\beta_K \to \infty$ eliminates the last two terms, proving that asymptotic accuracy is bounded solely by prior coverage $\Delta_{\theta,\rho}$.

### Loss & Training
The offline prior is trained with standard DDPM noise-prediction MSE $\mathcal{L}_{\mathrm{diff}}(\theta) = \mathbb{E}_{(X_0,\rho),t,\epsilon}[\|\epsilon - \epsilon_\theta(X_t, t, \rho)\|_2^2]$ using $1{,}000$ forward steps, a linear variance schedule from $10^{-4}$ to $0.02$, Adam ($\text{lr}=10^{-4}$, batch size $256$), and $10{,}000$ constraint-filtered samples with $\rho \sim \mathrm{Uniform}[0, 0.5]$. Conditional 1D U-Nets are used for linear Gaussian and robust waveform tasks, and a conditional 2D U-Net is used for 10-unit economic dispatch (CCED-VPE-10, with generator outputs normalized to $[-1,1]$ and zero-padded to 16 dimensions). Inference uses stochastic DDIM ($\eta=1$) with $M=512$ particles (and default $\beta_{\max}=10$ on CCED-VPE-10) on a single NVIDIA RTX 5090 GPU.

## Key Experimental Results

### Main Results
D3Opt is evaluated over 100 independent runs on linear Gaussian CCP ($n=8, \rho=0.1$), objective transfer using the same frozen checkpoint to a smooth anisotropic shifted quadratic (ASQ) and a non-convex non-smooth four-well objective (MW4), 10-unit chance-constrained economic dispatch with non-smooth valve-point effects (CCED-VPE-10, $\rho=0.10$), plus appendix benchmarks on multi-risk generalization and 16-antenna, 3-user robust waveform design. The table below summarizes the headline objective-transfer (Table 2) and economic-dispatch (Table 3) comparisons:

| Task | Method | Mean Obj. ↓ | Std ↓ | Best Obj. ↓ | Opt. Gap / Mean Prob. |
|------|--------|-------------|-------|-------------|-----------------------|
| ASQ Transfer | SOC-CVX (Global Ref.) | 0.0979 | – | 0.0979 | Gap 0.000% |
| ASQ Transfer | GGDOpt Second-order | 0.1994 | 0.0625 | 0.1055 | Gap 103.646% |
| ASQ Transfer | DiffOPT (IIS) | 0.1313 | 0.0081 | 0.1092 | Gap 34.098% |
| ASQ Transfer | D3Opt w/o FKC | 0.8549 | 0.2086 | 0.3209 | Gap 773.101% |
| ASQ Transfer | **D3Opt** | **0.1035** | **0.0018** | **0.0999** | **Gap 5.704%** |
| MW4 Non-Smooth Transfer | SOC-CVX (4-branch) | 0.1762 | – | 0.1762 | Gap 0.000% |
| MW4 Non-Smooth Transfer | GGDOpt Second-order | 0.3123 | 0.0639 | 0.2159 | Gap 77.263% |
| MW4 Non-Smooth Transfer | DiffOPT (IIS) | 0.2233 | 0.0132 | 0.1901 | Gap 26.725% |
| MW4 Non-Smooth Transfer | D3Opt w/o FKC | 0.7856 | 0.1518 | 0.4425 | Gap 345.920% |
| MW4 Non-Smooth Transfer | **D3Opt** | **0.1834** | **0.0018** | **0.1798** | **Gap 4.078%** |
| CCED-VPE-10 ($\rho=0.10$) | DE + Exact Projection | 104399.055 | $5.2\times 10^{-8}$ | 104399.055 | Prob. 0.9000 |
| CCED-VPE-10 ($\rho=0.10$) | GGDOpt + VPE Adaptation | 108821.619 | 1389.720 | 106540.523 | Prob. 0.9522 |
| CCED-VPE-10 ($\rho=0.10$) | DiffOPT (IIS) | 105678.450 | 163.418 | 105240.143 | Prob. 0.9210 |
| CCED-VPE-10 ($\rho=0.10$) | D3Opt w/o FKC | 107183.587 | 268.987 | 106146.715 | Prob. 0.9518 |
| CCED-VPE-10 ($\rho=0.10$) | **D3Opt** | **104823.577** | **102.065** | **104582.444** | Prob. 0.9123 |

On the base linear Gaussian CCP (Table 1), D3Opt attains a mean objective of $-0.6519$ (std $0.0015$), within $0.0067$ of the exact SOC-CVX optimum ($-0.6586$) and outperforming second-order GGDOpt ($-0.6491$) and DiffOPT ($-0.5614$). On robust waveform design (Table 7), D3Opt achieves the lowest mean and best transmit power among learning-based methods across all four risk levels ($\rho \in \{0.05, 0.10, 0.15, 0.20\}$), reducing mean power by $0.20\%$, $1.48\%$, $2.29\%$, and $2.81\%$ relative to second-order GGDOpt while matching the $1-\rho$ per-user satisfaction thresholds.

### Ablation Study
Table 6 ablates particle count $M$ and terminal inverse temperature $\beta_{\max}$ on CCED-VPE-10 at $\rho=0.10$ (100 runs each):

| Config ($\beta_{\max}, M$) | Cost Mean ↓ | Cost Std ↓ | Cost Best ↓ | Note |
|----------------------------|-------------|------------|-------------|------|
| $\beta_{\max}=10, M=64$ | 105161.669 | 243.555 | 104691.425 | Fewer particles lead to higher cost and variance |
| $\beta_{\max}=10, M=256$ | 104887.677 | 126.620 | 104593.105 | Substantial reduction in mean and variance |
| $\beta_{\max}=10, M=512$ | 104823.577 | 102.065 | 104582.444 | Default setting balancing quality and compute |
| $\beta_{\max}=10, M=1024$ | 104759.778 | 90.430 | 104549.575 | Further gains in cost and stability |
| $\beta_{\max}=10, M=2048$ | **104707.598** | **74.224** | **104521.263** | Best particle-count configuration |
| $\beta_{\max}=0, M=512$ | 107183.587 | 268.987 | 106146.715 | Unguided prior (equivalent to w/o FKC) |
| $\beta_{\max}=5, M=512$ | 104977.214 | 124.773 | 104665.561 | Mild tilt already yields a large drop |
| $\beta_{\max}=20, M=512$ | 104768.454 | 104.858 | 104523.105 | Lower cost with slightly higher variance |
| $\beta_{\max}=50, M=512$ | **104759.376** | 103.180 | **104519.511** | Strongest tilt achieves lowest mean and best cost |

### Key Findings
- **Feynman-Kac correction drives almost all optimization gains**: Removing FKC ($\beta_{\max}=0$) leaves optimality gaps of $773.1\%$ on ASQ and $345.9\%$ on MW4; enabling FKC slashes them to $5.704\%$ and $4.078\%$, and reduces CCED-VPE-10 mean cost by $2.20\%$ and standard deviation by $62.1\%$.
- **Empirical ablations validate Proposition 2**: Scaling $M$ from $64$ to $2048$ monotonically reduces both mean cost and standard deviation ($243.555 \to 74.224$), reflecting the $O(M^{-1/2})$ finite-particle bound; raising $\beta_{\max}$ steadily improves mean and best costs, though variance plateaus past $\beta_{\max}=10$, illustrating the stability-concentration trade-off.
- **Zero-retraining multi-risk adaptation**: Reusing the single frozen CCED-VPE-10 checkpoint across $\rho \in \{0.05, 0.15, 0.20\}$ yields 100/100 analytically feasible solutions at every risk level and outperforms both DiffOPT and GGDOpt-VPE in mean cost and variance.
- **Gap to specialized exact solvers on tractable instances**: On CCED-VPE-10 where the Beta-wind constraint admits a closed-form quantile reformulation, projected DE and PWL-MILP remain $0.407\%$ cheaper than D3Opt, highlighting that D3Opt's main advantage lies in derivative-free generality and zero-retraining reuse.

## Highlights & Insights
- **Clean constraint-objective decoupling**: Training a neutral feasible prior purely on constraint-filtered samples turns a single diffusion checkpoint into a reusable constraint backbone across shifting operational objectives and risk tolerances.
- **Telescoping incremental potentials without terminal bias**: Evaluating $\exp[\beta_{k-1}f(\widehat{X}_{k-1}) - \beta_k f(\widehat{X}_k)]$ on intermediate denoised predictions guides particle allocation early while guaranteeing exact cancellation to $\exp[-\beta_K f(X_K)]$ at the terminal step.
- **Transferable black-box inference-time paradigm**: Combining an offline constraint-only generative prior with online annealed particle FKC naturally extends beyond CCP to molecular design, offline black-box optimization, and safe trajectory planning whenever constraints are reusable and objectives are non-differentiable.

## Limitations & Future Work
- **Strict dependence on prior support coverage**: Because FKC only reweights within the support of the frozen prior, any optimal region missed during constraint-only training leaves an irreducible coverage gap $\Delta_{\theta,\rho}$ regardless of particle count or temperature.
- **Gap between ideal support assumptions and finite-sample reality**: Proposition 1 assumes an exact almost-surely feasible prior ($p_\theta(\mathcal{X}_\rho \mid \rho)=1$), whereas finite-scenario filtering and diffusion approximation errors can still permit minor violations; additionally, the error bound applies to raw particles rather than post-screened or projected outputs.
- **Modest problem dimensionality and unmatched inference budgets**: Evaluated benchmarks remain relatively low-dimensional ($n=8$, 10-unit dispatch, $16\times 3$ beamforming) and baselines use differing inference budgets; scaling to high-dimensional intractable chance constraints with better boundary coverage and tighter particle efficiency remains open.

## Related Work & Insights
- **vs GGDOpt (Zhang et al., 2025)**: GGDOpt trains on solutions of objective-dependent restricted problems and uses first- or second-order gradient guidance, requiring retraining for new objectives and ad-hoc subgradient adaptations for non-smooth costs; D3Opt removes objective dependence from training and uses value-only FKC, winning by wide margins on objective transfer and VPE dispatch.
- **vs DiffOPT (Kong et al., 2025)**: DiffOPT also frames constrained optimization as Boltzmann-tilted diffusion sampling and uses iterative importance sampling for non-differentiable objectives, but suffers higher error and variance under strong tilting; D3Opt's annealed path-space FKC with adaptive ESS resampling achieves far tighter concentration.
- **vs Classical SAA / Heuristic Solvers (DE, PWL-MILP)**: When chance constraints admit exact analytical reformulations or cheap projections, specialized solvers still achieve marginally lower cost on a single instance, whereas D3Opt provides amortized reuse across objectives and risk levels without problem-specific derivations.

## Rating
- Novelty: ⭐⭐⭐⭐ Cleanly combines an objective-free risk-conditioned diffusion prior with annealed derivative-free Feynman-Kac particle correction for reusable chance-constrained optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers linear Gaussian CCP, smooth and non-smooth objective transfer, valve-point economic dispatch, multi-risk generalization, robust waveform design, and particle/temperature ablations, though high-dimensional tests and matched runtime budgets would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐ Well-structured exposition with clear motivation, concise telescoping FKC derivation, and thorough continuous/discrete theoretical proofs.
- Value: ⭐⭐⭐⭐ Offers a principled, theoretically grounded recipe for derivative-free inference-time optimization under reusable probabilistic constraints.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] TACIT: Optimization Models that Learn from Their Mistakes](tacit_optimization_models_that_learn_from_their_mistakes.md)
- [\[ICLR 2027\] Steering Diffusion Models to Rare Events with Sequential Monte Carlo](steering_diffusion_models_to_rare_events_with_sequential_monte_carlo.md)
- [\[ICLR 2027\] Diffusion Removes Langevin's Conditioning Dependence: A Sharp Gaussian Analysis](diffusion_removes_langevins_conditioning_dependence_a_sharp_gaussian_analysis.md)
- [\[ICLR 2027\] ENCORE: Exact Non-equilibrium COntrol with Replica Exchange for Diffusion Generation](encore_exact_non-equilibrium_control_with_replica_exchange_for_diffusion_generat.md)
- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)

</div>

<!-- RELATED:END -->
