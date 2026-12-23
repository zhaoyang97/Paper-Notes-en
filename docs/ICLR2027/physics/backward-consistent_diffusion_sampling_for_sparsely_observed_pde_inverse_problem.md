---
title: >-
  [Paper Note] Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems
description: >-
  [ICLR 2027][Physics & Scientific Computing][PDE Inverse Problems] FunBCS moves measurement-consistency optimization into the denoiser input space with selection-window step scheduling, cutting PDE reconstruction error by 27%-69% at 1.4-2.1x speedup.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - PDE Inverse Problems
  - Function Space Diffusion
  - Input Space Optimization
date: 2026-12-19
content_hash: 3fd23010c0287690
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/) for clean math rendering, diagrams, and cross-venue search.

# Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems

**Conference**: ICLR 2027  
**arXiv**: [2610.04624](https://arxiv.org/abs/2610.04624)  
**OpenReview**: [https://openreview.net/forum?id=L6tx0YqWOk](https://openreview.net/forum?id=L6tx0YqWOk)  
**Area**: Physics & Scientific Computing  
**Keywords**: PDE inverse problems, function space diffusion, input space optimization, backward-consistent sampling, step scheduling  
**Web**: [https://en.papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/](https://en.papernotes.org/ICLR2027/physics/backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem/)  

## TL;DR
To fix the inability of output-space diffusion solvers to correct measurement nullspace errors in sparsely observed PDE inverse problems, this paper proposes Function Space Backward-Consistent Sampling (FunBCS), which optimizes the denoiser input with a theory-guided selection-window step scheduler, reducing reconstruction error by 27%–69% while running 1.4–2.1x faster across four PDE benchmarks.

## Background & Motivation
Inverse problems governed by partial differential equations (PDEs) aim to reconstruct an unknown physical coefficient field from sparse, incomplete observations of the PDE solution across geophysics, fluid dynamics, materials science, and biomedical imaging. Because the forward operator is typically non-injective and severely ill-posed, multiple coefficient fields can explain the same sparse measurements, making Bayesian posterior sampling the standard formulation. Function space diffusion models have recently emerged as expressive priors for high-dimensional multimodal fields. Existing diffusion PDE inverse solvers—including DiffusionPDE, FunDPS, and the state-of-the-art Decoupled Diffusion Inverse Solver (DDIS)—decouple each sampling step into two disjoint operations: first denoising the current state to obtain a clean estimate, and then modifying that estimate in the denoiser's output space to enforce measurement consistency while keeping the denoiser input fixed.

This output-space optimization paradigm hits a fundamental barrier under sparse observations. Because the forward operator has a nontrivial nullspace, the gradient of the measurement-consistency loss vanishes along unobserved directions, leaving the unobserved component of the denoiser's prediction unchanged. When the physical coefficient field contains discontinuities—such as piecewise-constant permeability in Darcy flow—the prior becomes sharply multimodal, and modes corresponding to different discontinuity locations differ substantially in the measurement nullspace. If the denoiser commits to an erroneous mode, output-space updates cannot correct the nullspace error or help the sampler escape, forcing it to rely passively on renoising at subsequent steps.

This paper attacks the bottleneck through the structure of the denoiser itself: under a multimodal prior, the nullspace component of the denoiser output is governed by posterior mode weights that are functions of the denoiser input. **Core idea: couple denoising and measurement consistency via input-space optimization (Function Space Backward-Consistent Sampling, FunBCS), backpropagating through both the neural operator surrogate and the denoiser to update unobserved components, paired with a step scheduler that concentrates compute inside a theoretically derived intermediate-noise selection window.**

## Method

### Overall Architecture
FunBCS adopts a decoupled function-space diffusion setup: a pretrained variance-exploding (VE) function-space diffusion denoiser models the coefficient-field prior, while a differentiable neural operator surrogate approximates the PDE forward solution operator, allowing reuse across different measurement operators without retraining. Sampling starts from a high-noise state drawn from a Gaussian random field (GRF) and runs over only $N=10$ noise levels (compared to 100 in DDIS). At each noise level, the scheduler allocates a tailored number of optimization steps; FunBCS warm-starts from the current noisy state, iteratively optimizes the denoiser input for measurement consistency, and then renoises the resulting denoiser output to advance to the next level until producing the final reconstructed coefficient field.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sparse Observations & GRF Initial Noise"] --> B["Selection-Window Step Scheduling<br/>Allocate F(t_k) steps by noise level"]
    B --> C["Input-Space Backward-Consistent Optimization<br/>Backprop through surrogate & denoiser to update input"]
    C --> D["Denoise & Renoise<br/>Advance to next noise level"]
    D -->|More levels remain| B
    D -->|Reached t_0| E["Reconstructed Coefficient Field"]
```

### Key Designs

**1. Input-Space Backward-Consistent Optimization: Coupling observed residuals to nullspace components to escape wrong prior modes**

In output-space solvers such as DDIS, the measurement-consistency gradient acts directly on the reconstructed field and lies strictly orthogonal to the forward operator's nullspace. As proven in Proposition 1 and Corollary 1 on a discontinuous Poisson inverse problem, the expected nullspace error of DDIS remains identical to that of the denoiser's initial prediction. When the denoiser leans toward an incorrect discontinuity location, this nullspace error persists through the end of sampling.

FunBCS merges denoising and measurement consistency into a single optimization over the denoiser input $\bm{v}$ at each noise level $t_k$, seeking an input whose denoised output matches the sparse observations $\bm{u}_{\mathrm{obs}}$ through the differentiable surrogate $\mathcal{O}_h \circ \mathcal{G}_{h,\bm{\phi}}$:

$$\arg\min_{\bm{v}} \left\| \mathcal{O}_h \circ \mathcal{G}_{h,\bm{\phi}} \circ D_{\bm{\theta}}(\bm{v}, t_k) - \bm{u}_{\mathrm{obs}} \right\|_2^2$$

Starting from the current noisy iterate $\bm{a}_{t_k}^{(B)}$, FunBCS runs $F(t_k)$ Adam steps on $\bm{v}$, then takes $D_{\bm{\theta}}(\bm{v}_{F(t_k)}, t_k)$ directly as the clean reconstruction before adding function-space Gaussian noise with covariance $\bm{K}$. Because the reconstruction is constrained to lie exactly in the denoiser's range, the sampler achieves backward-consistent sampling in function space.

Theoretically, continuous-time gradient flow in input space is equivalent to preconditioned output-space optimization with preconditioner $\nabla_{\bm{v}} D^*(\bm{v}, t_k)\nabla_{\bm{v}} D^*(\bm{v}, t_k)^\top$ (Proposition 7). This implicit Jacobian preconditioner couples observed measurement residuals into unobserved nullspace directions, monotonically increases the posterior weight of the true prior mode, strictly contracts nullspace error relative to DDIS (Proposition 3), and guarantees recovery of the true mode as optimization time grows (Theorem 1). Unlike concurrent methods such as FAPS that estimate anisotropic covariances externally, this preconditioner emerges directly from the pretrained denoiser at no extra estimation cost.

**2. Selection-Window Step Scheduling: Concentrating compute at intermediate noise levels while keeping a global floor**

Each input-space step differentiates through both the neural operator surrogate and the denoiser, making per-step cost higher than DDIS's surrogate-only Langevin updates. Allocating steps uniformly across noise levels wastes compute where input updates are least effective. The authors' gradient-flow analysis establishes two principles: first, skipping optimization at a higher noise level when the iterate leans toward the wrong mode causes the hitting time required to escape at lower noise levels to explode exponentially as $\sigma_{t_k}\to 0$ (Proposition 4); second, at very high noise the denoiser is insensitive to input perturbations (slow gradient flow), while at very low noise it has already committed to the wrong mode, leaving an optimal intermediate-noise interval $[\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}}]$—the selection window—where mode switching is cheapest (Proposition 5).

Guided by these two results, the scheduler assigns each noise level $\sigma$ a smooth polynomial effort weight:

$$\omega(\sigma) = \left[1 + (\sigma/\sigma_{\mathrm{high}})^\beta\right]^{-1}\left[1 + (\sigma_{\mathrm{low}}/\sigma)^\beta\right]^{-1}$$

Given a total budget $M$, it reserves a minimum floor of $k_{\min}$ steps at every noise level to prevent mode lock-in and distributes the remaining $M - N k_{\min}$ steps proportionally to $\omega(\sigma_{t_k})$. This yields two inference modes without retuning: Accuracy mode (FunBCS-AC) preserves the full budget $M=NK=800$ and shifts steps into the selection window for lower error, whereas Efficiency mode (FunBCS-EF) dynamically computes a reduced budget $M^\star$ that preserves at least $K$ steps inside the window while trimming redundant steps outside it.

### Loss & Training
FunBCS is a purely inference-time sampling algorithm requiring no retraining of the diffusion prior or forward surrogate. Experiments reuse the exact pretrained function-space diffusion prior (neural-operator score network), neural-operator forward surrogate, and VE noise schedule from DDIS's public codebase. Input optimization uses Adam with learning rate 0.03 across $N=10$ noise levels and base step count $K=80$ ($M=800$ in Accuracy mode). Shared scheduler constants are fixed across all tasks at $\beta=2$, $k_{\min}=10$, and $\tau=0.7$. Only the window edges $(\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}})$ are calibrated per PDE via a coarse grid search over 20 validation samples (at most 9 runs, ~50 minutes on one A100 GPU): $(0, 0.711)$ for Poisson, $(0, 0.335)$ for Helmholtz, $(0, 0.144)$ for Navier–Stokes, and a two-sided window $(0.335, 2.6)$ for multimodal Darcy flow.

## Key Experimental Results

### Main Results
Evaluations cover four 2D PDE inverse problems on a $128\times 128$ grid, each with 500 noiseless observations (3% of the grid) averaged over 100 test samples. Poisson, Helmholtz, and Navier–Stokes report relative $\ell_2$ error (%), while Darcy reports pixel misclassification rate (%) thresholded at 7.5; $E_s$ is the radially averaged spectral energy error, and runtime is measured in seconds per sample on a single NVIDIA A100 GPU (lower is better).

| Method | Poisson rel. $\ell_2$ / $E_s$ | Helmholtz rel. $\ell_2$ / $E_s$ | Navier–Stokes rel. $\ell_2$ / $E_s$ | Darcy err. rate / $E_s$ | s/sample |
|--------|-------------------------------|---------------------------------|-------------------------------------|-------------------------|----------|
| DiffusionPDE | 21.20 ± 6.86 / 0.150 | 18.93 ± 5.04 / 0.133 | 9.49 ± 1.65 / 0.230 | 7.49 ± 4.60 / 0.311 | 274.5 |
| FunDPS | 22.05 ± 7.11 / 0.169 | 16.25 ± 4.09 / 0.156 | 8.18 ± 1.53 / 0.381 | 5.04 ± 2.71 / 0.152 | 14.5 |
| DDIS | 15.76 ± 5.08 / 0.071 | 15.47 ± 4.34 / 0.070 | 8.36 ± 1.55 / 0.158 | 7.48 ± 3.89 / 0.165 | 18.0 |
| FunBCS (uniform) | 10.51 ± 3.38 / 0.050 | 9.90 ± 2.71 / 0.056 | 6.23 ± 1.13 / 0.300 | 2.82 ± 1.56 / 0.113 | 16.5 |
| FunBCS-EF | 10.22 ± 3.33 / 0.056 | 10.04 ± 2.95 / 0.085 | 6.14 ± 1.11 / 0.280 | 2.69 ± 1.50 / 0.086 | 10.4 |
| **FunBCS-AC** | **9.60 ± 3.08 / 0.047** | **9.06 ± 2.51 / 0.069** | **5.89 ± 1.04 / 0.288** | **2.32 ± 1.27 / 0.080** | **16.5** |

### Ablation Study
The table below summarizes scheduler ablations on FunBCS and its transfer to DDIS across the same 100 test samples (FunBCS-EF dynamically selects budgets $M^\star$ of 607, 506, 406, and 488 steps across the four tasks, removing 37% of steps on average).

| Config | Poisson rel. $\ell_2$ | Helmholtz rel. $\ell_2$ | Navier–Stokes rel. $\ell_2$ | Darcy err. rate | Avg. s/sample | Note |
|--------|-----------------------|-------------------------|-----------------------------|-----------------|---------------|------|
| FunBCS (uniform, $M=800$) | 10.51 | 9.90 | 6.23 | 2.82 | 16.5 | No scheduler; 80 steps per level across 10 levels |
| FunBCS-AC ($M=800$) | 9.60 | 9.06 | 5.89 | 2.32 | 16.5 | Same budget focused in window; -10% avg. error |
| FunBCS-EF (dynamic $M^\star$) | 10.22 | 10.04 | 6.14 | 2.69 | 10.4 | Cuts 24%–49% steps; 1.6x faster than uniform with lower avg. error |
| DDIS (uniform, $M=2000$) | 15.76 | 15.47 | 8.36 | 7.48 | 18.0 | 100 levels with 20 Langevin steps each |
| DDIS + scheduler (AC) | 14.68 | 13.95 | 8.08 | 6.64 | 18.0 | Transfers to output-space solver; -8% avg. error |
| DDIS + scheduler (EF) | 15.56 | 16.66 | 8.28 | 6.64 | 13.9 | 1.3x faster avg. (Darcy hits full budget cap) |

### Key Findings
- **Largest gains on discontinuous multimodal fields**: Compared to DDIS, FunBCS-AC reduces reconstruction error by 39% on Poisson, 41% on Helmholtz, 30% on Navier–Stokes, and 69% on Darcy (a 3.2x drop from 7.48% to 2.32%), directly confirming the theoretical advantage on multimodal priors.
- **Superior escape from wrong modes**: On 50 Darcy test instances where all interfaces of the true field are shifted by 5 pixels to construct an erroneous field $\bm{a}_-$ (11% pixel error) and sampling starts at $\sigma=0.5$, FunBCS escapes to the true mode on 94% of instances, whereas DDIS escapes on 0% (and only 18% even with double the inference budget).
- **Dominant compute-accuracy Pareto frontier**: FunBCS outperforms all baselines at every tested time budget; on Poisson, FunBCS at 8 s/sample achieves 11.8% relative $\ell_2$ error, whereas DDIS at 72 s/sample reaches at best 13.7%.
- **Phase-blindness of spectral energy error on Navier–Stokes**: Although FunBCS lowers $\ell_2$ error on Navier–Stokes, DDIS achieves a lower $E_s$ (0.158 vs 0.288). Using Fourier coherence $\mathcal{K}(k)$, the authors show that coherence drops near zero for both methods above wavenumber $k \approx 8$; DDIS scores better on $E_s$ by hallucinating prior-consistent but phase-uncorrelated high-frequency texture, which hurts squared error.
- **Window shape matters more than exact edge values**: Shifting either or both window edges on Darcy by one grid step (~2x in $\sigma$) keeps pixel error between 2.34% and 2.60% (all beating uniform's 2.88%), whereas applying a one-sided low-noise window suited to smooth PDEs degrades Darcy error up to 4.67%.

## Highlights & Insights
- **Sharp taxonomy and clean theory for diffusion inverse solvers**: Framing existing methods as output-space vs. input-space optimization and proving nullspace invariance alongside implicit Jacobian preconditioning on a 1D discontinuous Poisson model turns backward-consistent sampling into a principled PDE inverse-problem framework.
- **Principled compute allocation via the selection window**: Rather than tuning guidance weights or step sizes, the paper proves exponential hitting-time blowup under zero steps and an intermediate-noise escape optimum, yielding a simple scheduler with three shared constants that even accelerates DDIS.
- **Diagnostic rigor on spectral metrics**: Instead of glossing over the worse $E_s$ on Navier–Stokes, the Fourier coherence analysis exposes how phase-blind power-spectrum metrics can reward spurious high-frequency texture, offering a reusable evaluation diagnostic for scientific generative models.

## Limitations & Future Work
- **Reliance on pretrained prior and forward surrogate fidelity**: Because FunBCS backpropagates through both the denoiser and the neural operator surrogate, surrogate inaccuracies on out-of-distribution states or prior misspecification can directly bias input-space updates.
- **Task-specific window calibration**: Although coarse grid search takes under an hour and is insensitive to small edge shifts, each new PDE still requires a small validation set to choose $(\sigma_{\mathrm{low}}, \sigma_{\mathrm{high}})$; an online calibration-free scheduler remains open.
- **Noiseless fixed-sparsity evaluation**: Experiments follow DDIS with noiseless 3% point observations and do not yet benchmark noisy measurements, extreme sparsity regimes, or posterior uncertainty calibration metrics (e.g., coverage and multi-sample diversity).
- **Future directions**: The authors highlight incorporating discontinuous bases (e.g., level-set priors) for sharp interfaces and extending input-space backward-consistent sampling to sequential PDE data assimilation.

## Related Work & Insights
- **vs DDIS (ICLR Workshop 2026)**: Both share the exact same decoupled architecture (function-space diffusion prior on $\bm{a}$ plus a neural operator surrogate for $\bm{u}$), but DDIS runs annealed Langevin sampling in the denoiser output space (100 levels × 20 steps) and preserves nullspace error; FunBCS optimizes in input space over just 10 levels, beating DDIS in both accuracy and speed.
- **vs DiffusionPDE (NeurIPS 2024) / FunDPS (NeurIPS 2025)**: Both learn joint priors over $(\bm{a}, \bm{u})$ and apply DPS-style guidance in output space; FunBCS avoids joint-prior coupling and DPS likelihood approximations, achieving substantially lower error and >20x speedup over DiffusionPDE.
- **vs SITCOM (ICML 2025)**: SITCOM introduced backward-consistent sampling for finite-dimensional imaging inverse problems; FunBCS lifts the approach to infinite-dimensional function spaces and nonlinear PDEs, provides multimodal nullspace theory, and introduces selection-window step scheduling.
- **vs DDNM (ICLR 2023) / Posterior-DDIM (2026)**: Vision nullspace diffusion methods assume linear forward operators or tractable SVDs, which do not directly apply to nonlinear PDEs like Darcy flow or Navier–Stokes, and DDNM still leaves the denoiser's nullspace component intact; FunBCS handles nonlinear operators via neural surrogates and updates unobserved components through the denoiser Jacobian.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Systematically brings input-space backward-consistent sampling to function-space PDE inverse problems with rigorous nullspace and selection-window theory.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers four linear/nonlinear and smooth/discontinuous PDEs, compute scaling, wrong-mode escape tests, and Fourier coherence diagnostics, though noisy observations and posterior calibration are absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight logical arc from motivation to theory, algorithm, and experiments, with an especially clear appendix analyzing metric disagreement.
- Value: ⭐⭐⭐⭐☆ Drop-in inference-time solver requiring no retraining, directly useful for scientific diffusion inverse solvers and step-budget scheduling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Guided Diffusion Sampling on Function Spaces with Applications to PDEs](../../NeurIPS2025/physics/guided_diffusion_sampling_on_function_spaces_with_applications_to_pdes.md)
- [\[ICLR 2026\] Physics-Constrained Fine-Tuning of Flow-Matching Models for Generation and Inverse Problems](../../ICLR2026/physics/physics-constrained_fine-tuning_of_flow-matching_models_for_generation_and_inver.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)
- [\[NeurIPS 2025\] Adaptive Stochastic Coefficients for Accelerating Diffusion Sampling](../../NeurIPS2025/physics/adaptive_stochastic_coefficients_for_accelerating_diffusion_sampling.md)
- [\[NeurIPS 2025\] Integration Matters for Learning PDEs with Backward SDEs](../../NeurIPS2025/physics/integration_matters_for_learning_pdes_with_backward_sdes.md)

</div>

<!-- RELATED:END -->
