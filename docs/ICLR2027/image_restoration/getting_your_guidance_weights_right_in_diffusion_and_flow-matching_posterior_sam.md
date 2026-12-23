---
title: >-
  [Paper Note] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling
description: >-
  [ICLR 2027][Image Restoration][Posterior Sampling] SIMCA calibrates time-dependent prior and measurement guidance weights offline via a greedy 2x2 linear least-squares solve per step, improving training-free diffusion and flow-matching inverse solvers and cutting diffusion steps from 1000 to 50.
tags:
  - ICLR 2027
  - Image Restoration
  - Diffusion Models
  - Flow Matching
  - Posterior Sampling
date: 2026-12-19
content_hash: f9e40a8706aa0faf
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/) for clean math rendering, diagrams, and cross-venue search.

# Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling

**Conference**: ICLR 2027  
**arXiv**: [2610.03503](https://arxiv.org/abs/2610.03503)  
**OpenReview**: [https://openreview.net/forum?id=eD7cww8QVc](https://openreview.net/forum?id=eD7cww8QVc)  
**Area**: Image Restoration  
**Keywords**: Diffusion Models, Flow Matching, Posterior Sampling, Inverse Problems, Guidance Weight Calibration  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/](https://en.papernotes.org/ICLR2027/image_restoration/getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/)  

## TL;DR
This paper introduces SIMCA, a greedy offline calibration strategy that reduces per-step prior and measurement guidance weight tuning in training-free diffusion and flow-matching inverse problem solvers to a $2\times 2$ linear least-squares problem, surpassing state-of-the-art baselines from a single minibatch of trajectories while enabling a $20\times$ step reduction from 1000 to 50 steps.

## Background & Motivation
Diffusion models and flow matching models have become dominant iterative generative priors, yet in inverse problems such as super-resolution, inpainting, deblurring, and denoising, the measurement operator and noise level frequently vary with the acquisition setup, making per-task retraining or fine-tuning impractical. Practitioners therefore rely on training-free (Plug-and-Play) posterior sampling methods—such as DPS, $\Pi$GDM, TMPD, FlowDPS, and PnP-Flow—that combine an unconditionally pretrained score or velocity network with a measurement-consistency guidance term (e.g., a Tweedie-based likelihood gradient) at every reverse step to steer trajectories toward measurement-consistent samples.

Despite their popularity, these methods leave a critical practical bottleneck largely unaddressed: how to choose the time-dependent guidance weights. Approaches like DPS and flow-based solvers rely on heuristic residual normalization or hand-crafted schedules, whereas $\Pi$GDM, TMPD, and OT-ODE derive analytic weights from an assumed Gaussian denoising posterior without fitting them to data—and all existing methods hard-code the weight of the pretrained unconditional field to 1. Whenever sensor geometry or noise level changes, practitioners must re-run expensive hyperparameter sweeps, while iterative gradient-based optimizers require differentiating through repeated ODE/SDE integrations, violating the few-second calibration budget needed in practice.

Starting from the unified $L_2$ regression structure of conditional Denoising Score Matching (DSM) and Conditional Flow Matching (CFM), this paper observes that parameterizing the conditional vector field as a two-weight linear combination of the unconditional network output and the measurement-guidance term turns weight selection at each step into a closed-form two-dimensional linear least-squares problem. Accounting further for trajectory drift (exposure bias) caused by imperfect networks and approximate likelihood terms, the **core idea is to introduce SIMCA, a greedy simulation-based offline calibration algorithm that propagates a single minibatch of trajectories with the actual sampler and solves a $2\times 2$ linear system at each step to jointly calibrate both the unconditional prior weight $w_{u,t}$ and the measurement-guidance weight $w_{f,t}$.**

## Method

### Overall Architecture
SIMCA targets linear Gaussian inverse problems $\mathbf{y} = \mathcal{A}\mathbf{x}_0 + \mathbf{n}$. Given any pretrained unconditional score or velocity network $\mathbf{u}_{\bm{\theta}}$, any additive measurement-consistency term $\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t)$ (instantiated with the standard DPS Tweedie gradient in the main experiments), a chosen sampler $\Phi$, and a step budget $K$, SIMCA runs a single offline reverse pass over a tiny calibration minibatch (even a single image suffices) to output the optimal scalar weight schedule $\{(w_{u,t_k}^*, w_{f,t_k}^*)\}_{k=1}^K$. Once calibrated, the weights are frozen and incur zero inference-time overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Pretrained Network + Guidance Term<br/>+ Calibration Minibatch + Sampler & Steps K"] --> B["Initialize Gaussian Noise Trajectories x_tK"]
    B --> C["Unified Additive Conditional Field<br/>Two-Weight Combination of u_theta and f"]
    C --> D["Closed-Form 2D Least-Squares Solve<br/>Accumulate 2x2 Matrix H and Vector b"]
    D --> E["Greedy Simulation-Based Propagation<br/>Advance Trajectories via Sampler with Optimal Weights"]
    E -->|next timestep k-1| C
    E -->|k = 1 done| F["Output Calibrated Weight Schedule<br/>Frozen for Zero-Overhead Posterior Sampling"]
```

### Key Designs

**1. Unified Additive Conditional Field: Bringing Diffusion and Flow Matching Under One Linear Regression View**

To handle both diffusion and (Gaussian) flow-matching backbones seamlessly, the paper writes both forward marginals as $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \bm{\epsilon}$ and unifies their regression targets into $\bm{\psi}_t(\mathbf{x}_0, \bm{\epsilon})$ (equal to $-\bm{\epsilon}/\sigma_t$ for diffusion and $\dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \bm{\epsilon}$ for flow matching). The conditional vector field is approximated as a weighted sum of the unconditional network output and the measurement-consistency term:

$$\mathbf{c}_{\bm{\theta}}(\mathbf{x}_t, \mathbf{y}, t) \approx w_{u,t}\,\mathbf{u}_{\bm{\theta}}(\mathbf{x}_t, t) + w_{f,t}\,\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t)$$

Unlike all prior additive samplers that fix $w_{u,t} \equiv 1$, freeing the prior weight $w_{u,t}$ is crucial: when the pretrained network is imperfect or the step count is aggressively reduced, rescaling the unconditional field directly counteracts exposure bias, acting as a principled data-driven analogue to hand-tuned epsilon scaling.

**2. Closed-Form 2D Least-Squares Solve: Exact Per-Step Calibration Without Iterative Optimization**

Substituting the two-weight approximation into the conditional DSM or CFM objective yields a convex quadratic objective in $\mathbf{w}_t = [w_{u,t}, w_{f,t}]^\top$:

$$\mathcal{L}_{t}(\mathbf{w}_{t}) = \mathbb{E}\left[\left\|w_{u,t}\,\mathbf{u}_{\bm{\theta}}(\mathbf{x}_t, t) + w_{f,t}\,\mathbf{f}(\mathbf{x}_t, \mathbf{y}, t) - \bm{\psi}_t\!\left(\mathbf{x}_0, \frac{\mathbf{x}_t - \alpha_t \mathbf{x}_0}{\sigma_t}\right)\right\|^2\right]$$

Because only two scalar parameters are estimated per step while every high-dimensional image contributes full-dimensional inner products, no gradient descent or grid search is needed. Accumulating the $2\times 2$ Gram matrix $\mathtt{H}$ (entries $\mathbf{u}_i^\top \mathbf{u}_i$, $\mathbf{u}_i^\top \mathbf{f}_i$, $\mathbf{f}_i^\top \mathbf{f}_i$) and the 2D vector $\mathbf{b}$ (entries $\mathbf{u}_i^\top \bm{\psi}_i$, $\mathbf{f}_i^\top \bm{\psi}_i$) across the calibration minibatch allows solving $\mathtt{H}\mathbf{w}_t = \mathbf{b}$ directly in closed form. Drawing $\mathbf{x}_t$ from the forward process $p(\mathbf{x}_t \mid \mathbf{x}_0)$ produces an efficient simulation-free calibration variant.

**3. Greedy Simulation-Based Propagation: Matching the Actual Approximate Posterior Trajectory**

Although theoretically clean, simulation-free calibration relies on an assumption that breaks in the two-parameter regime: minimizing the conditional regression error over forward marginals recovers the true posterior score only for an expressive function class such as a full neural network. With only two scalars and imperfect $\mathbf{u}_{\bm{\theta}}$ and $\mathbf{f}$, states visited at step $t_k$ during inference follow an approximate posterior $\widetilde{p}(\mathbf{x}_{t_k} \mid \mathbf{y})$ shaped by all preceding weights rather than the forward marginal $p(\mathbf{x}_{t_k} \mid \mathbf{x}_0)$.

SIMCA addresses this discrepancy by replacing $p(\mathbf{x}_{t_k} \mid \mathbf{x}_0)$ with the simulated approximate posterior $\widetilde{p}(\mathbf{x}_{t_k} \mid \mathbf{y})$ and optimizing greedily from noise to data. Keeping previously calibrated weights $\{\mathbf{w}_{t_i}^*\}_{i=k+1}^K$ fixed, SIMCA infers the effective noise $\bm{\epsilon}_i = (\mathbf{x}_{t_k}^{(i)} - \alpha_{t_k}\mathbf{x}_{0,i})/\sigma_{t_k}$ on the current simulated states to form $\bm{\psi}_i$, solves the $2\times 2$ system for $\mathbf{w}_{t_k}^*$, and immediately propagates the trajectories to $\mathbf{x}_{t_{k-1}}^{(i)}$ using the target sampler $\Phi$. Because the sampler itself sits inside the calibration loop, the resulting schedule adapts automatically to both the sampler choice (DDPM, Euler-Maruyama, DDIM, Flower renoising, etc.) and the exact step count $K$, unlocking high-quality low-step reconstruction.

## Key Experimental Results

### Main Results
Under the DAPS diffusion benchmark (100 held-out $256\times 256$ images each on FFHQ and ImageNet, $\sigma_m=0.05$), SIMCA paired with the basic DPS Tweedie gradient improves dramatically over DPS and matches or surpasses the strongest baseline DAPS on most tasks. Halving the budget from 1000 to 500 steps improves nearly every metric, and cutting to 50 steps ($20\times$ speedup) achieves the best PSNR/SSIM on four of five FFHQ tasks:

| Dataset / Task | Metric | DPS | DAPS (Strong Baseline) | SIMCA-1k | SIMCA-500 | SIMCA-50 |
|----------------|--------|-----|------------------------|----------|-----------|----------|
| FFHQ SR$\times 4$ | PSNR↑ / LPIPS↓ / FID↓ | 25.86 / 0.269 / 81.07 | 29.07 / 0.177 / 51.44 | 29.12 / 0.145 / 46.39 | 29.26 / **0.143** / **43.14** | **30.00** / 0.144 / 49.02 |
| FFHQ Box Inpainting | PSNR↑ / SSIM↑ / LPIPS↓ | 22.51 / 0.792 / 0.209 | **24.07** / 0.814 / 0.133 | 22.90 / 0.846 / 0.106 | 23.28 / 0.850 / **0.105** | 23.42 / **0.855** / 0.110 |
| FFHQ Random Inpainting | PSNR↑ / LPIPS↓ / FID↓ | 25.46 / 0.203 / 69.20 | 31.12 / 0.098 / 32.17 | 32.91 / 0.069 / 19.16 | 33.07 / **0.068** / **18.31** | **33.76** / 0.072 / 24.88 |
| FFHQ Motion Deblur | PSNR↑ / SSIM↑ / LPIPS↓ | 24.52 / 0.801 / 0.246 | 29.66 / 0.847 / 0.157 | 30.55 / 0.850 / 0.122 | **30.64** / 0.855 / **0.121** | 30.29 / **0.863** / 0.131 |
| ImageNet Random Inpainting | PSNR↑ / LPIPS↓ / FID↓ | 23.52 / 0.297 / 87.53 | 28.44 / 0.135 / 54.25 | 29.22 / **0.109** / **32.08** | 29.30 / 0.110 / 33.69 | **29.46** / 0.132 / 46.08 |
| ImageNet Gaussian Deblur | PSNR↑ / LPIPS↓ / FID↓ | 20.31 / 0.397 / 116.42 | **26.15** / **0.253** / **75.68** | 25.28 / 0.281 / 121.85 | 25.19 / 0.272 / 120.68 | 25.02 / 0.294 / 141.21 |

Under the Flower flow-matching benchmark (100 held-out images each on CelebA $128\times 128$ and AFHQ-Cat $256\times 256$), SIMCA transfers unchanged to velocity networks and ranks first on 14 of 15 CelebA columns:

| Dataset / Task | Metric | OT-ODE | PnP-Flow | Flower-OT | SIMCA (ren.) | SIMCA (eul.) |
|----------------|--------|--------|----------|-----------|--------------|--------------|
| CelebA Denoising | PSNR↑ / LPIPS↓ | 30.54 / 0.032 | 31.80 / 0.044 | 32.28 / 0.034 | **32.64** / **0.020** | 31.83 / 0.026 |
| CelebA Deblurring | PSNR↑ / LPIPS↓ | 33.01 / 0.029 | 34.48 / 0.040 | 34.98 / 0.026 | **35.17** / **0.023** | 33.30 / 0.031 |
| CelebA SR | PSNR↑ / LPIPS↓ | 31.46 / 0.025 | 31.09 / 0.045 | 32.36 / 0.034 | **33.02** / **0.021** | 31.45 / 0.025 |
| CelebA Random Inp. | PSNR↑ / LPIPS↓ | 28.68 / 0.051 | 33.05 / 0.018 | 33.08 / 0.018 | **34.80** / **0.012** | 31.10 / 0.022 |
| CelebA Box Inp. | PSNR↑ / LPIPS↓ | 29.40 / 0.038 | 30.47 / 0.037 | 31.19 / 0.022 | **32.40** / **0.018** | 29.45 / 0.026 |
| AFHQ-Cat Random Inp. | PSNR↑ / LPIPS↓ | 29.40 / 0.090 | 33.00 / 0.037 | 32.97 / 0.040 | **33.53** / **0.031** | 31.57 / 0.039 |
| AFHQ-Cat Box Inp. | PSNR↑ / LPIPS↓ | 24.62 / 0.085 | 26.00 / 0.103 | 26.19 / 0.063 | **27.46** / **0.049** | 24.85 / 0.055 |

### Ablation Study
Comparison of simulation-free vs. simulation-based calibration across three measurement-consistency surrogates (DPS, $\Pi$GDM, TMPD) on FFHQ Random Inpainting:

| Config | PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | Note |
|--------|-------|-------|--------|------|------|
| DPS (uncalibrated) | 25.46 | 0.823 | 0.203 | 69.20 | Isotropic Gaussian likelihood baseline |
| DPS + sim.-free | 31.69 | 0.897 | 0.103 | 33.71 | +6.23 dB from simulation-free solve |
| DPS + SIMCA | 32.91 | 0.916 | 0.069 | 19.16 | Further 43% FID reduction via simulation |
| $\Pi$GDM (uncalibrated) | 25.10 | 0.719 | 0.248 | 67.93 | Pseudoinverse covariance correction |
| $\Pi$GDM + sim.-free | 32.12 | 0.903 | 0.096 | 30.68 | Simulation-free calibration |
| $\Pi$GDM + SIMCA | **32.97** | **0.916** | **0.069** | **18.35** | Nearly identical to calibrated DPS |
| TMPD (uncalibrated) | 27.89 | 0.835 | 0.156 | 56.43 | Leads DPS by 2.43 dB uncalibrated |
| TMPD + sim.-free | 32.02 | 0.879 | 0.115 | 30.72 | Simulation-free calibration |
| TMPD + SIMCA | 32.84 | 0.915 | 0.070 | 20.21 | Within 0.07 dB of calibrated DPS |

Effect of calibration set size $N$ on FFHQ (with per-timestep compute time):

| Calibration Images $N$ | Random LPIPS↓ / FID↓ | Box LPIPS↓ / FID↓ | Compute Time / Step (s) |
|------------------------|---------------------|-------------------|-------------------------|
| 1 | 0.069 / **19.03** | 0.107 / 44.13 | **0.11** |
| 5 | 0.069 / 19.18 | **0.106** / **43.61** | 0.38 |
| 20 | 0.069 / 19.20 | **0.106** / 43.62 | 1.35 |
| 100 | 0.069 / 19.16 | **0.106** / 43.68 | 6.76 |

### Key Findings
- **Elaborate likelihood surrogates mostly win through effective scaling rather than expressiveness**: Uncalibrated TMPD outperforms DPS by 2.43 dB, yet after SIMCA calibration DPS, $\Pi$GDM, and TMPD converge to nearly identical PSNR (32.91 / 32.97 / 32.84 dB) and LPIPS (0.069 / 0.069 / 0.070), revealing that much of the historical gain came from better implicit weight scaling.
- **Single-image calibration is sufficient and fast**: Fitting only two scalars per step means $N=1$ image matches $N=100$ in both LPIPS and FID, taking just 0.11 s per step (roughly 5.5 s total for a 50-step schedule).
- **Stochastic samplers dominate deterministic ones, with DDPM uniquely robust at low step counts**: Across four samplers and seven step budgets (1000 down to 10), stochastic samplers (DDPM, Euler-SDE, Flower renoising) outperform deterministic ones (DDIM, Euler-ODE) everywhere; DDPM improves in PSNR all the way down to 50 steps and only fails below 20, whereas Euler-SDE destabilizes below 100 steps.
- **Distortion-perception trade-off across step counts**: Coarser discretization (1000 to 50 steps) accumulates less stochasticity and pulls samples toward the posterior mean, boosting PSNR/SSIM at a modest LPIPS/FID cost. On wide-posterior box inpainting, SIMCA generates context-coherent posterior completions rather than mean-collapsed blurs, giving top SSIM/LPIPS despite lower PSNR than DDNM/FPS-SMC.
- **Clear failure boundary**: On ImageNet Gaussian deblurring (25.28 dB vs. 28.06 dB for DDNM) and AFHQ-Cat deblurring/denoising, SIMCA still boosts DPS by nearly 5 dB but trails specialized baselines, indicating that an isotropic Gaussian likelihood surrogate is intrinsically limiting for strongly ill-conditioned blur operators.

## Highlights & Insights
- **Turning heuristic guidance tuning into a closed-form $2\times 2$ solve**: Exploiting the least-squares form of DSM/CFM avoids backpropagating through sampling trajectories, delivering second-scale offline calibration with zero inference overhead.
- **Exposing the hidden cost of fixing $w_{u,t}=1$**: Allowing the unconditional prior weight to vary freely mitigates exposure bias and produces operator-specific, non-monotonic schedules that hand-designed curves cannot replicate—especially at low step counts.
- **Diagnostic insight for the inverse-problem community**: Showing that DPS, $\Pi$GDM, and TMPD perform nearly identically once calibrated encourages future work to separate genuine structural improvements in likelihood approximations from implicit step-size scaling.
- **Broad transferability**: Any inference-time additive guidance setup (e.g., energy guidance, physics-constrained generation, or scientific imaging inverse problems) can directly adopt this greedy closed-form calibration whenever a tractable conditional target $\bm{\psi}_t$ is available.

## Limitations & Future Work
- **Configuration-specific recalibration**: Calibrated weights depend on the operator $\mathcal{A}$, noise level $\sigma_m$, guidance term $\mathbf{f}$, sampler $\Phi$, and step count $K$, requiring a fresh offline pass whenever any component changes (and blind inverse problems with unknown operators/noise remain unexplored).
- **Restricted to known linear operators and clean reference samples**: All experiments assume known linear degradations with additive white Gaussian noise and require at least one clean in-distribution calibration image; extending the framework to nonlinear inverse problems (e.g., phase retrieval) or fully reference-free settings is left for future work.
- **Bounded by the expressiveness of the underlying guidance term**: As seen on ImageNet Gaussian deblurring, tuning two scalar weights cannot close the gap with null-space or spectral methods (like DDNM) when the isotropic Gaussian likelihood surrogate itself is weak; generalizing from scalar weights to frequency- or channel-grouped linear weights is a promising direction.

## Related Work & Insights
- **vs DPS / $\Pi$GDM / TMPD / OT-ODE**: These methods set measurement weights heuristically or via Gaussian posterior covariance approximations while fixing the prior weight to 1; SIMCA keeps the simple additive form unchanged and fits both weights in closed form against a data-measurable criterion, elevating basic DPS to match or beat elaborate surrogates.
- **vs DAPS / Flower**: DAPS uses decoupled noise annealing and Flower introduces a specialized renoising flow solver, both relying on grid-searched hyperparameters; SIMCA outperforms DAPS on most diffusion tasks with a much simpler additive update and plugs directly into Flower's renoising sampler for further gains.
- **vs Analytic-DPM / SAIP / Diffusion Optimal Control**: Methodologically, solving in closed form from Monte Carlo moments parallels Analytic-DPM (which targets unconditional reverse variance). Compared to full-dimensional optimal control solvers (Li & Pereira, 2024) that differentiate through sampling dynamics or SAIP's single coupled online parameter, SIMCA achieves a far better speed-accuracy trade-off.

## Rating
- Novelty: ⭐⭐⭐⭐☆ A remarkably clean insight that recasts training-free guidance tuning as greedy closed-form $2\times 2$ least squares across both diffusion and flow matching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across four datasets, diffusion and flow-matching backbones, four samplers, seven step budgets, and informative likelihood and sample-size ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formulation, crisp derivations, and honest analysis of both failure modes and metric trade-offs.
- Value: ⭐⭐⭐⭐⭐ Plug-and-play, second-scale calibration with zero inference overhead and $20\times$ step reduction makes it immediately useful for inverse-problem practitioners.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)
- [\[ICML 2026\] Triadic Dynamics Aware Diffusion Posterior Sampling for Inverse Problems: Optimizing Guidance and Stochasticity Schedules](../../ICML2026/image_restoration/triadic_dynamics_aware_diffusion_posterior_sampling_for_inverse_problems_optimiz.md)
- [\[ICLR 2027\] Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate](super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate.md)
- [\[ICLR 2026\] A Statistical Benchmark for Diffusion-Posterior-Sampling Algorithms](../../ICLR2026/image_restoration/a_statistical_benchmark_for_diffusion-posterior-sampling_algorithms.md)
- [\[ICLR 2027\] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)

</div>

<!-- RELATED:END -->
