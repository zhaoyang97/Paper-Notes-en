---
title: >-
  [Paper Note] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds
description: >-
  [ICLR 2027][Physics & Scientific Computing][Continuous-Time Generative Dynamics] Uses pretrained score-induced Riemannian interpolation priors, latent CVAE conditioning, and path-relative transverse contraction to train simulation-free continuous-time generative dynamics across PDEs, molecular trajectories, and natural videos.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Continuous-Time Generative Dynamics
  - Score Manifold
  - Simulation-Free Training
date: 2026-12-19
content_hash: 91cedd1dc1b1c5ea
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/) for clean math rendering, diagrams, and cross-venue search.

# Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds

**Conference**: ICLR 2027  
**arXiv**: [2609.17901](https://arxiv.org/abs/2609.17901)  
**OpenReview**: [https://openreview.net/forum?id=PtLnLKwE1k](https://openreview.net/forum?id=PtLnLKwE1k)  
**Area**: Physics & Scientific Computing  
**Keywords**: Continuous-Time Generative Dynamics, Score Manifold, Simulation-Free Training, Transverse Exponential Stability, Spatiotemporal Physics Modeling  
**Web**: [https://en.papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/](https://en.papernotes.org/ICLR2027/physics/walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m/)  

## TL;DR
This paper uses a pretrained score-based model as a Riemannian geometric prior to construct manifold-aware interpolation paths, turning continuous-time generative modeling of PDEs, molecular dynamics, and natural videos into simulation-free local velocity regression stabilized by path-relative transverse exponential contraction and a latent-conditioned CVAE framework.

## Background & Motivation
Generative modeling of time-dependent data—spanning natural video, spatiotemporal fields governed by partial differential equations (PDEs), and molecular dynamics trajectories—is predominantly formulated on a fixed discrete temporal grid. Both recurrent stochastic predictors and modern video diffusion models (such as Video Diffusion Models and Make-A-Video) bind learned dynamics to the training discretization. Continuous-time formulations such as Neural ODEs, Latent ODEs, and Vid-ODE remove this grid constraint by parameterizing evolution through a queryable vector field, yet supervision still enters only at observed timestamps. Between observations, intermediate evolution remains underconstrained: adopting simple Euclidean straight lines from flow matching or rectified flow can cut through implausible off-manifold regions, yielding double-exposure ghosting in video frames or physically impossible bond contractions in molecular trajectories.

Two deeper obstacles compound this problem: long-horizon error accumulation and multimodal futures. First, adopting flow-matching-style local regression for simulation-free training avoids expensive, unstable adjoint backpropagation through ODE solvers, but the vector field is never exposed to drifted states during training, allowing small local errors to compound over long rollouts. Second, partially observed systems (such as Gray-Scott reaction-diffusion with one hidden chemical species, or video extrapolation from a short prefix) admit multiple valid continuations from the same history; learning a deterministic vector field is ill-posed, and naive contraction regularizers can pull trajectories toward the wrong mode near branch points.

This paper's angle is that pretrained score-based models encode nontrivial manifold geometry through their score Jacobian, naturally separating tangent and normal directions to define manifold-aware geodesic interpolations. **Core idea: frame continuous-time temporal generation as a stochastic walk on a pretrained score manifold—using a frozen score model and an amortized geodesic interpolator to turn sparse observations into dense local velocity targets, and training a step-conditioned, latent-variable vector field simulation-free with a path-relative transverse contraction objective for multimodal, rollout-stable evolution.**

## Method

### Overall Architecture
The framework operates in two stages. First, a pretrained flow-matching or score-based model induces a Riemannian metric in a slightly noised lifted space, and a lightweight amortized neural interpolator is trained to approximate score-induced geodesics between adjacent observed frames, converting discrete trajectories into continuous-time local evolution targets at arbitrary times and step sizes. Second, freezing this geometric prior, the method trains a full-trajectory posterior encoder, a history-conditioned causal prior encoder, and a step-conditioned vector field via simulation-free regression with orthogonal perturbations and exponential-return target corrections. At inference time, the $h=0$ slice drives continuous-time ODE integration at arbitrary timestamps while $h>0$ enables fast finite-step rollouts; for high-dimensional natural video, the entire pipeline runs inside the latent space of a frozen frame autoencoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Observations<br/>Adjacent Frame Pairs"] --> B["Score-Manifold Amortized<br/>Interpolation Prior"]
    B --> C["Multi-Scale Local<br/>Evolution Targets"]
    C --> D["Path-Relative Transverse<br/>Contraction Stabilization"]
    A --> E["Latent-Conditioned<br/>Stochastic Dynamics"]
    D --> F["Simulation-Free Step-Conditioned<br/>Vector Field Training"]
    E --> F
    F -->|h=0 ODE Solve / h>0 Direct Step| G["Arbitrary-Time Generation<br/>& Long-Horizon Rollout"]
```

### Key Designs

**1. Score-Manifold Amortized Interpolation Prior: replacing Euclidean lines with score-induced geodesics**

Linear interpolation between discrete frames traverses low-density off-manifold regions, whereas solving Riemannian geodesic boundary-value problems online during training is prohibitively expensive. Building on Saito & Matsubara (2025), the paper constructs a positive semidefinite Riemannian metric $G(x) = J_x^\top J_x$ (optionally Tikhonov-regularized by $\lambda_G I$) from the Jacobian $J_\psi(x, r_m) = D_x s_\psi(x, r_m)$ of a pretrained score model evaluated at a fixed denoising time $r_m < 1$ to avoid the vanishing-noise singularity at $r=1$. Because the score varies slowly along manifold tangents and rapidly along normals, this metric penalizes normal excursions while favoring tangential travel.

To amortize geodesic computation, clean endpoints are lifted to $r_m$ via the pretrained reverse probability-flow ODE, bridged in lifted space by a neural correction $\bar{\gamma}_t = (1-t)\bar{x}_0 + t\bar{x}_1 + \alpha t(1-t)\varphi_\omega(\bar{x}_0, \bar{x}_1, t)$ trained via JVP to minimize pointwise metric energy $\frac{1}{2}\|J_{\bar{\gamma}_t}\dot{\bar{\gamma}}_t\|_2^2$ (ramping $\alpha$ from 0 to 1), and mapped back to clean space via forward denoising. Proposition 4 proves that metric energy factorizes into squared metric length times phase-speed variance, so energy minimization simultaneously finds shortest manifold paths and enforces uniform metric speed. When domain physics is available—such as a full-species PDE residual or inter-segment velocity continuity and Euclidean speed floors in molecular dynamics—those penalties add directly into the interpolator objective while the $t(1-t)$ factor preserves exact endpoint matching.

**2. Multi-Scale Local Evolution Targets: simulation-free learning of both continuous and finite-step dynamics**

Standard Neural ODE training requires integrating trajectories and backpropagating through the solver, which is slow and prone to stiffness instability. Once the score-induced path $x_t = \gamma(t)$ is frozen, the method extracts local evolution targets at arbitrary continuous time $t$ and step size $h \ge 0$: the instantaneous tangent velocity $\dot{x}_t$ (via JVP through the denoising flow) at $h=0$, and the finite-step secant $(x_{t+h} - x_t)/h$ for $h>0$. Conditioning the vector field $v_\theta(x_t, z, h)$ explicitly on $h$ and mixing tangent and secant queries within each training batch (e.g., $p_{\text{tan}}=0.2$ on KTH) eliminates ODE solver backpropagation during training while supporting both arbitrary-time RK4/adaptive ODE integration ($h=0$) and rapid coarse-step rollouts ($h>0$) at inference.

**3. Latent-Conditioned Stochastic Dynamics: disambiguating multimodal futures via a local CVAE ELBO**

In partially observed systems—such as Gray-Scott with an unobserved second species or the branching 2D square-arc manifold—the same observed history corresponds to multiple plausible continuations. Regressing a deterministic vector field averages across modes and creates conflicting contraction targets near bifurcations. The paper introduces a sequence-level latent variable $z$ with conditional independence $p_\theta(\Delta_h x_t \mid x_{\le t}, z) = p_\theta(\Delta_h x_t \mid x_t, z)$, turning each $(t, h)$ conditional evolution into a CVAE.

During training, an amortized full-trajectory posterior $q_\phi(z \mid x)$ identifies the realized branch while a causal history-conditioned prior $p_\vartheta(z \mid x_{\le t})$ learns the distribution over compatible futures. Under a Gaussian likelihood, reconstruction reduces to latent-conditioned velocity matching, and the KL term aligns the causal prior with the posterior. Proposition 1 establishes that under fixed discretization, averaging this local ELBO over $(t, h)$ remains a valid lower bound on the full sequence log-likelihood up to scaling and additive constants. At test time, drawing multiple latents from $p_\vartheta(z \mid x_{\le t})$ generates diverse yet manifold-consistent rollouts.

**4. Path-Relative Transverse Contraction Stabilization: unifying exponential stability with normal denoising score matching**

Because simulation-free regression only supervises states on the reference path $\Gamma$, numerical errors during rollout can push states off-path with no restoring force. Analyzing a tubular neighborhood $U_\rho$ around $\Gamma$, the paper defines an ideal path-relative field $v^\star(x) = \tau(\pi(x)) - \lambda e(x)$, where $\pi(x)$ is the nearest-point projection onto the path, $e(x) = x - \pi(x)$ is the transverse displacement, and $\tau$ is the tangent velocity. Proposition 2 and Corollary 2.1 prove that $v^\star$ achieves exponential transverse decay $\|e(y_t)\| \le e^{-\lambda(t-t_0)}\|e(y_{t_0})\|$ and satisfies Manchester & Slotine's infinitesimal transverse contraction criterion; Proposition 3 further proves that any learned field $v_\theta$ with transverse error $\varepsilon_\perp < \lambda \rho$ contracts all trajectories into a stable tube of radius $\varepsilon_\perp / \lambda$.

To translate this geometry into a practical regression target for any step size $h \ge 0$, training perturbs $x_t$ along a unit direction $\eta$ orthogonal to the local target $\Delta_h x_t$, yielding $\tilde{x}_t = x_t + \sigma_k \eta$, and computes the closest velocity target that enforces exact exponential transverse decay:

$$
\tilde{\Delta}_h x_t = \Delta_h x_t + c(h, \lambda)\sigma_k \eta, \qquad c(h, \lambda) = \begin{cases} \dfrac{e^{-\lambda h} - 1}{h}, & h > 0, \\ -\lambda, & h = 0. \end{cases}
$$

Projecting $\eta$ orthogonal to the secant (rather than only the tangent) prevents the correction from altering longitudinal step progress. In the $h=0$ limit with $\lambda = \sigma_k^{-2}$, the term $-\lambda e$ coincides exactly with the normal conditional denoising score $\nabla^\perp_{\tilde{x}} \log p(\tilde{x} \mid x)$, unifying tangential velocity matching with transverse denoising score matching without second-order Jacobian penalties.

### Loss & Training
In the final stage, only the vector field $v_\theta$, posterior encoder $q_\phi$, and prior encoder $p_\vartheta$ are trained (with the score model and interpolator frozen) by minimizing:

$$
\mathcal{L}(x) = \frac{1}{2\sigma^2}\mathbb{E}_{t, h, k, \eta}\,\mathbb{E}_{q_\phi(z\mid x)}\!\left[\|\tilde{\Delta}_h x_t - v_\theta(x_t + \sigma_k \eta, z, h)\|^2\right] + \mathbb{E}_t\!\left[\mathrm{KL}\!\left(q_\phi(z\mid x)\,\|\,p_\vartheta(z\mid x_{\le t})\right)\right]
$$

Noise levels $\sigma_k$ are drawn from a log-spaced geometric grid (e.g., $[0.001, 0.05]$ in 2D, $[0.01, 0.5]$ on KTH, and $[0.01, 0.1]\,\text{\AA}$ on MD17). In most experiments, gradients from the KL term into the posterior parameters are stopped so the posterior only receives reconstruction gradients while the KL acts as a prior-matching objective. Backbones match each modality: residual MLPs with causal dilated TCNs for 2D trajectories, multiscale 2D U-Nets with latent cross-attention for PDE fields, a 12-layer E(n)-equivariant GNN (EGNN) for molecular coordinates, and an AdaGN U-Net operating in the $4\times 32\times 32$ latent space of a 55.3M-parameter KL frame autoencoder for KTH videos. All stages optimize with AdamW and learning-rate warmup on a single L40S, A6000, or A100 GPU within 1–3 days.

## Key Experimental Results

### Main Results
The method is evaluated across five settings—a branching 2D square-arc manifold, 2D Navier-Stokes vorticity, Gray-Scott reaction-diffusion PDEs, MD17 ethanol molecular dynamics, and $128\times 128$ KTH Actions natural videos—measuring intermediate plausibility, stochastic long-horizon distribution fidelity, and video generation quality.

| Task & Dataset | Metric | Ours | Baselines | Gain / Takeaway |
|---|---|---|---|---|
| Gray-Scott frozen prior (fine-time GT, $w=10$) | rel-L2 ↓ / spectral ↓ | **0.019** / **0.134** | Linear: 0.055 / 0.471 | 2.9× lower L2 error, 3.5× better spectral score |
| Gray-Scott 2× wider spacing ($w=20$) | rel-L2 ↓ / spectral ↓ | 0.115 / **0.335** | Linear: 0.177 / 0.439; Neural ODE: **0.060** / 0.482 | Best spectral plausibility; Neural ODE is worst |
| Gray-Scott partial-obs. stochastic rollout (norm. SWD, ~1 ideal) | $T=64$ / $T=128$ / $T=256$ | **0.98** / **0.75** / **0.75** | Deterministic FNO: 5.70 / 5.72 / 6.49 | Simulator-level distribution match at 4× training horizon |
| KTH Actions extrapolation (frames 1–5 → 6–10) | SSIM ↑ / PSNR ↑ / LPIPS ↓ | **0.868** / **29.46** / **0.099** | Vid-ODE: 0.859 / 29.21 / 0.125 | Surpasses Vid-ODE on all three metrics |
| KTH Actions interpolation (odd → even frames) | SSIM ↑ / PSNR ↑ / LPIPS ↓ | 0.904 / 31.86 / 0.090 | Vid-ODE: 0.912 / 33.08 / 0.049; Ours (linear): 0.890 / 29.59 / 0.086 | Beats linear targets cleanly; avoids half-frame ghosting |

On the fully observed two-species Gray-Scott variant (ground-truth PDE residual floor $1.79\times 10^{-5}$), pure score geometry (V-score) cuts rel-L2 from 0.0768 to 0.0283 and PDE residual from $7.9\times 10^{-4}$ to $3.5\times 10^{-4}$ relative to linear interpolation. Supervising the same interpolator with the PDE residual (V-phys) reaches rel-L2 0.0035 and residual $5.4\times 10^{-5}$; even inference-time FFT physics refinement (2000 steps) reaches $5.6\times 10^{-5}$ from the score path versus $1.6\times 10^{-4}$ from the linear path. On MD17 ethanol, adding the junction-continuity and Euclidean speed-floor penalties reduces inter-segment velocity kink angle from $92.5^\circ$ to $28.0^\circ$ (ground truth $8.9^\circ$) and preserves physical O-H bond lengths and C-O-H angles between frames, whereas both linear targets and Neural ODE produce unphysical bond shrinkage to ~1/3 true length and severe angle spikes.

### Ablation Study
The table below consolidates the 2D branching-manifold ablations (Table 13) and transverse contraction diagnostics on 2D and Navier-Stokes (Table 1), isolating the score prior, latent conditioning, and transverse target correction:

| Experiment & Config | Off-Manifold ↓ / Branch Acc. ↑ | Empirical Decay Rate ↓ | Contracting Frac. ↑ / Note |
|---|---|---|---|
| 2D full model (score + corrected + latent, $\lambda=10$) | **0.007** / **1.000** | **-5.4** | Median $\lambda_\perp=-8.28$, 98% tube contracting |
| 2D w/o latent (`-latent`) | 0.009 / 0.047 | -4.0 | Near chance ($1/16$); cannot disambiguate branches |
| 2D w/o target correction (`-correction`, input noise only) | 0.024 / 1.000 | +0.0 | $\lambda_\perp=-0.31$; off-path states circulate |
| 2D linear targets (`-score -> linear`) | 0.036 / 1.000 | -3.6 | >5× higher off-manifold error |
| Navier-Stokes full model ($\lambda=1$) | — | **-0.90** | **100%** contracting; lowest 64-frame LPIPS across solvers |
| Navier-Stokes input noise only (`input noise`) | — | +0.00 | 47% contracting; severe artifacts under coarse rollouts |
| Navier-Stokes no noise (`vanilla`) | — | -0.13 | 75% contracting; iterative errors compound over time |

### Key Findings
- **Input noise alone does not induce transverse stability**: Perturbing inputs orthogonally without applying the $c(h, \lambda)\sigma_k\eta$ target correction collapses the empirical decay rate to `+0.0` in both 2D and Navier-Stokes, performing worse than the unnoised baseline in contraction fraction (47% vs. 75%). Only the corrected target yields 98%–100% transverse contraction and consistent LPIPS gains across direct secant steps, fixed-step RK4, and adaptive Dormand-Prince solvers.
- **Endpoint accuracy masks off-manifold intermediates**: On $w=20$ Gray-Scott and MD17 ethanol, the solver-in-the-loop Neural ODE fits discrete observed endpoints tightly (0.003 endpoint error on Gray-Scott) yet suffers the worst intermediate spectral plausibility (0.482) and collapses molecular bonds mid-segment. By contrast, the score-supervised field closely tracks its frozen teacher (rel-L2 0.115 vs. 0.116; spectral 0.335 vs. 0.331).
- **Divergent behavior between KTH interpolation and extrapolation**: On KTH extrapolation, the proposed method outperforms Vid-ODE across SSIM, PSNR, and LPIPS. On interpolation, Vid-ODE scores higher at observed integer timestamps, but half-frame visualizations reveal strong double-exposure ghosting on moving limbs at unsupervised intermediate times, whereas walking the score manifold stays sharper and drifts less over extrapolation horizons.

## Highlights & Insights
- **Score Jacobians as an off-the-shelf manifold prior**: Pairing Saito & Matsubara's score-induced metric with Metric Flow Matching's amortized bridge yields uniform-metric-speed geodesic supervision without hand-crafted manifold equations. This extends simulation-free flow matching from static noise-to-data transport to arbitrary-time temporal dynamics.
- **Control-theoretic contraction meets normal denoising score matching**: Starting from the tubular field $v^\star(x) = \tau(\pi(x)) - \lambda e(x)$, the paper derives both an explicit approximation-tube bound ($\varepsilon_\perp/\lambda$) and a closed-form finite-step correction $c(h,\lambda)=(e^{-\lambda h}-1)/h$ whose $h \to 0$ limit is exact normal denoising score matching. This formulation transfers directly to stabilizing autoregressive neural PDE emulators, continuous-time robotics policies, or latent video flow models without expensive Jacobian backpropagation.
- **Geometry-phase decoupling with pluggable physics priors**: Proposition 4 shows that monotone time-warps alter only tangential phase without disturbing transverse tube stability. Experiments confirm that known physical laws (PDE residuals) or kinematic smoothness (MD junction continuity) can be seamlessly combined with the score metric inside the same interpolator interface.

## Limitations & Future Work
- **Inherited limitations of score-based Riemannian geometry**: The approach depends on the quality of the pretrained score Jacobian at lift time $r_m$, inheriting gauge-freedom and noise-level sensitivity issues from data-driven Riemannian geometry; moreover, a score prior alone cannot guarantee exact recovery of true intermediate physics (such as thermal jitter in molecular dynamics).
- **Low-resolution scope and single-latent bottleneck**: Experiments focus on low-resolution domains ($64\times 64$ PDEs, $128\times 128$ grayscale video, 9-atom ethanol) and moderate training windows. Representing an entire trajectory with a single global latent vector $z$ limits expressiveness for multi-timescale or hierarchical stochastic events in long rollouts.
- **Multi-stage training overhead**: High-dimensional pipelines such as KTH require four sequential stages (frame autoencoder, flow-matching score model, amortized interpolator, and generative vector field). Promising directions include hierarchical or multi-timescale latents, improved latent identifiability under local regression, and scaling joint score-plus-physics priors to high-resolution spatiotemporal systems.

## Related Work & Insights
- **vs Vid-ODE / Neural ODE (Chen et al., 2018; Park et al., 2021)**: Both learn continuous-time vector fields supporting arbitrary query times, but Neural ODE and Vid-ODE only supervise discrete observed timestamps through solver backpropagation, leading to off-manifold intermediates (ghosting, distorted molecular geometry) and slow training. This work supplies dense manifold-aware intermediate supervision simulation-free, at the cost of pretraining a score model and amortized interpolator.
- **vs Flow Matching / Metric Flow Matching (Lipman et al., 2023; Kapuśniak et al., 2024)**: Flow matching uses linear or amortized geodesic interpolants for static distribution transport. This paper repurposes amortized score-metric geodesics as local supervision for history-conditioned stochastic temporal dynamics and introduces path-relative transverse contraction for rollout stability.
- **vs Neural ODE stability regularizers (Finlay et al., 2020; Zakwan et al., 2025)**: Prior regularizers penalize global Jacobian norms, kinetic energy, or generic contractivity, adding differentiation overhead without referencing the data manifold. By supervising explicit normal restoring velocities relative to each interpolation path, this method achieves stronger rollout contraction with first-order regression alone.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cohesively unifies score-induced Riemannian geometry, simulation-free multi-scale regression, latent CVAE dynamics, and path-relative transverse contraction.
- Experimental Thoroughness: ⭐⭐⭐⭐ Spans 2D, two PDE families, molecular dynamics, and natural video with sharp mechanistic diagnostics (eigenvalues, spectra, bond geometry, SWD), though limited to low-resolution settings.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous proofs, and unusually thorough implementation details across all appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a general, composable paradigm for intermediate-state plausibility and drift-resistant rollouts in continuous-time physical and visual generative modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction](test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction.md)
- [\[ICLR 2026\] CFO: Learning Continuous-Time PDE Dynamics via Flow-Matched Neural Operators](../../ICLR2026/physics/cfo_learning_continuous-time_pde_dynamics_via_flow-matched_neural_operators.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2027\] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems](identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems.md)

</div>

<!-- RELATED:END -->
