---
title: >-
  [Paper Note] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems
description: >-
  [ICLR 2027][Image Restoration][Flow Matching] LyapuFlow introduces a training-free Lyapunov feedback controller with a flow-relative trust region for pretrained generative flows, improving both sample fidelity and constraint satisfaction across PDE physics-constrained generation and latent-space image inverse problems.
tags:
  - ICLR 2027
  - Image Restoration
  - Flow Matching
  - Inverse Problems
  - Lyapunov Control
date: 2026-12-19
content_hash: 3fc87ff41b4d556b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble/) for clean math rendering, diagrams, and cross-venue search.

# LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems

**Conference**: ICLR 2027  
**arXiv**: [2610.04326](https://arxiv.org/abs/2610.04326)  
**OpenReview**: [https://openreview.net/forum?id=og3q6q0PxP](https://openreview.net/forum?id=og3q6q0PxP)  
**Area**: Image Restoration  
**Keywords**: flow matching, inverse problems, Lyapunov feedback control, test-time constrained generation, physics-constrained generation  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble/](https://en.papernotes.org/ICLR2027/image_restoration/lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble/)  

## TL;DR
This paper proposes LyapuFlow, a training-free test-time feedback controller for pretrained generative flows that evaluates constraint energy on predicted terminal samples and applies a closed-form minimum-norm correction bounded by a flow-relative trust region, outperforming prior guidance and projection methods on both PDE physics-constrained generation and latent-space image inverse problems.

## Background & Motivation
Pretrained flow matching models have become strong generative priors across scientific machine learning and computer vision, yet downstream deployment often imposes test-time constraints that were unavailable during training—such as initial conditions and conservation laws in PDE solution generation, or measurement consistency in image super-resolution and deblurring. Existing test-time constrained generation approaches generally fall into three camps, each with distinct drawbacks: trajectory-level iterative optimization (e.g., FlowGrad, OC-Flow) repeatedly integrates the full generative ODE at heavy computational cost; projection methods (e.g., ECI, PCFM) enforce feasibility by snapping states onto the constraint manifold, which can degrade prior fidelity and scale poorly when nonlinear constraints require solving linear systems; and posterior gradient guidance (e.g., DPS, FlowChef, FlowDPS) relies on task- and model-sensitive step sizes.

The central tension is a structural mismatch between where the control acts and where the constraint lives: inference-time steering must intervene at intermediate sampling states, whereas physical laws and observation operators are defined strictly on the clean terminal sample. Prior control-theoretic samplers in robotics (such as SAD-Flower and UniConFlow) construct Lyapunov or barrier conditions directly on partially denoised states, making it difficult to preserve high-dimensional generative prior fidelity. A principled single-rollout mechanism is therefore needed that avoids inner-loop optimization while adapting intervention strength to how the pretrained dynamics are already evolving.

Drawing on nonlinear Lyapunov stability theory, this paper reframes constraint enforcement as driving a terminal constraint energy to decay along the sampling trajectory. **Core idea: define a terminal-aware Lyapunov function on the one-step extrapolated endpoint of the pretrained flow, compute the closed-form minimum-norm feedback that satisfies a prescribed exponential decrease condition, and bound the update within a flow-relative trust region so the controller stays silent when the pretrained flow already reduces violation and intervenes conservatively otherwise.**

## Method

### Overall Architecture
LyapuFlow augments a pretrained velocity field into a controlled ODE $\dot{\bm{x}}_t = \bm{v}_\theta(\bm{x}_t, t) + \bm{u}(\bm{x}_t, t)$ and performs constrained sampling in a single Euler rollout without retraining or trajectory-level inner optimization. At each integration step, the sampler extrapolates the terminal sample from the current velocity, evaluates the terminal constraint energy, and analytically computes the minimum-norm feedback required to meet a prescribed Lyapunov decay rate. The resulting correction is then clipped by a trust region proportional to the pretrained velocity norm before advancing the state; in latent-space models such as Stable Diffusion 3.5, constraints are evaluated through the decoder and paired with a gradient switch schedule that blocks velocity-network back-propagation early for low-frequency stability and optionally restores it later for fine-scale detail recovery.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Intermediate state & pretrained velocity"] --> B["Terminal-Aware Lyapunov Function<br/>Extrapolate endpoint & evaluate energy"]
    B --> C["Latent-Space Gradient Switch<br/>Optionally stop velocity Jacobian early"]
    C --> D["Minimum-Norm Feedback Control<br/>Closed-form correction for decay condition"]
    D -->|Natural decay sufficient: zero control| E["Feedback Trust Region<br/>Clip norm relative to flow velocity"]
    D -->|Correction needed| E
    E --> F["Euler step toward terminal sample"]
```

### Key Designs

**1. Terminal-Aware Lyapunov Function: Propagating endpoint constraints to intermediate states**

Because the constraint applies to the final sample while feedback acts at intermediate times, LyapuFlow predicts the evolving endpoint via first-order extrapolation over the remaining interval, $\hat{\bm{x}}_{1|t} = \bm{x}_t + (1-t)\bm{v}_\theta(\bm{x}_t, t)$, and defines the Lyapunov function as the quadratic constraint residual evaluated at this predicted endpoint:

$$V(\bm{x}_t, t) = \mathcal{L}(\hat{\bm{x}}_{1|t}) = \frac{1}{2}\left\|\bm{h}(\hat{\bm{x}}_{1|t})\right\|_2^2$$

This energy is nonnegative everywhere and matches the true constraint loss exactly at $t=1$. Differentiating $V$ along the controlled dynamics yields a flow-aware spatial gradient combining the direct perturbation effect with a $(1-t)$-weighted indirect term through the velocity-field Jacobian, while the explicit time derivative and uncontrolled drift terms combine to measure how variations of the pretrained velocity field naturally alter the predicted terminal violation. Unlike evaluating constraints on noisy intermediate states, this construction aligns local corrections directly with the eventual output of the flow.

**2. Minimum-Norm Feedback Control: State-adaptive closed-form correction activated on demand**

Fixed-scale gradient guidance struggles across diverse tasks because an appropriate step size depends heavily on the underlying dynamics and operator scaling. LyapuFlow instead enforces a continuous-time exponential Lyapunov decrease condition $\dot{V} \le -\alpha V$ (for a user-specified decay rate $\alpha \ge 0$), which imposes a single linear half-space constraint on the instantaneous control. Minimizing the squared control norm subject to this inequality yields an exact KKT closed-form solution:

$$\bm{u}_t^\star = -\frac{\left[\partial_t V + \nabla_{\bm{x}_t} V^\top \bm{v}_\theta(\bm{x}_t, t) + \alpha V\right]_+}{\|\nabla_{\bm{x}_t} V\|_2^2}\nabla_{\bm{x}_t} V$$

The positive-part operator $[\cdot]_+$ ensures that whenever the pretrained flow already decreases the predicted constraint violation at or above rate $\alpha$, the feedback vanishes completely and leaves the learned generative trajectory untouched. When intervention is needed, the feedback gain automatically scales with the current residual energy, natural drift, and local gradient norm, freeing the user from tuning fragile task-specific gradient step sizes.

**3. Feedback Trust Region: Controlling finite-step discretization error and trajectory drift**

Under finite-step Euler integration, a control magnitude derived from an instantaneous continuous-time condition can overshoot the local region where the linear decrease holds—particularly when the constraint is nearly satisfied or gradients are small—degrading sample fidelity by pushing states off the learned transport path. Proposition 3.1 formalizes this discrete-time trade-off: clipping the control introduces a bounded Lyapunov decrease shortfall, whereas allowing an unbounded control inflates the second-order Euler discretization error quadratically with the controlled velocity norm.

To balance these two effects without per-step optimization overhead, LyapuFlow bounds the feedback norm relative to the pretrained flow magnitude, $\bar{u}_k = c_{\mathrm{tr}}\|\bm{v}_k\|_2$, scaling the control along its original direction whenever it exceeds this threshold:

$$\tilde{\bm{u}}_k = \min\left(1, \frac{c_{\mathrm{tr}}\|\bm{v}_k\|_2}{\|\bm{u}_k^\star\|_2}\right)\bm{u}_k^\star$$

This preserves the descent direction chosen by the Lyapunov controller while preventing corrective updates from dominating the pretrained dynamics, and because the feedback displacement scales with $\Delta t_k$, the discretization error vanishes cleanly as the time grid is refined.

**4. Latent-Space Gradient Switch: Balancing decoder-only efficiency with high-frequency refinement**

In latent flow models such as Stable Diffusion 3.5, the flow evolves in latent space while measurement constraints remain in pixel space, requiring gradients to pass through the decoder $\mathcal{D}$. Back-propagating all the way through the large velocity network at every step is both memory-intensive and prone to overemphasizing high-frequency corrections early in sampling.

Stopping gradients on the velocity prediction eliminates both the velocity-Jacobian and explicit time-derivative terms, reducing the unbounded control to a lightweight decoder-only surrogate $\bm{u}_t^\star = -\frac{\alpha V}{\|\tilde{\bm{g}}_t\|_2^2}\tilde{\bm{g}}_t$ that effectively restores low-frequency structure. For tasks demanding sharper high-frequency recovery (such as Gaussian and motion deblurring), LyapuFlow introduces a gradient switch step $k_{\mathrm{sg}}$: velocity gradients are stopped for $k < k_{\mathrm{sg}}$ to stabilize coarse geometry and re-enabled for $k \ge k_{\mathrm{sg}}$ to restore the flow-aware Jacobian term for fine-scale refinement.

### Loss & Training
LyapuFlow is purely a test-time sampler and modifies no pretrained model weights. For data-space PDE benchmarks, the pretrained backbones are unconditional Functional Flow Matching (FFM) models parameterized by Fourier Neural Operators (FNOs), sampled with 100 Euler steps and matched final projections across all baselines (3 projections for Burgers, 1 for others), using $\alpha \in [10, 50]$ and $c_{\mathrm{tr}} \in \{1, 10\}$. For latent-space image inverse problems, all methods share Stable Diffusion 3.5-Medium (CFG scale 2, $768\times 768$ resolution, measurement noise $\sigma_n = 0.03$) with 28 or 40 NFEs and a single feedback update per step, typically with $\alpha = 5$, $c_{\mathrm{tr}} = 1.0$, $k_{\mathrm{sg}} = \text{NFE}$ for super-resolution, and $k_{\mathrm{sg}} \in \{3, 7\}$ for deblurring.

## Key Experimental Results

### Main Results
Across four physics-constrained PDE benchmarks (Table 1, matched final projection budget), LyapuFlow achieves the best mean error (MMSE/CMMSE) on all four tasks and the best standard-deviation error (SMSE/CSMSE) and Fréchet Poseidon Distance (FPD) on three tasks, while keeping constraint error (CE) at zero or near zero:

| Task | Metric ($\downarrow$) | Ours (LyapuFlow) | DPS | PCFM | OC-Flow | FlowDPS |
|------|------|------|------|------|------|------|
| 1D Heat | MMSE/$10^{-2}$ / FPD | **0.012** / **0.006** | 0.221 / 0.093 | 0.115 / 0.639 | 0.134 / 0.353 | 2.127 / 0.826 |
| 1D Burgers | CMMSE/$10^{-2}$ / FPD | **0.163** / **0.204** | 0.254 / 0.649 | 4.303 / 7.072 | 4.172 / 1.020 | 7.578 / 2.911 |
| 1D Burgers | CE(ND)/$10^{-2}$ / CE(CL)/$10^{-2}$ | 0.010 / 0.005 | 0.015 / 0.007 | **0** / **0** | 13 / 82 | 18 / 116 |
| 1D RD | CMMSE/$10^{-2}$ / FPD | **0.019** / **0.002** | 0.090 / 0.008 | 0.386 / 3.712 | 0.083 / 1.928 | 2.070 / 24 |
| 2D NS | CMMSE/$10^{-2}$ / FPD | **5.457** / 0.568 | 5.871 / 0.763 | 23 / 0.314 | 13 / **0.263** | 22 / 0.638 |

On $768\times 768$ latent-space image inverse problems with Stable Diffusion 3.5-Medium at 28 NFEs (Table 2, single feedback update per step), LyapuFlow achieves the best SSIM and LPIPS across all three datasets and all three degradations, while also leading PSNR and FID in most settings:

| Dataset | Task | Ours (PSNR$\uparrow$ / FID$\downarrow$ / LPIPS$\downarrow$) | FlowChef (PSNR$\uparrow$ / FID$\downarrow$ / LPIPS$\downarrow$) | FlowDPS (PSNR$\uparrow$ / FID$\downarrow$ / LPIPS$\downarrow$) |
|------|------|------|------|------|
| AFHQ 1k | Super-res $\times 4$ | **30.05** / **9.68** / **0.045** | 29.43 / 27.30 / 0.095 | 28.24 / 16.05 / 0.122 |
| AFHQ 1k | Gauss Deblur | **26.88** / **20.21** / **0.172** | 25.22 / 40.81 / 0.274 | 25.41 / 26.87 / 0.244 |
| AFHQ 1k | Motion Deblur | **27.03** / **20.47** / **0.166** | 26.33 / 40.83 / 0.230 | 25.95 / 22.78 / 0.212 |
| FFHQ 1k | Super-res $\times 4$ | 29.97 / 27.91 / **0.046** | **30.02** / 67.74 / 0.074 | 28.99 / **27.36** / 0.098 |
| FFHQ 1k | Gauss Deblur | **27.56** / **41.83** / **0.144** | 25.67 / 108.32 / 0.232 | 26.03 / 46.25 / 0.210 |
| FFHQ 1k | Motion Deblur | **27.81** / 40.92 / **0.138** | 26.97 / 94.39 / 0.193 | 26.74 / **38.52** / 0.177 |
| DIV2K 0.8k | Super-res $\times 4$ | **24.78** / **25.54** / **0.051** | 24.47 / 51.53 / 0.111 | 23.74 / 33.68 / 0.117 |
| DIV2K 0.8k | Gauss Deblur | **21.79** / **75.67** / **0.252** | 20.72 / 98.34 / 0.343 | 20.55 / 95.47 / 0.346 |
| DIV2K 0.8k | Motion Deblur | **22.28** / **68.05** / **0.230** | 21.77 / 86.97 / 0.285 | 21.35 / 76.59 / 0.281 |

### Ablation Study
Removing the feedback trust region or the explicit time-derivative term on 1D Burgers and 2D NS demonstrates each component's role (Table 3, Burgers evaluated with 1 final projection):

| Config | 1D Burgers CMMSE/$10^{-2}$ $\downarrow$ | 1D Burgers FPD $\downarrow$ | 1D Burgers CE(ND)/$10^{-2}$ $\downarrow$ | 2D NS CMMSE/$10^{-2}$ $\downarrow$ | 2D NS FPD $\downarrow$ | Note |
|------|------|------|------|------|------|------|
| Full model (LyapuFlow) | **0.165** | **0.200** | 1.532 | **5.457** | **0.568** | Full controller |
| w/o feedback trust region | 0.285 | 0.474 | **1.303** | 5.497 | 0.576 | Burgers FPD worsens by >2$\times$ |
| w/o time derivative | 0.574 | 1.890 | 4.757 | 6.038 | 0.761 | Loses flow tracking; both fidelity and CE degrade |

### Key Findings
- **The explicit time derivative is the most critical component**: Dropping $\partial_t V$ spikes 1D Burgers FPD from 0.200 to 1.890 (and in the full appendix ablation, pushes 1D RD FPD from 0.002 to 3.525), confirming that tracking how the pretrained velocity field naturally evolves the predicted endpoint is essential for accurate feedback.
- **The feedback trust region safeguards nonlinear regimes**: On shock-forming 1D Burgers dynamics, removing the trust region increases CMMSE from 0.165 to 0.285 and more than doubles FPD (0.200 to 0.474), illustrating how bounding discrete updates prevents prior distortion.
- **Strong cross-task hyperparameter stability**: While DPS step size $\eta_{\mathrm{DPS}}$ exhibits sharp task-dependent swings (larger values help 2D NS but severely harm Heat, Burgers, and RD), LyapuFlow remains stable across tested values of $\alpha$, reducing per-task tuning burden.
- **Favorable quality-speed trade-off**: At 40 NFEs on FFHQ (Table 11), LyapuFlow takes 13.8 s/image—nearly 2$\times$ faster than FlowDPS (26.6 s) and over 8$\times$ faster than iteration-heavy FlowLPS (112.6 s)—while preserving instance-specific details (such as freckles and eyelid creases) that FlowDPS loses even at 40 NFEs.

## Highlights & Insights
- **On-demand minimum-norm Lyapunov feedback**: Casting test-time guidance as a closed-form minimum-norm control with a $[\cdot]_+$ activation ensures zero interference whenever the pretrained dynamics already satisfy the prescribed decay rate. This mechanism cleanly avoids over-steering away from the data manifold and explains the consistent gains in perceptual and distributional metrics (LPIPS, FPD).
- **Principled discrete-time analysis leading to a simple bound**: Rather than stopping at continuous-time stability, Proposition 3.1 explicitly decomposes discrete-time energy evolution into a clipping shortfall and a velocity-dependent discretization error. This directly motivates the lightweight flow-relative trust region without expensive per-step optimization.
- **Staged gradient switching in latent space**: Blocking the velocity-field Jacobian in early steps and optionally restoring it later decouples coarse low-frequency reconstruction from high-frequency refinement. This recipe transfers naturally to other latent-flow or latent-diffusion editing and inverse-problem pipelines where full DiT back-propagation is costly and noisy early on.

## Limitations & Future Work
- **Requirement of differentiable constraints**: As noted by the authors, LyapuFlow requires gradients of the constraint residual with respect to the generated sample, preventing direct application to discrete, non-differentiable, or black-box constraints without zeroth-order estimators or learned surrogates.
- **Overhead from velocity-field back-propagation**: Whenever the full flow-aware Jacobian term is active (e.g., data-space PDEs or late deblurring steps), computing vector-Jacobian products through the velocity model adds runtime and memory cost relative to pure forward sampling; pairing LyapuFlow with accelerated flow samplers is a natural next step.
- **Task-dependent selection of the gradient switch step $k_{\mathrm{sg}}$**: Ablations show that the best intermediate $k_{\mathrm{sg}}$ varies by degradation type and metric (full stop-gradient for super-resolution vs. switching at step 3 or 7 for deblurring), suggesting room for an adaptive trigger based on residual curvature or spectral energy.

## Related Work & Insights
- **vs DPS / FlowDPS / FlowChef**: These posterior and task-objective guidance methods also steer a single rollout, but rely on manually tuned step scales and (for FlowDPS/FlowChef) omit the velocity Jacobian; LyapuFlow computes state-adaptive minimum-norm gains from a Lyapunov condition and selectively restores the velocity Jacobian, achieving lower hyperparameter sensitivity and stronger detail preservation.
- **vs PCFM / ECI (Projection methods)**: Projection samplers enforce feasibility via linearized or Gauss-Newton projections onto the constraint set, which incur costly $m \times m$ linear solves for nonlinear constraints and can distort the conditional distribution; LyapuFlow steers trajectories smoothly throughout sampling, yielding substantially lower CMMSE and FPD under the same final projection budget.
- **vs OC-Flow / FlowGrad (Trajectory optimal control)**: Optimal-control methods iteratively optimize a full control trajectory via Pontryagin's Maximum Principle at several times the runtime; LyapuFlow replaces trajectory optimization with instantaneous closed-form feedback while achieving stronger PDE distributional fidelity.
- **vs SAD-Flower / UniConFlow**: Both also use Lyapunov or control-barrier formulations, but evaluate constraints on partially denoised states and solve quadratic programs; LyapuFlow defines its Lyapunov function on the predicted terminal sample with an analytic closed-form solution and flow-relative trust region, better preserving prior fidelity in high-dimensional PDEs and images.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies terminal-aware Lyapunov functions, closed-form minimum-norm feedback, and discrete trust-region analysis into a distinct control-theoretic paradigm for flow inverse problems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across four PDE benchmarks and three high-resolution image datasets under three degradations, backed by ablations, hyperparameter sweeps, spectral analysis, and runtime benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical development from continuous-time control to discrete implementation, with crisp algorithms and well-structured empirical comparisons.
- Value: ⭐⭐⭐⭐⭐ Training-free, hyperparameter-robust, and effective across both scientific computing and image restoration, offering strong practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Livin' on a Prior: Likelihood Score Approximation for Inverse Problems](livin_on_a_prior_likelihood_score_approximation_for_inverse_problems.md)
- [\[ICLR 2027\] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)
- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)
- [\[ICML 2026\] Solving Inverse Problems with Flow-based Models via Model Predictive Control](../../ICML2026/image_restoration/solving_inverse_problems_with_flow-based_models_via_model_predictive_control.md)
- [\[CVPR 2026\] Dual Ascent Diffusion for Inverse Problems](../../CVPR2026/image_restoration/dual_ascent_diffusion_for_inverse_problems.md)

</div>

<!-- RELATED:END -->
