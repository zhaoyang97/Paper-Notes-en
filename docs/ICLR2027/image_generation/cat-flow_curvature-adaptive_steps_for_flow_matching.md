---
title: >-
  [Paper Note] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching
description: >-
  [ICLR 2027][Image Generation][Flow Matching] CAT-Flow introduces two training-free, curvature-adaptive ODE step-size algorithms (CAT-OT and CAT-OV) inspired by gradient flow that cut text-to-image sampling steps by up to 40% without extra NFEs.
tags:
  - ICLR 2027
  - Image Generation
  - Flow Matching
  - Adaptive Step Size
  - ODE Solver
date: 2026-12-19
content_hash: 61336c12799b2156
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/cat-flow_curvature-adaptive_steps_for_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/cat-flow_curvature-adaptive_steps_for_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# CAT-Flow: Curvature-Adaptive sTeps for Flow Matching

**Conference**: ICLR 2027  
**arXiv**: [2609.01746](https://arxiv.org/abs/2609.01746)  
**Area**: Image Generation  
**Keywords**: Flow Matching, Adaptive Step Size, ODE Solver, Curvature-Aware Sampling, Text-to-Image Generation  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/cat-flow_curvature-adaptive_steps_for_flow_matching/](https://en.papernotes.org/ICLR2027/image_generation/cat-flow_curvature-adaptive_steps_for_flow_matching/)  

## TL;DR
By establishing a formal equivalence between straight-path Flow Matching and Euclidean gradient flow, CAT-Flow introduces two training-free, curvature-adaptive ODE step-size algorithms (CAT-OT and CAT-OV) that require zero additional neural function evaluations (NFEs) and reduce sampling steps by up to 40% across FLUX and SD-3.5 text-to-image models.

## Background & Motivation
Flow Matching has become a leading generative modeling paradigm behind state-of-the-art text-to-image systems such as FLUX and Stable Diffusion 3.5. Because generation relies on numerically integrating an ordinary differential equation (ODE) from noise to data, sample quality and inference latency are highly sensitive to how the interval $[0, 1]$ is discretized. Existing step-size strategies leave clear gaps: uniform Euler discretization ignores local trajectory difficulty; heuristic schedules such as Diffusers' `dynamic_shifting` monotonically enlarge step sizes based only on image resolution rather than sample-specific trajectory geometry; learned schedulers require extra training and risk domain overfitting; classical adaptive ODE solvers (e.g., Dopri5, adaptive Heun) evaluate the neural network multiple times per step, which is prohibitive for billion-parameter backbones; and bandit-based step-skipping methods (e.g., FastFlow) are confined to a predefined discrete set of jumps.

The underlying tension is that although ideal straight-path (Rectified/Optimal) Flow Matching defines constant-velocity linear trajectories, neural approximations of the vector field inevitably introduce curvature—and fewer sampling steps amplify discretization-induced vector field variance. An effective solver should take smaller steps through curved regions and larger steps through flat regions without paying for extra NFEs. Adaptive optimizers such as RMSProp and Adam follow this exact geometric principle in numerical optimization, yet Flow Matching lacked a formal bridge connecting ODE sampling to gradient flow.

This paper proves that straight-path Flow Matching shares the exact same analytical solution as a Euclidean gradient flow under matching initial conditions, justifying the transfer of adaptive optimization ideas to Flow Matching inference. **Core idea: reuse vector field evaluations already computed along the sampling trajectory to estimate local curvature—via temporal finite differences or historical approximate-gradient variance—and adapt Euler step sizes on the fly with no training and no extra NFEs.**

## Method

### Overall Architecture
CAT-Flow operates as a drop-in, inference-time ODE solver that replaces static or heuristic time-step schedules in pretrained Flow Matching models. Starting from Gaussian noise, each iteration performs a single neural function evaluation to obtain the current vector field, leverages the Flow Matching–gradient flow equivalence to compute a curvature proxy via either **CAT-OT** (adjacent temporal finite difference) or **CAT-OV** (exponential moving variance of historical approximate gradients), and sets the adaptive step size $\Delta t_k$ inversely proportional to that curvature. Each step size is clipped to $[\Delta_{\min}, 1 - t_k]$ (default $\Delta_{\min} = 0.01$) before applying a standard Euler update until $t = 1$. Because non-distilled pretrained models exhibit noisy velocity predictions at very early timesteps ($t < 0.05$), the practical implementation runs a short fixed-step warm-up ($\Delta t = 0.01$ for 2 steps on FLUX-1-dev, 3 steps on SD-3.5-large and FLUX-1-Krea, and 0 steps on step-distilled FLUX-1-Schnell) before engaging adaptive stepping.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial noise x_0 & warm-up"] --> B["Single NFE for vector field u(x_t, t)"]
    B --> C["Bridging Flow Matching and Gradient Flow<br/>(1-t)·u ≈ -∇G(x_t)"]
    C -->|adjacent two steps| D["Time-Derivative Curvature Step-Size (CAT-OT)<br/>Δt = λ / ||Δu / Δt_prev||_2"]
    C -->|EMA over full history| E["Historical Gradient-Variance Step-Size (CAT-OV)<br/>Δt = λ / sqrt(||v_k - g_k^2||_2)"]
    D --> F["Step clipping & Euler update<br/>x ← x + Δt·u, loop while t < 1"]
    E --> F
    F -->|t = 1| G["Generated image x_1"]
```

### Key Designs

**1. Bridging Flow Matching and Gradient Flow: recasting ODE sampling as potential minimization to unlock adaptive optimizer principles**

To port adaptive step-size rules like RMSProp into Flow Matching in a principled way, one must identify what loss gradient the learned vector field represents. Proposition 1 proves that for $t \in [0, 1)$, straight-path Flow Matching $\frac{dX_t}{dt} = X_1 - X_0$ and the following Euclidean gradient flow share the exact same linear interpolation solution $X_t = tX_1 + (1 - t)X_0$ if and only if they share the same initial condition $X_0$:

$$\frac{dX_t}{dt} = -\nabla_{X_t} \frac{\|X_1 - X_t\|_2^2}{2 - 2t} = \frac{X_1 - X_t}{1 - t}$$

Defining the quadratic potential $\mathcal{G}(x) := \frac{1}{2}\|X_1 - x\|_2^2$ rewrites this ODE as $(1 - t)\frac{dX_t}{dt} = -\nabla_{X_t}\mathcal{G}(X_t)$. Since a trained Flow Matching network $u(X_t, t; \theta)$ approximates $\frac{dX_t}{dt}$, it directly yields $-\nabla_{X_t}\mathcal{G}(X_t) \approx (1 - t)\cdot u(X_t, t; \theta)$. This $(1 - t)$ scaling explains how to treat rescaled velocity evaluations as trajectory gradients and directly underpins the moving-average curvature estimator in CAT-OV.

**2. Time-Derivative Curvature Step-Size (CAT-OT): lightweight local curvature estimation via backward finite differences**

The local truncation error of an Euler step is bounded proportionally to $(\Delta t_k)^2 \|\ddot{X}_t\|$, meaning stronger temporal curvature amplifies discretization error for a given step size. Because an ideal straight flow has a constant vector field, any temporal change in $u(x_t, t; \theta)$ directly signals curvature. CAT-OT approximates $\frac{d}{dt}u(x_t, t; \theta)$ using a backward finite difference between the current and previous velocity evaluations and sets the step size inversely proportional to its Euclidean norm:

$$a_k = \frac{u(x_{t_k}, t_k; \theta) - u(x_{t_{k-1}}, t_{k-1}; \theta)}{t_k - t_{k-1}}, \quad \Delta t_k = \frac{\lambda}{\|a_k\|_2}$$

Large velocity shifts shrink $\Delta t_k$ to keep local integration accurate, while flat segments expand $\Delta t_k$ to save steps. Because CAT-OT only caches the immediately preceding velocity and step size, it incurs just $5d + 1$ extra FLOPs per step (where $d$ is the latent dimension) and zero additional NFEs. Under standard Lipschitz and curvature lower-bound conditions ($M_k \le m_k^2$), Appendix E establishes a uniform $O(\lambda^2)$ local truncation error bound ($\frac{\lambda^2}{2}$).

**3. Historical Gradient-Variance Step-Size (CAT-OV): capturing full-trajectory curvature via discounted moving variance**

Because CAT-OT inspects only two consecutive steps, it can be sensitive to local velocity noise and guidance-scale shifts. Inspired by Centered RMSProp and the gradient-flow approximation $(1 - t_k)u(x_{t_k}, t_k; \theta)$, CAT-OV tracks exponential moving averages of both the first and second moments of the approximate gradient with decay $\beta$ (fixed to $0.3$ to emphasize recent steps):

$$v_k = \beta v_{k-1} + (1 - \beta)\big((1 - t_k) u(x_{t_k}, t_k; \theta)\big)^2, \quad g_k = \beta g_{k-1} + (1 - \beta)(1 - t_k) u(x_{t_k}, t_k; \theta)$$

$$\Delta t_k = \frac{\lambda}{\sqrt{\|v_k - g_k^2\|_2}}$$

All squaring is entrywise, and at $t = 0$ the step size is scaled by $\sqrt{1 - \beta}$ so the initial step equals $\lambda / \sqrt{\beta}$. Since the exponentially decaying weights form a convex combination over visited states, $v_k - g_k^2$ equals the variance of the approximate gradient along the integration path. Higher historical variance indicates stronger trajectory bending and shrinks $\Delta t_k$, whereas consistent velocities allow larger jumps. CAT-OV adds only $8d + 2$ FLOPs per step (~1–2 ms on an A100 vs. ~650–680 ms per NFE) and shares the same constant-order $O(\lambda^2)$ local truncation error bound.

### Loss & Training
Both CAT-OT and CAT-OV are completely training-free inference algorithms applicable to any pretrained Flow Matching model. The sole budget control is the scalar $\lambda$ (larger $\lambda$ yields larger step sizes and fewer total steps; empirically $\lambda \in [1.5, 2]$ consistently hits peak or near-saturation quality around 15 steps for FLUX models and 17 steps for SD-3.5-large). Across all models, CAT-OV fixes $\beta = 0.3$ and $\Delta_{\min} = 0.01$.

## Key Experimental Results

### Main Results
Evaluated on four pretrained text-to-image Flow Matching models (FLUX-1-dev, FLUX-1-Krea-dev, FLUX-1-Schnell, SD-3.5-large) over 1,000 deduplicated real-world prompts from DiffDB (CLIP similarity $\le 0.75$), CAT-OV is compared against Diffusers' default `dynamic_shifting` (Dynamic) schedule on prompt alignment (CLIP $\times 100$), aesthetic quality (AES $\times 10$), and human preference (HPSv3 $\times 10$):

| Model | Steps | CAT-OV CLIP | Dynamic CLIP | CAT-OV AES | Dynamic AES | CAT-OV HPSv3 | Dynamic HPSv3 |
|-------|-------|-------------|--------------|------------|-------------|--------------|---------------|
| FLUX-1-dev | 8 | **28.50** | 28.18 | **61.90** | 60.45 | **97.16** | 92.28 |
| FLUX-1-dev | 14 | **28.54** | 28.30 | **62.71** | 61.76 | **104.70** | 100.78 |
| FLUX-1-dev | 20 | **28.50** | 28.46 | **62.37** | 61.87 | **105.99** | 104.48 |
| SD-3.5-large | 10 | **29.30** | 28.70 | **56.26** | 53.97 | **88.47** | 75.97 |
| SD-3.5-large | 15 | **29.72** | 29.49 | **57.38** | 55.99 | **96.26** | 88.95 |
| SD-3.5-large | 20 | **29.87** | 29.66 | **57.65** | 57.09 | **98.01** | 94.47 |
| FLUX-1-Krea | 10 | 28.65 | **28.86** | 59.58 | **59.83** | **96.52** | 94.92 |
| FLUX-1-Krea | 15 | 28.62 | **28.72** | 60.34 | **60.53** | **99.27** | 98.72 |
| FLUX-1-Schnell | 2 | **29.65** | 29.60 | 60.99 | **61.49** | **97.92** | 97.77 |
| FLUX-1-Schnell | 4 | **29.45** | 29.36 | **60.62** | 60.39 | **97.06** | 96.72 |

Across all 36 metric-step pairs, CAT-OV outperforms Dynamic in 83.33% (30/36) of cases, with 46.67% achieving statistically significant gains (non-overlapping 95% confidence intervals). In terms of efficiency, 14-step CAT-OV surpasses 20-step Dynamic on FLUX-1-dev (HPSv3 104.70 vs. 104.48), and 15-step CAT-OV beats 20-step Dynamic on SD-3.5-large (HPSv3 96.26 vs. 94.47). To reach quality saturation, CAT-OV saves 10 NFEs (~6.7 s) on FLUX-1-dev, 8 NFEs (~5.2 s) on SD-3.5-large, and 6 NFEs (~3.4 s) on FLUX-1-Krea—up to a 40% reduction in generation steps.

### Ablation Study
Below are multi-seed comparisons across 100 prompts $\times$ 6 random seeds (Table 3, HPSv3 $\times 10$) and sensitivity to the moving-average decay $\beta$ for CAT-OV (Table 5, unscaled HPSv3):

| Config / Comparison | FLUX-1-dev (10 / 15 / 20 steps) | SD-3.5-large (10 / 15 / 20 steps) | FLUX-1-Krea (10 / 15 / 20 steps) | Note |
|---------------------|---------------------------------|-----------------------------------|----------------------------------|------|
| **CAT-OV** ($\beta=0.3$) | **101.29** / **103.94** / **105.24** | **89.71** / **98.77** / **100.67** | **96.76** / **99.91** / **100.56** | beats both baselines in 24/30 (80.0%) settings |
| **CAT-OT** | 97.62 / 103.41 / 104.87 | 87.24 / 94.48 / 97.74 | 89.88 / 95.45 / 97.57 | beats both baselines in 16/30 (53.3%) settings |
| Dynamic (Diffusers) | 94.32 / 100.82 / 103.79 | 78.75 / 92.44 / 97.64 | 93.95 / 98.31 / 99.93 | resolution-based heuristic schedule |
| Fixed (Uniform Euler) | 93.52 / 100.59 / 103.33 | 76.09 / 90.07 / 98.59 | 92.92 / 97.89 / 99.41 | uniform step-size baseline |

| CAT-OV $\beta$ Sensitivity (SD-3.5-large) | 12 steps (AES / HPSv3) | 16 steps (AES / HPSv3) | 20 steps (AES / HPSv3) | Note |
|-------------------------------------------|------------------------|------------------------|------------------------|------|
| $\beta = 0.1$ | 5.77 / **9.53** | 5.83 / 9.90 | 5.85 / 10.02 | slightly stronger at 12-step HPSv3 |
| $\beta = 0.3$ (default) | **5.83** / 9.44 | **5.90** / 9.99 | **5.90** / **10.17** | most balanced overall |
| $\beta = 0.5$ | **5.83** / 9.34 | 5.88 / **10.00** | 5.89 / 10.13 | robust across $\beta \in [0.1, 0.5]$ |

### Key Findings
- **Historical variance (CAT-OV) consistently beats two-step finite differences (CAT-OT)**: Across 30 multi-seed settings, CAT-OV beats both baselines in 80.0% of cases versus 53.3% for CAT-OT. CAT-OT is also more sensitive to classifier-free guidance (CFG) scales—outperforming baselines mainly at higher CFG (6–7)—whereas CAT-OV leads across CFG 3–7.
- **Largest gains occur at low step counts and track empirical velocity variance**: Appendix J shows that empirical vector field variance increases monotonically as total steps decrease, explaining why curvature adaptation yields its biggest quality jump at 8–15 steps. FLUX-1-Krea exhibits the lowest vector field variance and correspondingly the smallest efficiency gain, corroborating the geometric mechanism.
- **Negligible overhead and broad empirical robustness**: Per-step overhead on an A100 is only ~1–2 ms (<0.3% of a ~0.65–0.68 s NFE). On unconditional generation (FID over 1,000 seeds), CAT-OV achieves better FID across all models and step counts (e.g., SD-3.5 at 12 steps: 67.65 vs. Dynamic 79.75), and it also outperforms concurrent step-skipping FastFlow and multi-NFE adaptive Heun2 at comparable NFE budgets.

## Highlights & Insights
- **Clean theoretical bridge from Flow Matching to gradient flow**: Proposition 1 establishes with a short separation-of-variables proof that straight-path Flow Matching shares solutions with a Euclidean gradient flow, identifying $(1 - t)u(x_t, t; \theta)$ as an approximate negative potential gradient. This framing opens a systematic path to importing adaptive optimization algorithms into ODE sampling.
- **Zero-extra-NFE curvature adaptation**: Unlike classical adaptive ODE solvers that probe candidate step sizes with multiple network evaluations per step, CAT-OV extracts curvature solely from the moving variance of already-computed velocities, suppressing low-step visual artifacts at virtually zero latency cost.
- **Direct transferability to other Flow Matching modalities**: Because CAT-OV relies only on the predicted velocity tensor and timestamp, it can be dropped directly into Flow Matching pipelines for audio, video, 3D, or visuomotor policies; the authors also highlight training time-invariant gradient flow models directly on $(1 - t)u(x_t, t; \theta)$ as a promising future direction.

## Limitations & Future Work
- **Bounded by pretrained velocity accuracy and first-order curvature proxies**: Performance remains limited by the pretrained vector field—especially near $t < 0.05$, where non-distilled models still require 2–3 fixed warm-up steps—and by lightweight curvature approximations. Post-training or more exact curvature estimators (e.g., auto-differentiation, at higher compute cost) are left for future work.
- **Non-deterministic per-sample step counts complicate batched inference**: Because $\lambda$ controls the average step budget rather than an exact fixed step count, different prompts in a batch can reach $t = 1$ at different iterations, creating synchronization overhead that the paper does not analyze.
- **Evaluation scoped to image generation**: Although the formulation is modality-agnostic, experiments only cover four text-to-image models and unconditional image FID, leaving generalization of warm-up steps and $\lambda$ on video, audio, or robotics Flow Matching untested.

## Related Work & Insights
- **vs Dynamic Shifting (Esser et al., 2024)**: Diffusers' default schedule assigns a fixed, resolution-dependent monotonic time grid that ignores per-sample trajectory curvature; CAT-Flow adapts step sizes dynamically per trajectory, cutting artifacts and saving 6–10 NFEs.
- **vs Classical Adaptive ODE Solvers (Dopri5 / Adaptive Heun, Jolicoeur-Martineau et al., 2021)**: Classical solvers reject/retry candidate step sizes using multiple NFEs per step; CAT-Flow strictly maintains 1 NFE per step by reusing velocity history, delivering far better quality per NFE on large models.
- **vs Learned Schedulers & Step-Skipping (Chen et al., 2024; FastFlow, Bajpai et al., 2026)**: Learned schedules incur extra training and risk domain overfitting, while FastFlow selects jumps only from a discrete preset menu via bandits; CAT-Flow is training-free and adapts step sizes continuously.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Establishing a formal equivalence between straight-path Flow Matching and Euclidean gradient flow to derive zero-extra-NFE curvature-adaptive step sizes is clean and conceptually illuminating.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across four distinct text-to-image backbones, 1,000 real prompts, multi-seed runs, CFG/$\beta$ sweeps, unconditional FID, and diverse baselines, though batched inference and non-image modalities are absent.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, intuitive derivation, and informative error-bound and variance analyses in the appendices, with minor typos in Eq. (6)–(7) signs and Table 9 ("CAT-OX").
- Value: ⭐⭐⭐⭐⭐ A nearly zero-overhead, training-free drop-in solver that cuts FLUX and SD-3.5 sampling steps by up to 40% has immediate practical impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)
- [\[ICLR 2027\] Improved Training of Strong Stochastic Flow Maps](improved_training_of_strong_stochastic_flow_maps.md)
- [\[NeurIPS 2026\] Preconditioned Flow Matching](../../NeurIPS2026/image_generation/preconditioned_flow_matching.md)
- [\[CVPR 2026\] Stepwise-Flow-GRPO: Assigning Stepwise Credit to Denoising Steps in Flow-Matching Models](../../CVPR2026/image_generation/stepwise_credit_assignment_for_grpo_on_flow-matching_models.md)
- [\[ICLR 2026\] Delay Flow Matching](../../ICLR2026/image_generation/delay_flow_matching.md)

</div>

<!-- RELATED:END -->
