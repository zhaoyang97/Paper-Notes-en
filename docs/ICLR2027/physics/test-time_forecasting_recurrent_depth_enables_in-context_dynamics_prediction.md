---
title: >-
  [Paper Note] Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction
description: >-
  [ICLR 2027][Physics & Scientific Computing][Test-Time Forecasting] Establishes an equivalence between looped linear attention and DMD/EDMD and introduces the Test-Time Forecasting (TTF) framework that turns latent gradient descent into recurrent depth for parameter-efficient OOD ODE and PDE rollout generalization.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Test-Time Forecasting
  - Recurrent Depth
  - In-Context Learning
  - Dynamical Systems
  - Koopman Operator
date: 2026-12-19
content_hash: 8a0ca740ffb8876f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/) for clean math rendering, diagrams, and cross-venue search.

# Test-Time Forecasting: Recurrent Depth Enables In-Context Dynamics Prediction

**Conference**: ICLR 2027  
**arXiv**: [2610.19552](https://arxiv.org/abs/2610.19552)  
**OpenReview**: [https://openreview.net/forum?id=y9TdCNCSPF](https://openreview.net/forum?id=y9TdCNCSPF)  
**Area**: Physics & Scientific Computing  
**Keywords**: Test-Time Forecasting, Recurrent Depth, In-Context Learning, Dynamical Systems, Koopman Operator  
**Web**: [https://en.papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/](https://en.papernotes.org/ICLR2027/physics/test-time_forecasting_recurrent_depth_enables_in-context_dynamics_prediction/)  

## TL;DR
This paper proves a theoretical equivalence between looped linear attention and (extended) dynamic mode decomposition (DMD/EDMD), generalizing it into the Test-Time Forecasting (TTF) framework that embeds latent-space one-step regression via gradient descent as recurrent depth so lightweight ODE/PDE models generalize to unseen, harder system parameters during autoregressive rollout.

## Background & Motivation
Data-driven forecasting of dynamical systems underpins weather prediction, physical simulation, physiology, and economics. Foundation models pretrained on heterogeneous mixtures of dynamical systems can now forecast unseen partial differential equations (PDEs), ordinary differential equations (ODEs), and time series directly at inference time, a capability typically attributed to in-context learning (ICL). Unlike discrete language modeling, where mechanistic interpretability has begun to explain how ICL operates, the mechanisms behind continuous-valued in-context forecasting remain poorly understood.

A practical tension lies in scale versus mechanism: existing dynamics foundation models typically use 10M-100M parameters, yet prior work across language, vision, DNA, and time series shows severe parameter redundancy where half of the weights can often be pruned without major loss. Meanwhile, standard neural operator benchmarks usually hold PDE parameters fixed and only vary unseen initial conditions, leaving open whether compact models can adapt at test time to out-of-distribution (OOD) system parameters with stronger advection or chaos. This motivates the central question: can in-context forecasting emerge without massive parameter counts by trading parameters for weight-tied recurrent depth?

Starting from linear dynamical systems (LDS), the authors show that solving the dynamic mode decomposition (DMD) least-squares objective with gradient descent in prediction space is mathematically equivalent to iterating a single linear attention layer with input injection and short convolutions. **Core idea: formulate Test-Time Forecasting (TTF) by embedding gradient-descent iterations of a latent-space one-step forecasting objective into recurrent depth—either implicitly in prediction space or explicitly in parameter space—so lightweight models perform adaptive in-context system identification and rollout at test time.**

## Method

### Overall Architecture
TTF considers a parametric one-step forecaster $\mathcal{F}_{\bm{\theta}}(\bm{x}_t)\approx\bm{x}_{t+1}$ evaluated on a context trajectory $\bm{X}=[\bm{x}_1,\dots,\bm{x}_T]^\top$. A pretrained slow-weight encoder $\phi$ lifts the context into latent trajectory $\bm{\Phi}$, where $L$ recurrent iterations implicitly or explicitly minimize the in-context one-step forecasting objective; a slow-weight decoder $\chi$ then projects the updated state back to ambient space for next-step prediction and sliding-window autoregressive rollout. The framework bifurcates into prediction-space recurrence (implicit TTF, iTTF) and parameter-space recurrence (explicit TTF, eTTF), trained end to end with randomized loop depth and truncated backpropagation through time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Context Trajectory X"] --> B["Slow-Weight Encoder ϕ<br/>Lift to Latent Trajectory Φ"]
    B -->|Prediction-space recurrence| C["Implicit TTF (iTTF)<br/>Short Conv + Looped Linear Attention (L steps)"]
    B -->|Parameter-space recurrence| D["Explicit TTF (eTTF)<br/>Fast-Weight Inner Optimization (L steps)"]
    C --> E["Slow-Weight Decoder χ<br/>Next-Step Prediction & Autoregressive Rollout"]
    D --> E
    E -->|Randomized depth & TBPTT| F["Stochastic-Depth Training & Risk Decomposition"]
```

### Key Designs

**1. Implicit TTF (iTTF): Exact DMD/EDMD Gradient Descent via Short Convolutions and Looped Linear Attention**

Architectural choices in modern sequence forecasters—such as input injection, depthwise short convolutions, re-weighted residuals, and attention gating—are largely empirical in continuous dynamics settings. Lifting an affine LDS $\dot{\bm{x}}=\bm{A}\bm{x}+\bm{b}$ to a $(d+1)$-dimensional homogeneous system, the paper shows that full-batch gradient descent on the DMD objective $\min_{\bm{M}}\frac{1}{2}\|\bm{X}_-\bm{M}^\top-\bm{X}_+\|_F^2$, projected into prediction space via $\bm{Z}_\ell=\bm{X}\bm{M}_\ell^\top$, reduces exactly to a looped linear attention layer. Adding a nonlinear encoder $\phi$ extends this directly to Extended DMD (EDMD):

$$\bm{Z}_{\ell+1}=\bm{Z}_\ell+\eta\,\texttt{LA}\bigl(\bm{\Phi},\,\bm{s}_-\star\bm{\Phi},\,\bm{\omega}\star[\bm{Z}_\ell\,|\,\bm{\Phi}]\bigr)$$

Here $\texttt{LA}(\bm{Q},\bm{K},\bm{V})=(\bm{Q}\bm{K}^\top)\bm{V}$ is linear attention, and $\bm{s}_-$, $\bm{\omega}$ are 2-tap cross-correlation filters along time that respectively extract backward-shifted keys $\bm{\Phi}_-$ and compute the prediction residual $\bm{\Phi}_+-\bm{S}_-\bm{Z}_\ell$ from the concatenated input-injected state $[\bm{Z}_\ell\,|\,\bm{\Phi}]$. Beyond explaining why concatenation input injection and short convolutions stabilize looped linear attention, the iTTF lens recovers several transformer primitives: Tikhonov regularization yields the sharpness-controlled residual $\frac{L-1}{L}\bm{Z}_\ell+\frac{1}{L}\texttt{Block}(\bm{Z}_\ell)$; adding a scalar potential solved via gradient splitting yields a weight-tied FFN or GLU block; and applying a nonlinear activation $\sigma(\bm{\Phi}\bm{A})$ to the inner forecaster yields value- and output-gated attention to first order in $\eta$.

**2. Explicit TTF (eTTF): Fast-Weight Inner-Loop Optimization for Arbitrary Nonlinear Propagators**

Expressive nonlinear propagators such as Fourier Neural Operators (FNOs) rarely admit closed-form prediction-space recurrences. eTTF instead treats the inner forecaster parameters $\bm{\theta}$ as fast weights adapted online during inference, while keeping the encoder $\phi$, decoder $\chi$, and initial fast weights $\bm{\theta}_0$ as slow weights $\bm{\Theta}$ learned only in the outer loop. Given the latent context trajectory $\bm{\Phi}$, each recurrent step directly updates the fast weights using the entire context window as a full batch:

$$\bm{\theta}_{\ell+1}=\bm{\theta}_\ell-\eta\nabla\mathcal{L}(\bm{\theta}_\ell;\bm{\Phi})$$

In practice, AdamW serves as the inner optimizer because it substantially outperforms plain GD, while linear EDMD eTTF can use exact `torch.lstsq` as an upper-bound solver. The resulting Markovian state-space forecaster $\chi\circ\mathcal{F}_{\bm{\theta}_L}\circ\phi$ adapts its propagator to unseen system parameters before rolling out. Because fast-weight gradients reduce across the batch axis, each eTTF batch must contain windows from a single dynamical system, giving batch size $B$ a clear interpretation as the number of in-context trajectories available from that system at test time.

**3. Stochastic-Depth Training & Risk Decomposition: Adaptive Test-Time Compute and Generalization Bounds**

Training at a fixed depth rarely equips a model to scale monotonically with extra loops at test time. Following looped language models, TTF samples the loop count during pretraining from a log-normal Poisson distribution $L\sim\text{Poisson}(e^r)+1$ with $r\sim\mathcal{N}(\log\bar{r}-\frac{1}{2}\sigma^2,\sigma)$, and applies truncated backpropagation through time (TBPTT) over only the final $\tau$ loops. For eTTF, bounding TBPTT to $\tau$ steps keeps the second-order Hessian-vector product (HVP) cost tractable.

Theoretically, Proposition 3.1 bounds the one-step population risk $\mathcal{R}=\mathbb{E}[\|\bm{x}_{T+1}-\chi\circ\mathcal{F}_{\bm{\theta}_L}\circ\phi(\bm{x}_T)\|_2^2]$ for an $L_\chi$-Lipschitz decoder by three interpretable terms: **Embedding Risk** (autoencoding error of $\chi\circ\phi$), **Latent Model Risk** (approximation error of the optimal in-context regressor $\bm{\theta}^*$ in latent space), and **Test-Time Regression Risk** (optimization gap between $\bm{\theta}_L$ and $\bm{\theta}^*$ after $L$ iterations). This bound directly motivates adding forward/backward latent reconstruction penalties to suppress Embedding Risk, and under a Koopman-invariant subspace with an invertible encoder, the authors prove $\lim_{L\to\infty}\mathcal{R}=0$ for the EDMD baseline.

### Loss & Training
- **Outer & Inner Objectives**: Slow weights are trained via $\min_{\bm{\Theta}}\mathbb{E}_{L\sim\mu,\bm{X}\sim\mathcal{D}}[\mathcal{J}(\bm{\Theta};\bm{\theta}_L,\bm{X})]$ using one-step MSE for both inner and outer loops; tasks such as Duffing and KS add forward/backward latent reconstruction penalties ($10^{-3}$ to $10^{-2}$) to enforce dynamical consistency.
- **Optimizers & Schedules**: Outer loops use preconditioned optimizers (SOAP or PSGD-Kron) with a Warmup-Stable-Decay (WSD) schedule and gradient clipping for 30K-50K steps; eTTF inner loops use AdamW (with optional inference-time early stopping when relative inner loss improvement drops below $10^{-5}$, as in Duffing MLP eTTF).
- **Inference Protocol**: Except for Advection-Diffusion (where fast weights adapt once on the first step and are reused across the 128-step rollout), models refit for $L$ loops at each sliding-window step to evaluate test-time loop scaling.

## Key Experimental Results

### Main Results
The paper evaluates two ODE families (8D affine LDS, 4D forced Duffing oscillator) and three 1D periodic PDEs (Advection-Diffusion, Korteweg-De Vries, Kuramoto-Sivashinsky at spatial resolution $N=256$). For each system, ~200 instances are generated along a difficulty parameter and split into easier ID systems (evaluated on one-step prediction) and harder unseen OOD systems (evaluated on long rollouts with both unseen system parameters and unseen initial conditions). Note: the paper reports main quantitative comparisons via scaling plots (Figs. 2-6, 14) rather than summary tables; the table below synthesizes task setups, parameter counts, and headline findings directly from the text and appendices.

| Task (Type) | OOD Split & Rollout Horizon | TTF Model (Params) | Baselines (Params) | Headline Result (Paper Figures) |
|---|---|---|---|---|
| Affine LDS (ODE, $d=8$) | 53/213 held-out unseen systems; 128-step rollout | 1-layer short-conv linear attention iTTF (620 params) | Same architecture across $L\in\{2^1,\dots,2^7\}$ | Linear scaling of spectral error $\varepsilon_{\mathrm{spec}}(k)$ with loops; eigenvalues converge near the unit circle and learned conv filters match theory (Figs. 2, 9) |
| Forced Duffing (ODE, 4D) | 50 most strongly forced systems $\gamma\in[0.376,0.450]$; 256-step rollout | EDMD iTTF / EDMD eTTF / MLP eTTF | Ambient-space DMD (test-time regression) | EDMD iTTF improves monotonically with loops ($L=1$ locks onto one basin vs. $L=32$ covering the chaotic attractor); exact-solve EDMD eTTF achieves the best performance (Figs. 3, 14) |
| Advection-Diffusion (PDE) | Upper half of $Pe=c/\nu\in[10^3,10^8]$ (10x in $c$, 32x in $\nu$); 128-step rollout | Minimal 1-layer 7-mode FNO eTTF (17 params) | Random / identity / pretrained initializations | 17-parameter model performs in-context system identification with inferred $Pe$ converging to OOD ground truth; identity and pretrained init reach near-fp32 precision (Fig. 4) |
| Korteweg-De Vries (PDE) | 80 least dispersive systems $\beta\in[0.150,0.319]$; 32-step rollout | 1-block FNO eTTF (38K params, context 8) | Parameter-matched 1-block FNO (38K), depth-matched 16-block FNO (545K), linear-enc/dec regression, Persistence | FNO eTTF outperforms both 38K and 545K fixed-depth FNOs on OOD median nRMSE and spectral nRMSE, improving early soliton error and energy ratio with loops (Fig. 5) |
| Kuramoto-Sivashinsky (PDE) | 50 largest domains $L_x\in[65.2,80]$; 64-step rollout | 2-block FNO eTTF (82,130 params, context 64) | Parameter-matched 2-block FNO (82K), depth-matched 16-block FNO (613K), linear-enc/dec regression, Persistence | Strong loop scaling and tight IQRs beating the 613K fixed-depth FNO; excessive loops $L$ tend to over-energize high wavenumbers (Fig. 6) |

### Ablation Study
Four targeted ablations isolate the roles of nonlinear latent lifting, fast-weight initialization, inner-model inductive bias, and test-time batch size:

| Config / Ablation | Task | Note |
|---|---|---|
| w/o Nonlinear Encoder & Decoder (Test-Time Regression baseline) | Duffing, KdV, KS | On Duffing MLP eTTF, nonlinear encoder/decoder cuts spectral Hellinger error nearly 4x at matched nRMSE; on KdV/KS it similarly confirms latent lifting drives generalization |
| Fast-weight init: Identity / Pretrained vs. Random | Advection-Diffusion (17-param FNO eTTF) | Identity and pretrained initializations scale super-linearly to near-fp32 precision, whereas random initialization fails even with retuned inner LR and weight decay (Fig. 4B) |
| Inner model & solver: EDMD eTTF vs. EDMD iTTF vs. MLP eTTF | Duffing (256-step rollout) | Exact least-squares EDMD eTTF sets the ceiling, followed by EDMD iTTF, then MLP eTTF—reflecting inductive-bias mismatch and inner-optimizer sensitivity for MLPs (Figs. 3, 14) |
| Test-time same-system trajectories (Batch size $B\in[1,16]$) vs. loops $L$ | KS (FNO eTTF, 16-trajectory OOD subset) | Larger $B$ supplies more in-context trajectory samples from the target system and synergizes with more inner loops $L$ to reduce nRMSE and spectral nRMSE (Fig. 7) |

### Key Findings
- **Recurrent depth performs physical system identification**: On Advection-Diffusion, decoding $c$ and $\nu$ directly from the adapted FNO spectral weights shows the inferred Péclet number converging to the true OOD value as $L$ increases, giving direct mechanistic evidence of in-context dynamics learning.
- **Extreme parameter efficiency under OOD shifts**: Lightweight FNO eTTF models (38K on KdV, 82K on KS) beat 16-block fixed-depth FNOs with 7x-14x more parameters (545K and 613K) when both equation parameters and initial conditions are unseen.
- **High-wavenumber over-energizing at large loop counts**: On turbulent KS ($L_x=80$), cumulative energy-ratio analysis $R_t(k)$ reveals that too many inner iterations over-energize high wavenumbers, motivating adaptive early stopping or spectral regularization.
- **Practical trade-off between iTTF and eTTF**: eTTF accommodates arbitrary differentiable neural operators but requires HVPs, disables `torch.compile`, and depends on batch composition; iTTF avoids second-order gradients, supports compilation, and is batch-size invariant whenever a closed-form recurrence exists.

## Highlights & Insights
- **Unifying Koopman/DMD theory with looped transformer design**: Casting EDMD gradient descent as concatenated input injection plus 2-tap short convolutions before linear attention—and deriving sharpness-controlled residuals, weight-tied FFN/GLU blocks, and gated attention from modified objectives—turns empirical transformer tricks into principled optimization updates.
- **The 17-parameter system-identification probe**: Exploiting Fourier diagonalization of Advection-Diffusion to extract physical parameters directly from fast weights provides an unusually clean diagnostic for verifying genuine in-context learning rather than context parroting.
- **Transferable recipe for adaptive test-time scientific surrogates**: Training on one-step prediction with stochastic loop depth, TBPTT, and latent reconstruction losses transfers naturally to other continuous spatiotemporal domains such as fluid dynamics, weather, or molecular simulation where test-time stiffness varies across regimes.

## Limitations & Future Work
- **Higher training and inference overhead than fixed-depth models**: Looped training schedules are costlier overall; eTTF requires second-order Hessian-vector products, cannot use `torch.compile`, incurs extra memory for AdamW moment buffers, and becomes prohibitively expensive for multi-layer convolutional inner forecasters.
- **Batch-size dependence in eTTF**: Grouping windows from a single dynamical system per batch is required so inner gradients do not mix distinct dynamics; enforcing per-sample invariance via `vmap` scales memory and compute by $B\times M$.
- **Scope of benchmarks and reporting**: Experiments are limited to low-dimensional ODEs and 1D periodic PDEs ($N=256$), without 2D/3D irregular geometries or real-world multivariate time series; moreover, the paper reports metrics exclusively in figures without tabular numeric summaries.
- **Future directions**: Deriving closed-form iTTF update rules for spatially extended PDEs to eliminate HVP overhead, and developing adaptive early-exit or step-dependent loop schedules to prevent high-wavenumber blowup in chaotic rollouts.

## Related Work & Insights
- **vs Looped Transformers for Language (e.g., Geiping et al., 2025)**: Prior work uses prelude-recurrent-coda blocks and stochastic-depth training for discrete reasoning; TTF maps this directly to encoder-recurrence-decoder dynamics forecasting and grounds the recurrent block in EDMD optimization.
- **vs Test-Time Training (TTT, e.g., Sun et al., 2025; Wang et al., 2026)**: TTT typically applies test-time gradient descent sequentially along the token/time axis for causal sequence modeling, whereas TTF applies full-batch gradient descent over the context along network depth, matching non-causal encoder-style scientific forecasters.
- **vs Deep Learning EDMD / Koopa (e.g., Lusch et al., 2018; Liu et al., 2023)**: Classical deep EDMD learns observables for a single system with linear dynamics, and Koopa corresponds to a linear least-squares eTTF; TTF generalizes this to cross-system pretraining, nonlinear neural-operator inner models, and both implicit and explicit recurrences.
- **vs Recurrent-FNO (Abdul Majid et al., 2026)**: Recurrent-FNO also uses weight-tied FNO blocks for test-time accuracy-cost control, but evaluates unseen initial conditions under fixed PDE parameters rather than joint OOD extrapolation over harder system parameters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies DMD/EDMD, looped transformer primitives, and fast-weight test-time optimization into a clean, theoretically grounded framework.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two ODEs and three PDEs with strict OOD parameter splits and targeted ablations, though limited to 1D/low-D synthetic systems and lacking numeric summary tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Progresses smoothly from linear toy theory to nonlinear PDEs and generalization bounds, backed by thorough appendix derivations.
- Value: ⭐⭐⭐⭐☆ Offers a strong blueprint for parameter-efficient, adaptive-compute foundation models in scientific machine learning and dynamics forecasting.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Test-Time Accuracy-Cost Control in Neural Simulators via Recurrent-Depth](../../ICLR2026/physics/test-time_accuracy-cost_control_in_neural_simulators_via_recurrent-depth.md)
- [\[ICLR 2027\] Walking the Score Manifold: Continuous-time Generative Dynamics on Learned Data Manifolds](walking_the_score_manifold_continuous-time_generative_dynamics_on_learned_data_m.md)
- [\[ICLR 2027\] Generative Forecasting from Coarse Observations: Does Cascading Help?](generative_forecasting_from_coarse_observations_does_cascading_help.md)
- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems](identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems.md)

</div>

<!-- RELATED:END -->
