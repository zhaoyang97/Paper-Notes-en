---
title: >-
  [Paper Note] Improved Training of Strong Stochastic Flow Maps
description: >-
  [ICLR 2027][Image Generation][Strong Stochastic Flow Maps] iSSFM combines shifted Legendre Brownian representations, a Wong-Zakai derivative-based iMF objective, and an exponentially lifted fine-tuning parameterization to achieve a roughly 3x FDDINOv2 reduction over SSFM at 4 NFE on ImageNet-256.
tags:
  - ICLR 2027
  - Image Generation
  - Strong Stochastic Flow Maps
  - Flow Matching
  - Wong-Zakai Objective
  - Few-Step Sampling
date: 2026-12-19
content_hash: d7cb824984f95843
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/) for clean math rendering, diagrams, and cross-venue search.

# Improved Training of Strong Stochastic Flow Maps

**Conference**: ICLR 2027  
**arXiv**: [2610.29605](https://arxiv.org/abs/2610.29605)  
**OpenReview**: [https://openreview.net/forum?id=e972ELXH6t](https://openreview.net/forum?id=e972ELXH6t)  
**Code**: [https://github.com/zblasingame/improved-strong-stochastic-flow-maps](https://github.com/zblasingame/improved-strong-stochastic-flow-maps)  
**Area**: Image Generation  
**Keywords**: strong stochastic flow maps, flow matching, shifted Legendre polynomials, Wong-Zakai objective, exponential integrators, few-step sampling  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/](https://en.papernotes.org/ICLR2027/image_generation/improved_training_of_strong_stochastic_flow_maps/)  

## TL;DR
This paper introduces Improved Strong Stochastic Flow Maps (iSSFM), pairing a shifted Legendre polynomial representation of Brownian paths with a Wong-Zakai derivative-based Eulerian objective (iMF) and an exponentially lifted fine-tuning parameterization to distill pretrained flow models into strong stochastic flow maps, reducing ImageNet-256 $\text{FD}_{\text{DINOv2}}$ by roughly 3x over SSFM at 4 NFE (475.1 to 143.0).

## Background & Motivation
Diffusion models and flow matching frame generative modeling as integrating neural ODEs or SDEs, yet standard numerical solvers often require tens to hundreds of neural function evaluations (NFE). Deterministic flow maps such as Consistency Models, MeanFlow, and Decoupled MeanFlow amortize ODE integration into training to enable high-quality few-step sampling, where the strongest objectives rely on time derivatives of the flow map (Eulerian or iMF losses). However, applications that depend on genuine stochastic trajectories—including pathwise guidance, Feynman-Kac correctors (FKC), and Boltzmann sampling—cannot rely solely on deterministic or weak stochastic flow maps that only match marginal or conditional laws; they require strong solutions (Itô maps) that remain pathwise consistent for a shared Brownian realization.

Scaling strong stochastic flow maps such as SSFM and Itô maps faces three obstacles. First, Brownian motion is infinite-dimensional and nowhere differentiable, preventing direct application of derivative-based Eulerian losses and forcing SSFM back to the weaker semigroup loss; even when avoiding path differentiation via the Doss-Sussmann transform, naive Eulerian losses fail to constrain higher-order path coefficients. Second, finite-dimensional path encodings differ sharply in local accuracy and interval composition: global Karhunen-Loève (KL) expansions lack closed-form local Chen composition laws and fail to match the exact endpoint $W_t$ under truncation. Third, fine-tuning a large pretrained flow matching model (such as DMF-XL/2+) into a strong stochastic flow map is hindered by the extra linear term in the equivalent SDE drift $2u_t(x) - \frac{\dot\alpha_t}{\alpha_t}x$, which induces stiffness, diverges as $t \to 0$, and breaks exact boundary alignment on the diagonal $s=t$.

To resolve these bottlenecks, the authors formulate three design principles: use a smooth higher-order Brownian basis with closed-form composition laws, train with a derivative-based objective that forces the network to use the full path representation, and choose a parameterization whose diagonal drift matches the pretrained flow model. **Core idea: approximate the rough Brownian path with shifted Legendre polynomials to convert the SDE into a pathwise-convergent Wong-Zakai random ODE that unlocks Eulerian/iMF derivative losses, and combine this with exponential-integrator lifting and a closed-form martingale parameterization to fine-tune large pretrained flow models into strong stochastic flow maps (iSSFM).**

## Method

### Overall Architecture
iSSFM fine-tunes a large pretrained deterministic flow model (specifically DMF-XL/2+, itself distilled from SiT-XL/2+REPA) into a strong stochastic flow map $\Psi^\theta_{s,t}(x; \mathcal{I}_{s,t})$ that jumps directly from time $s$ to $t$ along a given Brownian realization of the equivalent flow matching SDE. The pipeline consists of three tightly coupled components: an exponential-integrator lift removes the stiff linear drift and defines a closed-form time-changed martingale; an $N$-th order shifted Legendre polynomial expansion encodes this martingale on $[s,t]$ and injects the coefficients into a decoupled-time DiT backbone via a $(t-s)$-gated zero-initialized residual; and a Wong-Zakai iMF derivative objective computed with a single forward-mode JVP jointly trains rank-16 LoRA adapters alongside a diagonal drift-matching anchor loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input state x_s, times (s, t)<br/>and Brownian realization W"] --> B["Exponential Lift & Closed-Form Martingale<br/>Remove stiff linear term and form M_alpha"]
    B --> C["Shifted Legendre Path Representation<br/>Extract N smooth coefficients with gated injection"]
    C --> D["Decoupled-Time DiT + LoRA<br/>Predict interval mean drift u_{s,t}"]
    D --> E["Wong-Zakai iMF Derivative Objective<br/>Fixed-path forward JVP distills all N orders"]
    E --> F["Strong Stochastic Flow Map Psi_{s,t}<br/>Few-step sampling & FKC augmented sampling"]
```

### Key Designs

**1. Exponential Lift & Closed-Form Martingale: Removing Stiffness and Aligning the Pretrained Drift**

The equivalent marginal SDE for flow matching has drift $2u_t(X_t) - \frac{\dot\alpha_t}{\alpha_t}X_t$, where the linear term $-\frac{\dot\alpha_t}{\alpha_t}X_t$ diverges as $t \to 0$ and makes the SDE stiff, preventing direct diagonal alignment with a pretrained flow matching network $u^\theta_t$. Applying an exponential integrator with integrating factor $\alpha_t$ eliminates the linear term, yielding $d[\alpha_t X_t] = 2\alpha_t u_t(X_t)\,dt + \alpha_t \nu_t\,dW_t$ and the exponentially weighted Euler-Maruyama flow map parameterization:

$$\Psi^\theta_{s,t}(x; \mathcal{I}_{s,t}) = \frac{\alpha_s}{\alpha_t} x + \frac{2 \mathcal{A}_{s,t}}{\alpha_t} u^\theta_{s,t}(x; \mathcal{I}_{s,t}) + \frac{1}{\alpha_t}\left(W_{\langle M^\alpha\rangle_t} - W_{\langle M^\alpha\rangle_s}\right)$$

where $\mathcal{A}_{s,t} = \int_s^t \alpha_r\,dr$, and the stochastic integral $M^\alpha_t = \int_{t_0}^t \alpha_r \nu_r\,dW_r$ is a time-changed Brownian motion whose quadratic variation $\langle M^\alpha\rangle_t$ admits closed-form expressions for standard linear and variance-preserving schedules. This parameterization yields three advantages: on the diagonal $s=t$, setting $u^\theta_{t,t}(x;0)=u^\theta_t(x)$ exactly recovers the teacher SDE drift at initialization under DMF's decoupled time conditioning (first 20 blocks conditioned on $s$, last 8 on $t$) and rank-16 LoRA; constructing path coefficients directly around $M^\alpha_t$ eliminates learned diffusion heads and numerical quadrature while avoiding the variance explosion that occurs if a closed-form martingale is used without the exponential lift; and knowing the diffusion term in closed form allows replacing small-step Euler-Maruyama regression with instantaneous drift matching on the diagonal.

**2. Shifted Legendre Path Representation: High-Order Local Geometry, Closed-Form Derivatives, and Arbitrary Splits**

Feeding a finite-dimensional representation of the Brownian path on $[s,t]$ into a neural network requires local higher-order information, closed-form composition laws, and smoothness. Discrete Brownian increments carry only first-order information, whereas global Karhunen-Loève coefficients depend on $[0,1]$, lack closed-form Chen relations on subintervals, and misalign at endpoints when truncated. iSSFM represents the time-changed martingale on $[s,t]$ with an $N$-th order shifted Legendre polynomial expansion $W^{(N,s,t)}_{u,v}$ (default $N=3$), whose coefficients $I^{(n)}_{s,t} \sim \mathcal{N}(0, \frac{t-s}{2n+1}I)$ correspond directly to space-time Lévy areas in the stochastic Taylor expansion of additive-noise SDEs.

The authors extend Chen composition relations for shifted Legendre coefficients from midpoints to arbitrary split points $u \in (s,t)$ and derive closed-form time derivatives of the polynomial path. Architecturally, the $N$ path coefficients pass through a shared PatchEmbed layer, concatenate with the state tokens, and enter a zero-initialized residual module $f_\theta$ gated by $(t-s)$. Because the $(t-s)$ gate vanishes at $s=t$, noise injection leaves the pretrained diagonal representation completely intact at initialization.

**3. Wong-Zakai iMF Derivative Objective: Unlocking Eulerian Distillation Across All Path Orders**

Naive Eulerian losses cannot be evaluated on a rough Brownian path because $\dot W_t$ does not exist, and reformulating the SDE as a $Z$-space random ODE via the Doss-Sussmann transform fails empirically to teach the network higher-order coefficients (1-NFE strong error stays flat as $N$ grows). Instead, the authors invoke a Wong-Zakai approximation that replaces the Brownian path with its smooth $N$-th order shifted Legendre polynomial, defining a family of random ODEs $\dot X^{(N)}_r = b_r(X^{(N)}_r) + \nu_r \dot W^{(N,s,t)}_r$ that converges almost surely pathwise to the original SDE as $N \to \infty$.

Because the shifted Legendre basis depends on the interval endpoints $(s,t)$, shifting an endpoint re-expresses the same fixed curve with different coefficients. The authors therefore define a fixed-path derivative $\mathfrak{D}_s$ via the chain rule over both explicit time and restricted-interval coefficients. In the lifted state $y = \alpha x$, the improved MeanFlow (iMF) objective regresses $2\alpha_s u^\theta_{s,t} - 2\mathcal{A}_{s,t}\text{sg}[D_s u^\theta_{s,t}]$ onto $2\alpha_s \text{sg}[u^{\text{teacher}}_s]$, where the material derivative $D_s u^\theta_{s,t}$ along the lifted smooth vector field $2\alpha_s u^{\text{teacher}}_s + \dot M^{\alpha,(N)}_s$ is computed with a single forward-mode JVP. Since $\dot M^{\alpha,(N)}_s$ explicitly depends on all $N$ coefficients, the objective forces the network to utilize the entire path encoding. Furthermore, the same formulation extends to an augmented state $(X_t, w_t) \in \mathbb{R}^d \oplus \mathbb{R}$ to jointly distill particle dynamics and Feynman-Kac corrector (FKC) log-weight increments for few-step correctable sampling.

### Loss & Training
ImageNet-256 models are fine-tuned from pretrained DMF-XL/2+ in SD-VAE $4\times 32\times 32$ latent space under the linear schedule $\alpha_t=t, \sigma_t=1-t$, freezing the backbone and wrapping attention, MLP, and adaLN layers with rank-16 LoRA adapters. Each batch uses a fixed split of $p=0.75$ for the off-diagonal distillation loss (Wong-Zakai iMF) and $1-p=0.25$ for the diagonal anchor loss (instantaneous drift matching against a single forward pass of frozen DMF-XL/2+, which already bakes in model guidance), giving total loss $p\mathcal{L}_{\text{distill}} + (1-p)\mathcal{L}_{\text{anchor}}$ with per-sample learned log-variance reweighting $l_{s,t}$ predicted from random Fourier features of $(s,t)$. Intervals are sampled with $t \sim \mathcal{U}[\epsilon+\delta, 1]$ and $t-s \sim \mathcal{U}[\delta, t-\epsilon]$ ($\epsilon=0.01, \delta=0.05$), with class labels dropped at probability 0.1. Training uses AdamW (lr $10^{-4}$, no weight decay, $\beta_1=0.9, \beta_2=0.95$, gradient clipping 1.0, bf16 mixed precision, effective batch size 128) for 100k steps on a single NVIDIA H100 NVL (94 GB) GPU with EMA decay 0.9999 and a Triton attention kernel supporting forward-mode JVP.

## Key Experimental Results

### Main Results
Class-conditional ImageNet-256 evaluation (50k class-balanced samples) comparing iSSFM against SSFM, SSFM with the improved parameterization (semigroup loss), and the pretrained SiT-XL/2+REPA SDE teacher (Tables 3 and 5):

| Model | NFE | FID (↓) | $\text{FD}_{\text{DINOv2}}$ (↓) | ImageReward (↑) | PickScore (↑) | HPSv2.1 (↑) |
|-------|-----|---------|---------------------------------|-----------------|---------------|-------------|
| SSFM (McCallum et al. 2026) | 4 | 31.00 | 475.1 | -0.872 | 19.33 | 0.2031 |
| SSFM + improved param. | 4 | 14.67 | 288.1 | -0.683 | 19.75 | 0.2060 |
| **iSSFM (Ours)** | **4** | **5.96** | **143.0** | **-0.453** | **19.99** | **0.2143** |
| SSFM (McCallum et al. 2026) | 8 | 11.09 | 229.1 | -0.493 | 19.78 | 0.2177 |
| SSFM + improved param. | 8 | 4.15 | 128.2 | -0.366 | 20.15 | 0.2218 |
| **iSSFM (Ours)** | **8** | **2.37** | **75.2** | **-0.219** | **20.35** | **0.2282** |
| SSFM (McCallum et al. 2026) | 16 | 4.82 | 135.6 | -0.312 | 20.04 | 0.2253 |
| SSFM + improved param. | 16 | 2.03 | 70.8 | -0.189 | 20.40 | 0.2317 |
| **iSSFM (Ours)** | **16** | **2.07** | **55.1** | **-0.127** | **20.49** | **0.2346** |
| SiT-XL/2+REPA teacher (SDE) | 85 | 3.65 | 88.5 | -0.193 | 20.205 | 0.2316 |
| SiT-XL/2+REPA teacher (SDE) | 170 | 1.77 | 60.1 | -0.126 | 20.388 | 0.2342 |

At 4 NFE, iSSFM reaches an $\text{FD}_{\text{DINOv2}}$ of 143.0—roughly a 3.3x reduction over SSFM (475.1) and nearly matching 16-NFE SSFM (135.6). At 16 NFE, iSSFM attains $\text{FD}_{\text{DINOv2}}$ 55.1, outperforming the 170-NFE SiT-XL/2+REPA SDE teacher (60.1) with more than a 10x reduction in NFE.

### Ablation Study
Step-by-step parameterization ablation on ImageNet-256 (all trained with semigroup loss and $N=3$ shifted Legendre coefficients, Table 1):

| Config | 4-NFE FID (↓) | 16-NFE FID (↓) | 4-NFE $\text{FD}_{\text{DINOv2}}$ (↓) | 16-NFE $\text{FD}_{\text{DINOv2}}$ (↓) | Note |
|--------|---------------|----------------|---------------------------------------|----------------------------------------|------|
| SSFM baseline | 31.00 | 4.82 | 475.1 | 135.6 | Non-lifted SDE + learned diffusion head |
| + exponential lift | 28.15 | 3.16 | 447.4 | 104.0 | Removes stiff linear drift; strong gains at higher NFE |
| + closed-form martingale | 18.33 | 2.98 | 301.6 | 72.6 | Eliminates diffusion head; largest single gain |
| + drift matching | 14.67 | 2.03 | 288.1 | 70.8 | Replaces small EM step regression on diagonal |

Preliminary screening sweep over distillation losses and Brownian representations on ImageNet-256 (4-NFE FID-50k at best live checkpoint, Table 2):

| Loss | Path Representation | 4-NFE FID (↓) | Note |
|------|---------------------|---------------|------|
| Semigroup | Shifted Legendre | 14.68 | Strong path consistency but limited sample quality |
| Semigroup | Global KL + inc. | 24.92 | Global KL substantially trails shifted Legendre |
| dESD (discrete Eulerian) | Shifted Legendre | 15.95 | Slightly worse than semigroup at scale |
| dLSD (discrete Lagrangian) | Shifted Legendre | 23.81 | Higher error on Lagrangian side |
| WZ-LMD (Lagrangian) | Shifted Legendre | 214.91 | Unstable; collapses to blurred average images |
| **WZ-iMF (Ours)** | **Shifted Legendre** | **6.75** | Clear winner across all tested objectives |

### Key Findings
- **Improved parameterization and Wong-Zakai iMF contribute ~1.5x and ~2x gains respectively**: For NFE $\ge 4$, upgrading only the parameterization improves $\text{FD}_{\text{DINOv2}}$ by ~1.5x over SSFM, and switching from semigroup to Wong-Zakai iMF adds another ~2x improvement, compounding into the headline ~3x reduction.
- **Exponential lifting is strictly required to stabilize the closed-form martingale**: Training with the closed-form martingale without the exponential lift diverges completely into pure noise due to unbounded variance and numerical precision breakdown; the lift makes both the closed-form martingale and instantaneous drift matching viable.
- **The objective determines whether the network uses higher-order path coefficients**: On the 1D non-linear SDE toy problem, Doss-Sussmann objectives show almost no 1-NFE error reduction from $N=1$ to $N=4$ (~1.00x ratio), whereas Wong-Zakai iMF achieves an 8.5x error reduction, proving it actively exploits higher-order Legendre coefficients.
- **Trade-off between sample quality and strong self-consistency**: Measuring latent MSE against each model's own 32-step rollout on shared Brownian paths confirms both iSSFM and the semigroup model satisfy the strong solution property (error decays to 0 with NFE, unlike a weak baseline); the semigroup variant achieves slightly tighter pathwise self-consistency at the expense of substantially worse FID and $\text{FD}_{\text{DINOv2}}$.
- **Few-step FKC augmented sampling**: On 2D 40-Gaussian annealing ($\beta=3$), standard diffusion SDE integration diverges at 4-12 NFE, whereas augmented iSSFM remains stable at 4 NFE; adding FKC with 25% log-weight clipping improves TV, W1, W2, and MMD (while energy distance rises slightly due to heavy-tailed weight variance).

## Highlights & Insights
- **Bridging rough SDEs to mature ODE distillation via smooth polynomial paths**: Rather than abandoning derivative-based losses, replacing Brownian motion with its shifted Legendre polynomial produces a pathwise-convergent Wong-Zakai random ODE, directly unlocking iMF while using fixed-path derivatives to pass gradient signal through all $N$ path orders.
- **Exponential lifting solves both pretraining alignment and martingale numerics**: Beyond its classical role in numerical solvers, exponential lifting simultaneously eliminates the structural mismatch between pretrained flow drifts and SDE drifts on the diagonal and prevents numerical divergence in the closed-form martingale.
- **Joint distillation of trajectory functionals in augmented space**: Augmenting a strong stochastic flow map to jointly track particle states and FKC log-weights enables few-step importance-reweighted sampling, providing a transferable blueprint for Boltzmann sampling, annealed generation, products of experts, and inference-time steering.

## Limitations & Future Work
- **Gap to deterministic few-step flow maps remains**: As acknowledged by the authors, iSSFM still trails state-of-the-art deterministic few-step models at very low step counts (e.g., 1-NFE FID 111.61 and 2-NFE FID 53.11 on ImageNet-256), highlighting the difficulty of compressing both stochastic path variability and fine image synthesis into 1-2 steps.
- **Simple Brownian coefficient conditioning**: Injecting the $N$ path coefficients solely via shared PatchEmbed concatenation and a zero-initialized residual at the network input is effective but preliminary; designing dedicated multi-scale or cross-layer conditioning architectures for higher-order path features remains open.
- **High-dimensional FKC scalability is untested**: The augmented FKC experiments are limited to a 2D 40-Gaussian mixture, and unclipped heavy-tailed weights inflate energy-distance variance; scaling few-step FKC to high-dimensional image or molecular domains will likely require stronger weight variance control and adaptive resampling.

## Related Work & Insights
- **vs SSFM (McCallum et al., 2026)**: SSFM introduced shifted Legendre polynomials and the semigroup loss for strong stochastic flow maps, but trained from scratch with a learned diffusion head and weaker semigroup distillation; iSSFM adds arbitrary-split Chen relations, fixed-path derivatives, exponential lifting, a closed-form martingale, and Wong-Zakai iMF to cut 4-NFE $\text{FD}_{\text{DINOv2}}$ by ~3x.
- **vs Itô Maps (Pan et al., 2026)**: Itô Maps encode Brownian paths with global Karhunen-Loève coefficients plus local increments, use numerical quadrature for the stochastic integral, and observe that naive Eulerian losses lack pathwise constraints; this work demonstrates shifted Legendre outperforms global KL at multi-step NFE and resolves Eulerian ill-posedness via Wong-Zakai random ODEs.
- **vs Decoupled MeanFlow (Lee et al., 2026)**: DMF fine-tunes pretrained flow models into deterministic flow maps via decoupled time conditioning, which only applies to ODEs; iSSFM adapts this paradigm to SDEs through exponential lifting and $(t-s)$-gated Brownian coefficient injection.
- **vs Weak Stochastic Flow Maps (Diamond Maps / Meta Flow Maps)**: Weak stochastic flow maps only match conditional transition distributions and cannot support algorithms requiring integrals along a single particle trajectory; strong stochastic flow maps preserve pathwise consistency and directly enable trajectory-level methods such as FKC.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cohesively combines shifted Legendre bases, Wong-Zakai derivative distillation, and exponentially lifted fine-tuning to overcome the core scaling barriers of strong stochastic flow maps.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 2D/1D toy diagnostics, comprehensive ImageNet-256 parameterization and loss ablations, and 40-Gaussian FKC validation, though 1-2 NFE quality and high-dimensional FKC remain open.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly structured around three design principles in the main text, backed by rigorous appendices for extended Chen relations, Wong-Zakai convergence bounds, and exponential-lift derivations.
- Value: ⭐⭐⭐⭐⭐ Establishes the first practical recipe for fine-tuning large pretrained flow models into strong stochastic flow maps, opening up few-step stochastic sampling and pathwise inference-time correction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](cat-flow_curvature-adaptive_steps_for_flow_matching.md)
- [\[ICLR 2026\] Decoupled MeanFlow: Turning Flow Models into Flow Maps for Accelerated Sampling](../../ICLR2026/image_generation/decoupled_meanflow_turning_flow_models_into_flow_maps_for_accelerated_sampling.md)
- [\[NeurIPS 2025\] Improved Training Technique for Shortcut Models (iSM)](../../NeurIPS2025/image_generation/improved_training_technique_for_shortcut_models.md)
- [\[ICCV 2025\] Improved Noise Schedule for Diffusion Training](../../ICCV2025/image_generation/improved_noise_schedule_for_diffusion_training.md)
- [\[ICLR 2027\] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)

</div>

<!-- RELATED:END -->
