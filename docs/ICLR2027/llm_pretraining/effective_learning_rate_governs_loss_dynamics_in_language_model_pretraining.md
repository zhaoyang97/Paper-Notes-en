---
title: >-
  [Paper Note] Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining
description: >-
  [ICLR 2027][Pretraining][Effective Learning Rate] Uncovers ELR collapse at the 10^-3 scale across LLM pretraining regimes, enabling zero-refit scaling-law transfer across norm-control methods and explaining delayed acceleration.
tags:
  - ICLR 2027
  - Pretraining
  - Effective Learning Rate
  - Norm Control
  - Functional Scaling Laws
date: 2026-12-19
content_hash: d20a896da5906531
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/) for clean math rendering, diagrams, and cross-venue search.

# Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining

**Conference**: ICLR 2027  
**arXiv**: [2608.24814](https://arxiv.org/abs/2608.24814)  
**Area**: Pretraining  
**Keywords**: Effective Learning Rate, Norm Control, Functional Scaling Laws, Loss Dynamics, Delayed Acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/](https://en.papernotes.org/ICLR2027/llm_pretraining/effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/)  

## TL;DR
This paper uncovers "ELR collapse" as a macroscopic law in language model pretraining: matching the ratio of learning rate to parameter norm (the effective learning rate, ELR) collapses full training-loss trajectories to within a few $10^{-3}$ across diverse LR schedules and norm-control methods, enabling zero-refit transfer of functional scaling laws across norm-control regimes and quantitatively explaining delayed acceleration.

## Background & Motivation
In large language model (LLM) pretraining, parameter norm control has emerged alongside learning rate (LR) and batch size as a major optimization axis, spanning implicit regulation via decoupled weight decay and explicit spherical constraints such as Hyperball and Spectral Sphere Optimization (SSO). While norm control improves training stability, aids cross-scale hyperparameter transfer, and often reshapes convergence curves to reach lower final loss, standard practice still treats LR scheduling and norm control as separate tuning axes. This leaves a fundamental question unresolved: does norm control introduce an independent degree of freedom governing pretraining loss dynamics?

In classical optimization theory, the effective learning rate (ELR)—defined as the ratio of step size to weight norm—is derived from exact scale invariance ($\mathcal{L}(c\mathbf{W}) = \mathcal{L}(\mathbf{W})$). Modern Transformers, however, strongly break this symmetry: pre-norm residual blocks rescale the identity and residual branches asymmetrically, attention value-output products ($W_V W_O$) scale quadratically, SwiGLU combines non-homogeneous activations with multiplicative gating, embeddings and output heads alter residual-stream magnitude and softmax temperature, and normalization layers carry learnable gains. Whether ELR can nevertheless act as an accurate governing coordinate in realistic LLM pretraining, and whether it mediates the full loss-level effects of practical norm-control schemes like weight decay and Hyperball, has remained untested at trajectory-level precision.

This work investigates the question through paired, seed-controlled interventions that decouple LR and parameter-norm trajectories across architectures, optimizers, datasets, and norm-control regimes. **Core idea: at the level of pretraining loss dynamics, LR scheduling and norm control are not independent dynamical coordinates but alternative mechanisms for realizing a shared ELR trajectory; reparameterizing dynamics in ELR coordinates collapses distinct loss curves to the $10^{-3}$ scale, enables functional scaling laws (FSL) to transfer across norm-control methods without refitting, and turns "delayed acceleration" into an explainable and controllable ELR phenomenon.**

## Method

### Overall Architecture
Rather than proposing a new architecture or optimizer, the paper establishes a four-stage quantitative framework spanning macroscopic validation, boundary-condition ablations, scaling-law transfer, and schedule control. First, it defines optimizer-consistent ELR coordinates for both direct-update optimizers and Hyperball, paired with two controlled matching protocols (prescribed-ELR norm projection and reference-run LR-only adaptation) under shared initialization and data-order seeds. Second, it probes the conditions governing collapse precision via nested normalization ablations and variable-frequency LR-norm modulation. Third, it replaces nominal LR with ELR inside the functional scaling law (FSL) to test zero-refit out-of-distribution transfer across norm-control regimes. Finally, it uses the signal-noise decomposition of elr-FSL to explain delayed acceleration and design an ELR-guided explicit norm schedule that improves final loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretraining Setup<br/>Shared init and data-order seeds"] --> B["Optimizer-Consistent ELR & Matching<br/>Prescribed norm projection / LR-only tracking"]
    B --> C["Collapse Boundary Probing<br/>Normalization design & LR-norm timescale"]
    B --> D["ELR-Based Functional Scaling Law<br/>Zero-refit elr-FSL transfer across norm control"]
    D --> E["Delayed Acceleration Analysis & Control<br/>Signal-noise separation & late norm growth"]
```

### Key Designs

**1. Optimizer-Consistent ELR & Matching: Controlled protocols decoupling LR and parameter norm**

Testing whether LR and parameter norm govern loss purely through their ratio requires a consistent ELR definition across optimizers that parameterize step sizes differently. For direct-update optimizers where the LR $\eta_k$ multiplies the unscaled update $\mathbf{U}_k$ (such as AdamW, Muon, and Signum), the ELR of a matrix parameter $\mathbf{W}_k$ at step $k$ is $\eta_k^{\mathrm{eff}} \coloneqq \eta_k / \|\mathbf{W}_k\|_F$. Hyperball instead normalizes the update onto a sphere of radius $R$ before projecting the updated weight back onto that sphere: $\mathbf{W}_{k+1} = \texttt{Norm}_R(\mathbf{W}_k - \eta_k \texttt{Norm}_R(\mathbf{U}_k))$, where $\texttt{Norm}_R(\mathbf{Q}) \coloneqq R\mathbf{Q}/\|\mathbf{Q}\|_F$. Because the effective step multiplying $\mathbf{U}_k$ prior to the outer projection is $\tilde{\eta}_k = \eta_k R / \|\mathbf{U}_k\|_F$ while $\|\mathbf{W}_k\|_F = R$, Hyperball's ELR simplifies to:

$$\eta_k^{\mathrm{eff}} = \frac{\tilde{\eta}_k}{\|\mathbf{W}_k\|_F} = \frac{\eta_k}{\|\mathbf{U}_k\|_F}$$

Using these definitions, the authors activate two paired post-warmup intervention protocols starting at step $k_0$ while fixing initialization and data-order seeds. The **prescribed-ELR protocol** takes a target ELR trajectory $\{\eta_k^{\mathrm{eff}}\}$ from a reference run and pairs dramatically different LR curves (linear-up, linear-down, sinusoidal) with target norm schedules $\rho_k \coloneqq \eta_k / \eta_k^{\mathrm{eff}}$, projecting each provisional update onto Frobenius norm $\rho_{k+1}$ so that LR and norm diverge while ELR matches step by step. The **reference-run LR-only protocol** tests practical norm-control methods (weight decay and Hyperball): it leaves the comparison run's norm-control mechanism untouched and adapts only its LR at each step to match the reference ELR ($\eta_k^B = \eta_k^{\mathrm{eff},A}\|\mathbf{W}_k^B\|_F$ for direct-update optimizers, or $\eta_k^B = \eta_k^{\mathrm{eff},A}\|\mathbf{U}_k^B\|_F$ for Hyperball). Recovering the target loss via LR-only adaptation directly proves that practical norm control acts primarily through its induced ELR.

Trajectory agreement is measured on EMA-smoothed losses ($\alpha_{\mathrm{EMA}}=0.99$) via the signed residual $r_k \coloneqq L_k - L_k^{\mathrm{ref}}$ and the post-warmup mean collapse error $\Delta_{\mathrm{coll}} \coloneqq \frac{1}{|\mathcal{T}|}\sum_{k\in\mathcal{T}} |r_k|$, calibrated against ordinary pairwise run-to-run variation $\Delta_{\mathrm{stoch}}$ obtained by changing only initialization or data-order seeds.

**2. Collapse Boundary Probing: Separating dynamic compensation from static scale invariance**

Because Transformers lack exact scale invariance, high-precision ELR collapse is not an automatic consequence of architectural symmetry. To identify what actually controls collapse precision, the authors ablate normalization modules and the timescale of joint LR-norm variation. Along the normalization axis, they start from the default architecture (QK-Norm after query/key projections plus pre-block RMSNorm with learnable gains), first remove QK-Norm, and then freeze all RMSNorm gains. Crucially, freezing RMSNorm gains makes the parameterization *more* scale invariant statically, yet severely degrades collapse precision—demonstrating that high-precision collapse relies on a dynamical compensation process during training rather than static reparameterization symmetry.

Along the timescale axis, the authors modulate both the WSD reference LR and target norm by a shared sinusoidal factor $s_m(k) = 1 + 0.5\sin(2\pi m k / N)$, keeping ELR strictly unchanged while varying the number of oscillation cycles $m$ over the training horizon $N$. Collapse error rises monotonically with $m$, and the residuals oscillate at the imposed frequency rather than drifting systematically, indicating that the underlying dynamical compensation mechanism operates with a finite response timescale.

**3. ELR-Based Functional Scaling Law (elr-FSL): Zero-refit transfer across norm-control regimes**

Pairwise trajectory collapse shows that individual curves can be aligned, but a stronger test is whether distinct norm-control methods obey one shared predictive law. The original functional scaling law (lr-FSL) defines intrinsic training time $t_k = \sum_{j=0}^k \eta_j$ from nominal LRs and decomposes loss into an irreducible floor, a power-law signal-learning term, and a memory-kernel optimization noise term. When moving across norm-control regimes—particularly from standard weight decay to Hyperball—nominal LR no longer tracks effective step size, causing lr-FSL to suffer severe systematic bias.

Motivated by ELR collapse, the authors keep the functional form untouched and simply replace the rate input $r_k^{\mathrm{lr}} = \eta_k$ with $r_k^{\mathrm{elr}} = \eta_k / n_k$ (where $n_k$ is the parameter Frobenius norm for standard runs and the post-warmup mean update norm for Hyperball), yielding elr-FSL:

$$\widehat{L}_k = L_\infty + C_1(B_1 + t_k^{\mathrm{eff}})^{-a_1} + C_2 \sum_{j=0}^{k}(B_2 + t_k^{\mathrm{eff}} - t_j^{\mathrm{eff}})^{-a_2}\left(\eta_j^{\mathrm{eff}}\right)^2, \qquad t_k^{\mathrm{eff}} = \sum_{j=0}^{k} \eta_j^{\mathrm{eff}}$$

All seven parameters $(L_\infty, C_1, B_1, a_1, C_2, B_2, a_2)$ are fitted exclusively on four non-Hyperball trajectories ($\lambda \in \{0, 0.1\}$) and evaluated without refitting on held-out LR schedules (ID) and unseen Hyperball runs (OOD).

**4. Delayed Acceleration Analysis & Control: Early signal acquisition, late noise forgetting**

Norm-controlled runs (with weight decay or Hyperball) frequently exhibit higher loss early in training than an unregularized baseline, only to overtake it late in training and reach a lower final loss—a phenomenon termed "delayed acceleration." Under elr-FSL, the mechanism becomes transparent: without norm control, parameter norms grow steadily and prematurely suppress ELR. Weight decay and Hyperball curb norm growth and sustain a larger ELR earlier in training, which advances effective training time $t_k^{\mathrm{eff}}$ faster to lower the signal term $S(t_k^{\mathrm{eff}})$, while simultaneously injecting higher noise through $(\eta_j^{\mathrm{eff}})^2$ that masks the gain. Only when ELR decays late in training does new noise drop off while accumulated noise is forgotten, revealing the earlier signal-learning advantage.

This explanation yields a direct control principle: lowering final loss does not require keeping parameter norms uniformly small. Under a shared LR schedule, the authors prescribe an ELR-guided norm trajectory that tracks a $\lambda=0.3$ weight-decay run early on, then accelerates norm growth in the terminal phase to drive faster ELR decay—preserving delayed acceleration while achieving an even lower final loss than the weight-decay baseline.

### Loss & Training
All language model runs use standard autoregressive cross-entropy loss with default batch size $B=128$, sequence length 1024, and a warmup-stable-decay (WSD) schedule. Optimizer defaults are AdamW ($\beta_1=0.9, \beta_2=0.95$), the MoonShot variant of Muon ($\beta=0.95$), and Signum ($\beta=0.95$), with $\lambda=0$ unless explicitly stated. For FSL transfer, Llama-124M is trained on FineWeb for 42,000 steps (1,000 warmup steps); the seven FSL parameters are fitted on steps after 2,000 using 800 Adam steps followed by 10 L-BFGS refinement steps. Vision validation trains a 9.8M pre-norm ViT on ImageNet-1K ($64\times 64$) in FP32 for 50,000 steps with batch size 512.

## Key Experimental Results

### Main Results

**Table 1: Prescribed-ELR collapse errors across architectures, scales, datasets, and optimizers (Table C.1 summary: 26 comparisons, median $2.5\times 10^{-3}$, all $< 5\times 10^{-3}$)**

| Validation Setting | Model | Dataset | Optimizer | Linear-Up $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | Linear-Down $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | Sinusoidal $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) |
|---|---|---|---|---|---|---|
| Dense Llama | Llama-124M | FineWeb | AdamW | 1.8 | 2.5 | 2.6 |
| Sparse MoE | Qwen3-MoE 586M | FineWeb | AdamW | 3.0 | 4.1 | 3.3 |
| 1B Scale Stress Test | Llama-1B | FineWeb | AdamW | 2.0 | 2.0 | — |
| Dense Qwen3 | Qwen3-145M | FineWeb | AdamW | 1.2 | 1.9 | 2.7 |
| Linear Attention | KDA-127M | FineWeb | AdamW | 0.9 | 1.7 | 3.2 |
| Dataset Transfer (C4) | Qwen3-145M | C4 | AdamW | 2.1 | 2.1 | 2.5 |
| Dataset Transfer (OWT) | Qwen3-145M | OpenWebText | AdamW | 3.5 | 3.4 | 3.5 |
| Optimizer (Signum) | Llama-124M | FineWeb | Signum | 4.8 | 1.6 | 4.9 |
| Optimizer (Muon) | Llama-124M | FineWeb | Muon | 1.3 | 1.8 | 2.5 |
| Vision Transformer | ViT-9.8M | ImageNet-1K | AdamW | 3.16–3.19 (mean 3.18 across 3 schedules) | — | — |

Note: As an internal baseline on Llama-124M (FineWeb, AdamW), changing only the initialization seed produces $\Delta_{\mathrm{stoch}}(\text{init}) = 1.11\times 10^{-2}$ and changing only the data-order seed produces $\Delta_{\mathrm{stoch}}(\text{data-order}) = 1.62\times 10^{-2}$, placing Llama-124M ELR collapse errors 4.3–9.0× below ordinary seed variation.

**Table 2: Zero-refit FSL transfer across norm-control regimes (Llama-124M, FineWeb, Adam; fitted solely on non-Hyperball runs)**

| Evaluation Split | # Runs | lr-FSL RMSE ↓ | elr-FSL RMSE ↓ | Ratio $\mathrm{RMSE}_{\mathrm{lr}} / \mathrm{RMSE}_{\mathrm{elr}}$ ↑ |
|---|---|---|---|---|
| Fit (wd=0 / 0.1) | 4 | 0.0183 | **0.0131** | 1.40× |
| ID: Held-out LR schedules | 4 | 0.0239 | **0.0133** | 1.80× |
| OOD: Unseen Hyperball (mean) | 2 | 0.2508 | **0.0212** | **11.83×** |
| — Hyperball, cosine | 1 | 0.1353 | **0.0241** | 5.61× |
| — Hyperball, WSD-10% | 1 | 0.3662 | **0.0183** | 19.96× |

### Ablation Study

**Table 3: Normalization design, modulation timescale, and LR-only norm-control interventions (Llama-124M on FineWeb unless noted)**

| Experiment Category | Config / Intervention | Mean $\Delta_{\mathrm{coll}}$ ($\times 10^{-3}$) | Note |
|---|---|---|---|
| Norm Ablation (LLM) | Default (QK-Norm + learnable RMSNorm gains) | 2.3 | Mean across 3 nonconstant LR schedules |
| Norm Ablation (LLM) | w/o QK-Norm (learnable gains kept) | 5.2 | Training stays stable, error rises 2.26× |
| Norm Ablation (LLM) | w/o QK-Norm + fixed RMSNorm gains | 18.4 | More scale invariant statically, yet 3.5× worse |
| Norm Ablation (ViT) | Default → w/o QK-Norm → fixed gains | 3.18 → 3.90 → 6.46 | Identical monotonic ordering on ImageNet-1K |
| Timescale Ablation | Sinusoidal modulation $m=2 \to 32$ cycles | 2.8 → 7.5 | Monotonic error rise; oscillatory residuals at freq. $m$ |
| Practical Norm Control | AdamW: $\lambda=0.1$ target, $\lambda=0$ LR-adapted | 4.8 | LR-only adaptation recovers weight-decay trajectory |
| Practical Norm Control | Muon: MuonH target, MuonW LR-adapted | 1.2 | Evaluated at steps $\ge 7.5\mathrm{k}$ (after onset transient) |
| Practical Norm Control (Rev.) | Muon: MuonW target, MuonH LR-adapted | 2.5 | Reverse direction also collapses; fixed gains degrade to $10^{-2}$ |

### Key Findings
- **Learnable normalization gains unexpectedly drive collapse precision**: Removing QK-Norm raises Llama-124M collapse error from $2.3\times 10^{-3}$ to $5.2\times 10^{-3}$, and fixing RMSNorm gains further degrades it to $1.84\times 10^{-2}$ (with the same $10^{-2}$-scale degradation appearing under LR-only weight-decay matching). Because fixed gains increase static scale invariance, this rules out static symmetry as a complete explanation and points to dynamical gain adaptation.
- **Rapid joint LR-norm modulation causes short-timescale oscillation rather than divergence**: Increasing sinusoidal modulation from 2 to 32 cycles raises $\Delta_{\mathrm{coll}}$ monotonically from $2.8\times 10^{-3}$ to $7.5\times 10^{-3}$, with residuals oscillating at the imposed frequency—evidence of a finite compensation timescale.
- **WSD decay duration directly tests delayed acceleration**: On Llama-135M (FineWeb), a short 0.1 WSD decay ratio ends before the $\lambda=0.1$ run can overtake $\lambda=0$; extending the decay ratio to 0.3 provides enough low-ELR time for accumulated noise to decay, enabling $\lambda=0.1$ to cross over and reach a lower final loss.

## Highlights & Insights
- **Dimensionality reduction from LR + norm control to one ELR coordinate**: Analogous to density governing bulk physical behavior despite varying mass and volume, ELR unifies LR scheduling, weight decay, and spherical norm constraints into a single macroscopic coordinate for loss dynamics.
- **Refuting static scale symmetry as the explanation**: The nested normalization ablations and reverse LR-only interventions cleanly demonstrate that ELR collapse in modern Transformers is an emergent dynamical phenomenon with a finite response timescale, rather than a trivial algebraic invariance.
- **Actionable "ELR-first" pretraining and transfer paradigm**: Cross-scale hyperparameter transfer (e.g., jointly tuning $\mu$P and weight decay) can be decoupled into two stages—first determine the target ELR trajectory via elr-FSL, then realize it robustly through whichever combination of LR schedule and norm control best satisfies stability and systems constraints.

## Limitations & Future Work
- **Scope restricted to training loss dynamics**: As the authors note, matched loss trajectories do not guarantee identical weight trajectories, internal representations, or downstream task performance; verifying whether ELR collapse extends to downstream generalization remains open.
- **Microscopic dynamical mechanism remains open**: Why QK-Norm and learnable RMSNorm gains sharpen collapse by nearly an order of magnitude, and what sets the finite response timescale under rapid modulation, still lack an analytical theory.
- **Scale and onset-transient boundaries**: Main experiments span 124M–1B parameters (with FSL transfer and delayed acceleration primarily at 124M/135M), and MuonH LR-only matching exhibits an initial transient prior to step 7.5k when the adapted LR is largest; validating collapse precision at 10B+ scales, longer token horizons, and low-precision training is a natural next step.

## Related Work & Insights
- **vs Classical Scale-Invariant ELR Theory (van Laarhoven, 2017; Li et al., 2020)**: Prior analyses derived ELR from exact scale invariance $\mathcal{L}(c\mathbf{W})=\mathcal{L}(\mathbf{W})$; this paper demonstrates $10^{-3}$-precision ELR collapse in non-scale-invariant Transformers and shows that learnable gains—which break static symmetry—actually sharpen the collapse.
- **vs Approximate Weight-Decay ELR Observations (D'Angelo et al., 2024; Li et al., 2025b)**: Earlier studies showed that rescaling LR without weight decay approximately mimics weight decay or aligns late-stage loss via equilibrium proxies like $\eta\lambda$; this work establishes a full-trajectory $10^{-3}$-scale empirical law across architectures, optimizers, and explicit Hyperball constraints, while pinning down its boundary conditions.
- **vs Original FSL (Li et al., 2025a) and Concurrent ELR Studies (Yang et al., 2026; Xiao et al., 2026)**: Standard lr-FSL breaks down across norm-control regimes, whereas elr-FSL achieves zero-refit OOD transfer and explains delayed acceleration; compared with concurrent work on ELR LR-scaling laws (Yang et al.) and angular ELR for Muon (Xiao et al.), this study provides a comprehensive trajectory-level collapse law, systematic boundary ablations, and predictive scaling-law transfer.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies LR scheduling, weight decay, and Hyperball under a quantitative ELR collapse law and reveals the counterintuitive dynamical role of learnable normalization gains.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans Dense/MoE/Linear-Attention/ViT architectures, 100M–1B scales, multiple corpora, and AdamW/Muon/Signum, backed by seed-variance calibration, reverse interventions, and zero-refit OOD transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression from empirical law to boundary conditions, scaling-law transfer, and actionable delayed-acceleration control.
- Value: ⭐⭐⭐⭐⭐ Establishes an operational "ELR-first" coordinate that simplifies pretraining schedule design and cross-scale hyperparameter transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Matryoshka Language Model Suites](matryoshka_language_model_suites.md)
- [\[ICLR 2027\] Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)
- [\[ICLR 2027\] CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)
- [\[ACL 2025\] Training Dynamics Underlying Language Model Scaling Laws: Loss Deceleration and Zero-Sum Learning](../../ACL2025/llm_pretraining/training_dynamics_underlying_language_model_scaling_laws_loss_deceleration_and_z.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)

</div>

<!-- RELATED:END -->
