---
title: >-
  [Paper Note] Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification
description: >-
  [ICLR 2027][Computational Biology][Simulation-Based Inference] Unifies observation-count-aware diffusion composition (F-NPSE-SDE), sampling-time hierarchical block updates (HBDS), and path-regularized likelihood fine-tuning with Girsanov misspecification localization on a single pretrained Simformer, scaling to 940 BMP signaling measurements.
tags:
  - ICLR 2027
  - Computational Biology
  - Simulation-Based Inference
  - Diffusion Models
  - Hierarchical Bayesian Inference
  - Simulator Misspecification
date: 2026-12-19
content_hash: b7073553346eeba0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/) for clean math rendering, diagrams, and cross-venue search.

# Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification

**Conference**: ICLR 2027  
**arXiv**: [2609.36950](https://arxiv.org/abs/2609.36950)  
**OpenReview**: [https://openreview.net/forum?id=MU3zPRfKjc](https://openreview.net/forum?id=MU3zPRfKjc)  
**Area**: Computational Biology  
**Keywords**: Simulation-Based Inference, Diffusion Models, Compositional Sampling, Hierarchical Bayesian Inference, Simulator Misspecification  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/](https://en.papernotes.org/ICLR2027/computational_biology/scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat/)  

## TL;DR
This paper introduces a unified diffusion-based simulation-based inference (SBI) framework that combines an observation-count-aware continuous-time compositional sampler (F-NPSE-SDE), sampling-time hierarchical blockwise diffusion sampling (HBDS), and path-regularized likelihood fine-tuning with Girsanov path-divergence localization on a single pretrained conditional diffusion model, scaling to 940 measurements across four cell lines in a mechanistic BMP signaling model.

## Background & Motivation
Mechanistic simulators encode physical and biological knowledge into latent-parameter models whose parameters carry interpretable scientific meaning, and simulation-based inference (SBI) enables amortized Bayesian inference even when likelihoods are intractable. Yet real scientific inference rarely involves conditioning on a single observation from a perfectly specified simulator. Experimental datasets routinely combine hundreds of heterogeneous measurements across varying experimental designs $\xi$, exhibit hierarchical structure with shared global parameters and group-specific local states (such as cell-line-specific receptor abundances), and suffer from systematic discrepancies between the simulator and the true data-generating process. Prior SBI lines of work have tackled compositional sampling (such as F-NPSE and covariance- or Jacobian-corrected samplers like JAC and GAUSS), hierarchical amortized inference, and simulator misspecification separately—often requiring retraining for new observation counts or hierarchies, or incurring prohibitive Jacobian and covariance costs in high-dimensional models.

This fragmentation creates a sharp tension in large-scale systems biology: on one hand, a pretrained joint conditional diffusion model (such as Simformer) should act as a reusable inference engine that handles arbitrary observation subsets and sampling-time hierarchies without retraining; on the other hand, when the simulator is misspecified, adapting the surrogate likelihood to real observations must transfer cleanly to posterior queries while preserving the original mechanistic parameterization—and practitioners need a principled way to tell where adaptation fixes misspecification versus where it degrades already well-modeled regions.

The authors treat a single mask-conditioned joint diffusion model (Simformer) as a coupled surrogate and address composition, hierarchy, and misspecification simultaneously at both the sampling and representation levels. **Core idea: derive an observation-count-dependent continuous-time diffusion coefficient for Jacobian-free compositional sampling (F-NPSE-SDE), layer sampling-time hierarchical blockwise updates (HBDS) on top of the same pretrained network, and adapt the surrogate likelihood via path-space KL-regularized implicit diffusion fine-tuning—transferring corrections to posterior queries through shared token-aware FiLM embeddings while localizing misspecification with Girsanov path divergence.**

## Method

### Overall Architecture
The framework builds on a single pretrained mask-conditioned joint diffusion model (Simformer) whose tokens represent experimental designs $\xi$, shared mechanistic parameters $\theta$, group-specific latent states $R^k$, and observed responses $y$, allowing the same network to answer both likelihood and posterior score queries. Given real experimental observations, the workflow proceeds along two coordinated stages: first, path-regularized likelihood fine-tuning adapts the surrogate likelihood at a simulator-aligned reference parameter while transferring updates to posterior representations via token-aware FiLM layers, accompanied by Girsanov path-divergence diagnostics across design space; second, at inference time, the adapted model performs observation-count-aware compositional sampling (F-NPSE-SDE) and, when grouped structure is present, alternates local and global updates through Hierarchical Blockwise Diffusion Sampling (HBDS).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Joint Diffusion<br/>Simformer p(y,θ,R|ξ)"] --> B["Path-Regularized Likelihood Fine-Tuning<br/>& Token-Aware FiLM Transfer"]
    B --> C["Girsanov Path-Divergence<br/>Misspecification Localization"]
    B --> D["Observation-Count-Aware Composition<br/>F-NPSE-SDE"]
    D --> E["Hierarchical Blockwise Sampling<br/>HBDS Alternating R^k & θ"]
    E --> F["Joint Posterior over Shared θ<br/>& Group States R^(1:K)"]
```

### Key Designs

**1. Path-Regularized Likelihood Fine-Tuning & Token-Aware FiLM Transfer: transferring likelihood adaptation to posterior inference without posterior collapse**

A pretrained surrogate likelihood $p_{\phi_0}(y \mid \theta, \xi)$ inherits systematic bias relative to real observations, conceptualized as an unknown pushforward map $T$ from simulator outputs to observation space. Because true mechanistic parameters are unknown on real data, the authors anchor likelihood fine-tuning at a fixed, simulator-aligned reference parameter $\theta^{\mathrm{ref}}$ (such as the least-squares estimate $\theta^{\mathrm{LSR}}$ in BMP). For observed pairs $(y_i^o, \xi_i)$, responses are sampled from the reverse SDE $y \sim p_\phi(y \mid \theta^{\mathrm{ref}}, \xi)$ and evaluated with a negative-MSE reward against $y_i^o$, regularized by a path-space KL penalty relative to the pretrained reverse-SDE law. Network parameters are updated by differentiating through the discretized sampling rollout using checkpointed discrete-adjoint backpropagation (Implicit Diffusion).

To ensure likelihood-side updates transfer to posterior queries, the authors modify the original Simformer—which zeros condition inputs on latent tokens—by inserting token-aware Feature-wise Linear Modulation (FiLM) before the transformer. Each token's identity and latent/conditioned state embeddings $[e_i^{\mathrm{id}}, e_i^{\mathrm{cond}}]$ are linearly projected into bounded modulation factors $\gamma_i = 1 + \varepsilon \tanh(\tilde{\gamma}_i)$ and $\beta_i = \varepsilon \tanh(\tilde{\beta}_i)$ that scale and shift the value–identity representation $[e_i^{\mathrm{val}}, e_i^{\mathrm{id}}]$ before concatenating $e_i^{\mathrm{cond}}$. Bounding the modulation by $\varepsilon$ prevents latent and conditioned representations from drifting apart, coupling likelihood and posterior queries so that even when fine-tuning is anchored at a single point $\theta^{\mathrm{ref}}$, fine-tuned posterior marginals shift toward the reference while retaining broad uncertainty rather than collapsing to a point mass.

**2. Girsanov Path-Divergence Misspecification Localization: distinguishing genuine correction from over-adaptation across designs**

Fine-tuning modifies not only the endpoint response distribution but the entire reverse-SDE trajectory measure $\mathbb{P}_\phi^{\theta,\xi}$ relative to the pretrained path measure $\mathbb{P}_{\phi_0}^{\theta,\xi}$. By the data-processing inequality, path-space KL upper-bounds endpoint KL and captures trajectory-level adaptation invisible from final samples alone. Under standard integrability conditions, Girsanov's theorem expresses this path divergence as an expectation of squared score differences integrated over diffusion time:

$$\mathcal{A}(\theta, \xi) = \mathrm{KL}\!\left(\mathbb{P}_{\phi}^{\theta,\xi}\,\middle\|\,\mathbb{P}_{\phi_0}^{\theta,\xi}\right) = \frac{1}{2}\,\mathbb{E}_{\mathbb{P}_{\phi}^{\theta,\xi}}\!\left[\int_{0}^{T} g(t)^2 \left\| s_{\phi}^{y}(Y_t, t; \theta, \xi) - s_{\phi_0}^{y}(Y_t, t; \theta, \xi) \right\|_2^2 \, dt\right]$$

Evaluating $\mathcal{A}(\theta^{\mathrm{ref}}, \xi)$ over the experimental design space $\Xi$ and pairing it with changes in predictive error against observations produces a four-regime diagnostic: large divergence with reduced error indicates corrected misspecification; large divergence without error reduction signals over-correction or forgetting; small divergence with persistent error indicates under-correction; and small divergence where error is already low confirms simulator adequacy. This diagnostic directly motivates sampling-time score blending (autoguidance) and future design-dependent regularization.

**3. Observation-Count-Aware Compositional Sampling (F-NPSE-SDE): avoiding Jacobian and auxiliary-covariance overhead**

Conditioning a single-observation score model on $n$ observations $\mathcal{D}_n = \{(y_j, \xi_j)\}_{j=1}^n$ leverages the conditionally independent factorization $p(\theta \mid \mathcal{D}_n) \propto p(\theta)^{1-n}\prod_{j=1}^n p(\theta \mid y_j, \xi_j)$. However, reusing the single-observation VP-SDE diffusion schedule causes step-size overshoot when $n$ is large and the composed posterior becomes sharply concentrated, whereas covariance-aware alternatives such as JAC and GAUSS require $d \times d$ score Jacobians or auxiliary DDIM rollouts that scale poorly with $n$ and $d$.

Motivated by the discrete F-NPSE reverse transition variance contraction $\kappa_k^{(n)} = 1 + (n-1)(1-\alpha_k)$, the authors construct a continuous-time Gaussian surrogate that preserves the ordinary VP-SDE mean attenuation and drift $f(t) = \dot{\alpha}(t)/(2\alpha(t))$ while prescribing a narrower cumulative noise variance $V_n(t) = (1 - \alpha(t))/\kappa^{(n)}(t)$ with $\kappa^{(n)}(t) = 1 + (n-1)(1-\alpha(t))$. Solving the variance evolution equation $\dot{V}_n(t) = 2 f(t) V_n(t) + g_n(t)^2$ yields the closed-form diffusion coefficient:

$$g_n(t)^2 = \beta(t)\,\frac{1 + (n-1)(1-\alpha(t))^2}{\left[\kappa^{(n)}(t)\right]^2}, \qquad \beta(t) = -\frac{\dot{\alpha}(t)}{\alpha(t)}$$

This schedule satisfies $g_1(t)^2 = \beta(t)$ and contracts as $g_n(t)^2/\beta(t) \to 1/n$ as $\alpha(t) \to 0$, moderating both reverse-SDE predictor steps and $L$ optional unadjusted Langevin corrector steps (ULA) in stiff regimes. Because $g_n(t)$ depends only on diffusion time $t$ and observation count $n$, F-NPSE-SDE requires only score evaluations and $\mathcal{O}(Pd)$ state memory, avoiding JAC's $\mathcal{O}(Pnd^2)$ Jacobian footprint and GAUSS's nested covariance estimation.

**4. Hierarchical Blockwise Diffusion Sampling (HBDS): introducing hierarchical latent structure only at sampling time**

Naive pooled compositional sampling forces all observations to share a single latent state, which fails when distinct experimental groups require different local states—for instance, four BMP cell lines (one parent and three receptor knockdowns) that share 60 biophysical parameters $\theta$ but possess distinct 5-dimensional receptor states $R^k$. Existing hierarchical SBI methods generally require specialized hierarchical architectures or retraining for a fixed grouping.

HBDS reuses the same pretrained single-observation joint model by alternating conditional block updates within every reverse-diffusion interval $(t \to s)$. Holding the current shared state $\theta_t$ fixed, HBDS updates each group's local state $R_s^k$ via F-NPSE-SDE predictor–corrector steps conditioned on that group's observations $(y^k, \xi^k)$ with count $n_k$; it then updates the global state $\theta_s$ conditioned on all refined group blocks $\{(R_s^k, \xi^k, y^k)\}_{k=1}^K$ with total count $n$. When $M > 1$ block-refinement rounds are specified, $(\theta_s, R_s^{1:K})$ are re-noised back to level $t$ and the block pass repeats. This yields globally consistent $\theta$ and distinct local states $R^{1:K}$ without retraining a hierarchical estimator or tokenizing the entire dataset jointly.

### Loss & Training
Pretraining uses 1,000 prior parameter draws evaluated across all 940 BMP experimental designs ($\approx 940{,}000$ simulator outputs) to train a 4-layer Simformer (widening factor 4, embedding dimension 32, 3 attention heads) for 100 epochs with batch size 2,048. Training applies equal-probability edge masks (marginals, full joint, expert graph) and condition masks (20% joint, 20% posterior, 20% likelihood, 40% random 30%-token conditioning) to prevent overconfident conditionals.

Fine-tuning minimizes the path-regularized objective:

$$\mathcal{L}_{\mathrm{FT}}(\phi) = \mathbb{E}_{\mathbb{P}_{\phi}^{\theta^{\mathrm{ref}},\xi}}\!\left[\|Y_0 - y^o\|_2^2 + \frac{\lambda}{2}\int_0^T g(t)^2 \left\|s_\phi^y(Y_t, t) - s_{\phi_0}^y(Y_t, t)\right\|_2^2 dt\right]$$

optimized via checkpointed discrete-adjoint backpropagation through the reverse-SDE rollout. For BMP, default fine-tuning uses $\lambda = 5 \times 10^{-4}$, and sampling incorporates a log-space probabilistic receptor prior constructed from qPCR measurements to guide the local receptor blocks.

## Key Experimental Results

### Main Results
Table 1 compares compositional samplers on the 10D exact-score Gaussian benchmark ($\rho=0.8, n=100, T=400$) and the multimodal SLCP benchmark ($n=30$). Table 2 compares full-data BMP posterior predictive performance across all 940 measurements (250 posterior draws evaluated through the original mechanistic simulator) against the external calibration baseline FMCPE-LSR.

| Method | max-sW ↓ (Gaussian) | sW ↓ (SLCP) | MMD ↓ (SLCP) | C2ST → 0.5 (SLCP) |
|---|---|---|---|---|
| GAUSS | $0.24 \pm 0.23$ | $0.45 \pm 0.18$ | $0.05 \pm 0.16$ | $0.97 \pm 0.04$ |
| JAC | $0.26 \pm 0.22$ | $0.53 \pm 0.19$ | $0.05 \pm 0.14$ | $0.95 \pm 0.05$ |
| Langevin | $0.52 \pm 0.50$ | $0.81 \pm 0.28$ | $0.13 \pm 0.22$ | $0.97 \pm 0.03$ |
| F-NPSE | $0.29 \pm 0.24$ | $0.83 \pm 0.29$ | $0.11 \pm 0.13$ | $0.98 \pm 0.03$ |
| **F-NPSE-SDE (L=1)** | $0.29 \pm 0.25$ | $0.74 \pm 0.31$ | $0.10 \pm 0.15$ | $0.98 \pm 0.03$ |
| **F-NPSE-SDE (L=5)** | $0.31 \pm 0.27$ | $0.73 \pm 0.28$ | $0.10 \pm 0.15$ | $0.98 \pm 0.03$ |

| BMP Full-Data Method (940 obs.) | LSR Fits Used | $\mathrm{RMSE}_{\min}$ ↓ | Median Distance $d_{\mathrm{med}}$ ↓ | $\ell$-C2ST ↓ |
|---|---|---|---|---|
| FMCPE-LSR (235 obs.) | 4,816 | $0.168 \pm 0.011$ | $136.460 \pm 77.855$ | $0.157 \pm 0.049$ |
| FMCPE-LSR (940 obs.) | 4,816 | $\mathbf{0.175 \pm 0.005}$ | $31.051 \pm 8.460$ | $0.086 \pm 0.017$ |
| PT BMP Simformer (HBDS) | 0 | $0.252 \pm 0.003$ | $11.111 \pm 0.116$ | $0.157 \pm 0.010$ |
| **FT BMP Simformer (HBDS)** | 1 | $0.245 \pm 0.003$ | $\mathbf{10.376 \pm 0.058}$ | $0.189 \pm 0.019$ |

### Ablation Study
The table below reports BMP ablations (4-layer Simformer, 250 draws, 100 diffusion steps, $\lambda = 5 \times 10^{-4}$) across sampling strategy (Pooled vs. HBDS), fine-tuning (PT vs. FT), and token-aware FiLM ($\neg$FiLM is a separately pretrained and fine-tuned architecture without FiLM), followed by the analytic design-misspecification toy results:

| Config (BMP 940 obs.) | RMSE ↓ | Median Distance ↓ | $\ell$-C2ST ($\theta$) ↓ | $\ell$-C2ST ($R$) ↓ | Note |
|---|---|---|---|---|---|
| PT Pooled | 0.58 | 1,594.55 | 0.22 | 0.06 | Pretrained + pooled; shared receptor fails across cell lines |
| FT Pooled | 0.36 | 66.77 | 0.18 | 0.02 | Fine-tuning helps substantially but remains limited by pooling |
| $\neg$FiLM Pooled | 12.30 | 4,538.82 | 0.13 | 0.03 | Removing FiLM breaks likelihood-to-posterior transfer |
| PT HBDS | 0.78 | 194.01 | 0.05 | 0.04 | Hierarchical updates cut median distance and parameter $\ell$-C2ST |
| **FT HBDS (Full)** | **0.34** | **14.94** | **0.02** | 0.07 | Full method; best RMSE and median predictive distance |
| $\neg$FiLM HBDS | 0.91 | 274.61 | 0.09 | 0.01 | Without FiLM, HBDS still degrades sharply vs. full model |

On the analytic design-misspecification toy (a linear-Gaussian simulator missing a localized Gaussian bump $h(\xi)$), fine-tuning reduces posterior $W_2$ distance from 0.09 to 0.07 ($1.35\times$), posterior mean error from 0.08 to 0.03 ($2.88\times$), and misspecified-region likelihood RMSE from 0.45 to 0.30 ($1.49\times$), while increasing correct-region likelihood RMSE from 0.05 to 0.26 ($0.18\times$). Mean path divergence $\mathcal{A}(\theta^{\mathrm{LSR}}, \xi)$ inside the misspecified region ($h \ge 0.1$) is $4.73\times$ higher than outside and correlates strongly with $h(\xi)$ (Pearson $r = 0.75$). Blending PT and FT scores at sampling time via autoguidance ($w=0.5$) lowers full-grid MAE to 0.12, beating both PT (0.14) and FT (0.15).

### Key Findings
- **Both FiLM transfer and HBDS are critical**: Removing FiLM inflates median distance to 4,538.82 (Pooled) and 274.61 (HBDS), showing that vanilla transformer attention alone cannot reliably transfer likelihood fine-tuning to posterior queries; switching from Pooled to HBDS reduces FT median distance by roughly $4.5\times$ (66.77 to 14.94).
- **Score-only scaling unlocks high-dimensional hierarchical SBI**: On BMP HBDS ($n=940, d=65$), JAC increases runtime from ~1 hour to >10 hours and GAUSS runs out of GPU memory estimating 940 design-specific covariances, whereas F-NPSE-SDE completes cleanly using only $\mathcal{O}(Pd)$ particle state memory.
- **Non-trivial regularization and Langevin corrector trade-offs**: In the BMP sweep (Table 5), $\lambda = 5 \times 10^{-4}$ yields the lowest median distance among positive penalties at $L=5$ (14.94), while omitting Langevin corrections ($L=0$) actually improves error across every tested $\lambda$ at 100 steps (reaching RMSE 0.28 and median distance 14.30 at $\lambda = 5 \times 10^{-4}$).
- **Typical vs. best-draw predictive fit**: FMCPE-LSR leverages 4,816 LSR pseudo-calibration fits and subset-specific networks (0.87M–1.28M parameters) to obtain lower best-draw RMSE (0.175), whereas FT Simformer uses only 1 LSR reference and ~0.48M shared parameters yet achieves a far better median predictive distance (10.38 vs. 31.05).

## Highlights & Insights
- **Closed-form $n$-dependent diffusion schedule from a Gaussian surrogate**: Extending discrete F-NPSE variance contraction to a continuous-time VP-SDE gives a simple scalar schedule $g_n(t)$ that tames stiff composed scores without Jacobians or DDIM covariance rollouts, making it immediately reusable in any score-based compositional sampler.
- **Bounded token-aware FiLM for bidirectional conditional transfer**: Modulating value–identity embeddings with $\tanh$-bounded condition projections couples likelihood and posterior queries inside a masked joint diffusion model, enabling observation-space fine-tuning at a single reference point to shift posteriors meaningfully without collapsing uncertainty.
- **Girsanov path divergence as a design-space misspecification map**: Repurposing the path-space KL regularizer into a scalar field $\mathcal{A}(\theta^{\mathrm{ref}}, \xi)$ and interpreting it alongside predictive error separates helpful correction from over-adaptation, naturally motivating zero-retraining PT–FT score blending (autoguidance).

## Limitations & Future Work
- **Fixed reference parameter and global scalar regularization**: Anchoring fine-tuning at a single $\theta^{\mathrm{ref}}$ with a uniform penalty $\lambda$ improves misspecified regions while degrading already well-specified regions (seen in both the analytic toy and parts of the NMuMG BMP competition series). Design-dependent penalties $\lambda(\xi)$, adaptive curricula, and Fisher–Rao-guided refinement of $\theta^{\mathrm{ref}}$ remain open extensions.
- **Approximate intermediate-time targets**: Both F-NPSE-SDE and HBDS approximate intractable intermediate-time joint posteriors; on strongly multimodal low-dimensional benchmarks like SLCP, explicit covariance methods (JAC/GAUSS) remain more accurate. Incorporating learned flow maps could improve both accuracy and sampling speed.
- **Single-seed ablations and simulator-mediated evaluation**: Key BMP ablations (Tables 4–5) and toy localization diagnostics are single-seed runs, and BMP posterior-predictive metrics still pass inferred parameters through the potentially misspecified original simulator rather than a ground-truth oracle.

## Related Work & Insights
- **vs F-NPSE (Geffner et al., 2023) & JAC / GAUSS (Linhart et al., 2026)**: F-NPSE introduced discrete factorized score composition, and JAC/GAUSS improved tall-data accuracy via score Jacobians or DDIM covariance estimation at steep compute/memory cost. F-NPSE-SDE generalizes F-NPSE to continuous-time SDEs with an analytic $g_n(t)$, outperforming F-NPSE and Langevin on SLCP while remaining the only sampler practical inside high-dimensional BMP HBDS.
- **vs Simformer (Gloeckler et al., 2024)**: Simformer established mask-conditioned joint diffusion models for arbitrary SBI conditionals but did not address tall-data composition, sampling-time hierarchies, or misspecification adaptation. This work augments Simformer with token-aware FiLM, F-NPSE-SDE, HBDS, and path-regularized fine-tuning to turn it into an adaptable inference engine.
- **vs FMCPE (Ruhlmann et al., 2026)**: FMCPE corrects a neural posterior estimator via flow matching using calibration pairs, requiring subset-specific posterior models and leaving the likelihood unadapted. Here, fine-tuning a single joint model with one LSR reference supports arbitrary subsets, hierarchical inference, and misspecification localization while achieving much lower median predictive distance on BMP (10.38 vs. 31.05).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cohesively unifies compositional SDE sampling, sampling-time hierarchical block updates, FiLM-mediated likelihood-to-posterior transfer, and Girsanov misspecification localization in one diffusion SBI framework.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers exact Gaussian, SLCP, hierarchical toy, analytic misspecification toy, and a 940-observation 65D BMP systems biology model, though several ablations are single-seed.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical derivations (variance evolution, Girsanov path divergence, SOC perspective) paired with candid analysis of over-adaptation trade-offs.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, scalable blueprint for applying diffusion SBI to realistic, hierarchical, and misspecified scientific simulators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity](few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[NeurIPS 2025\] Remasking Discrete Diffusion Models with Inference-Time Scaling](../../NeurIPS2025/computational_biology/remasking_discrete_diffusion_models_with_inference-time_scaling.md)
- [\[NeurIPS 2025\] KLASS: KL-Guided Fast Inference in Masked Diffusion Models](../../NeurIPS2025/computational_biology/klass_kl-guided_fast_inference_in_masked_diffusion_models.md)
- [\[ICLR 2026\] Scalable Spatio-Temporal SE(3) Diffusion for Long-Horizon Protein Dynamics](../../ICLR2026/computational_biology/scalable_spatio-temporal_se3_diffusion_for_long-horizon_protein_dynamics.md)

</div>

<!-- RELATED:END -->
