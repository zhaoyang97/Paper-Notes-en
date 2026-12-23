---
title: >-
  [Paper Note] Learning Continuous Patient Trajectories from Electronic Health Records
description: >-
  [ICLR 2027][Time Series][EHRFlow] History-conditioned multi-marginal flow matching for continuous latent patient trajectory forecasting across arbitrary horizons on irregular EHRs.
tags:
  - ICLR 2027
  - Time Series
  - Electronic Health Records
  - Multi-Marginal Flow Matching
  - Continuous Latent Trajectories
date: 2026-12-19
content_hash: f7efb0ae997eeb5f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/learning_continuous_patient_trajectories_from_electronic_health_records/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/learning_continuous_patient_trajectories_from_electronic_health_records/) for clean math rendering, diagrams, and cross-venue search.

# Learning Continuous Patient Trajectories from Electronic Health Records

**Conference**: ICLR 2027  
**arXiv**: [2609.36144](https://arxiv.org/abs/2609.36144)  
**OpenReview**: [https://openreview.net/forum?id=DEnQPWXtmd](https://openreview.net/forum?id=DEnQPWXtmd)  
**Area**: Time Series  
**Keywords**: Electronic Health Records, Multi-Marginal Flow Matching, Continuous Latent Trajectories, History Conditioning, Clinical Event Forecasting  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/learning_continuous_patient_trajectories_from_electronic_health_records/](https://en.papernotes.org/ICLR2027/time_series/learning_continuous_patient_trajectories_from_electronic_health_records/)  

## TL;DR
This paper introduces EHRFlow, a history- and duration-conditioned multi-marginal flow-matching framework for irregular electronic health records that outperforms autoregressive and history-independent flow baselines on horizon-averaged top-5 clinical-code accuracy across synthetic benchmarks and million-patient clinical cohorts, while recovering a known antihypertensive intervention effect via classifier-free guidance.

## Background & Motivation
Electronic health records (EHRs) capture sparse, irregular, and incomplete snapshots of an underlying patient health state that evolves continuously over time. Clinical records are high-dimensional, mixed-type (combining discrete diagnosis/medication codes with continuous laboratory measurements), and lack a shared temporal origin across patients. Recent autoregressive and encoder-decoder sequence models such as DELPHI-2M, COMET, Foresight, and APOLLO condition on patient history to predict future clinical events, yet they represent disease evolution purely as discrete event tokens. Consequently, they do not explicitly model continuous latent state progression between visits, and long-horizon forecasting requires sequential rollout that accumulates errors at substantial training cost.

Continuous-time neural models such as Neural ODEs, Latent ODEs, Neural CDEs, and GRU-ODE-Bayes model evolving hidden states directly, but training through numerical ODE integration becomes computationally prohibitive on population-scale EHRs containing hundreds of millions of events. Flow matching avoids numerical integration during training by regressing directly onto conditional velocities, and recent multi-marginal (MMFM) and Gaussian-process (GP-CFM) formulations construct training paths from multiple observations per trajectory. The core tension, however, is that supervising training paths with multiple observations does not give the learned vector field access to preceding patient history at inference time. Clinically, two patients with identical current measurements can diverge sharply depending on cumulative drug exposure, relapse history, or individual progression rate; a history-independent field may match population marginals while still failing on individual trajectory forecasts.

To resolve this gap, the authors pair continuous latent dynamics with explicit longitudinal history conditioning and duration-aware normalized flow time. **Core idea: EHRFlow extends multi-marginal flow matching by conditioning a latent vector field on a frozen pretrained GRU summary of preceding patient history and the log forecast horizon, while jointly fine-tuning the observation decoder via a single-step linear endpoint surrogate to align continuous latent dynamics with mixed-type clinical observations without numerical integration during training.**

## Method

### Overall Architecture
EHRFlow converts each patient's irregular EHR into a time-stamped sequence of daily aggregated state vectors (encoding event source, frequent clinical codes, standardized continuous values, and temporal features) and operates in a staged pipeline: latent observation pretraining, history encoder pretraining, history-conditioned multi-marginal flow training, and ODE integration at inference. During flow training, windows of multiple irregular visits from the same patient are mapped by a frozen observation encoder into latent space, while a frozen GRU summarizes the anchor visit and up to $K=32$ preceding visit days into a fixed history context. The vector field regresses onto multi-marginal path velocities conditioned on this history and the log window duration, while jointly updating the decoder via a one-step endpoint reconstruction loss. At inference, no future observations are needed: the learned field is integrated from the encoded anchor state over normalized flow time $s \in [0, 1]$ for any requested calendar horizon $\Delta$ and decoded into clinical code logits and continuous measurements.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Irregular EHR Daily State Sequence"] --> B["Staged Latent & History Pretraining<br/>VAE anchor encoding + GRU history summary"]
    B --> C["Multi-Marginal Paths & Duration Normalization<br/>4-knot spline/GP paths + log(1+Δ) conditioning"]
    C --> D["History-Conditioned Field & One-Step Endpoint Supervision<br/>Velocity regression + joint decoder fine-tuning"]
    D --> E["Inference-Time ODE Integration<br/>16-step Euler-midpoint from s=0 to s=1"]
    E --> F["Arbitrary-Horizon Δ Clinical Code & Lab Forecasts"]
```

### Key Designs

**1. Staged Latent & History Pretraining: Injecting longitudinal context while keeping representations stable**

Direct flow matching in raw EHR space is brittle because clinical visits mix high-dimensional sparse categorical codes with noisy continuous lab values. EHRFlow first pretrains a modified variational autoencoder (VAE) to map each daily state into a compact continuous latent vector, combining cross-entropy losses on event source and clinical code with $0.1 \times \text{MSE}$ on continuous features and a $10^{-3}$ KL weight. Separately, to distinguish patients who share similar current states but differ in disease course, EHRFlow pretrains a single-layer GRU history encoder on up to $K=32$ visit days ending at the anchor to predict the next clinical event, projecting its final hidden state into a 32-dimensional history context $h_a = g_\omega(\mathcal{H}_a)$.

Theoretical analysis in Appendix B (Theorems 1 and 2) formalizes why this context is essential: conditioning on history strictly reduces optimal flow-matching risk whenever history shifts expected velocity given the current state, and in a linear-Gaussian trajectory model both history-independent and history-conditioned flows match population marginals, yet only the history-conditioned flow achieves strictly lower individual forecast MSE (vanishing in the noiseless limit). Both the VAE encoder and GRU history encoder are frozen during flow training, keeping $h_a$ constant along the trajectory window and preventing representation drift observed under end-to-end training.

**2. Multi-Marginal Paths & Duration Normalization: Supervising irregular trajectories for arbitrary horizons**

Pairwise conditional flow matching (CFM) connects only two visits with a straight line, discarding intermediate clinical observations that reveal trajectory curvature and progression tempo. EHRFlow constructs training paths jointly from multiple irregular observations within each patient window (4 knots spaced at least 2% of the window apart), normalizing calendar timestamps into flow time $s \in [0, 1]$ and defining knot-interpolating paths whose time derivatives provide target velocities. The formulation is interpolant-agnostic and instantiated with both Gaussian-process interpolation with linear endpoint mean and RBF residual kernel, termed EHRFlow (GP-CFM), and natural cubic splines with bridge noise, termed EHRFlow (MMFM).

Because windows spanning vastly different calendar durations $\Delta$ are mapped onto the same unit flow interval $[0, 1]$, normalized velocity scales as $\mathrm{d}z/\mathrm{d}s = \Delta\,\mathrm{d}z/\mathrm{d}\tau$. Conditioning the vector field on the log calendar span $\lambda = \log(1 + \Delta)$ enables a single network to distinguish short-term from multi-year dynamics and generalize smoothly to off-grid forecast horizons at test time.

**3. History-Conditioned Field & One-Step Endpoint Supervision: Aligning latent dynamics with clinical observations without integration**

Minimizing latent velocity MSE alone with a frozen decoder causes severe accuracy degradation because small latent velocity errors compound during ODE rollout and push trajectories off the pretrained decoder manifold (removing the decoder loss drops synthetic top-5 accuracy by ~30 percentage points). To inject observation-space supervision without paying for numerical ODE integration during training, EHRFlow forms a single-step linear endpoint surrogate $\hat{z}_1 = z_s + (1 - s)\cdot v_\theta(z_s, s, \lambda, h_a)$ at each sampled flow time $s$, decodes it through $D_\phi$ against the true window endpoint observation $x_{K+j-1}$, and optimizes the vector field and decoder jointly:

$$\mathcal{L}_{\mathrm{EHRFlow}} = \mathbb{E}_{(\mathcal{W}, \Delta, \mathcal{H}_a)\sim \pi, s, \xi}\left[\left\|v_\theta(z_s, s, \lambda, h_a) - u_s\right\|_2^2 + \ell_{\mathrm{rec}}\!\left(D_\phi\!\left(z_s + (1 - s)\cdot v_\theta(z_s, s, \lambda, h_a)\right),\, x_{K+j-1}\right)\right]$$

This objective retains simulation-free training throughput while continually adapting the decoder to predicted latent states. At inference, the field $\mathrm{d}\hat{z}_s/\mathrm{d}s = v_\theta(\hat{z}_s, s, \lambda, h_a)$ is integrated from $\hat{z}_0 = z_a$ to $s=1$ using 16 Euler-midpoint steps and decoded into clinical predictions. For intervention modeling, treatment assignment is passed as an additional 32-dimensional embedding dropped to a learned null token with probability 0.1 during training, enabling classifier-free guidance (CFG) at inference without training a separate outcome model.

### Loss & Training
- **Stage 1 (Observation VAE)**: Single hidden layer with SiLU activation and 0.05 dropout; pretrained for 3 epochs with AdamW using source/code cross-entropy, $0.1 \times \text{MSE}$ on continuous variables, and $10^{-3}$ KL weight; encoder is then frozen and latent means are used thereafter.
- **Stage 2 (History GRU)**: Single-layer GRU (hidden size 128) reading $K=32$ daily states up to the anchor and projecting to 32 dimensions; pretrained for 2 epochs on next-event cross-entropy and frozen.
- **Stage 3 (Vector Field & Decoder)**: 3-hidden-layer SiLU MLP (hidden/latent widths: 488/64 on synthetic, 567/256 on CPRD, 614/64 on AMC-EHR) trained jointly with the decoder via AdamW (lr $10^{-3}$, weight decay $10^{-6}$, gradient clip 1.0) for 16 epochs at batch size 512 on synthetic benchmarks and 5 epochs at batch size 4,096 on CPRD and AMC-EHR, selecting checkpoints by validation loss.

## Key Experimental Results

### Main Results
Evaluation spans five controlled synthetic benchmarks (20,000 patients each, isolating cumulative exposure in Anthracycline, delayed treatment effect in RA on DMARD, patient-specific progression rate in CKD, relapse history in RRMS, and Markovian worsening in Heart failure), a 23,072-patient Synthea cohort, and two real-world EHR datasets exceeding 500M clinical events each: Stanford Medicine AMC-EHR (647,447 patients) and UK CPRD (815,092 Aurum training patients evaluated externally on 53,599 independent Gold patients). The primary metric is top-5 clinical-code accuracy averaged over horizons $\Delta \in \{90, 180, 365, 730, 1095\}$ days.

| Method | Anthracycline | RA on DMARD | CKD | RRMS | Heart failure | Synthea | CPRD (External) | AMC-EHR |
|--------|---------------|-------------|-----|------|---------------|---------|-----------------|---------|
| Decoder-only | 0.510 ± 0.017 | 0.821 ± 0.010 | 0.614 ± 0.008 | 0.600 ± 0.023 | 0.405 ± 0.019 | 0.432 ± 0.029 | 0.368 ± 0.012 | 0.259 ± 0.008 |
| Encoder-decoder | 0.507 ± 0.015 | 0.860 ± 0.007 | 0.668 ± 0.016 | 0.593 ± 0.013 | 0.403 ± 0.019 | 0.278 ± 0.121 | 0.335 ± 0.001 | 0.232 ± 0.037 |
| GRU-ODE-Bayes | 0.546 ± 0.022 | 0.829 ± 0.042 | 0.656 ± 0.022 | 0.524 ± 0.026 | 0.386 ± 0.064 | 0.439 ± 0.052 | — | — |
| Neural CDE | 0.411 ± 0.066 | 0.729 ± 0.061 | 0.577 ± 0.069 | 0.491 ± 0.044 | 0.305 ± 0.084 | 0.601 ± 0.027 | — | — |
| CFM (adjacent) | 0.574 ± 0.035 | 0.971 ± 0.003 | 0.812 ± 0.014 | 0.781 ± 0.024 | 0.602 ± 0.026 | 0.790 ± 0.014 | — | — |
| Metric FM | 0.597 ± 0.036 | 0.963 ± 0.004 | 0.789 ± 0.021 | 0.759 ± 0.062 | 0.627 ± 0.053 | 0.766 ± 0.008 | — | — |
| GP-CFM | 0.779 ± 0.004 | 0.977 ± 0.001 | 0.912 ± 0.003 | 0.895 ± 0.005 | 0.770 ± 0.005 | 0.875 ± 0.004 | 0.554 ± 0.021 | 0.275 ± 0.004 |
| MMFM | 0.785 ± 0.003 | 0.980 ± 0.001 | 0.913 ± 0.004 | 0.896 ± 0.003 | 0.767 ± 0.004 | 0.874 ± 0.003 | 0.548 ± 0.014 | 0.279 ± 0.004 |
| **EHRFlow (GP-CFM)** | 0.863 ± 0.007 | **0.986 ± 0.002** | **0.941 ± 0.001** | **0.944 ± 0.005** | **0.787 ± 0.004** | **0.875 ± 0.003** | **0.638 ± 0.009** | 0.283 ± 0.013 |
| **EHRFlow (MMFM)** | **0.865 ± 0.007** | 0.985 ± 0.002 | 0.940 ± 0.004 | 0.942 ± 0.004 | 0.775 ± 0.009 | **0.875 ± 0.003** | 0.621 ± 0.021 | **0.302 ± 0.016** |

### Ablation Study
Average top-5 clinical-code accuracy across all six synthetic datasets and forecast horizons isolates the impact of history conditioning, parameter capacity, how history enters the flow, and staged training (Table 3).

| Config | GP-CFM Avg Top-5 Acc | MMFM Avg Top-5 Acc | Note |
|--------|----------------------|--------------------|------|
| **EHRFlow (full model)** | **0.899 ± 0.001** | **0.897 ± 0.002** | Anchor source + frozen GRU context + decoder loss |
| EHRFlow matched | 0.897 ± 0.002 | 0.897 ± 0.002 | Narrowed MLP matching baseline parameter count; performance unchanged |
| EHRFlow, zero context | 0.868 ± 0.002 | 0.869 ± 0.001 | Full architecture with history vector zeroed; drops to no-history baseline |
| No history | 0.868 ± 0.001 | 0.869 ± 0.002 | History-independent GP-CFM / MMFM |
| EHRFlow, end-to-end GRU | 0.873 ± 0.004 | 0.878 ± 0.003 | Training GRU jointly with flow loss drops accuracy by ~2% |
| EHRFlow, fully end-to-end | 0.876 ± 0.008 | 0.865 ± 0.004 | Jointly optimizing VAE, GRU, and field lowers accuracy and raises variance |
| EHRFlow, no decoder loss | 0.599 ± 0.013 | 0.606 ± 0.011 | Removing endpoint decoder loss and freezing decoder drops ~30% |
| History as source | 0.865 ± 0.003 | 0.867 ± 0.003 | Using variational history prior as flow source underperforms anchor source |
| History as source + context | 0.864 ± 0.007 | 0.865 ± 0.003 | History as both source and context still lags anchor source + context |
| CFM (adjacent) + history | 0.776 ± 0.005 (linear) | — | Beats adjacent CFM (0.755) but remains far below multi-marginal models |
| CFM (MMFM windows) + history | 0.808 ± 0.007 (linear) | — | Pairwise linear path across MMFM windows still lags multi-knot supervision |

### Key Findings
- **Both history conditioning and multi-marginal supervision are essential, with endpoint decoder loss being the single largest contributor**: Removing the one-step decoder loss collapses average top-5 accuracy from ~0.898 to ~0.60. History conditioning adds ~3.0 percentage points on synthetic averages (and up to +8.0 points on Anthracycline and +4.8 points on RRMS) and delivers +8.4 (GP-CFM) and +7.3 (MMFM) percentage points on the external CPRD Gold cohort; parameter-matched and zero-context controls confirm the gain stems from historical information rather than extra MLP capacity.
- **Continuous latent dynamics hold up under latent recovery, off-grid horizons, and rollout consistency**: EHRFlow achieves the lowest latent severity MSE across all five controlled datasets (e.g., reducing RRMS MSE from 2.23/2.35 to 1.58/1.67, Table 5), generalizes to unseen interior (270/545/912 d) and exterior (45/1460 d) horizons (Table 6), and shows 93.1%–93.9% mean top-5 overlap between direct forecasts to day $h$ and states read off longer rollouts to day $H$ (Table 7).
- **Interpolant family matters far less than history conditioning, while runtime is 1–2 orders of magnitude faster than autoregressive models**: GP-CFM and MMFM perform nearly identically across benchmarks, and Appendix C.1 shows neural velocity regression averages out knot-interpolant differences (terminal Wasserstein-1 distances of only 0.02–0.04). Synthetic training and evaluation take 0.18–0.76 hours for EHRFlow versus 23.36–56.94 hours for Decoder-only and 10.02–15.24 hours for Encoder-decoder transformers (Table 10).
- **Controlled counterfactual recovery via CFG**: In a Synthea hypertension simulation with ground-truth antihypertensive effect $\theta = -20.48\text{ mmHg}$, CFG-guided EHRFlow (with guidance weight tuned solely on factual validation MSE) recovers the effect within 0.07–2.07 mmHg (0.3%–10.1% relative error) across both Paired and Split-arm designs (Table 4).

## Highlights & Insights
- **Sharp conceptual separation between multi-marginal training supervision and history-conditioned inference dynamics**: Theorem 2 and the synthetic suite cleanly show that supervising a flow with multiple future knots does not let the vector field look backward at test time. This distinction applies broadly beyond EHRs to any non-Markovian continuous trajectory domain such as longitudinal biomedicine or equipment degradation.
- **The single-step linear endpoint surrogate is a high-leverage, transferable training trick**: Decoding $z_s + (1-s)v_\theta$ against the window endpoint bridges latent flow matching and mixed-type discrete/continuous observation losses without ODE integration during training. Its ~30-point impact makes it immediately transferable to other latent flow models paired with discrete or structured decoders.
- **Anchor-as-source with history-as-context beats history-as-source**: Replacing the encoded current visit with a variational history prior blurs the exact present state and hurts accuracy. Initializing ODE rollout at the encoded anchor while letting history modulate the velocity field better reflects dynamical systems where current state sets initial position and history governs transition parameters.
- **Rigorous dynamical evaluation protocol**: Rather than relying solely on next-code accuracy, the paper evaluates linear latent-state readout, off-grid interpolation/extrapolation, nested rollout self-consistency, and controlled intervention recovery, setting a strong benchmark for continuous clinical trajectory models.

## Limitations & Future Work
- **Informative observation times and healthcare utilization bias are not explicitly modeled**: Real EHR visit timing reflects clinical urgency, coding conventions, and informative missingness; treating the forecast horizon $\Delta$ as an exogenous input does not capture point-process observation intensity.
- **Short-horizon discrimination and multimodal clinical inputs remain open**: Autoregressive transformers still achieve higher macro-AUROC at short horizons on AMC-EHR, whereas EHRFlow leads at longer horizons and on top-5 accuracy. Moreover, while the encoder formulation can in principle absorb imaging, histopathology, and genomics, current experiments evaluate only structured codes and continuous lab measurements.
- **Staged optimization limits and observational causal identification**: Fully end-to-end optimization currently underperforms staged freezing, pointing to a need for better joint representation-dynamics objectives. Finally, the antihypertensive experiment is a controlled simulator proof of concept; classifier-free guidance does not by itself resolve time-varying confounding or establish causal identification in observational EHRs.

## Related Work & Insights
- **vs DELPHI-2M / COMET / APOLLO (discrete autoregressive and encoder-decoder clinical sequence models)**: These models operate directly on discrete event tokens and remain strong on short-horizon macro-AUROC, but lack explicit continuous latent states, suffer rollout error accumulation over long horizons, and train 1–2 orders of magnitude slower; EHRFlow trades a small short-horizon AUROC gap on AMC-EHR for much faster training, continuous states, and stronger long-horizon top-5 accuracy.
- **vs MMFM / GP-CFM (history-independent multi-marginal flow matching)**: Both construct simulation-free multi-knot paths via splines or Gaussian processes, yet condition the field only on current state and time; EHRFlow preserves their interpolant flexibility while adding frozen GRU history conditioning and one-step endpoint decoder supervision for consistent gains across synthetic and real cohorts.
- **vs Trajectory Flow Matching (TFM)**: TFM conditions pairwise flows on the most recent observations in low-dimensional observation space; EHRFlow scales to high-dimensional mixed-type EHRs in a VAE latent space, upgrades pairwise supervision to multi-marginal paths, and encodes up to 32 days of longitudinal history.
- **vs GRU-ODE-Bayes / Neural CDE**: Classic continuous-time recurrent/differential models require numerical integration during training and struggle to scale to million-patient EHRs; EHRFlow avoids training-time integration via flow matching while delivering substantially higher accuracy and lower runtime on synthetic benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly integrates history conditioning, duration normalization, and one-step endpoint decoder supervision into multi-marginal flow matching with clear theoretical justification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates five controlled mechanistic benchmarks, Synthea, and over one million real-world patients (including external CPRD Gold validation), backed by comprehensive ablations, latent recovery, rollout consistency, and CFG intervention tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured problem formulation, concise theoretical proofs, and measured discussion of limitations without overstating causal claims.
- Value: ⭐⭐⭐⭐⭐ Establishes a scalable, simulation-free continuous trajectory modeling framework for population-scale irregular EHRs with broadly reusable training techniques.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] CTPD: Cross-Modal Temporal Pattern Discovery for Enhanced Multimodal Electronic Health Records Analysis](../../ACL2025/time_series/ctpd_cross-modal_temporal_pattern_discovery_for_enhanced_multimodal_electronic_h.md)
- [\[ICML 2025\] Foundation Models for Clinical Records at Health System Scale](../../ICML2025/time_series/foundation_models_for_clinical_records_at_health_system_scale.md)
- [\[ICLR 2027\] CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting](ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore.md)
- [\[AAAI 2027\] HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling](../../AAAI2027/time_series/hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_.md)
- [\[ICLR 2027\] Learning Collective Dynamics with Differentiable Gaussian Representations](learning_collective_dynamics_with_differentiable_gaussian_representations.md)

</div>

<!-- RELATED:END -->
