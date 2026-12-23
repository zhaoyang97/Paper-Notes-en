---
title: >-
  [Paper Note] On the Divergence of Accuracy and Mechanism Consistency in Time Series World Models
description: >-
  [ICLR 2027][Time Series][Time Series World Model] Formalizes time series world models, benchmarks three architectural choices across eight real-action datasets, uncovers accuracy-mechanism divergence, and introduces directional supervision to push mechanism consistency above 0.99 without hurting MAE.
tags:
  - ICLR 2027
  - Time Series
  - Time Series World Model
  - Mechanism Consistency
  - Directional Supervision
date: 2026-12-19
content_hash: f6991b0e3437926b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod/) for clean math rendering, diagrams, and cross-venue search.

# On the Divergence of Accuracy and Mechanism Consistency in Time Series World Models

**Conference**: ICLR 2027  
**arXiv**: [2610.01842](https://arxiv.org/abs/2610.01842)  
**OpenReview**: [https://openreview.net/forum?id=CU01X3V9Eo](https://openreview.net/forum?id=CU01X3V9Eo)  
**Code**: [https://github.com/HaochenZhang717/TSWM-Official-Repo](https://github.com/HaochenZhang717/TSWM-Official-Repo)  
**Area**: Time Series  
**Keywords**: Time Series World Model, Mechanism Consistency, Directional Supervision, Action-Conditioned Forecasting, Latent-Space Forecasting  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod/](https://en.papernotes.org/ICLR2027/time_series/on_the_divergence_of_accuracy_and_mechanism_consistency_in_time_series_world_mod/)  

## TL;DR
This paper formalizes the time series world model (TSWM), systematically benchmarks prediction space, plan fusion, and plan encoding across eight engineered and clinical datasets with real actions, uncovers a stark divergence between forecast accuracy and mechanism consistency, and introduces an architecture-agnostic directional supervision loss that raises mechanism consistency above 0.99 without sacrificing MAE.

## Background & Motivation
Operational and clinical decision-making—from ICU vasopressor titration and anesthesia management to greenhouse climate control and district heating—relies on predicting how a multivariate time series evolves under candidate future actions and uncontrollable exogenous inputs. A model that maps observed state history and a future plan of actions and exogenous inputs to future states acts as a world model in the same sense as in reinforcement learning and video generation; the authors term this a time series world model (TSWM). Current practice implements such models as covariate-aware forecasters (e.g., TimeXer, TiDE, ChronosX), yet prior papers evaluate only a handful of variants inside their own architectures. Neither the choice of prediction space (observation space vs. pretrained latent space) nor the way actions enter the network (input concatenation vs. output modulation) has been systematically benchmarked on time series with real control actions under fixed backbones.

A deeper failure mode is that models trained purely for forecasting accuracy frequently respond in the wrong direction when an action is altered. In closed-loop control and clinical records, controllers react to abnormal states—clinicians raise vasopressors when blood pressure drops and deepen propofol when anesthesia becomes shallow—so the observational correlation in training data often carries the opposite sign of the true physical or pharmacological mechanism. Standard forecasting benchmarks (e.g., Monash, GIFT-Eval) rarely include action-conditioned prediction, while interventional benchmarks mostly test on synthetic simulators rather than real systems, leaving the gap between low forecast error and causally consistent counterfactual responses unmeasured.

To fill both gaps, the paper assigns explicit roles to state, action, and exogenous channels, defines a domain-grounded mechanism consistency (MC) metric alongside MAE, and sweeps three architectural dimensions across eight real-action datasets and seven forecasting backbones. Finding that no architectural choice escapes accuracy-mechanism divergence, the authors shift focus to the training objective itself. **Core idea: decouple a TSWM into a frozen latent state codec, a plan-blind forecasting backbone, and an output-side plan fusion adapter, then apply a dimensionless directional supervision penalty on decoded quantile-shifted counterfactual responses to achieve both high forecast accuracy and near-perfect mechanism consistency without altering the network.**

## Method

### Overall Architecture
A TSWM learns a mapping $f_\theta$ from an $L$-step state history $h$ and an $(L+H)$-step plan $a$ (combining exogenous inputs and three action types) to an $H$-step future state forecast $\widehat{y}$. A state encoder maps the observed state history into a prediction space, a plan-blind forecasting backbone produces a base forecast from state history alone, a plan encoder causally transforms the plan sequence, a fusion adapter adjusts the base forecast with the encoded plan at each horizon step, and a state decoder maps the adjusted representation back to observation space. During training with directional supervision, the same backbone forward pass is reused for an upward quantile-shifted plan on declared mechanisms, and the decoded difference is penalized whenever it opposes the known sign; at evaluation time, bidirectional quantile shifts probe mechanism consistency.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input Window: State History h + Exogenous & Action Plan a"] --> B["TSWM Formalization & Action Typing<br/>Continuous / Mode / Event Unified Representation"]
    subgraph C ["Three-Axis Architectural Design Space"]
        direction TB
        C1["State Encoder E<br/>Obs / Frozen AE / Frozen VAE / Joint JEPA"] --> C2["Plan-Blind Backbone B<br/>Base Forecast ẑ from History Only"]
        C3["Plan Encoder<br/>Instant / Decay / Conv / Attn"] --> C4["Plan Fusion Adapter G<br/>Concat / Res / FiLM-0 / Gate / X-attn"]
        C2 --> C4
        C4 --> C5["State Decoder D<br/>Observation-Space Forecast ŷ"]
    end
    B --> C1
    B --> C3
    C5 --> D["Mechanism Consistency Metric (MC)<br/>Eval: Bidirectional Quantile-Shift Sign Probe"]
    C2 -->|Train: Reuse ẑ + Upward-Shifted Plan τ(a)| E["Directional Supervision<br/>Decoded Dimensionless Wrong-Sign Penalty L_dir"]
    C5 --> E
```

### Key Designs

**1. TSWM Formalization & Action Typing: Unifying heterogeneous real-world control inputs**

Treating all non-target variables as generic numeric covariates blurs the physical distinction between off-positions, discrete operating regimes, and instantaneous interventions. The paper partitions every channel of a discrete-time multivariate system into three strict roles: regulated **state** channels to be predicted (min-max scaled to $[-1, 1]$ using physical/physiological limits or dataset percentiles), controllable **action** channels representing the controller's only degrees of freedom, and uncontrollable **exogenous inputs** (such as outdoor weather or network supply temperature).

Actions are factored into three orthogonal components: continuous levels (e.g., drug infusion rates or valve openings, scaled to $[0, 1]$ whenever the declared lower bound represents an exact off state and $[-1, 1]$ otherwise), discrete modes (e.g., HVAC heating/cooling/dry regimes, mapped via learned embedding tables), and instantaneous events (e.g., meals or drug boluses represented as subsets of event types administered at a single step, embedded with a reserved index for missing or unseen combinations). This unified schema spans all eight datasets from 2-second surgical traces to 30-minute ICU records.

**2. Three-Axis Architectural Design Space: Decoupling representation, encoding, and fusion under fixed backbones**

Existing covariate-aware forecasters entangle representation space, temporal modeling, and covariate injection inside custom networks, making it impossible to attribute gains cleanly. Holding seven forecasting backbones fixed (TimeXer, TiDE, DUET, PatchTST, TimeKAN, CrossLinear, Amplifier), the benchmark sweeps three independent axes. First, **prediction space** compares raw observation space, the 32-dimensional latent space of a pretrained and frozen MLP autoencoder (AE) or variational autoencoder (VAE), and a jointly trained JEPA whose target encoder follows an exponential moving average (EMA) with a latent MSE weight of 0.02.

Second, **plan fusion** contrasts dropping the plan (None) and feeding it into the backbone (Concat) against five output-side adapters (Res, Res-0, FiLM-0, Gate, X-attn) that keep the backbone plan-blind and adjust its latent forecast using last-value and mean history summaries, horizon position embeddings, and the encoded plan. In particular, Gate computes a gated residual $\widehat{\bm{z}}_{t+k} + \bm{\alpha}_k \odot \sigma(\bm{b}_k)$, while FiLM-0 applies zero-initialized feature-wise scaling and shifting. Third, **plan encoding** tests whether causal memory over preceding plan steps helps before fusion, comparing the identity map (Instant) against learned per-channel exponential decay (Decay), six dilated depthwise causal convolution blocks (Conv, receptive field 442 steps), and causal self-attention (Attn), all initialized as the identity.

**3. Mechanism Consistency Metric (MC): An in-distribution counterfactual probe via quantile shifts**

Validation MAE only scores predictions under the historically executed plan and cannot detect when a model learns an inverted causal direction from confounded data. Using system documentation and pharmacology, the authors pre-declare 21 directional mechanisms $(i \to c, s_{i \to c} \in \{-1, +1\})$ pairing a continuous action channel with a state channel. Rather than relying on an external simulator, the probe applies an empirical quantile shift $\tau_{i,\delta}$ of size $\delta$ along the held-out empirical CDF $F_i$ of action channel $i$ across all $H$ horizon steps, keeping perturbed actions strictly within observed ranges while holding history, exogenous inputs, and all other actions identical.

Defining the average predicted response over the horizon as $\Delta_\theta^{i \to c}(h, a; \delta) = \frac{1}{H}\sum_{k=1}^{H}[f_\theta(h, \tau_{i,\delta}a) - f_\theta(h, a)]_{k,c}$, mechanism consistency measures the fraction of eligible windows whose response sign matches the declared mechanism:

$$\mathrm{MC}_\theta(i \to c; \delta) = \Pr_{(h, a)}\!\left[\operatorname{sign}\Delta_\theta^{i \to c}(h, a; \delta) = \operatorname{sign}(\delta)\, s_{i \to c}\right]$$

Only windows where the shift actually alters the plan and moves the forecast by more than $10^{-3}\sigma_c$ (the median absolute deviation of state channel $c$) are counted; mode-conditional mechanisms (such as HVAC heating vs. cooling setpoints) are scored only on windows spending at least half their steps in that mode. $\mathrm{MC}=1$ indicates perfect agreement and $0.5$ indicates chance.

**4. Directional Supervision: A lightweight counterfactual sign penalty without changing the network**

Because observational confounding resides in the data rather than the architecture, every design combination fails MC on most datasets. The authors therefore augment the best benchmark configuration (AE–Gate–Instant) with a directional supervision loss. Since the backbone is plan-blind, it runs only once per batch to produce $\widehat{z} = B_\theta(E(h))$; the fusion adapter $G_\theta$ and frozen decoder $D$ then run on both the factual plan $a$ and an upward quantile-shifted plan $\tau_{i,\delta}a$ (with $\delta \sim \mathcal{U}(0.05, 0.30)$ sampled per batch; downward shifts are never trained on and reserved for evaluation), yielding the decoded response $d_{k,c}^p = [\widehat{y}^+ - \widehat{y}]_{k,c}$.

Across the set $\mathcal{P}_b$ of eligible mechanisms in the batch, directional supervision penalizes the wrong-signed fraction of the response mass:

$$\mathcal{L}_{\mathrm{dir}} = \frac{1}{|\mathcal{P}_b|}\sum_{p \in \mathcal{P}_b} \frac{\left\langle \operatorname{relu}(-s\, d_{k,c}^p) \right\rangle_p}{\operatorname{sg}\!\left(\left\langle |d_{k,c}^p| \right\rangle_p\right) + \varepsilon}, \qquad \mathcal{L} = \mathcal{L}_{\mathrm{forecast}} + \rho\, \mathcal{L}_{\mathrm{dir}}$$

where $\operatorname{sg}$ stops gradients and $\varepsilon = 10^{-6}$. Applying the penalty after decoding aligns directly with observation-space mechanisms; normalizing by total response magnitude makes $\mathcal{L}_{\mathrm{dir}}$ dimensionless so a single weight $\rho=0.1$ transfers across datasets with different scales; and detaching the denominator ensures gradients suppress wrong-signed responses rather than inflating right-signed magnitudes.

### Loss & Training
All 5,040 distinct forecasting runs share a single un-tuned protocol: context $L=256$, horizon $H=16$, stride 80, an 80%/20% system-level split (temporal split for the single-plant Wastewater dataset), Adam with learning rate $10^{-3}$, no weight decay, batch size 128, gradient clipping at norm 1, learning-rate halving after 5 stagnant epochs, and early stopping after 20 stagnant epochs (up to 100 epochs). The AE and VAE codecs ($d_x \to 64 \to 32 \to 64 \to d_x$ ReLU MLPs) are pretrained once per dataset on state channels, frozen, and shared across all five seeds (VAE KL weight $10^{-3}$, posterior mean at forecast time). Directional supervision fixes $\rho=0.1$ from a three-backbone Greenhouse pilot and keeps early stopping strictly on $\mathcal{L}_{\mathrm{forecast}}$.

## Key Experimental Results

### Main Results
Three one-factor-at-a-time sweeps are run across 8 datasets (65,644 held-out windows), 7 backbones, and 5 seeds (Tables 3, 7, 8, and 10). Experiment 1 fixes Concat + Instant to compare prediction spaces; Experiment 2 fixes AE + Instant to compare fusion adapters; Experiment 3 fixes AE + Gate/FiLM-0 to compare plan encoders.

| Sweep Axis | Option | Mean Rank ↓ | $\Delta$MAE vs. Ref. | Datasets Won | 5-Dataset Mean MC ↑ |
|------------|--------|-------------|----------------------|--------------|---------------------|
| Prediction Space | Observation (ref.) | 2.52 | – | – | **0.59** |
| Prediction Space | **AE (frozen)** | **1.93** | **-9.87%** | **8/8** | 0.57 |
| Prediction Space | VAE (frozen) | 1.95 | -7.54% | 7/8 | 0.55 |
| Prediction Space | JEPA (joint) | 3.61 | +20.21% | 0/8 | 0.54 |
| Plan Fusion | Concat (ref.) | 5.70 | – | – | **0.57** |
| Plan Fusion | None (no plan) | 4.89 | +5.73% | 0/8 | – |
| Plan Fusion | Res / Res-0 | 3.43 / 3.66 | -11.73% / -11.62% | 8/8 | 0.55 / 0.52 |
| Plan Fusion | FiLM-0 | 2.91 | -12.58% | 8/8 | 0.53 |
| Plan Fusion | **Gate** | **2.52** | **-12.73%** | **8/8** | 0.54 |
| Plan Fusion | X-attn | 4.89 | -7.27% | – | 0.46 |
| Plan Encoding | Instant (ref.) | 2.79 | – | – | 0.54 |
| Plan Encoding | Decay | 2.40 | -0.81% | 4/8 | 0.53 |
| Plan Encoding | **Conv** | **2.06** | **-2.20%** | 4/8 | **0.56** |
| Plan Encoding | Attn | 2.74 | -1.15% | 3/8 | 0.53 |

### Ablation Study
Starting from AE–Gate–Instant, directional supervision (+DS) penalizes 12 of the 21 declared mechanisms while holding out 9 mechanisms and using Wastewater (0 penalized mechanisms) as a null control (Tables 12 and 13, averaged over 35 backbone-seed runs per dataset).

| Dataset | Penalized Mech. | Gate MAE | +DS MAE | Median $\Delta$MAE | Representative MC (Gate → +DS, $\delta=+0.1$) |
|---------|-----------------|----------|---------|--------------------|------------------------------------------------|
| Greenhouse | 3 | 0.0632 | 0.0639 | +0.03% | windward vent→air temp.: 0.196 → **1.000**; leeward vent→air temp.: 0.653 → **1.000** |
| PleiaData | 1 | 0.0205 | 0.0198 | -1.54% | heating setpoint→indoor temp.: 0.606 → **1.000** |
| PREDIST | 2 | 0.1641 | 0.1641 | +0.35% | valve→flow: 0.966 → **1.000**; valve→heat power: 0.969 → **1.000** |
| VitalDB | 2 | 0.0313 | 0.0312 | -0.07% | propofol→BIS: 0.218 → **1.000**; propofol→MAP: 0.574 → **1.000** |
| MIMIC-Cardio | 4 | 0.0543 | 0.0542 | -0.15% | norepinephrine→MAP: 0.150 → **1.000**; FiO2→SpO2: 0.194 → **1.000** |
| Wastewater (null) | 0 | 0.1500 | 0.1498 | +0.00% | No penalized mechanisms; confirms training parity with Gate |
| **Pooled (210 runs)** | **12** | **0.0806** | **0.0805** | **-0.05%** | All 12 penalized mechanisms average **1.000** (lowest single run: 0.991) |

### Key Findings
- **Frozen latent space and output gated fusion drive accuracy gains**: Frozen AE cuts MAE by 9.87% over observation space and wins on all 8 datasets, whereas jointly trained JEPA degrades MAE by 20.21% (0/8), showing that representation stability matters more than end-to-end latent shaping. At the fusion stage, Gate (-12.73%) and FiLM-0 (-12.58%) outperform input concatenation on all 8 datasets while differing by only 0.17%, and both beat the much heavier cross-attention adapter X-attn (113k parameters, -7.27%).
- **Explicit plan memory brings no universal gain**: Conv achieves a modest 2.20% overall improvement over Instant, but only wins on 4 of 8 datasets and shows virtually no benefit on clinical datasets, indicating that the history summaries supplied to output adapters already capture most needed context.
- **Accuracy and mechanism consistency diverge sharply, with mode collapse on conditional actuators**: Except for PREDIST (where actuator-to-flow and setpoint-to-temperature correlations already align with physics, MC 0.88–0.99), every architectural option scores near or below 0.50 chance on the other four datasets, dropping to 0.15–0.41 on clinical data. On PleiaData, heating (+) and cooling (-) setpoint consistencies are strongly anticorrelated across cells ($\rho=-0.86$), with only 21 of 506 runs getting both right—evidence of a single mode-independent sign.
- **Directional supervision is exact where applied but does not transfer to unpenalized mechanisms**: All 12 supervised mechanisms reach 1.000 mean MC under both upward shifts and unseen downward shifts ($\delta=-0.1$) with negligible MAE change (-0.05%). However, none of the 9 held-out mechanisms improve meaningfully, and three degrade (PleiaData cooling setpoint drops from 0.373 to 0.000; remifentanil→MAP from 0.284 to 0.156; vasopressin→MAP from 0.531 to 0.182), confirming that the penalty enforces only the signs explicitly supplied.
- **Auxiliary pre-fusion supervision hurts full-model and rollout accuracy (Appendix G)**: Adding observation-space MSE to the pre-fusion backbone output ($\lambda=0.1$) reduces bypass MAE by 44.73% but worsens fused 16-step MAE by +1.75% and autoregressive rollout MAE (steps 49–64) by +1.19%.

## Highlights & Insights
- **First controlled world-model architecture benchmark on real-action time series**: Covering 12,205 systems across engineered infrastructure and clinical care with seven diverse backbones, the study demonstrates that frozen AE + plan-blind backbone + output Gate/FiLM-0 generalizes across backbones and even scrambles backbone rankings relative to input concatenation (Kendall $\tau = 0.05$ between None and Concat).
- **Clear diagnosis of the accuracy-mechanism divergence**: Inverted drug responses in clinical forecasting are not caused by insufficient model capacity or missing attention mechanisms, but by closed-loop observational confounding; consequently, fixing the objective via a dimensionless, stop-gradient sign penalty in decoded space succeeds where every architectural sweep fails.
- **Highly transferable, zero-inference-overhead regularization**: Reusing the plan-blind backbone output requires only one lightweight adapter-plus-decoder pass per mechanism during training and zero extra cost at inference. The combination of in-distribution quantile perturbations and dimensionless wrong-sign mass normalization can be directly ported to energy dispatch, price-elasticity forecasting, and industrial process control.

## Limitations & Future Work
- **Author-acknowledged limitations**: Directional supervision constrains only the sign of continuous-action responses—not effect magnitudes or safety bounds—and does not yet cover discrete event actions (such as meals and insulin injections in CGM datasets). Moreover, declared pharmacological signs are simplified qualitative directions, and any misspecified sign will be faithfully enforced by the penalty.
- **Experimental and methodological limitations**: Evaluation uses a fixed 16-step horizon, which cannot capture slow mechanisms whose physical delay exceeds the forecast window (as seen in Wastewater phosphate precipitation, excluded after evaluation because its lag exceeds 32 minutes). In addition, supervising only one operating mode (PleiaData heating) collapses the held-out opposite mode (cooling) to 0.000, showing that the adapter still lacks true mode-conditional disentanglement.
- **Concrete next steps**: Extending directional supervision to discrete event interventions (event-present vs. event-absent counterfactual pairs), calibrating response magnitudes under multi-step closed-loop control, and enforcing paired mode-conditional constraints when a single actuator reverses sign across operating regimes.

## Related Work & Insights
- **vs TimeXer / TiDE / ChronosX (covariate-aware forecasters)**: Prior forecasters inject covariates at the input or via architecture-specific attention and evaluate only forecast error. By holding seven backbones fixed, this paper shows that keeping the backbone plan-blind and applying Gate/FiLM-0 modulation in a frozen AE latent space cuts MAE by 12.7% over input concatenation while exposing a severe mechanism-consistency blind spot.
- **vs Physics-Informed Neural Networks (PINNs) & Monotonic Networks**: PINNs require explicit governing differential equations and monotonic networks (e.g., CMNN) hard-code sign constraints into network weights. Directional supervision requires only weak qualitative sign priors and works as a soft loss on arbitrary black-box backbones without changing the architecture, though it does not guarantee strict monotonicity.
- **vs Longitudinal Causal Effect Models (Causal Transformer / CRN)**: Observational counterfactual estimators attempt to recover treatment effects by debiasing representations from data alone. This paper demonstrates that under strong closed-loop feedback (such as ICU drug titration), purely observational fitting easily learns inverted signs, making explicit sign supervision a pragmatic alternative when domain directions are known.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly formalizes time series world models, systematically maps their design space on real-action data, and resolves accuracy-mechanism divergence with an elegant loss.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 5,040 forecasting runs across 8 real-world datasets, 7 backbones, and 5 seeds, backed by bootstrap confidence intervals, a null control, and full held-out failure analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Disciplined, transparent, and self-contained, with exact formulas, unified hyperparameters, and candid reporting of post-hoc exclusions and negative transfer on held-out mechanisms.
- Value: ⭐⭐⭐⭐⭐ Provides a reusable benchmark, counterfactual evaluation probe, and plug-and-play training objective for industrial control, clinical dynamics, and time series world modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Beyond Accuracy: Are Time Series Foundation Models Well-Calibrated?](../../ICLR2026/time_series/beyond_accuracy_are_time_series_foundation_models_well-calibrated.md)
- [\[ICLR 2027\] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode.md)
- [\[ICLR 2027\] TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)
- [\[ICML 2026\] Building Social World Models with Large Language Models](../../ICML2026/time_series/building_social_world_models_with_large_language_models.md)
- [\[NeurIPS 2025\] Diffusion Transformers as Open-World Spatiotemporal Foundation Models](../../NeurIPS2025/time_series/diffusion_transformers_as_open-world_spatiotemporal_foundation_models.md)

</div>

<!-- RELATED:END -->
