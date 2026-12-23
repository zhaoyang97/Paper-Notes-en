---
title: >-
  [Paper Note] GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring
description: >-
  [NeurIPS 2026][Time Series][Continuous Glucose Monitoring (CGM)] GlucoFM is a lightweight self-supervised foundation model for continuous glucose monitoring (CGM) that preserves observation masks on a 24-hour chronological grid, decomposes glucose dynamics into slow glycemic trends and short-term deviations via learnable causal filtering, and pretrains using dual JEPA-style latent objectives, outperforming existing general time-series and CGM-specific models across metabolic…
tags:
  - "NeurIPS 2026"
  - "Time Series"
  - "Continuous Glucose Monitoring (CGM)"
  - "Foundation Model"
  - "Dual-Stream Architecture"
  - "Joint-Embedding Predictive Architecture (JEPA)"
  - "Metabolic Phenotyping"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/) for clean math rendering, diagrams, and cross-venue search.

# GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30865](https://arxiv.org/abs/2605.30865)  
**Area**: Time Series  
**Keywords**: Continuous Glucose Monitoring (CGM), Foundation Model, Dual-Stream Architecture, Joint-Embedding Predictive Architecture (JEPA), Metabolic Phenotyping  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring/)  

## TL;DR
GlucoFM is a lightweight self-supervised foundation model for continuous glucose monitoring (CGM) that preserves observation masks on a 24-hour chronological grid, decomposes glucose dynamics into slow glycemic trends and short-term deviations via learnable causal filtering, and pretrains using dual JEPA-style latent objectives, outperforming existing general time-series and CGM-specific models across metabolic phenotyping and postprandial response forecasting.

## Background & Motivation
Continuous glucose monitoring (CGM) provides a dense window into human metabolic physiology, capturing fasting baselines, circadian rhythms, postprandial excursions, and transient fluctuations driven by nutrition, physical activity, psychological stress, and sensor characteristics. Moving beyond traditional type 1 diabetes management, CGM has increasingly expanded to type 2 diabetes, prediabetes, and normoglycemic populations, serving as an accessible digital biomarker for metabolic phenotyping, including diabetes risk assessment, insulin resistance, and beta-cell dysfunction. However, acquiring high-quality clinical ground truth labels requires invasive, costly, and protocol-heavy laboratory assessments, resulting in label scarcity and high cohort-specific variability that severely constrain fully supervised modeling.

Existing representation learning approaches predominantly fall into two paradigms, both of which exhibit fundamental structural limitations when applied to CGM. Generic time-series foundation models (such as Chronos and MOMENT) and prior CGM-specific models (such as GluFormer, CGM-LSM, and CGMformer) typically treat glucose traces as entangled single-stream 1D sequences, leaving multiscale physiological dynamics only implicitly modeled. In reality, CGM dynamics comprise slow-varying homeostatic trends governed by endogenous neuroendocrine regulation superimposed with sharp, transient deviations from meals or behavioral events. Furthermore, real-world CGM data suffer from irregular sampling frequencies (e.g., 5-minute Dexcom vs. 15-minute Abbott Libre) and frequent missingness from sensor dropouts, compressions, or warm-up periods. Common practices that rely on naive interpolation and raw-value autoencoding fail to distinguish real measurements from artifacts and risk overfitting high-frequency sensor noise.

To overcome these challenges, representation learning must explicitly respect multiscale glycemic physiology and observational sensor constraints without relying on artificial value reconstruction. **Core idea: align irregular CGM recordings onto a 24-hour chronological grid while preserving physical observation masks, decouple glucose dynamics into slow-trend and short-deviation streams via learnable causal Gaussian filtering, and pretrain a compact encoder via dual-stream JEPA latent prediction to produce reusable frozen representations for diverse metabolic tasks.**

## Method

### Overall Architecture
GlucoFM is designed to accommodate the multiscale physiological dynamics and sensing irregularity of CGM recordings, converting unaligned raw glucose readings into frozen 24-hour latent embeddings with high downstream transferability. The architecture comprises three sequential stages: mask-preserving chronological grid alignment with CGM-aware data augmentation, causal signal decomposition into dual-stream patch tokens with circular time encoding, and latent predictive pretraining based on a joint-embedding predictive architecture (JEPA).

During inference or downstream adaptation, unaligned daily CGM records are mapped onto the chronological grid, filtered, and tokenized; the frozen online encoder extracts compact daily representations without updating backbone weights. The extracted frozen features directly support downstream subject-disjoint linear probing for metabolic phenotyping or feed into lightweight MLP heads for postprandial glycemic response prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Irregular CGM Readings + Timestamps"] --> B["Chronological Grid Alignment & Observation Masking<br/>24h grid at 5-min intervals with explicit binary mask M"]
    B --> C["CGM-Aware Data Augmentation<br/>Baseline wander, compression drops, & structural decimation"]
    C --> D["Learnable Causal Gaussian Signal Decomposition<br/>Causal trend filtering decouples state and event streams"]
    D --> E["Dual-Stream Patch Tokenization & Circadian Encoding<br/>Hourly 12-step patch statistics + circular time embeddings"]
    E --> F["Dual-Objective JEPA Latent Predictive Pretraining<br/>Masked contextual representation (MCR) + Temporal dynamics (TD)"]
    F --> G["Downstream Frozen Embeddings<br/>Subject-disjoint linear probing & postprandial response prediction"]
```

### Key Designs

**1. Chronological Grid Alignment and CGM-Aware Augmentation: Preserving physical observation patterns without interpolation artifacts**

Because real-world CGM data originate from disparate commercial sensors with distinct native cadences (typically 5 minutes or 15 minutes) and frequent disconnections, conventional models rely on spline or linear interpolation, creating artificial smoothness. GlucoFM maps any incoming sequence onto a canonical 24-hour chronological grid with fixed spacing $\Delta t = 5$ minutes, yielding $L=288$ discrete steps. Using the earliest physical timestamp $t_1$, the absolute daily start index is calculated as $s = \lfloor (60 \cdot \text{hour}(t_1) + \text{minute}(t_1)) / \Delta t \rfloor$. The aligned input consists of glucose values $\hat{X} \in \mathbb{R}^L$ and an observation mask $M \in \{0, 1\}^L$, where $M_j = 1$ strictly when a genuine physical reading was recorded. Missing positions are filled only to assemble dense tensor shapes, while the binary mask $M$ is maintained across all computational stages to prevent models from learning ungrounded interpolation shortcuts.

During pretraining, two distinct CGM-specific augmentation families are injected on the fly. *Value perturbations* introduce low-frequency sinusoidal drift to simulate sensor baseline drift and inject brief negative dips to emulate nocturnal compression artifacts (falsely reported hypoglycemia when the user lies on the sensor). *Structural sparsification* randomly downsamples dense 5-minute recordings into 15-minute cadences and zeroes out contiguous blocks of observations to mimic sensor detachment and dropout, teaching the encoder invariance across device sampling protocols.

**2. Learnable Causal Dual-Stream Decomposition: Disentangling homeostatic baselines from transient excursions**

Glycemic dynamics reflect two superimposed physiological scales: slow-moving basal glycemic levels governed by continuous endocrine feedback, and rapid, high-frequency excursions caused by meals, physical activity, or acute stress. Rather than feeding an entangled sequence into a standard attention block, GlucoFM applies a learnable causal Gaussian filter $\text{Filter}(\hat{X}, M)$ to estimate the underlying slow-varying state. The smoothing filter's standard deviation $\sigma$ is treated as a trainable parameter, initialized at $\sigma = 6.0$ and strictly bounded within $[2.0, 12.0]$ grid steps (corresponding to a 10 to 60 minute temporal window). The filter is strictly causal, conditioning only on current and past observations to prevent future information leakage, and mask-aware, normalizing solely over valid measurements.

The decomposition yields low-frequency state components and high-frequency event residuals:
$$\hat{X}_{\mathrm{state}} = \mathrm{Filter}(\hat{X}, M), \qquad \hat{X}_{\mathrm{event}} = (\hat{X} - \hat{X}_{\mathrm{state}}) \odot M$$
The 288 steps are subsequently grouped into $P=24$ non-overlapping temporal patches of 12 steps (1 hour) each. The state stream encodes smoothed glucose trajectories and mask-aware patch-level summaries, while the event stream encodes residual deviations and rate-of-change statistics. Both streams project into unified patch tokens and incorporate circular time-of-day features:
$$\tau(i) = \left[\sin\left(\frac{2\pi i}{L}\right), \cos\left(\frac{2\pi i}{L}\right)\right]$$
which explicitly inject circadian phase awareness into the representation space.

**3. Dual-Objective JEPA Latent Predictive Pretraining: Non-reconstructive contextual and temporal dynamics modeling**

Reconstructing exact raw glucose values often biases models toward fitting high-frequency measurement noise or sensor drift. GlucoFM sidesteps input-space reconstruction by adopting a Joint-Embedding Predictive Architecture (JEPA), leveraging an online Transformer branch and an Exponential Moving Average (EMA) target branch across two complementary self-supervised objectives.

The first objective, **Masked Contextual Representation Learning (MCR)**, masks 50% to 60% of patch tokens in the online branch with learnable mask tokens. A 3-layer Transformer context encoder processes the masked sequence, while an identical EMA target encoder processes the uncorrupted input sequence. A light 1-layer Transformer predictor maps online context tokens to target representations, minimizing a mask-weighted Smooth L1 loss:
$$\mathcal{L}_{\mathrm{MCR}} = \frac{\sum_{i=1}^P w_i m_i^{\mathrm{mask}} \mathrm{SmoothL1}\left(Z_i^{\mathrm{pred}}, Z_i^{\mathrm{tgt}}\right)}{\sum_{i=1}^P w_i m_i^{\mathrm{mask}} + \epsilon}$$
where $w_i$ represents the proportion of valid physical measurements within patch $i$.

The second objective, **Temporal Dynamics Modeling (TD)**, explicitly enforces directional temporal evolution across decoupled representations. Given context-branch state and event tokens $(S_i, E_i)$ at patch $i$, two residual transition heads $g_S$ and $g_E$ predict the next patch's state and event latents:
$$\hat{S}_{i+1} = S_i + g_S([S_i, E_i, \tau_i]), \qquad \hat{E}_{i+1} = E_i + g_E([E_i, S_i, \tau_i])$$
Target latents $(S_{i+1}^{\mathrm{tgt}}, E_{i+1}^{\mathrm{tgt}})$ are extracted from the EMA target branch prior to global self-attention to avoid future information leakage. The transition loss is computed over valid adjacent transitions:
$$\mathcal{L}_{\mathrm{TD}} = \frac{1}{2}\left( \frac{\sum_{i=1}^{P-1} q_i \mathrm{SmoothL1}(\hat{S}_{i+1}, S_{i+1}^{\mathrm{tgt}})}{\sum_{i=1}^{P-1} q_i + \epsilon} + \frac{\sum_{i=1}^{P-1} q_i \mathrm{SmoothL1}(\hat{E}_{i+1}, E_{i+1}^{\mathrm{tgt}})}{\sum_{i=1}^{P-1} q_i + \epsilon} \right)$$
The final pretraining loss balances both terms equally: $\mathcal{L} = \mathcal{L}_{\mathrm{MCR}} + \mathcal{L}_{\mathrm{TD}}$.

### Loss & Training
GlucoFM adopts a compact architecture: the context and target encoders are 3-layer Transformers with hidden dimension 128, 4 attention heads, and feed-forward dimension 256. The predictor is a 1-layer Transformer. During pretraining, the model contains 0.72M trainable parameters (1.18M total including the EMA target branch). Pretraining runs for 120 epochs on a single NVIDIA H100 GPU with batch size 128, base learning rate $10^{-4}$, weight decay $10^{-2}$, and an isolated learning rate of $10^{-3}$ for the Gaussian filter bandwidth $\sigma$. The EMA momentum parameter $m$ is cosine-scheduled from 0.997 to 1.0. Following pretraining, the target branch and predictor are discarded, retaining solely the 0.72M frozen online encoder.

## Key Experimental Results

### Main Results
Pretraining was conducted on 109,066 hours of unlabeled CGM from 477 subjects across five cohorts. Downstream evaluation utilized subject-disjoint 5-fold cross-validation (repeated across 10 iterations) over four cohorts (CGMacros, ShanghaiT2DM, Stanford, and Hall) covering seven clinical phenotype tasks. All evaluations fit logistic regression probes on frozen daily embeddings. The table below presents task-averaged linear probing benchmarks against general time-series and CGM-specific foundation models.

| Category | Model | Params | PR-AUC (Avg) | ROC-AUC (Avg) | Macro-F1 (Avg) |
|---|---|---|---|---|---|
| General TS FM | Chronos-2 (small) | 28M | 50.1 | 59.2 | 55.1 |
| General TS FM | Chronos-2 (base) | 120M | 50.4 | 58.9 | 55.1 |
| General TS FM | MOMENT (small) | 40M | 51.4 | 59.9 | 55.9 |
| General TS FM | MOMENT (large) | 385M | 50.8 | 59.7 | 55.2 |
| General TS FM | Mantis | 8M | 55.5 | 63.9 | 58.4 |
| General TS FM | MantisV2 | 4.2M | 56.9 | 64.7 | 58.5 |
| External CGM FM | CGMformer | 0.85M | 54.1 | 62.1 | 57.5 |
| Retrained CGM FM | GluFormer (tiny) | 0.65M | 53.0 | 61.9 | 56.7 |
| Retrained CGM FM | GluFormer (base) | 135M | 52.3 | 60.0 | 56.2 |
| Retrained CGM FM | CGM-JEPA | 0.52M | 54.7 | 62.4 | 57.3 |
| Retrained CGM FM | X-CGM-JEPA | 0.52M | 54.6 | 62.1 | 56.9 |
| Proposed Method | **GlucoFM** | **0.72M** | **58.8** (+4.1) | **66.7** (+4.3) | **59.9** (+2.6) |

In postprandial glycemic response (PPGR) forecasting (evaluated on CGMacros across 874 meal events per sensor, predicting the subsequent 2-hour glucose trajectory from a frozen 24-hour pre-meal CGM representation enriched with 1-hour pre-meal readings, meal macronutrients, fasting glucose, and BMI), GlucoFM achieves the lowest error across all response endpoints:

| Response Endpoint (MAE ↓) | GluFormer (tiny) | CGMformer | CGM-JEPA | **GlucoFM (Ours)** | Relative Gain |
|---|---|---|---|---|---|
| Trajectory (mg/dL) | 24.23 | 24.15 | 22.90 | **21.88** | 4.5% |
| Positive iAUC (mg/dL·h) | 32.56 | 32.17 | 30.24 | **28.50** | 5.8% |
| Peak Rise (mg/dL) | 28.10 | 27.93 | 25.97 | **25.40** | 2.2% |
| Peak Time (min) | 31.81 | 32.06 | 31.38 | **30.31** | 3.4% |

### Ablation Study
Ablations on encoder architecture and pre-fusion probe analyses were conducted under identical training protocols:

| Encoder Variant | PR-AUC (%) | ROC-AUC (%) | Macro-F1 (%) | Note |
|---|---|---|---|---|
| Raw Input | 55.3 | 63.7 | 58.3 | Single-stream without decomposition |
| State Only | 55.6 | 63.7 | 57.9 | Conditioned only on low-frequency trends |
| Event Only | 51.8 | 60.1 | 55.6 | Conditioned only on high-frequency residuals |
| **Dual Stream** | **58.8** | **66.7** | **59.9** | **Full State-Event decomposition (Proposed)** |

Pre-fusion linear probing ($R^2$) on Dexcom recordings highlights complementary temporal content:
- **Hourly Glucose Level**: State tokens achieve $R^2 = 0.962$, vastly outperforming Event tokens ($0.401$, gap $0.561$);
- **5-min Absolute Rate of Change**: Event tokens achieve $R^2 = 0.888$, outperforming State tokens ($0.832$, gap $0.056$).

### Key Findings
- **Dual-stream decomposition captures orthogonal physiology**: Empirical probe analysis confirms that the causal Gaussian filter cleanly segregates long-term glycemic levels into state tokens and short-term volatility into event tokens. Merging them into a naive single stream incurs a 3.5% drop in downstream PR-AUC.
- **Temporal dynamics provide crucial transitional constraints**: Setting $\lambda_{\mathrm{TD}} = 0$ reduces task-averaged PR-AUC, demonstrating that static masked contextual prediction alone fails to capture temporal transition rules. Optimal performance is reached around $\lambda_{\mathrm{TD}} \in [0.6, 1.0]$.
- **Observation masks surpass artificial interpolation**: Enforcing explicit binary observation masks significantly outperforms traditional spline or linear interpolation baselines, preventing the model from fitting artificial interpolation artifacts.
- **Superior few-shot and cross-cohort transfer**: In low-data regimes (1–2 labeled subjects per class) and out-of-distribution transfers (such as Stanford $\rightarrow$ Hall), GlucoFM exhibits substantial performance leads over retrained baselines, proving the generalizability of its frozen representations.

## Highlights & Insights
- **Physiology-informed dual-stream architecture**: Rather than treating physiological time-series as arbitrary token sequences, GlucoFM embeds a learnable causal filter directly into the front end, separating homeostatic baseline shifts from postprandial deviations in a lightweight 0.72M footprint.
- **Reconstruction-free JEPA pretraining**: By predicting representations in latent space via EMA targets rather than reconstructing noisy sensor values, GlucoFM avoids over-indexing on non-physiological high-frequency sensor noise and compression dips.
- **Multitask composition from frozen representations**: The same frozen encoder excels at both static patient-level metabolic classification (e.g., insulin resistance, beta-cell dysfunction) and dynamic event-conditioned forecasting (PPGR) when composed with external contextual features.

## Limitations & Future Work
- **Limited cohort scale and sensor diversity**: The pretraining corpus (477 subjects) contains relatively few native 15-minute sampling records (e.g., Abbott Freestyle Libre), leading to minor performance dips on specific Libre-derived test sets like ShanghaiT2DM.
- **Isolated 24-hour temporal horizons**: The backbone models 24-hour windows independently; multiday subject representations currently rely on post-hoc pooling (mean/max) rather than native longitudinal attention spanning multiple weeks.
- **Free-living confounding factors**: Downstream postprandial evaluation assumes clean, logged meal events with known macronutrients; translating to unstructured free-living scenarios requires modeling concurrent unlogged physical activity, sleep disturbances, and behavioral noise.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GlucoFM-Bench: Benchmarking Time-Series Foundation Models for Blood Glucose Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_bench_benchmarking_time_series_foundation_models_for_blood_glucose_forec/)
- [\[NeurIPS 2026\] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling.md)
- [\[AAAI 2026\] DeepBooTS: Dual-Stream Residual Boosting for Drift-Resilient Time-Series Forecasting](../../AAAI2026/time_series/deepboots_dual-stream_residual_boosting_for_drift-resilient_time-series_forecast.md)
- [\[NeurIPS 2026\] Dynamic Dual-Feedback Conformal Inference for Time Series Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/dynamic_dual_feedback_conformal_inference_for_time_series_forecasting/)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)

</div>

<!-- RELATED:END -->
