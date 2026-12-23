---
title: >-
  [Paper Note] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models
description: >-
  [ICLR 2027][Time Series][Data Contamination Auditing] TSFMAudit detects pretraining contamination in time series foundation models via probe-time adaptation efficiency debiased against unexposed reference models under conservative FP-0 calibration.
tags:
  - ICLR 2027
  - Time Series
  - Time Series Foundation Models
  - Data Contamination Auditing
  - Probe Adaptation Dynamics
date: 2026-12-19
content_hash: 523a4dbf18b67159
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/) for clean math rendering, diagrams, and cross-venue search.

# TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models

**Conference**: ICLR 2027  
**arXiv**: [2605.26161](https://arxiv.org/abs/2605.26161)  
**Code**: [https://github.com/kkevin117/TSFMAudit](https://github.com/kkevin117/TSFMAudit)  
**Area**: Time Series  
**Keywords**: time series foundation models, data contamination auditing, probe adaptation dynamics, reference-based debiasing, FP-0 calibration  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/](https://en.papernotes.org/ICLR2027/time_series/tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode/)  

## TL;DR
To audit pretraining data contamination in time series foundation models (TSFMs), TSFMAudit measures probe-time adaptation efficiency—fast loss reduction with small backbone parameter displacement—debiased against a suite of reference models without time-series pretraining exposure, consistently outperforming 10 LLM-adapted baselines across 6 TSFMs and 187 datasets.

## Background & Motivation
Time series foundation models (TSFMs) have achieved strong zero-shot forecasting across domains such as finance, transportation, and healthcare, yet both their pretraining corpora and major evaluation suites (e.g., GIFT-Eval, Monash, TSFM-Bench) draw heavily from overlapping public repositories. Contamination in time series is often unintentional and hard to trace: the same underlying signal can reappear after rescaling, renaming, or rewindowing while retaining nearly identical temporal dynamics (for instance, Monash's `Elecdemand` is a $1/1000$-scaled subset of Australian Electricity Demand), artificially inflating zero-shot benchmark scores.

Although contamination auditing is well studied in large language models (LLMs)—spanning n-gram overlap checks, memorization extraction, perplexity tests, and shadow-model membership inference attacks (MIAs) such as LiRA—these techniques fail to transfer cleanly to TSFMs. Time series are continuous and heterogeneous, rendering exact discrete matching brittle, while pretraining corpora are typically only partially documented. Static loss or perplexity criteria are equally unreliable because intrinsically smooth or strongly seasonal series yield low error even without prior exposure, and training multiple shadow TSFMs at pretraining scale is computationally prohibitive.

This paper reframes contamination auditing around fine-tuning learning dynamics rather than static loss or corpus matching: if a candidate TSFM has already encoded predictive structure specific to an audited dataset during pretraining, probing it via fine-tuning produces unusually efficient adaptation—rapid loss reduction accompanied by minimal backbone movement. To prevent intrinsically easy datasets from mimicking contamination, **Core idea: extract probe-time adaptation efficiency (relative loss drop divided by backbone parameter displacement) from the candidate model, debias it via elementwise differences and ratios against unexposed reference models, and apply conservative zero-false-positive (FP-0) calibration for dataset-level contamination decisions.**

## Method

### Overall Architecture
TSFMAudit structures dataset-level contamination auditing as a three-stage pipeline: probe fine-tuning, reference-based debiasing, and conservative threshold calibration. Given a candidate TSFM and an audited dataset, both the candidate and a reference suite of four models with no time-series pretraining exposure undergo an identical $T_{\mathrm{probe}}$-epoch fine-tuning protocol, logging per-epoch loss and backbone displacement traces. These traces are converted into relative candidate-reference difference and ratio features and scored by a lightweight epochwise logistic regression model; finally, the best probe epoch is chosen by validation MCC and thresholded under a strict FP-0 rule to produce a binary contamination decision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate TSFM + Audited Dataset<br/>+ 4 Unexposed Reference Models"] --> B["Probe Adaptation Traces & Efficiency<br/>10-Epoch Shared Fine-Tuning Protocol"]
    B --> C["Reference-Based Debiasing & Scoring<br/>Per-Epoch Difference & Ratio Features"]
    C --> D["Epoch Selection & FP-0 Calibration<br/>Val MCC Epoch + Max Clean Score Threshold"]
    D --> E["Dataset-Level Contamination Score<br/>& Binary Audit Decision"]
```

### Key Designs

**1. Probe Adaptation Traces & Efficiency: Capturing low-movement fast adaptation**

Static pre-probe loss $\ell_0$ conflates memorization with intrinsic predictability, frequently flagging clean seasonal datasets as leaked. TSFMAudit instead probes the candidate model on the audited dataset for $T_{\mathrm{probe}} = 10$ epochs of AdamW fine-tuning—resetting the model to the same initial checkpoint before each dataset and applying context-wise z-score normalization to every lookback-target window so dynamics remain comparable across scales. At each epoch $t$, it records the forecasting MSE loss $\ell_t$ and the cumulative $\ell_2$ backbone parameter displacement $w_t = \|\bm{\theta}^{\mathrm{bb}}_t - \bm{\theta}^{\mathrm{bb}}_0\|_2$.

To quantify fast error reduction with small weight movement, TSFMAudit computes the relative loss drop $d_t$ and adaptation efficiency $a_t$ at each probe epoch $t$:

$$d_t = \frac{\ell_0 - \ell_t}{\ell_0 + \varepsilon_{\ell}}, \qquad a_t = \frac{d_t}{w_t + \varepsilon_{\mathrm{ae}}}$$

where $\varepsilon_{\ell}, \varepsilon_{\mathrm{ae}} > 0$ are numerical stabilizers (default $10^{-6}$). Packing the three signals yields the per-epoch trace summary $\mathbf{x}_t(\mathcal{D}) = [w_t, d_t, a_t]$. When a model has previously internalized a dataset's dynamics during pretraining, minor parameter adjustments suffice to drive down forecasting error, elevating $a_t$; feature ablation confirms $a_t$ is the single most informative auditing signal.

**2. Reference-Based Debiasing & Scoring: Separating contamination from dataset easiness**

Even adaptation efficiency is confounded by dataset difficulty, since a trivial series allows any model to adapt quickly. Following the counterfactual logic of reference-based tests like ConStat, TSFMAudit assembles a reference suite $\mathcal{R}$ of four models with zero time-series pretraining exposure: randomly initialized `ScratchCNN` and `ScratchTransformer` trained from scratch, a non-parametric statistical anchor `Stat` (aggregating methods such as ETS), and `VisionTS`, a forecaster built on a natural-image masked autoencoder with no time-series pretraining corpus.

Probing each reference model $r \in \mathcal{R}$ under the exact same protocol produces reference trace summaries $\mathbf{x}_t^{(r)}(\mathcal{D})$. TSFMAudit then computes per-epoch elementwise differences and ratios between the candidate and each reference:

$$\bm{\Delta}_t^{(r)}(\mathcal{D}) = \mathbf{x}_t(\mathcal{D}) - \mathbf{x}_t^{(r)}(\mathcal{D}), \qquad \bm{\rho}_t^{(r)}(\mathcal{D}) = \mathbf{x}_t(\mathcal{D}) \oslash \left(\mathbf{x}_t^{(r)}(\mathcal{D}) + \varepsilon_{\mathrm{ref}}\mathbf{1}\right)$$

Concatenating these vectors across all references forms a $6|\mathcal{R}|$-dimensional debiased representation (`All Ref`; appending direct candidate dynamics yields `All Ref+Det`), which is fed into an epochwise logistic regression scorer $g_t$ with standard scaling, `liblinear` solver, and balanced class weights, fitted against observable documentation-based proxy labels $\widetilde{C}(f_{\bm{\theta}}, \mathcal{D}) \in \{0,1\}$. Combining convolutional, self-attention, statistical, and vision-pretrained references provides complementary difficulty counterfactuals that single references cannot match.

**3. Epoch Selection & FP-0 Calibration: Controlling false accusations under class imbalance**

Because memorization effects emerge at different rates across architectures, fixing a single probe epoch is suboptimal. TSFMAudit evaluates each epochwise scorer $\{g_t\}_{t=1}^{T_{\mathrm{probe}}}$ on a validation split and selects the epoch achieving the highest Matthews Correlation Coefficient (MCC) as the final scorer $g^{\ast}$.

To convert continuous risk scores into binary audit decisions, TSFMAudit adopts a conservative "do-not-accuse-the-innocent" rule: using only validation datasets known to be clean ($\mathcal{V}_{\mathrm{clean}}$), it sets the threshold $\tau$ to the highest score observed on clean validation pairs (the FP-0 protocol; more generally, FP-$k$ uses the $(k+1)$-st largest clean score):

$$\tau = \max_{\mathcal{D} \in \mathcal{V}_{\mathrm{clean}}} g^{\ast}\!\left(\{\bm{\Delta}_t^{(r)}(\mathcal{D}), \bm{\rho}_t^{(r)}(\mathcal{D})\}_{r=1}^{|\mathcal{R}|}\right)$$

A pair is flagged as contaminated only when its score strictly exceeds $\tau$. While conservative calibration trades away some recall, it enforces zero false positives on the clean calibration set, matching the high cost of false contamination accusations in benchmark auditing.

### Loss & Training
Probing uses MSE forecasting loss with AdamW (weight decay $0.01$, gradient norm clipping at $1.0$), batch size $4$, lookback/horizon $(L, H) = (128, 24)$, and $T_{\mathrm{probe}} = 10$ epochs; the learning rate is $10^{-3}$ by default and $10^{-4}$ for `TimesFM2.0` for stability. Evaluation runs over 30 repeated calibration/test splits with `group_split=family` so related dataset variants stay on the same side of each split, and calibration splits sample roughly 80% of clean pairs with a 1:1 leaked-to-clean ratio.

## Key Experimental Results

### Main Results
Evaluated across 6 candidate TSFMs (`Chronos`, `TiRex`, `TimesFM2.0`, `Kairos`, `Moirai1`, `Moirai2`) and 137 filtered datasets from GIFT-Eval and GIFT-Eval Pretrain under FP-0 calibration and family-aware splits (30 repeats, Model-MACRO average):

| Family | Method | MCC $\uparrow$ | Macro-F1 $\uparrow$ | Bal.Acc $\uparrow$ |
|--------|--------|----------------|---------------------|--------------------|
| Static baselines | Raw Loss ($\ell_0$) | $0.044 \pm 0.123$ | $0.342 \pm 0.255$ | $0.528 \pm 0.054$ |
| Static baselines | Loss Drop Rate ($d_{T_{\mathrm{probe}}}$) | $0.055 \pm 0.070$ | $0.346 \pm 0.217$ | $0.522 \pm 0.061$ |
| LiRA-inspired | LiRA Ratio (VisionTS, best) | $0.012 \pm 0.030$ | $0.334 \pm 0.184$ | $0.501 \pm 0.037$ |
| Frequency baseline | TS MinK FFT ($K=30\%$, best) | $0.015 \pm 0.113$ | $0.339 \pm 0.244$ | $0.512 \pm 0.030$ |
| Dynamics baseline | Candidate-only dynamics (No Ref) | $0.032 \pm 0.061$ | $0.411 \pm 0.113$ | $0.539 \pm 0.056$ |
| TSFMAudit (ours) | + ScratchCNN | $0.087 \pm 0.125$ | $0.453 \pm 0.140$ | $0.560 \pm 0.078$ |
| TSFMAudit (ours) | + VisionTS | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | $0.548 \pm 0.054$ |
| TSFMAudit (ours) | All Ref+Det | $0.102 \pm 0.116$ | $0.510 \pm 0.078$ | $0.589 \pm 0.085$ |
| TSFMAudit (ours) | **All Ref** | **$0.125 \pm 0.090$** | **$0.521 \pm 0.077$** | **$0.603 \pm 0.063$** |

### Ablation Study
Comparison of debiasing representations (Table 3) and individual probe-time feature families (Table 4) under the same FP-0 Model-MACRO protocol:

| Ablation Axis | Config | MCC $\uparrow$ | Macro-F1 $\uparrow$ | Note |
|---------------|--------|----------------|---------------------|------|
| Debiasing mode | $X_c$ only (no debiasing) | $0.032 \pm 0.061$ | $0.411 \pm 0.113$ | Candidate-only dynamics, biased by dataset easiness |
| Debiasing mode | $X_{\mathrm{diff}}$ ($X_c - X_r$) | $0.038 \pm 0.058$ | $0.425 \pm 0.095$ | Additive contrast improves over raw candidate trace |
| Debiasing mode | $X_{\mathrm{ratio}}$ ($X_c / X_r$) | $0.048 \pm 0.065$ | $0.442 \pm 0.088$ | Strongest single mode via scale-normalized comparison |
| Debiasing mode | $X_{\mathrm{inter}}$ ($X_c \odot X_r$) | $0.025 \pm 0.048$ | $0.398 \pm 0.102$ | Multiplicative interaction degrades performance |
| Debiasing mode | Full concat (all) | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | Complementary relative views perform best |
| Probe feature | Loss | $0.021 \pm 0.045$ | $0.385 \pm 0.098$ | Raw loss trajectory alone is weak |
| Probe feature | Loss drop rate | $0.028 \pm 0.052$ | $0.392 \pm 0.105$ | Conflates leakage with easy datasets |
| Probe feature | Parameter displacement | $0.018 \pm 0.041$ | $0.378 \pm 0.095$ | Weakest standalone, acts as complementary denominator |
| Probe feature | Adaptation efficiency | $0.045 \pm 0.068$ | $0.418 \pm 0.112$ | Strongest individual feature, confirming core hypothesis |
| Probe feature | Full dynamics (all) | $0.056 \pm 0.070$ | $0.458 \pm 0.086$ | Combining all trace signals achieves best result |

In a label-free deployment test on the fresh external TIME benchmark (50 datasets per candidate, 300 pairs total) reusing the main experiment's calibrated `All Ref` scorer and FP-0 threshold without any retraining, TSFMAudit reports a pooled non-leakage rate of **97.33%** (one-sided 95% lower bound 95.24%, with Kairos, Moirai2, and TimesFM2.0 all at 100.0%), substantiating TIME's claim as an uncontaminated evaluation suite.

### Key Findings
- **Static-loss and LLM-adapted baselines nearly fail**: Raw Loss, LiRA Ratio variants, and frequency-domain Min-K% FFT all yield MCC near zero or negative (at most 0.055), confirming that static likelihoods and residual spectra cannot reliably separate contamination from intrinsic series predictability.
- **Adaptation efficiency and ratio debiasing drive the gains**: `Adaptation efficiency` is the strongest standalone feature (0.045 MCC), and dropping displacement/efficiency features to a loss-only variant cuts `All Ref` Pair-MICRO MCC from 0.498 down to 0.372. Scale-normalized ratio features ($X_{\mathrm{ratio}}$) outperform additive or multiplicative alternatives, and pooling all four references (`All Ref`) raises Model-MACRO MCC to 0.125 and Pair-MICRO MCC to 0.498.
- **Robust to value normalization and moderate probe lengths**: On value-normalized duplicates, `All Ref` still retains Pair-MICRO MCC 0.415 and Macro-F1 0.642, showing that TSFMAudit detects shared underlying signal structure rather than verbatim raw values. Probe-length sweeps show performance plateaus around $T_{\mathrm{probe}} \in [6, 8]$, making 10 epochs a stable default.
- **Reference effectiveness varies by candidate architecture**: Per-candidate ablations show `TiRex` gains most from `ScratchCNN` (MCC jumping from roughly -0.02 to ~0.27), while `Moirai2` benefits most from `VisionTS`, explaining why combining heterogeneous references in `All Ref` consistently outperforms any single reference.

## Highlights & Insights
- **First dedicated contamination auditing framework for TSFMs**: Clearly identifies why discrete-token and shadow-model LLM auditing techniques break on continuous, rescalable time series, and establishes a formal dataset-level auditing objective and evaluation suite across 6 TSFMs and 187 datasets.
- **Measuring memorization through optimization geometry**: Defining adaptation efficiency as relative loss reduction per unit backbone $\ell_2$ displacement turns prior exposure into a clean, scale-invariant behavioral signature rather than relying on fragile absolute error thresholds.
- **Low-cost counterfactual debiasing without shadow pretraining**: Pairing from-scratch lightweight forecasters (`ScratchCNN`, `ScratchTransformer`), statistical anchors (`Stat`), and a cross-modal vision-pretrained model (`VisionTS`) eliminates the prohibitive cost of retraining shadow TSFMs; this unexposed-reference strategy transfers naturally to audio, video, and scientific foundation model auditing.

## Limitations & Future Work
- **Noisy documentation-based proxy supervision and severe class skew**: True pretraining corpora are rarely fully disclosed, so $\widetilde{C}=0$ only means "not documented" rather than guaranteed absence; extreme skew (e.g., `Moirai1` has only 5 documented-clean datasets out of 137) increases FP-0 threshold variance and keeps absolute Model-MACRO MCC modest (0.125).
- **White-box fine-tuning requirement and probe overhead**: Running 10 epochs of gradient updates requires weight access, preventing direct auditing of closed API-only TSFMs and incurring nontrivial compute when auditing very large models over hundreds of datasets.
- **Concrete next steps**: Probing lightweight adapters (e.g., LoRA) or selected backbone layers could cut auditing cost while preserving adaptation-efficiency signals, and controlled synthetic contamination injection experiments would provide exact ground-truth leakage ratios $C \in [0,1]$ for tighter sensitivity benchmarking.

## Related Work & Insights
- **vs ConStat (Dekoninck et al., 2024)**: ConStat uses reference-model performance comparisons to factor out benchmark difficulty in LLMs; TSFMAudit adopts the reference-debiasing principle but replaces static evaluation metrics with fine-tuning adaptation dynamics tailored to continuous time series.
- **vs LiRA (Carlini et al., 2022) & Min-K% (Shi et al., 2024)**: LiRA relies on expensive shadow-model ensembles for sample-level membership inference and Min-K% relies on low-probability discrete tokens; both collapse near chance MCC on TSFMs, whereas TSFMAudit operates at the dataset level using cheap unexposed references.
- **vs TSFM Leakage Studies (Meyer et al., 2026) & TIME (Qiao et al., 2026)**: Prior work diagnosed cross-source repackaging leakage in existing benchmarks or curated fresher datasets to avoid it; TSFMAudit provides the missing automated post-hoc auditor and empirically corroborates TIME's non-leakage claim.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic contamination auditing framework for TSFMs, pairing probe-time adaptation efficiency with unexposed reference debiasing.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation over 6 TSFMs, 187 datasets, 10 baselines, ablations, normalized duplicates, and label-free TIME deployment, though lacking controlled ground-truth leakage injection.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, transparent discussion of proxy-label limitations, and thorough appendix documentation of protocol details.
- Value: ⭐⭐⭐⭐☆ Delivers a practical, open-source white-box auditing tool that directly strengthens benchmark credibility for time series foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] WhatIf-Bench: Benchmarking Intervention-Aware Time Series Forecasting](whatif-bench_benchmarking_intervention-aware_time_series_forecasting.md)
- [\[ICLR 2026\] CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data](../../ICLR2026/time_series/cauker_classification_time_series_foundation_models_can_be_pretrained_on_synthet.md)
- [\[NeurIPS 2025\] SEMPO: Lightweight Foundation Models for Time Series Forecasting](../../NeurIPS2025/time_series/sempo_lightweight_foundation_models_for_time_series_forecasting.md)
- [\[NeurIPS 2025\] How Foundational are Foundation Models for Time Series Forecasting?](../../NeurIPS2025/time_series/how_foundational_are_foundation_models_for_time_series_forecasting.md)
- [\[ICLR 2027\] TimeVista: Exploring and Exploiting Vision-Language Models as Judges for Time Series Forecasting](timevista_exploring_and_exploiting_vision-language_models_as_judges_for_time_ser.md)

</div>

<!-- RELATED:END -->
