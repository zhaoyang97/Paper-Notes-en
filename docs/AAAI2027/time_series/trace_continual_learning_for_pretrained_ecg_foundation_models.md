---
title: >-
  [Paper Note] TRACE: Continual Learning for Pretrained ECG Foundation Models
description: >-
  TRACE uses frozen waveform features and label-wise analytic updates for replay-free ECG time-series classification, leading final Macro-AUC in all six benchmark settings.
tags:
  - AAAI 2027
  - Medical Imaging
  - ECG Time Series
  - Continual Learning
  - Multi-Label Classification
content_hash: db01dd40c3d2af96
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/trace_continual_learning_for_pretrained_ecg_foundation_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/trace_continual_learning_for_pretrained_ecg_foundation_models/) for clean math rendering, diagrams, and cross-venue search.

# TRACE: Continual Learning for Pretrained ECG Foundation Models

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.05106](https://arxiv.org/abs/2612.05106)  
**Code**: [https://github.com/IMLfsv/TRACE](https://github.com/IMLfsv/TRACE)  
**Area**: Time Series  
**Keywords**: ECG time series, multi-label classification, continual learning, analytic readout, multiscale waveforms  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/trace_continual_learning_for_pretrained_ecg_foundation_models/](https://en.papernotes.org/AAAI2027/time_series/trace_continual_learning_for_pretrained_ecg_foundation_models/)  

## TL;DR

TRACE combines frozen multiview ECG features, label-wise analytic accumulation, and decision-threshold adjustment for replay-free multi-label continual learning, achieving the highest final Macro-AUC across all six backbone–dataset combinations.

## Background & Motivation

A pretrained electrocardiogram (ECG) encoder extracts transferable features from recorded multilead waveforms, but a classification head trained once need not cover newly introduced labels. Several labels may apply to one record, and similar labels may differ only over a short waveform segment or in a particular lead. Task-level prompting assumes that task identity can resolve this local ambiguity. Under one fixed label order, the paper finds that even giving S-Prompt++ the true task identity yields uneven gains across tasks (Fig. 3, Tables 23–24).

Sequential parameter-efficient fine-tuning (PEFT) can change the features, but that puts previously accumulated second-order statistics and current samples in different coordinate systems. Freezing the encoder prevents that mismatch without guaranteeing that its features are sufficient. RanPAC gives more stable boundaries but trails a joint LoRA reference with access to all training tasks by 8.16 Macro-AUC percentage points in the motivating comparison (Fig. 4). Moreover, positive prevalence varies by label: a readout that ranks positive examples well does not necessarily make good binary decisions at one default threshold.

**Core idea: enrich the waveform features before the label stream begins, freeze their coordinates, and separate the ranking model learned from label-wise statistics from the threshold used for binary decisions.**

## Method

### Overall Architecture

TRACE maps recorded 12-lead ECG time series to fixed features and outputs continuous scores and binary predictions for all revealed labels without a task identity. Frozen Multi-Scale Expansion combines foundation-model views with waveform priors; at training time, Label-Wise Analytic Accumulation updates the readout using only current records and revealed targets. Rank-Preserving Target-Balanced Regression (Rank-TBR) supplies a default operating point, while Label-Wise Operating-Point Refinement (LOR) uses a shared offset selected on current validation data to obtain final thresholds.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["12-lead ECG"] --> F["Frozen Multi-Scale<br/>Expansion"]
    F --> A["Label-Wise Analytic<br/>Accumulation"]
    Y["Current revealed targets"] -.->|Training only| A
    A -->|Fitted readout and statistics| R["Rank-Preserving<br/>Target-Balanced Regression"]
    R --> L["Label-Wise Operating-Point<br/>Refinement"]
    V["Current validation set"] -.->|Threshold selection only| L
    F -->|Inference features| R
    L --> O["Scores and binary predictions<br/>for revealed labels"]
```

Inference records never update the accumulated statistics; the fitted state flows from the training stage to the readout. The learner neither replays historical records nor stores their instance-level features.

### Key Designs

**1. Frozen Multi-Scale Expansion: retain both record-level summaries and local waveform evidence**

Frozen Multi-Scale Expansion (FMSE) takes more than the backbone's final pooled output. The foundation anchor pools the sequence before it enters the Transformer; the shallow view pools the output of the first two frozen encoder blocks. The former retains features before deeper abstraction; the latter adds early context. Both branches use fixed projections, so revealing a new label does not shift the coordinates of earlier examples.

The Clinical Morphology Prior (CMP) summarizes rhythm, intervals, morphology, lead relationships, and signal quality. Missing or unreliable measurements are masked and set to zero. The Lead-Resolved Multiscale Modulus (LMM) provides local detail that the global summaries can lose: for each lead, it takes absolute responses to zero-mean filters of lengths 7, 15, 31, and 63 samples. It retains four temporal pooling values, the overall mean, and the standard deviation for each response. This gives 288 entries before projection without pooling different leads or scales together. The four views are L2-normalized separately, the shallow view and LMM are scaled by the same fixed weight $\alpha$, and the concatenation is normalized again. This prevents a high-dimensional branch from dominating the subsequent statistics merely through feature magnitude.

**2. Label-Wise Analytic Accumulation: count only supervision available since each label was revealed**

The raw readout is a ridge regression fitted separately for each label. Starting at the label's reveal stage, the learner accumulates its feature Gram matrix, feature–target cross-product sum, feature sum, total count, and positive count. The matrix captures second-order feature relations on records available to that label, and the cross-product sum supplies the fitting direction; together they give a closed-form solution. Labels revealed at different times can see the same current batch yet have different histories. A frozen map makes the statistics additive across stages; it does not give a new label access to supervision from before it was revealed.

**3. Rank-Preserving Target-Balanced Regression: transfer only the decision shift from a balanced reference**

A zero threshold on the raw ridge scores can overpredict positives. Rank-TBR uses accumulated positive prevalence to weight the positive and negative feature sums separately, subtracts them, and clips the resulting target statistics. It then fits a reference readout using the same Gram matrix. Replacing the raw readout with that reference could reorder samples; TRACE instead uses the accumulated first- and second-order statistics to fit the reference scores as a positive-slope affine function of the raw scores and takes only the shift needed to match its zero crossing:

$$
s^{\mathrm{rank}} = s^{\mathrm{raw}} + \delta_{\mathrm{TBR}},\qquad \delta_{\mathrm{TBR}} = b/a,\quad a>0.
$$

Here $a$ and $b$ are the fitted slope and intercept. An invalid or nonpositive slope triggers a fallback with no shift. All samples receive the same shift for a given label and stage, preserving within-label rankings while changing the default binary decision without a new threshold search.

**4. Label-Wise Operating-Point Refinement: estimate base thresholds from statistics and tune one validation offset**

LOR uses the positive prevalence and score mean and standard deviation accumulated since each label was revealed. Under a Gaussian approximation, these quantities define a label-specific base threshold: lower prevalence implies a higher base quantile. This approximation does not produce a probability for an individual sample. The method then searches for one shared residual offset on the current validation split to maximize Macro-F1, rather than fitting each label's threshold separately. Older labels without current validation positives can still get distinct base thresholds from accumulated statistics.

Rank-TBR shifts the mean by the same amount as the scores. LOR therefore shifts its threshold and its input scores equally, canceling the displacement in the comparison. Rank-TBR is a standalone default, not an additional gain required for final LOR predictions.

### A Worked Example

Consider two successive batches of records. Only label A is revealed in the first stage; label B arrives in the second. Even if the data constructor knows that a first-stage record is positive for B, the learner counts it as neither positive nor negative for B. In the second stage, it continues accumulating A's statistics and starts B's statistics using current records. On a subsequent test record, the learner extracts fixed features once, uses each label's analytic weights to score the record, and checks each score against the corresponding threshold. It can output both A and B. The example shows why the features can share coordinates even when the supervision statistics cannot simply be shared across labels.

### Loss & Training

Ridge regularization is used in the analytic solve; the backbone is not updated by back-propagation during the continual stream. Branch widths, $\alpha$, the ridge coefficient, and other fixed settings are selected on development data before the stream. Appendix C specifies that this offline selection includes the full label set at the last stage, unlike the online learner's revealed-only supervision. LOR's stage-wise search uses only current validation data and revealed targets, with 31 evenly spaced candidates on a predefined one-dimensional grid (Appendices B and J).

## Key Experimental Results

### Main Results

Table 1 uses 10 predefined label orders. PTB-XL's 23 subclasses are split into 10 stages, while Georgia's 67 labels and ECG-Arrhythmia's 94 labels are each split into 20 stages. Macro-AUC is averaged across tasks and labels, omitting task–label pairs without both positive and negative examples. Backward transfer (BWT) is the mean change in historical-task scores from introduction to the final stage; it can also reflect expanding label coverage in the main protocol (Appendices C and F).

| Backbone | Dataset | TRACE Final Macro-AUC (%) | RanPAC Final Macro-AUC (%) | Gain (percentage points) | TRACE BWT-AUC (%) |
|---|---|---:|---:|---:|---:|
| HuBERT-ECG | PTB-XL | 83.00 ± 0.85 | 74.72 ± 2.04 | +8.28 | 1.24 ± 0.91 |
| HuBERT-ECG | Georgia | 75.32 ± 1.43 | 69.23 ± 1.22 | +6.09 | 1.79 ± 2.22 |
| HuBERT-ECG | ECG-Arrhythmia | 81.61 ± 0.71 | 74.36 ± 0.71 | +7.25 | 2.01 ± 1.26 |
| ECG-FM | PTB-XL | 85.69 ± 0.14 | 83.34 ± 1.70 | +2.35 | −1.42 ± 0.77 |
| ECG-FM | Georgia | 86.00 ± 0.22 | 82.20 ± 0.51 | +3.80 | 0.33 ± 1.84 |
| ECG-FM | ECG-Arrhythmia | 90.70 ± 0.43 | 86.96 ± 1.33 | +3.74 | 0.66 ± 0.33 |

Values are means ± standard deviations, and gains are differences between means. The main-table baselines do not use FMSE, so the gap cannot be attributed entirely to the readout. In Table 15, giving RanPAC the same FMSE features raises its Macro-AUC on PTB-XL/HuBERT-ECG from the main-table 74.72% to 80.52%, still below TRACE's 83.00%. This comparison better separates feature access from the incremental readout.

### Ablation Study

Paper Table 2: PTB-XL/HuBERT-ECG, mean ± standard deviation. Macro-F1 here is task-balanced, not calculated per label after pooling all test records. Removing both operating-point adjustments leaves FMSE and the raw analytic readout in place.

| Config | Macro-AUC (%) | Macro-F1 (%) | BWT-F1 (%) |
|---|---:|---:|---:|
| Full TRACE | 83.00 ± 0.85 | 17.31 ± 1.19 | −11.72 ± 3.25 |
| Without CMP | 82.13 ± 0.79 | 17.13 ± 0.56 | −10.97 ± 2.73 |
| Without the shallow view | 82.59 ± 0.99 | 16.70 ± 0.55 | −11.09 ± 3.22 |
| Without LMM | 80.25 ± 1.51 | 16.47 ± 0.65 | −10.45 ± 2.67 |
| Without Rank-TBR and LOR | 83.01 ± 0.85 | 12.03 ± 0.53 | −9.62 ± 2.33 |
| Without Rank-TBR only | 83.00 ± 0.85 | 17.30 ± 1.13 | −11.55 ± 2.84 |
| Without LOR only | 82.99 ± 0.85 | 16.83 ± 0.77 | −11.60 ± 2.68 |

### Key Findings

- On PTB-XL with HuBERT-ECG, removing the Lead-Resolved Multiscale Modulus lowers Macro-AUC from 83.00% to 80.25%, the largest ranking drop in the table. Full FMSE gives the highest overall and minority-label AUC, but CMP plus LMM gets 78.69% on the hard subset, ahead of the full FMSE's 78.00% (Table 3).
- Removing both operating-point adjustments barely changes Macro-AUC but reduces final Macro-F1 by 5.28 percentage points. The full model's BWT-F1 is more negative, so better final-stage binary decisions are not evidence of improved historical-task retention.
- When the competing methods also use current validation data to set thresholds, final Macro-F1 on PTB-XL/HuBERT-ECG is 17.31% for TRACE, 16.84% for S-Prompt++, and 14.16% for RanPAC. The offline Joint Linear Probe is a reference at 37.69% (Table 12). In the separate default-rule comparison, TRACE scores 18.80% on ECG-FM/PTB-XL, slightly below S-Prompt++ at 18.97% (Table 13). The across-the-board AUC lead does not extend to F1.

## Highlights & Insights

- It is the supervision in fixed coordinates that must persist, not the historical waveforms. With FMSE held fixed on PTB-XL/HuBERT-ECG, current-stage-only fitting gives 62.59% Macro-AUC, cumulative statistics give 83.00%, and offline joint fitting gives 82.99% (Table 16). This supports retaining statistics but does not guarantee joint-fitting performance on other streams.
- Separating AUC from F1 clarifies whether an intervention affects feature ranking or thresholds. On other sensor streams with expanding label sets, comparing threshold strategies at fixed scores can help determine whether new features are needed.

## Limitations & Future Work

- All three streams are constructed from existing recordings, not prospectively evaluated under device or population change. Appendix D also reports overlap between pretraining corpora and downstream data sources; the results do not establish performance on sources unseen during pretraining.
- Replay-free does not mean small state. Label-wise Gram matrices have leading storage cost $O(Cd^2)$, where $C$ is the label count and $d$ the feature dimension. On PTB-XL/HuBERT-ECG, Appendix I reports 156.817 MiB of analytic state for TRACE and 25.227 MiB for RanPAC, excluding the shared backbone. This is a trade-off between persistent state and ranking performance.
- The Gaussian approximation and training prevalence may not reflect a changed score distribution. Future offline analyses could stratify operating-point stability by source and time and report retention on fixed label sets separately, without treating threshold gains as validated real-world outcomes.

## Related Work & Insights

- **vs RanPAC**: Both accumulate analytic statistics in frozen coordinates. RanPAC starts from backbone features and applies a fixed random expansion, while TRACE adds ECG waveform priors and accumulates label-wise statistics from reveal time. The shared-FMSE control is more informative about readout differences than the main table.
- **vs S-Prompt++**: Prompting depends on an inferred task branch; TRACE predicts revealed labels from shared features. Knowing the true branch did not reliably resolve ambiguity among similar labels, suggesting that better routing and better discriminative evidence are separate goals.

## Rating

- Novelty: 4/5. It combines fixed waveform priors, reveal-time accumulation, and the separation of ranking from thresholding to address the specific setting.
- Experimental Thoroughness: 4/5. Two backbones and three datasets include feature- and validation-matched controls, but no prospective evaluation.
- Writing Quality: 4/5. The motivating experiments connect clearly to the design, though the main table, fixed-order analyses, and F1 aggregation schemes require careful distinction.
- Value: 4/5. It provides a time-series continual-learning method without instance-level history and quantifies the additional state it requires.
