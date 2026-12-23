---
title: >-
  [Paper Note] NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces
description: >-
  [NeurIPS 2026][Medical Imaging][EEG Foundation Models] NeuroAtlas establishes a comprehensive benchmark of 42 datasets and ~260k hours of EEG across clinical neurology and BCIs, evaluating 20 foundation and supervised models under a unified frozen-probe protocol to expose substantial intra-domain rank shifts, marginal gains over general time-series models, and susceptibility to non-neural confounds.
tags:
  - "NeurIPS 2026"
  - "Medical Imaging"
  - "EEG Foundation Models"
  - "Clinical Benchmarking"
  - "Seizure Detection"
  - "Sleep Staging"
  - "Brain-Computer Interfaces"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in/) for clean math rendering, diagrams, and cross-venue search.

# NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14698](https://arxiv.org/abs/2605.14698)  
**Area**: Medical Imaging  
**Keywords**: EEG Foundation Models, Clinical Benchmarking, Seizure Detection, Sleep Staging, Brain-Computer Interfaces  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in/](https://en.papernotes.org/NeurIPS2026/medical_imaging/neuroatlas_benchmarking_foundation_models_for_clinical_eeg_and_brain-computer_in/)  

## TL;DR
NeuroAtlas establishes a comprehensive benchmark of 42 datasets and ~260k hours of EEG across clinical neurology and BCIs, evaluating 20 foundation and supervised models under a unified frozen-probe protocol to expose substantial intra-domain rank shifts, marginal gains over general time-series models, and susceptibility to non-neural confounds.

## Background & Motivation
Electroencephalography (EEG) serves as an essential, non-invasive, and cost-effective window into brain electrophysiology across clinical domains such as epilepsy monitoring, sleep medicine, intensive care triage, and neural decoding for brain-computer interfaces (BCIs). However, practical deployment today is heavily fragmented: analytical pipelines are traditionally custom-tailored to specific patient cohorts, recording hardware, electrode montages (e.g., standard 10-20 system vs. bipolar derivations), referencing schemes, and sampling parameters. To overcome this fragmentation, numerous EEG foundation models (EEG-FMs, including BIOT, LaBraM, EEGPT, CBraMod, NeuroLM, and REVE) have been proposed, aiming to extract cross-domain, task-agnostic neural representations via large-scale self-supervised pretraining on diverse unlabeled scalp recordings.

Despite optimistic claims, existing benchmarks present an incomplete and potentially misleading assessment of current EEG-FM capabilities along three critical axes. First, **intra-domain generalization remains largely unexamined**: most existing benchmarks represent each clinical domain using a single isolated dataset (e.g., TUSZ for epilepsy or Sleep-EDF for sleep staging), obscuring how sensitive model rankings are to multi-center distribution shifts across devices, electrode configurations, and demographic cohorts. Second, **standard machine learning metrics diverge from real-world clinical utility**: aggregate scalar metrics such as window-level accuracy or AUROC mask severe clinical failure modes, including unmanageable false alarm rates in continuous long-term ICU seizure monitoring, disrupted macrostructural sleep hypnograms, and task-coupled non-neural artifacts (such as saccades and ocular micro-movements) driving artificial decoding success in BCIs. Third, **evaluation protocols fail to benchmark against viable model alternatives**: prior studies compare EEG-FMs almost exclusively against one another, omitting direct comparisons against general-purpose time-series foundation models (TS-FMs, such as Chronos, MOMENT, and Moirai) or domain-specific supervised pretrained networks, leaving the distinct empirical value of neurophysiology-specific pretraining unverified.

To rigorously address these gaps, this work presents NeuroAtlas, an expansive, clinically grounded benchmark spanning four primary clinical domains: epileptic seizure detection, sleep staging, brain-age estimation, and brain-computer interfaces. Spanning 42 public and managed-access cohorts totaling ~260,000 hours of continuous EEG recordings, NeuroAtlas evaluates 20 distinct models (29 parameter configurations) across three model families under a strictly controlled cross-subject setup. **Core idea: evaluate frozen foundation model representations using a unified linear probing protocol alongside clinically grounded, domain-specific evaluation metrics—including event-level false alarm curves, hypnogram macrostructure error, brain-age gap biomarkers, and non-neural artifact filtering—to rigorously isolate representation quality from fine-tuning confounds and quantify real-world clinical generalizability.**

## Method

### Overall Architecture
NeuroAtlas investigates whether latent representations extracted from pretrained backbones encode sufficient neurophysiological structure to support clinical downstream tasks when accessed via an elementary linear readout. To strictly decouple representation capacity from downstream task-specific head capacity or fine-tuning dynamics, every model backbone is maintained entirely frozen as a feature extractor. The overall evaluation pipeline consists of minimal shared filtering, model-specific condition harmonization, frozen feature extraction across temporal epochs, task-tailored linear or ridge regression probing, non-neural confound suppression, and leave-one-dataset-out (LODO) zero-shot transfer assessment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Multicentric EEG Data<br/>42 Datasets / ~260k Hours"] --> B["Multi-Cohort Coverage and Two-Tier Preprocessing Harmonization<br/>0.5Hz Highpass/Notch + Model-Native Parameters"]
    B --> C["Frozen-Backbone Feature Extraction and Linear Probe Readout<br/>EEG-FMs / TS-FMs / Supervised-Pre / Random-Init"]
    C --> D["Clinically Grounded Domain-Specific Decision Metrics<br/>Event-Sens@FA AUC / Hypnogram Error / Brain-Age Gap"]
    C --> E["Non-Neural Confound Filtering and Sample-Size Significance Testing<br/>4-40Hz Bandpass / 1s Post-Cue Removal / Binomial Significance"]
    D --> F["Systematic Cross-Domain Clinical Utility Conclusions<br/>Intra-Domain Rank Volatility / Marginal Advantage over TS-FMs"]
    E --> F
```

### Key Designs

**1. Multi-Cohort Coverage and Two-Tier Preprocessing Harmonization: Eliminating Single-Cohort Bias while Matching Native Pretraining**
To expose intra-domain variability, NeuroAtlas incorporates multiple independent datasets per domain: epilepsy spans 7 continuous seizure cohorts and 3 recording-level abnormality datasets (~58k hours); sleep medicine spans 15 polysomnography (PSG) cohorts (~201k hours); brain aging covers 10 cohorts spanning the human lifespan; and BCI encompasses 17 datasets across motor imagery (MI), event-related potentials (ERP), steady-state visually evoked potentials (SSVEP), and cognitive-affective decoding. Because each foundation model was pretrained under distinct signal specifications, a two-tier preprocessing strategy is deployed. First, minimal universal preprocessing applies a 0.5 Hz zero-phase highpass filter to eliminate baseline drift, standard notch filtering at 50/60 Hz to suppress power-line interference, and uniform task-driven windowing. Second, model-specific parameters (resampling rates, spatial channel re-referencing such as common average reference CAR or bipolar montages, channel coordinate mapping, and amplitude normalization) strictly follow each model's native configuration, ensuring downstream test signals remain strictly in-distribution.

**2. Clinically Grounded Domain-Specific Decision Metrics: Accounting for Alarm Budgets, Sleep Architecture, and Biological Aging**
Recognizing that standard window-level classification metrics do not reflect clinical workflow demands, NeuroAtlas formulates bespoke clinical measures. For continuous seizure detection, where high window-level AUROC often coexists with unacceptable false alarm bursts, adjacent positive windows are merged into predicted events following the SzCORE protocol under any-overlap scoring. Sensitivity is integrated across a logarithmic clinical alarm budget from 0.1 to 100 false alarms per hour (FA/h):
$$\text{Event-Sens@FA AUC} = \frac{1}{3} \int_{-1}^{2} \bar{s}(f) \, \mathrm{d}f, \quad \text{where } f = \log_{10}(\text{FA}/T)$$
In sleep staging, beyond epoch-level Cohen's $\kappa$, NeuroAtlas measures recovery of 20+ clinical hypnogram macrostructure features (including REM latency MAE, total sleep time, and awakening frequencies) alongside microarousal and respiratory event detection AUPRC. In brain aging, Ridge regression models fitted on healthy cohorts predict chronological age to derive the Brain-Age Gap (BAG):
$$\mathrm{BAG}(x) = \hat{y}(x) - y(x), \quad \Delta\mathrm{BAG} = \overline{\mathrm{BAG}}_{\mathrm{CI}} - \overline{\mathrm{BAG}}_{\mathrm{Healthy}}$$
which is clinically evaluated as a digital biomarker for discriminating age-matched patients with Cognitive Impairment (CI) from healthy controls.

**3. Non-Neural Confound Filtering and Sample-Size Significance Testing: Unmasking Artifact-Driven Artifact Decoders**
In BCI decoding, non-neural physiological artifacts—particularly task-correlated saccades, microsaccades, and low-frequency ocular drifts—often produce high classification accuracy that does not originate from sensorimotor rhythm (SMR) modulations. NeuroAtlas introduces an explicit confound-filtering track: applying a 4–40 Hz bandpass filter and discarding the initial 1.0 second post-cue window where stimulus-evoked saccades concentrate. Furthermore, because BCI benchmarks span class counts from $C=2$ to $C=40$ with small per-subject trial counts, raw accuracy is subject to severe statistical inflation. NeuroAtlas establishes normalized balanced accuracy:
$$\widetilde{\mathrm{BA}} = \frac{\mathrm{BA} - \frac{1}{C}}{1 - \frac{1}{C}} \times 0.5 + 0.5$$
mapping chance level to 50% and perfect decoding to 100% across all tasks. This is paired with an exact binomial significance threshold $\widetilde{\mathrm{BA}}^*$ derived at $\alpha=0.05$ based on finite sample sizes, filtering out spurious above-chance results.

### Loss & Training
All encoder backbones remain frozen throughout the benchmark; no fine-tuning is performed. Downstream probing follows task-appropriate convex optimization:
- **Epilepsy and BCI Linear Probes**: Regularized $\ell_2$ logistic regression optimized via L-BFGS. In epilepsy, patient-level 5-fold cross-validation tunes inverse regularization strength $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 10^2\}$ based on validation AUPRC/Macro-F1. In BCI, evaluation strictly adheres to leave-one-subject-out (LOSO) cross-validation with standardized embeddings ($C=1.0$);
- **Sleep Staging and Event Probes**: Unweighted logistic regression with grid-searched $C$ on validation Cohen's $\kappa$ for staging; balanced cross-entropy loss for sparse event detection (microarousals, arousals); bidirectional LSTM probes (sequence length 20) are evaluated in ablations to evaluate temporal context recovery;
- **Brain-Age Ridge Regression**: 30-second epoch embeddings are mean-pooled across each entire overnight recording to create a single subject-level vector. Ridge regression regularization $\alpha \in \{0.001, \dots, 100\}$ is optimized via nested cross-validation across five outer age-stratified subject folds.

## Key Experimental Results

### Main Results
On the 7 continuously labeled clinical seizure detection cohorts (~58,374 hours, ~9,019 seizures), the performance comparison across 23 probed models on window-level metrics (AUROC, Balanced Acc) versus clinical event-level metrics (Event-Sens vs FA/h AUC) is summarized below:

| Model | Family | Window AUROC (Mean±SD) | Balanced Acc (Mean±SD) | Event-Sens@FA AUC (Mean±SD) | 7-Dataset Top-3 Win Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NeuroLM** | EEG-FM | 0.821 ± 0.079 | 0.640 ± 0.050 | **0.553 ± 0.093** | **6/7 ($p < 10^{-3}$)** |
| **REVE** | EEG-FM | **0.839 ± 0.086** | **0.664 ± 0.069** | 0.549 ± 0.098 | **5/7 ($p < 10^{-3}$)** |
| **Seizure-TF** | Supervised-Pre | 0.763 ± 0.111 | 0.613 ± 0.074 | 0.519 ± 0.101 | 3/7 ($p = 0.052$) |
| **SleepFM** | EEG-FM | 0.789 ± 0.099 | 0.603 ± 0.052 | 0.487 ± 0.117 | 1/7 ($p = 0.624$) |
| **Moirai-L** | TS-FM | 0.830 ± 0.067 | 0.616 ± 0.053 | 0.474 ± 0.119 | 2/7 ($p = 0.229$) |
| **Moirai-B** | TS-FM | 0.807 ± 0.093 | 0.625 ± 0.053 | 0.453 ± 0.123 | 1/7 ($p = 0.624$) |
| **STEEGFormer-B** | EEG-FM | 0.776 ± 0.077 | 0.598 ± 0.061 | 0.451 ± 0.118 | 0/7 ($p = 1.000$) |
| **Chronos-S** | TS-FM | 0.755 ± 0.078 | 0.590 ± 0.062 | 0.443 ± 0.110 | 0/7 ($p = 1.000$) |
| **CBraMod (Pretrained)** | EEG-FM | 0.787 ± 0.110 | 0.611 ± 0.070 | 0.440 ± 0.118 | 0/7 ($p = 1.000$) |
| **CBraMod (Random-Init)** | Random-Init | 0.773 ± 0.086 | 0.590 ± 0.064 | 0.440 ± 0.102 | 0/7 ($p = 1.000$) |
| **EEGPT** | EEG-FM | 0.752 ± 0.097 | 0.607 ± 0.081 | 0.431 ± 0.099 | 0/7 ($p = 1.000$) |
| **BIOT** | EEG-FM | 0.756 ± 0.082 | 0.591 ± 0.054 | 0.408 ± 0.074 | 0/7 ($p = 1.000$) |
| **NeuroGPT** | EEG-FM | 0.618 ± 0.113 | 0.555 ± 0.050 | 0.277 ± 0.048 | 0/7 ($p = 1.000$) |

### Ablation Study
The benchmark includes targeted ablation experiments investigating: ① the impact of non-neural confound filtering and token aggregation in BCI decoding; ② performance degradation under leave-one-dataset-out (LODO) zero-shot cross-cohort transfer; and ③ the role of inter-epoch sequence context in sleep staging.

| Ablation & Experimental Setup | Target Task & Metric | Baseline / Unablated Setting | Ablated / Alternative Setting | Relative Change & Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **BCI Confound Filtering** | Motor Imagery Norm. Balanced Acc | Significantly above chance threshold | Drops below statistical significance | Unfiltered decoding relies heavily on ocular artifacts/saccades |
| **BCI Token Aggregation** | 17-Dataset Mean Balanced Accuracy | Mean Pooling: 45.9% | Token Flattening: 53.0% | +7.1% gain; preserves localized spatial-temporal neural patterns |
| **SSVEP Token Flattening** | 40-class SSVEP Decoding Accuracy | Mean Pooling across tokens | Token Flattening concatenation | Massive +22.5% boost; essential for frequency-locked harmonics |
| **Epilepsy LODO Zero-Shot Transfer** | 7-Dataset Mean Event-Sens AUC | Within-dataset CV: 0.431–0.553 | LODO Probe: 0.275–0.362 | Severe 24%–45% drop; LODO scores fall below random-init baseline |
| **Sleep Sequence Context Removal** | 15-Dataset Staging Cohen's $\kappa$ | Supervised-Pre ($\ell=21$): Dominant | Supervised-Pre ($\ell=1$): Degraded | Removing sequence context collapses supervised lead to FM parity |
| **Foundation Models + BiLSTM Probe** | Sleep Staging Cohen's $\kappa$ | Linear Probe on single epoch | BiLSTM Probe ($\ell=20$) | Closes the gap with supervised models; confirms context primacy |

### Key Findings
- **Metric Disconnect and Ranking Inversion**: Conventional window-level AUROC and event-level Event-Sens@FA AUC produce substantially divergent rankings across all 7 seizure cohorts (Spearman $\rho \in [0.61, 0.81]$, mean $\bar{\rho} \approx 0.72$). Crucially on TUSZ, AUROC ranks NeuroLM first, but clinical event-level evaluation drops it below the supervised Seizure-TF detector.
- **EEG Pretraining Value is Narrow and Concentrated**: Out of 11 EEG-FMs, only NeuroLM and REVE significantly outperform the random top-3 win rate across epilepsy cohorts. General-purpose time-series model Moirai-L outperforms 9 of 11 EEG foundation models in event-level detection without any neurophysiological pretraining. Furthermore, pretrained CBraMod achieves an average Event-Sens AUC of 0.440, exactly matching randomly initialized CBraMod (0.440).
- **Failure of Brain-Age Gap as a Clinical Biomarker**: While models predict chronological age with reasonable correlation, when applied to the independent PhysioNet 2026 cognitive impairment (CI) holdout, BAG-based separation achieves modest AUROCs of only 0.50–0.59 across all foundation models, showing that fitting chronological age does not directly translate into a reliable neurodegenerative disease biomarker.

## Highlights & Insights
- **First Cross-Family, Multi-Cohort Standard**: NeuroAtlas dismantles the single-dataset evaluation tradition in EEG-FM research by enforcing multi-cohort evaluation across 42 datasets and pitting EEG-FMs directly against general-purpose time-series foundation models and domain-specific supervised architectures.
- **Methodological Realism in Bio-Signal Evaluation**: By replacing standard scalar accuracies with event-level false alarm budgets, sleep macrostructure fidelity metrics, and artifact-controlled BCI splits, the benchmark establishes a new rigor threshold necessary for genuine clinical translation.
- **Architectural & Data Recommendations**: The findings demonstrate that single-window temporal modeling is fundamentally inadequate for sequential clinical tasks such as sleep staging, while BCI representations require token-flattening to preserve local spatial-temporal features, and continuous seizure monitoring demands pretraining objectives that penalize fragmented false alarm bursts.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: To preserve strict comparability across distinct model families, NeuroAtlas focuses entirely on frozen linear probing, omitting parameter-efficient fine-tuning (PEFT/LoRA) and full end-to-end adaptation; furthermore, random-initialization controls were evaluated primarily on CBraMod rather than across all 20 individual architectures.
- **Identified Limitations**: The benchmark operates exclusively on offline retrospective datasets, lacking real-time prospective closed-loop validation in intensive care units or live BCI control setups; the robustness of frozen representations under ultra-low channel counts (e.g., 2–4 wearable channels) remains to be comprehensively explored.
- **Future Directions**: Developing hybrid pretraining paradigms that combine arbitrary spatial montage interpolation with multi-scale inter-epoch temporal modeling, while explicitly enforcing disentanglement between neural electrophysiology and ocular/myographic artifacts.

## Related Work & Insights
- **vs EEG-Bench / AdaBrain-Bench / EEG-FM-Benchmark**: Previous benchmarks evaluated fewer models across 10–14 single-cohort tasks with standard classification metrics; NeuroAtlas expands to 42 datasets (~260k hours), incorporates TS-FMs, and introduces domain-grounded clinical decision metrics.
- **vs SzCORE**: SzCORE established standardized any-overlap event scoring for automated seizure detection; NeuroAtlas incorporates this into a continuous log-FA curve integration framework (Event-Sens@FA AUC) for systematic foundation model ranking.
- **vs MOABB**: MOABB standardized open-source BCI benchmarking; NeuroAtlas demonstrates that uncorrected evaluations in MOABB paradigms can be confounded by post-cue saccades and proves that confound filtering is mandatory for assessing genuine neural decoding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first massive, clinically grounded, multi-family benchmark for EEG foundation models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 42 datasets, ~260k hours of EEG, 20 distinct models across 3 families, with comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid, analytically rigorous, and grounded in practical neurophysiological and clinical realities.
- Value: ⭐⭐⭐⭐⭐ Serves as an indispensable reality check and methodological guide for the entire brain-signal foundation model community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Handwriting Decoding as a Challenging Motor Task for EEG Foundation Models](https://en.papernotes.org/NeurIPS2026/medical_imaging/handwriting_decoding_as_a_challenging_motor_task_for_eeg_foundation_models/)
- [\[NeurIPS 2026\] LEAF: Language-EEG Aligned Foundation Model for Brain-Computer Interfaces](leaf_language-eeg_aligned_foundation_model_for_brain-computer_interfaces.md)
- [\[NeurIPS 2026\] EEG Benchmarking Needs a Task Specification Layer: NeuroDoc for Rulebook-Guided, Executable Benchmark Construction](https://en.papernotes.org/NeurIPS2026/medical_imaging/eeg_benchmarking_needs_a_task_specification_layer_neurodoc_for_rulebook_guided_e/)
- [\[NeurIPS 2026\] BrainPro: Process-conditioned Pretraining with Topographic Retrieval for Large EEG Models](https://en.papernotes.org/NeurIPS2026/medical_imaging/brainpro_process-conditioned_pretraining_with_topographic_retrieval_for_large_ee/)
- [\[NeurIPS 2026\] SPERA: Spherical Prior EEG Foundation Model with Geometry- and Frequency-Aware Latent Prediction](https://en.papernotes.org/NeurIPS2026/medical_imaging/spera_spherical_prior_eeg_foundation_model_with_geometry-_and_frequency-aware_la/)

</div>

<!-- RELATED:END -->
