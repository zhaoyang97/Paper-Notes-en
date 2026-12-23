---
title: >-
  [Paper Note] Beyond IID: How General Are Tabular Foundation Models, Really?
description: >-
  [NeurIPS 2026][Self-Supervised Learning][Tabular Foundation Models] Introduces BeyondArena, a unified 142-dataset benchmark evaluating tabular foundation models across non-IID (temporal, grouped), high-dimensional, and multimodal regimes.
tags:
  - NeurIPS 2026
  - Self-Supervised Learning
  - Tabular Foundation Models
  - In-Context Learning
  - Non-IID Benchmark
date: 2026-10-29
content_hash: 2ec6e53ff3fcbaf6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/beyond_iid_how_general_are_tabular_foundation_models_really/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/beyond_iid_how_general_are_tabular_foundation_models_really/) for clean math rendering, diagrams, and cross-venue search.

# Beyond IID: How General Are Tabular Foundation Models, Really?

**Conference**: NeurIPS 2026  
**arXiv**: [2606.30410](https://arxiv.org/abs/2606.30410)  
**OpenReview**: [https://openreview.net/forum?id=Mk0ohjszwO](https://openreview.net/forum?id=Mk0ohjszwO)  
**Code**: [https://tabarena.ai/code](https://tabarena.ai/code)  
**Area**: Self-Supervised Learning  
**Keywords**: Tabular Foundation Models, Non-IID Evaluation, Tabular Benchmarking, In-Context Learning, Generalization Limits  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/beyond_iid_how_general_are_tabular_foundation_models_really/](https://en.papernotes.org/NeurIPS2026/self_supervised/beyond_iid_how_general_are_tabular_foundation_models_really/)  

## TL;DR
This paper introduces BeyondArena, a unified holistic benchmark comprising 142 curated real-world datasets alongside the DataFoundry framework, systematically probing the true generalization limits of tabular foundation models across IID and non-IID regimes and showing that tuned traditional models still dominate challenging scenarios.

## Background & Motivation
Predictive machine learning on tabular data forms the backbone of quantitative decision-making across industry and science, from clinical prognosis and financial fraud prevention to materials design. Recently, tabular foundation models (TFMs) such as TabPFN, TabICLv2, and TabDPT have attracted tremendous attention by demonstrating remarkable zero-shot and few-shot in-context learning (ICL) capabilities via large-scale self-supervised pretraining. However, academic validation of these foundation models has largely been restricted to independent and identically distributed (IID) assumptions and modest-scale public benchmarks, encouraging models to optimize for narrow IID regimes that do not reflect the complex operational dynamics of real-world production environments.

In practical predictive deployments, tabular data frequently manifests non-IID structures, including temporal distribution drift, grouped hierarchies (e.g., multi-tenant records, patient cohorts across different hospitals, or unseen algorithmic entities), high-cardinality categorical variables, and unstructured free-text attributes. Applying standard random IID splits in such scenarios not only introduces severe lookahead or group leakage that artificially inflates performance metrics, but also completely obscures critical failure modes under out-of-distribution extrapolation. While fragmented efforts like TabReD (temporal evaluation) and TextTabBench (tabular-text data) expanded individual evaluation axes, their disconnected codebases and disparate protocols have prevented researchers from drawing unified, rigorous conclusions.

Bridging this gap demands an expansive, standardized benchmarking framework that unifies IID and non-IID task paradigms under realistic evaluation protocols. The core idea is to **construct BeyondArena, the first unified holistic benchmark spanning 142 manually curated datasets across IID, temporal, and grouped tasks alongside the DataFoundry curation pipeline, systematically evaluating the operational generalization boundaries of tabular foundation models against tuned tree-based and neural baselines.**

## Method

### Overall Architecture
BeyondArena builds upon the open-source TabArena ecosystem to establish a standardized, reproducible, and deployment-aligned tabular evaluation platform. The end-to-end pipeline begins with a four-tier manual curation and filtering funnel over a large corpus of candidate datasets, proceeds to schema normalization and multimodal preprocessing within DataFoundry, applies task-adaptive outer and inner splitting protocols corresponding to real-world deployment contexts, and executes rigorous benchmarking of 11 representative model configurations aggregated via Elo ratings and Improvability scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Dataset Candidate Pool<br/>1,128 candidate datasets"] --> B["DataFoundry Standardized Curation<br/>Four-tier audit and schema normalization"]
    B --> C["BeyondArena 142 Curated Datasets<br/>Covering IID, grouped, temporal & text fields"]
    D["Unified Multimodal & Structural Preprocessing<br/>Skrub datetimes / Qwen3 MRL text / group encodings"] --> E["Task-Adaptive Outer & Inner Splits<br/>Temporal rolling / grouped holdout / repeated CV"]
    C --> D
    E --> F["Systematic Benchmarking & Robust Metrics<br/>11 model families / Elo ratings / Improvability"]
    D --> E
```

### Key Designs

**1. DataFoundry Standardized Curation: Eliminating Synthetic and Leaky Artifacts via Strict Filtering**

Prior tabular benchmark suites frequently suffered from trivial tasks, synthetic functions, duplicate tasks, or non-tabular modalities (e.g., flattened image pixels). DataFoundry establishes a strict four-stage curation funnel: (1) global deduplication across datasets and prediction targets; (2) exclusion of few-shot problems with fewer than 100 training samples; (3) verification of legitimate predictive classification or regression objectives; (4) stringent manual inspection of practical domain relevance, data quality, and ethical considerations. Out of 1,128 candidates gathered from 21 prior studies and public repositories, only 142 datasets survived manual audit (an 87.4% rejection rate). DataFoundry encapsulates each dataset within an interactive, reproducible `.ipynb` notebook pipeline with an extensible metadata schema recording target attributes, group/temporal indices, and anomalous properties.

**2. Task-Adaptive Outer and Inner Splits: Preventing Information Leakage in Non-IID Evaluation**

To capture genuine out-of-distribution generalization, BeyondArena abandons blanket random splitting in favor of application-aligned protocols:
- **Temporal Splits**: Based on realistic prediction horizons, evaluation utilizes backward-rolling cutoffs where all historical records preceding a cutoff form the training split and subsequent observations within the horizon serve as the test set (maintaining at least 50% training data to preserve utility).
- **Grouped Splits**: Partitioned into label-per-sample and label-per-group regimes. Splitting enforces strict group-level isolation such that entity groups present in the test set remain completely unseen during training, evaluating inductive generalization across novel environments or hospitals.
- **Matched Inner Validation**: For small-sample regimes ($N < 500$), inner validation utilizes 5-repeated 5-fold cross-validation ($5 \times 5$ CV) to mitigate hyperparameter overtuning. Crucially, inner validation for non-IID tasks mirrors the outer structure via temporal time-bin folds or entity-grouped folds, preventing overfitted hyperparameter selection caused by mismatched IID validation.

**3. Model-Agnostic Multimodal and Structural Preprocessing: Establishing Resilient Feature Baselines**

To handle heterogeneous real-world tables, BeyondArena deploys a standardized model-agnostic preprocessing layer:
- **Datetime Encoding**: Employs Skrub's `DatetimeEncoder` to transform timestamp columns into 10 continuous numerical features, capturing calendar periods, day-of-week indicators, and spline-based cyclical components.
- **Compact Text Embeddings**: Encodes unstructured text features via Qwen3-Embedding-8B using Matryoshka Representation Learning (MRL) to extract the primary 32-dimensional slice, retaining dense multilingual semantics without overwhelming downstream tree algorithms.
- **Grouped Structural Aggregations**: For label-per-group datasets, raw group indices are replaced with a 50-dimensional summary vector capturing rolling variance, mean, extrema, and last-observed values across intra-group records, whereas for label-per-sample datasets, group index columns are strictly dropped to prevent memorization.

**4. Robust Evaluation System via Elo Ratings and Improvability: Overcoming Multitask Scale Invariance**

Across binary classification (evaluated by ROC AUC), multiclass classification (evaluated by Log-Loss), and regression (evaluated by RMSE), simple metric averaging fails due to incompatible numerical ranges. BeyondArena adopts two scale-invariant aggregation schemes:
- **Elo Ratings**: Each outer split evaluation constitutes an empirical match. Default XGBoost is calibrated to an invariant baseline of 1000 Elo, and iterative pairwise comparison modeling determines global and sub-benchmark ratings.
- **Mean Improvability**: Calculates the relative distance to the empirical frontier on every outer split:
$$
\text{Improvability}(m) = \frac{\text{Loss}(m) - \min_{m'} \text{Loss}(m')}{\max_{m'} \text{Loss}(m') - \min_{m'} \text{Loss}(m')} \times 100\%
$$
providing an intuitive, outlier-sensitive metric of how much remaining error can be eliminated relative to the optimal method.

## Key Experimental Results

### Main Results
All 11 competitive models were evaluated across the 142 curated datasets, spanning foundation models (TabPFN-2.6, TabICLv2, TabDPT under pure ICL), gradient-boosted decision trees (CatBoost, LightGBM, XGBoost), modern deep architectures (RealMLP, TabM), and classical baselines. The table summarizes aggregate performance across the full benchmark:

| Model | Config | Elo (↑) | Improvability (↓) | Avg. Rank (↓) | Train Time (s/1k) | Inference Time (s/1k) |
|---|---|---|---|---|---|---|
| **RealMLP** | Tuned + Ens. | **1282** [-26, +30] | 10.3% | 7.2 | 1316.51 | 14.54 |
| **TabPFN-2.6** | Default (ICL) | 1224 [-35, +40] | **9.6%** | 8.9 | 25.26 | 2.39 |
| **TabM** | Tuned + Ens. | 1210 [-24, +28] | 11.9% | 9.3 | 1072.09 | 6.78 |
| **CatBoost** | Tuned + Ens. | 1208 [-19, +27] | 12.3% | 9.4 | 425.71 | 1.10 |
| **TabICLv2** | Default (ICL) | 1205 [-42, +39] | 9.8% | 9.5 | 11.41 | 2.42 |
| **LightGBM** | Tuned + Ens. | 1187 [-22, +26] | 12.7% | 10.0 | 163.08 | 2.42 |
| **XGBoost** | Tuned + Ens. | 1138 [-22, +29] | 14.6% | 11.7 | 271.48 | 6.83 |
| **TabM** | Default | 1107 [-24, +24] | 14.5% | 12.7 | 29.89 | 0.98 |
| **RealMLP** | Default | 1056 [-25, +23] | 15.8% | 14.4 | 43.31 | 1.55 |
| **TabDPT** | Default (ICL) | 1052 [-44, +34] | 17.3% | 14.5 | 107.79 | 11.22 |
| **XGBoost** | Default | 1000 (Anchor) | 17.6% | 16.3 | 6.59 | 1.35 |
| **ExtraTrees** | Tuned + Ens. | 1008 [-27, +23] | 18.1% | 16.0 | 113.01 | 1.62 |
| **RandomForest** | Tuned + Ens. | 963 [-30, +23] | 19.3% | 17.5 | 143.88 | 1.47 |
| **Linear** | Tuned + Ens. | 890 [-38, +28] | 26.3% | 19.7 | 204.03 | 0.05 |

*Note: Datasets exceeding 100k samples were imputed for TabPFN-2.6 and TabDPT due to pretraining sequence constraints and retrieval costs; Elo is anchored to default XGBoost at 1000.*

### Ablation Study
The benchmark investigated the sensitivity of empirical conclusions to experimental protocol variations, measuring ranking preservation via Kendall's $\tau \in [-1, 1]$ and recording the win rate of BeyondArena's default setup against alternative configurations:

| Component | Ablation Setting (BeyondArena $\to$ Alternative) | Kendall $\tau$ | Win Rate | Key Finding & Empirical Impact |
|---|---|---|---|---|
| **Inner Splits (B.1)** | $5\times 5$ repeated CV $\to$ Standard 8-fold CV | 0.93 | 100% | Repeated CV prevents severe overtuning on small data ($N < 500$), boosting RealMLP |
| **Inner Split Protocol (B.2)** | Non-IID inner splits $\to$ Random IID inner splits | 1.00 | 100% | Preserves rank ordering while yielding hyperparameter sets that achieve higher peak test scores |
| **Grouped Preprocessing (C.1a)** | Label-per-group: 50D aggregations $\to$ Raw data only | 0.81 | 71% | GBDTs gain substantially from aggregation; however, TabPFN-2.6 performs better on raw features |
| **Grouped Preprocessing (C.1b)** | Label-per-sample: Drop group ID $\to$ Retain raw group ID | 0.43 | 71% | Retaining group IDs causes catastrophic memorization, severely scrambling relative rankings |
| **Text Preprocessing (C.2a)** | Short text ($\le 50$ chars): Qwen3 MRL $\to$ TF-IDF + SVD | 1.00 | 78% | Compact neural language embeddings systematically outperform bag-of-words representations |
| **Text Preprocessing (C.2b)** | Long text ($> 50$ chars): Qwen3 MRL $\to$ TF-IDF + SVD | 0.89 | 6% | Fixed 32-dim MRL slices discard nuanced document information; TF-IDF proves more effective |
| **Post-Processing (D)** | No calibration $\to$ Structured Matrix Scaling (SMS) | 0.85 | 18% | Post-hoc calibration improves log-loss across GBDTs, but degrades TabPFN-2.6 and RealMLP |

### Key Findings
- **TFMs excel in compact IID data but struggle in demanding non-IID regimes**: TabPFN-2.6 and TabICLv2 achieve dominant performance and the lowest Improvability across Tiny ($100 \le N < 1\text{k}$) and Small ($1\text{k} \le N < 10\text{k}$) IID datasets. However, under temporal drift, grouped entities, high dimensionality ($m > 100$), and high-cardinality categorical features, tuned traditional architectures (RealMLP and CatBoost) decisively surpass foundation models.
- **Outer splitting fidelity determines benchmark validity**: On grouped datasets like `musk` and `sat11_hand_algo_runtime`, replacing grouped outer splits with random IID splits trivializes test difficulty and distorts ranking correlations down to $\tau = 0.60$ and $\tau = 0.49$, showing that apparent foundation model superiority on IID suites can be an artifact of data leakage.
- **Computational efficiency and the BeyondArena-Core compromise**: While the full 60-split suite consumed over 16 CPU/GPU years and approximately $50,000, the curated BeyondArena-Core subset achieves a $5\times$ speedup while providing $2.3\times$ greater per-dataset ranking stability compared to TabArena-Lite.

## Highlights & Insights
- **Grounding Tabular Foundation Models in Realistic Deployments**: The paper pierces the narrative of universal tabular foundation model supremacy by shifting evaluation from synthetic/IID testbeds to challenging temporal, grouped, and multimodal distribution shifts.
- **Open-Source DataFoundry Infrastructure**: Beyond static leaderboards, the authors release complete data-curation scripts, reproducible notebooks, and AutoGluon-integrated model wrappers, providing an actionable foundation for community model development.
- **Pinpointing Structural Blind Spots of Current Architectures**: Analysis demonstrates that existing TFMs falter when scaling to large context windows, handling severe categorical cardinality, or reasoning over distributed group entities, outlining clear architectural requirements for next-generation tabular architectures.

## Limitations & Future Work
- **Constrained Hyperparameter Search and In-Context Focus**: Compute budgets limited traditional model tuning to 25 random search iterations, and foundation models were assessed solely via zero-shot ICL without task-specific fine-tuning.
- **Asymmetric Preprocessing Dynamics**: Default model-agnostic feature engineering strategies benefit tree-based architectures but can penalize tabular foundation models (e.g., TabPFN-2.6 on grouped data), indicating that future benchmarks should jointly optimize preprocessing choices.
- **Expanding Real-World Modality Frontiers**: Future extensions should incorporate relational databases, complex tabular-image-text tasks, survival analysis, and extreme low-data regimes ($N < 100$).

## Related Work & Insights
- **vs TabArena / AMLB**: Earlier benchmarking suites prioritized numerical/categorical features under random IID splits; BeyondArena broadens this envelope to temporal forecasting tasks, group-held-out splits, and text fields.
- **vs TabReD / TextTabBench**: Prior non-IID evaluations remained isolated within domain-specific software stacks; BeyondArena unifies them under a single reproducible API with standardized Elo and Improvability metrics.
- **vs TabPFN / TabICLv2**: While original publications emphasized near-instantaneous inference and dominance on small clean tables, this benchmark rigorously maps their operational failure envelopes in large-scale and complex settings.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified non-IID benchmark for tabular foundation models with rigorous real-world curation protocols.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 142 curated datasets, 11 models, multiple outer/inner split ablations, and 16 years of compute time.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, disciplined mathematical split formulations, and deeply informative visualizations.
- Value: ⭐⭐⭐⭐⭐ An indispensable reference and benchmarking infrastructure that will steer the tabular deep learning community toward genuine industrial relevance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Understanding the Surprising Generalization Properties of Tabular Foundation Models](understanding_the_surprising_generalization_properties.md)
- [\[NeurIPS 2026\] Benchmarking Attention for Tabular Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/benchmarking_attention_for_tabular_foundation_models/)
- [\[NeurIPS 2026\] What DNA Foundation Models Learn Beyond Sequence Composition](https://en.papernotes.org/NeurIPS2026/self_supervised/what_dna_foundation_models_learn_beyond_sequence_composition/)
- [\[NeurIPS 2025\] Mitra: Mixed Synthetic Priors for Enhancing Tabular Foundation Models](../../NeurIPS2025/self_supervised/mitra_mixed_synthetic_priors_for_enhancing_tabular_foundation_models.md)
- [\[AAAI 2026\] Robust Tabular Foundation Models](../../AAAI2026/self_supervised/robust_tabular_foundation_models.md)

</div>

<!-- RELATED:END -->
