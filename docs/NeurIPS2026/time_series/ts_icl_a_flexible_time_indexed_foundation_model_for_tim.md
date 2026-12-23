---
title: >-
  [Paper Note] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning
description: >-
  [NeurIPS 2026][Time Series][Foundation Model] TS-ICL unifies time series forecasting and imputation as continuous time-indexed in-context regression, combining structural causal synthetic priors with a Perceiver-Transformer architecture for robust zero-shot inference.
tags:
  - NeurIPS 2026
  - Time Series
  - Foundation Models
  - In-Context Learning
  - Imputation
date: 2026-10-30
content_hash: 7c4e2b1a8f903e5d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/ts_icl_a_flexible_time_indexed_foundation_model_for_tim/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/ts_icl_a_flexible_time_indexed_foundation_model_for_tim/) for clean math rendering, diagrams, and cross-venue search.

# TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05878](https://arxiv.org/abs/2606.05878)  
**Code**: [https://github.com/EDF-Lab/ts-icl](https://github.com/EDF-Lab/ts-icl)  
**Area**: Time Series  
**Keywords**: Time Series Foundation Model, In-Context Learning, Time-Indexed Regression, Structural Causal Model, Missing Value Imputation  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/ts_icl_a_flexible_time_indexed_foundation_model_for_tim/](https://en.papernotes.org/NeurIPS2026/time_series/ts_icl_a_flexible_time_indexed_foundation_model_for_tim/)  

## TL;DR
TS-ICL reformulates time series forecasting and imputation as continuous timestamp-aligned in-context regression, combining a DAG-based causal synthetic prior with an encoder–regressor architecture to achieve state-of-the-art zero-shot imputation and robust covariate-aware forecasting.

## Background & Motivation
Time Series Foundation Models (TSFMs) mark a profound paradigm shift in temporal data modeling, with large-scale pretrained zero-shot models rapidly supplanting domain-specific architectures. However, dominant foundation models such as Chronos, TiRex, and TimesFM rely heavily on fixed-grid patch-based representations, restricting their design strictly to regular forecasting. In real-world industrial systems, climate monitoring, and power grids, empirical time series are ubiquitously plagued by asynchronous sampling, sensor dropouts, contiguous missing gaps, and unaligned external covariates—settings where patch-based methods break down and cannot natively perform missing value imputation.

An alternative line of research leverages Tabular Foundation Models (TFMs, e.g., TabPFN and TabICLv2) adapted to temporal problems. These models naturally support arbitrary exogenous covariates and cast sequences into In-Context Learning (ICL) regression tasks, thereby simultaneously handling forecasting and imputation. Nevertheless, TFMs lack intrinsic temporal inductive biases, depend upon handcrafted Fourier and calendar features, and suffer from high computational overhead—often running one to two orders of magnitude slower than dedicated time series models during inference.

This fundamental tension between fragmented forecasting and imputation, rigid covariate integration, and prohibitive inference latency highlights the need for a continuous-time foundation model capable of flexible multi-task conditioning in a single forward pass. **Core idea: unify time series modeling as a continuous time-indexed in-context regression problem, where a Perceiver encoder compresses arbitrary observations, a channel mixer fuses exogenous signals, and a causal Transformer regressor trained on DAG-based Structural Causal Model (SCM) synthetic priors performs robust zero-shot forecasting and imputation.**

## Method

### Overall Architecture
TS-ICL conceptualizes historical observations and target horizons as timestamp-aligned input-output pairs. The architecture consists of four sequential modules: first, the Time Series Encoder independently maps observed context and covariates into compact channel-wise latent tokens; second, the Channel Mixer employs cross-channel attention to integrate exogenous signals into the primary series representation; third, the Temporal Context Query Module bridges discrete latent tokens and continuous timestamps via multi-frequency positional queries; finally, the In-Context Learning Regressor performs causal self-attention over the context dataset to predict dense probability quantiles at target timestamps.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Irregular/Incomplete Inputs & Covariates<br/>(x, t)"] --> B["Time Series Encoder<br/>Perceiver Bottleneck Compression"]
    B --> C["Channel Mixer<br/>Cross-Channel Attention Fusion"]
    C --> D["Temporal Context Query Module<br/>Multi-Scale Continuous Time Mapping"]
    D --> E["In-Context Learning Regressor<br/>Causal Self-Attention Quantile Regression"]
    E --> F["Probabilistic Quantile Forecasts<br/>(99 Quantiles Output)"]
```

### Key Designs

**1. Time Series Encoder: Perceiver-based Compression of Irregular Observations**
To handle variable-length inputs, missing values, and irregular sampling grids without heuristic interpolation, the encoder operates in a channel-independent manner. Timestamps for both target context and covariates are first mapped into continuous representations via base-2 logarithmic Fourier features and linear projections. A set of $M$ learnable latent tokens then attends to the coordinate grid via cross-attention, followed by cross-attention over lifted observation values and multi-layer self-attention refinement. This compresses arbitrary-length irregular series into a fixed latent tensor $Z^{\mathrm{val}} \in \mathbb{R}^{C \times M \times d}$, granting intrinsic immunity to sampling degradation.

**2. Channel Mixer and Temporal Context Query: Dynamic Covariate Fusion and Continuous Queries**
Addressing complex inter-variable dependencies and asynchronous covariate timestamps, the channel mixer lets the target series latent tokens query all covariate channels via cross-attention. This collapses the channel dimension while adaptively filtering out irrelevant exogenous signals, followed by global self-attention across tokens to yield an integrated task representation $Z^{\mathrm{final}} \in \mathbb{R}^{M \times d}$. Next, the temporal context query module encodes arbitrary query timestamps $t$ using multi-band sinusoidal frequency features (NeRF-style) across three distinct bandwidths. These continuous coordinates attend to $Z^{\mathrm{final}}$ via cross-attention, producing a context-aware temporal embedding $H(t)$ that serves as the query interface for downstream prediction.

**3. In-Context Learning Regressor: Causal Self-Attention Quantile Inference**
To formalize forecasting and imputation under a unified in-context learning setup, observed data points are structured as a conditioning dataset, while target evaluation points serve as test queries. Context tokens are constructed by cross-attending a learnable query with projected raw observations and available covariates, then summed with the context-aware temporal embedding $H(t)$. The combined sequence is processed by a 12-layer causal Transformer. Causal masking enforces that each target query attends to preceding conditioning pairs to infer the functional mapping $H(t) \to x(t)$ dynamically. A linear projection head maps the output hidden states to 99 uniformly spaced quantiles, yielding full predictive density estimation.

**4. Structural Causal Data Prior: DAG-based Multivariate Synthetic Generation**
To prevent models from overfitting to spurious correlations in empirical covariates, TS-ICL incorporates a synthetic multivariate data generation pipeline based on Structural Causal Models (SCMs). Directed Acyclic Graphs (DAGs) are sampled with root nodes instantiated from real-world or TempoPFN synthetic series. Non-root child nodes are recursively synthesized using operators sampled from an SCM registry, including linear mappings, multi-layer perceptrons with block dropout, causal GRUs, 1D convolutions, polynomial transforms, and discretization bins. One node is designated as the target and remaining connected or independent nodes form the covariates, ensuring rich exposure to direct causal drivers, confounders, and uninformative noise.

### Loss & Training
The quantile prediction head is optimized end-to-end using a Smoothed Pinball Loss:

$$
\mathcal{L} = \sum_{t_j \in \mathcal{T}^{\mathrm{tgt}}} \sum_{k=1}^{99} \left[ \alpha_k e_{j,k} + \beta \log\left(1 + \exp(-e_{j,k}/\beta)\right) \right]
$$

where $e_{j,k} = x(t_j) - \hat{q}_{\alpha_k}(t_j)$ denotes the prediction error, $\alpha_k \in (0, 1)$ represents the quantile level, and $\beta = 0.01$ provides smoothing for gradient stability. Gradients are backpropagated strictly through target queries $\mathcal{T}^{\mathrm{tgt}}$, treating context tokens purely as conditioning inputs. The model is trained with the Muon optimizer for 2D weight tensors and AdamW for 1D parameters, using a maximum learning rate of $4 \times 10^{-4}$ with cosine decay.

## Key Experimental Results

### Main Results
On the comprehensive zero-shot imputation benchmark `fm-impute-bench` (spanning 132 univariate tasks and 24 covariate-informed tasks), TS-ICL establishes a new state of the art, outperforming tabular foundation models and task-specific baselines while accelerating inference by up to 50x.

| Task Setting & Benchmark | Metric | TS-ICL (Ours) | TabICLv2-TS | TabPFNv2.5-TS | SAITS (Supervised) | Relative Gain |
|---|---|---|---|---|---|---|
| Univariate Imputation (132 tasks) | NMAE (↓) | **0.243** | 0.294 | 0.296 | 0.386 | 17.3% reduction vs. TabICLv2-TS |
| Univariate Imputation (132 tasks) | CRPS (↓) | **0.255** | 0.301 | 0.303 | 0.503 | 15.3% reduction vs. TabICLv2-TS |
| Covariate Imputation (24 tasks) | NMAE (↓) | **0.077** | 0.141 | 0.121 | - | 36.4% reduction vs. TabPFNv2.5-TS |
| Covariate Imputation (24 tasks) | CRPS (↓) | **0.074** | 0.134 | 0.115 | - | 35.7% reduction vs. TabPFNv2.5-TS |
| Median Imputation Latency | s / window | **0.0065** | 0.307 | 0.280 | 0.0133 | 47.2x faster than TabICLv2-TS |

On the zero-shot forecasting benchmark `fev-bench` (100 tasks), TS-ICL closely matches leading patch-based models (Chronos-2, TiRex) on clean data, and dramatically outperforms them under incomplete look-back windows:

| Look-Back Missingness Ratio (fev-bench) | Chronos-2 (MASE) | TS-ICL (MASE) | Relative Degradation & Robustness |
|---|---|---|---|
| 0% Missing (Complete History) | **1.62** (0%) | 1.70 (0%) | TS-ICL closely trails specialized patch models |
| 30% Missing Look-Back | 2.16 (-33%) | **1.77** (-4%) | TS-ICL degrades by only 4%, surpassing Chronos-2 |
| 50% Missing Look-Back | 2.44 (-50%) | **1.89** (-11%) | TS-ICL exhibits substantial error reduction |
| 70% Missing Look-Back | 2.54 (-56%) | **2.16** (-27%) | TS-ICL remains robust and reliable |
| 90% Missing Look-Back | 3.97 (-144%) | **3.63** (-113%) | Continuous-time formulation demonstrates superior resilience |

### Ablation Study
Ablations on the `fm-impute-mini` 44-task subset and covariate configurations confirm the necessity of the encoder–regressor synergy and evaluate covariate mixing strategies.

| Configuration | Architectural Modification | CRPS (↓) | Insight & Empirical Findings |
|---|---|---|---|
| Full TS-ICL | Encoder $\mathcal{E}$ + Regressor $\mathcal{R}$ (Large 27M) | **0.194** | Global context and in-context matching act synergistically |
| Regressor-Only | Remove $\mathcal{E}$ and $\mathcal{M}$, raw Fourier features to $\mathcal{R}$ | 0.204 | Lacks refined global temporal representations |
| Encoder-Only | Remove $\mathcal{R}$, temporal feature $H(t)$ directly to 5-layer MLP | 0.297 | Severe drop confirms necessity of ICL attention |
| Early Mixing | Covariates fused in $\mathcal{E} + \mathcal{M}$ only, regressor receives none | 0.123 | Lacks fine-grained pointwise conditioning at prediction |
| Late Mixing | Encoder is univariate, covariates injected in $\mathcal{R}$ token construction | **0.085** | Pointwise conditioning in regressor carries high predictive power |
| Dual Mixing | Full pipeline: covariates in both $\mathcal{E}+\mathcal{M}$ and $\mathcal{R}$ | **0.085** | Retains global covariate context while ensuring local alignment |

### Key Findings
- **Synergy between Encoder and Regressor**: Removing the in-context regressor (Encoder-Only) causes a drastic performance collapse (CRPS degrades from 0.194 to 0.297), confirming that associative in-context matching is essential for accurate reconstruction; removing the encoder also degrades performance, validating the hybrid pipeline.
- **Resilience to Historical Observation Gaps**: When look-back windows experience 50% missingness, Chronos-2 suffers a 50% error surge, whereas TS-ICL experiences only an 11% degradation, highlighting the intrinsic strength of time-indexed continuous representations over rigid patches.
- **Favorable Accuracy–Latency Trade-Off**: TS-ICL achieves up to a 50x speedup over TabPFN-TS and TabICLv2-TS while consistently setting new state-of-the-art imputation accuracy.

## Highlights & Insights
- **Unified Formulation for Time Series Tasks**: Casting both forecasting and imputation into timestamp-aligned in-context regression eliminates the historical fragmentation between prediction and reconstruction models.
- **SCM-Driven Synthetic Data Prior**: Generating multivariate structures through DAGs and heterogeneous causal operators exposes the model to complex dependency topologies, preventing spurious correlations from degrading zero-shot transfer.
- **Flexible Exogenous Interface**: By operating over permutation-invariant attention sets, TS-ICL natively accommodates covariates observed on irregular grids or with arbitrary availability patterns without requiring imputation preprocessing.

## Limitations & Future Work
- **Pointwise Computation Overhead**: Due to the point-by-point token construction in the regressor, TS-ICL remains roughly 4x slower than highly optimized patch-based models during pure forecasting, which can be mitigated in future work via KV-caching and linear attention.
- **Model Capacity Scaling**: The current model contains 27M parameters; scaling model parameters and expanding the synthetic stochastic process prior could further enhance out-of-distribution generalization.

## Related Work & Insights
- **vs Chronos-2 / TiRex**: Patch-based foundation models offer fast forecasting under clean regular grids, but cannot natively perform continuous imputation and degrade severely when past observations contain missing values; TS-ICL provides unified multi-task inference and superior robustness under missing data.
- **vs TabPFNv2.5-TS / TabICLv2-TS**: Tabular adaptations lack continuous temporal inductive bias and suffer from prohibitive inference latencies; TS-ICL introduces dedicated temporal encoders and channel mixers, achieving higher accuracy at a 50x faster inference speed.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates time series modeling as continuous time-indexed in-context regression with SCM synthetic priors in a highly elegant architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 132 univariate imputation tasks, 24 covariate tasks, 100 forecasting tasks, and extensive missingness stress tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously structured with formal mathematical formulation and complete reproducibility details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Provides an immediately deployable foundation model for practical industrial time series fraught with missing data and asynchronous covariates.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models](learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f.md)
- [\[NeurIPS 2026\] Why Do Time Series Models Need Long Context Windows?](https://en.papernotes.org/NeurIPS2026/time_series/why_do_time_series_models_need_long_context_windows/)
- [\[NeurIPS 2026\] In-Context Learning to Predict Critical Transitions in Dynamical Systems](https://en.papernotes.org/NeurIPS2026/time_series/in_context_learning_to_predict_critical_transitions_in_dynamical_systems/)
- [\[NeurIPS 2026\] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling.md)
- [\[NeurIPS 2026\] GlucoFM-Bench: Benchmarking Time-Series Foundation Models for Blood Glucose Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_bench_benchmarking_time_series_foundation_models_for_blood_glucose_forec/)

</div>

<!-- RELATED:END -->
