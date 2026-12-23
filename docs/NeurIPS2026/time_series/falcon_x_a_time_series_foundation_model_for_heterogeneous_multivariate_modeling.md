---
title: >-
  [Paper Note] Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling
description: >-
  [NeurIPS 2026][Time Series][Foundation Model] Decouples physical variates into a unified latent prototype space via differential attention to capture synergistic and antagonistic dynamics for zero-shot multivariate forecasting.
tags:
  - NeurIPS 2026
  - Time Series
  - Foundation Model
  - Multivariate Forecasting
  - Differential Attention
date: 2026-10-30
content_hash: 502310c549df67cb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27286](https://arxiv.org/abs/2605.27286)  
**OpenReview**: [https://openreview.net/forum?id=ekOExPyuZS](https://openreview.net/forum?id=ekOExPyuZS)  
**Code**: [https://github.com/ant-intl/Falcon-TST](https://github.com/ant-intl/Falcon-TST)  
**Area**: Time Series  
**Keywords**: time series foundation model, multivariate time series forecasting, heterogeneous variate modeling, differential prototype attention, zero-shot transfer  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/](https://en.papernotes.org/NeurIPS2026/time_series/falcon_x_a_time_series_foundation_model_for_heterogeneous_multivariate_modeling/)  

## TL;DR
Falcon-X decouples physical variates into a unified latent prototype space using differential attention to capture both synergistic and antagonistic affinities, achieving state-of-the-art zero-shot multivariate forecasting on GIFT-Eval and fev-bench.

## Background & Motivation
Time series forecasting is a fundamental task for understanding dynamic systems and supporting future-oriented decision making. Recently, time series foundation models (TSFMs) have begun reshaping the forecasting paradigm through large-scale cross-domain pretraining, substantially reducing the overhead of domain-specific model training and tuning. However, most prominent TSFMs still operate under a channel-independent univariate paradigm, extrapolating future trajectories solely from each series' own historical observations. This formulation fundamentally severs the co-evolving relationships ubiquitous in real-world systems, severely limiting the capacity of foundation models to capture complex multivariate dynamics.

Recent efforts have explored cross-variate modeling to transcend univariate limitations, such as flattening multivariate series into single sequences or organizing variates into structured group attention. Nevertheless, these approaches operate directly within the raw variate space. In real-world systems, different datasets share the same backbone while their physical channels correspond to entirely different dimensions, measurement units, and dynamics. Without an explicit alignment space, the model must implicitly absorb this severe heterogeneity into its weights, causing cross-variate attention to be easily diluted by noisy, weakly related variables. Furthermore, standard Transformer attention relies on the non-negative Softmax function with weights confined to $[0, 1]$, which can only represent aggregative synergies and fails to express opposing, antagonistic interactions ubiquitous in physical and economic systems.

To resolve these fundamental limitations, this paper proposes decoupling physical variates from the cross-variate interaction space by mapping disparate channels into a dimension-agnostic, compact latent prototype space. **The core idea is to project heterogeneous variates into a unified latent prototype space via differential prototype attention, explicitly capturing both synergistic and antagonistic interactions and reconstructing variate-specific trajectories through a dynamic soft-routing mechanism with gated residual connections.**

## Method

### Overall Architecture
Falcon-X adopts an encoder-only architecture parameterized by 591 million (591M) parameters. The end-to-end forecasting pipeline comprises four sequential stages: Preprocessing and Tokenization, Time Attention, Variate Attention, and the Quantile Forecasting Head.

In the preprocessing phase, raw heterogeneous time series are normalized via an arcsine transformation based strictly on observed values, augmented with normalized relative timestamps and binary observation masks, and mapped to hidden patch embeddings via residual projection. Next, stacked Time Attention layers independently process each individual variate to capture its intrinsic temporal evolutionary patterns. Subsequently, the core Variate Attention module processes these representations: Unified Prototype Diff-Attention (UPDA) projects the heterogeneous channels into a shared latent prototype space; Latent Entity Attention (LEA) performs cross-dataset global interaction in this unified semantic coordinate system; and the Variate Reassembly Router (VRR) dynamically reconstructs variate-specific dimensions via soft-routing while a gated residual mechanism filters irrelevant noise. Finally, the forecasting head projects future token embeddings into predefined quantiles and inverts the arcsine transformation to recover original physical scales.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Input X<br/>Dimension M × (L+T)"] --> B["Preprocessing & Patch Tokenization<br/>Arcsine Normalization + Timestamps + Mask"]
    B --> C["Independent Time Attention<br/>n-layer Transformer for Temporal Dynamics"]
    C --> D["Unified Prototype Diff-Attention UPDA<br/>Dual Prototype Projection to C-dim Space"]
    D --> E["Latent Entity Attention LEA<br/>l-layer Global Cross-Variate Interaction"]
    E --> F["Variate Reassembly Router VRR<br/>Request-and-Dispatch Soft Routing"]
    F --> G["Gated Residual Fusion<br/>Adaptive Noise and Context Filtering"]
    G --> H["Quantile Forecasting Head<br/>Probabilistic Quantiles + Arcsine De-Norm"]
```

### Key Designs

**1. Unified Prototype Diff-Attention (UPDA): Explicit Dual-Dependency Modeling**
To resolve semantic misalignment and quadratic complexity in the raw variate space, Falcon-X introduces a global set of learnable latent prototypes of fixed dimension $C$, reducing interaction complexity from $\mathcal{O}(M^2)$ to strictly linear $\mathcal{O}(M \cdot C)$ since $C \ll M$. Crucially, to overcome the non-negative constraint of standard Softmax attention, UPDA introduces differential attention with two globally shared learnable key matrices: synergistic prototype keys $\mathbf{K}_{\text{pos}} \in \mathbb{R}^{C \times D}$ and antagonistic prototype keys $\mathbf{K}_{\text{neg}} \in \mathbb{R}^{C \times D}$. For each entity's temporal embeddings, attention affinities are computed separately against positive and negative prototypes, aggregating value representations through differential subtraction:

$$\mathbf{h}_{C}^{i} = \left[\text{softmax}\left(\frac{\mathbf{Q}^{i}\mathbf{K}_{\text{pos}}^{\top}}{\sqrt{D}}\right) - \lambda \cdot \text{softmax}\left(\frac{\mathbf{Q}^{i}\mathbf{K}_{\text{neg}}^{\top}}{\sqrt{D}}\right)\right]^{\top}\mathbf{V}^{i}$$

where $\lambda$ is a learnable scaling factor. This differential formulation allows effective negative attention weights, granting the model the explicit ability to capture counteracting physical dynamics (such as resource depletion versus consumption spikes). Furthermore, an orthogonality loss constraint $\mathcal{L}_{\text{orth}} = \text{Sim}(\mathbf{K}_{\text{pos}}, \mathbf{K}_{\text{neg}})$ minimizes cosine similarity between positive and negative prototypes, enforcing distinct semantic specialization.

**2. Latent Entity Attention (LEA): Dimension-Agnostic Structural Interaction**
Once aligned by UPDA, multivariate inputs from arbitrary datasets or domains are standardized into a shared $C$-dimensional semantic space, decoupled from their original physical channel dimensions. Latent Entity Attention (LEA) applies $l$ layers of standard multi-head attention across the flattened entity-prototype sequence:

$$\mathbf{H}_{C}^{\prime} = \text{LayerNorm}\left(\mathbf{H}_{C} + \text{MHA}(\mathbf{H}_{C})\right)$$

Because the latent prototypes absorb dataset-specific temporal noise and retain reusable structural abstractions, LEA facilitates seamless zero-shot structural knowledge transfer. Cross-dataset interactions no longer depend on physical channel semantics matching, but occur directly on the universal temporal manifold.

**3. Variate Reassembly Router (VRR): Targeted Retrieval with Gated Residuals**
Following global interaction, the unified context $\mathbf{H}_{C}^{\prime}$ must be faithfully reconstructed back into the original physical dimensionality $m_i$ for each entity. Falcon-X casts this reconstruction as a targeted request-and-dispatch soft-routing operation. The original temporal representation $\mathbf{h}_{T}^{i}$ is linearly projected into a Routing Request $\mathbf{R}_{\text{req}}^{i}$ encoding the entity's physical identity and individual trajectory, which is matched against the Prototype Index $\mathbf{P}_{\text{idx}}^{i}$ to retrieve semantic payloads from the Source Context $\mathbf{S}_{\text{ctx}}^{i}$:

$$\mathbf{h}_{V}^{i} = \text{softmax}\left(\frac{\mathbf{R}_{\text{req}}^{i}(\mathbf{P}_{\text{idx}}^{i})^{\top}}{\sqrt{D}}\right)\mathbf{S}_{\text{ctx}}^{i}$$

To prevent semantic interference in datasets with weak cross-variate correlations, the reconstructed representations $\mathbf{H}_V$ are adaptively merged with the temporal representations $\mathbf{H}_T$ via a Sigmoid-activated gating network $\mathcal{G}(\mathbf{H}_T)$:

$$\mathbf{\hat{H}} = \mathbf{H}_{T} + \mathcal{G}(\mathbf{H}_{T}) \odot \mathbf{H}_{V}$$

In weakly correlated environments, the gate suppresses cross-variate noise, gracefully falling back to robust univariate forecasting; in strongly correlated environments, it fully exploits cross-channel synergies.

### Loss & Training
Falcon-X optimizes a probabilistic masked reconstruction objective. The future horizon tokens of the reassembled representation are linearly projected to predict a predefined set of quantiles $\mathcal{Q}$. The overall training objective balances Quantile Loss and prototype orthogonality:

$$\mathcal{L} = \frac{1}{|\mathcal{Q}|\cdot M\cdot T}\sum_{q\in\mathcal{Q}}\sum_{i=1}^{M}\sum_{t=1}^{T}\max\left(q(\mathbf{Y}_{i,t}-\mathbf{\hat{Y}}_{i,t}^{(q)}), (q-1)(\mathbf{Y}_{i,t}-\mathbf{\hat{Y}}_{i,t}^{(q)})\right) + \alpha \mathcal{L}_{\text{orth}}$$

The model was pretrained on NVIDIA B200 GPUs using Megatron-LM in bf16 precision for one million iterations. The architecture accommodates a context length up to $L=8192$ and predicts $T=480$ steps in a single forward pass. Dynamic variate shuffling is enforced during training to ensure permutation-invariant, content-driven cross-variate modeling.

## Key Experimental Results

### Main Results
Zero-shot forecasting performance was evaluated on the GIFT-Eval and fev-bench benchmarks using Mean Absolute Scaled Error (MASE) for point accuracy and Continuous Ranked Probability Score (CRPS) for probabilistic calibration (lower is better):

| Benchmark Setting | Metric | Falcon-X (Ours) | Prev. SOTA / Strong Baseline | Gain |
|---|---|---|---|---|
| GIFT-Eval Overall | MASE | **0.687** | 0.693 (Timer-S1) / 0.698 (Chronos-2) | +0.9% / +1.6% |
| GIFT-Eval Overall | CRPS | **0.485** | 0.485 (Timer-S1 / Chronos-2) | Tied SOTA |
| GIFT-Eval (Medium Horizon) | MASE | **0.66** | 0.73 (Chronos-2) | +9.6% |
| GIFT-Eval (Long Horizon) | MASE | **0.67** | 0.76 (Chronos-2) | +11.8% |
| fev-bench Overall | MASE | 0.689 | 0.645 (Chronos-2) | -6.8% (Rank 2, surpasses TiRex/Toto) |
| fev-bench Overall | CRPS | 0.513 | 0.485 (Chronos-2) | -5.8% (Rank 2, surpasses TiRex/Toto) |

On the comprehensive GIFT-Eval leaderboard, Falcon-X achieved the lowest overall MASE and tied for top CRPS. Notably, Falcon-X's advantage widened over longer prediction horizons, maintaining stable MASEs of 0.66 and 0.67 on medium and long horizons, whereas Chronos-2 degraded noticeably (0.67 $\to$ 0.73 $\to$ 0.76).

### Ablation Study
Ablations on GIFT-Eval evaluated the architectural components and training strategies:

| Category | Configuration / Variant | Empirical Impact & Observation |
|---|---|---|
| Full Model | Falcon-X (Full) | Achieves optimal baseline forecasting error |
| Architecture | Only Positive Prototype ($\mathbf{K}_{\text{pos}}$) | Suffers the largest performance degradation; confirms necessity of negative affinities |
| Architecture | w/o Gated Residual Connection | Error increases significantly due to unfiltered cross-variate noise in weak-dependency datasets |
| Architecture | w/o Relative Timestamp & Mask | Degrades robustness when dealing with irregular sampling frequencies and missing values |
| Strategy | w/o Sampling Shuffle | Performance drops without permutation invariance; model overfits to fixed channel indices |
| Strategy | w/o Flexible Horizon Sampling | Decreases zero-shot generalization across unseen target forecasting horizons |
| Strategy | Two-Stage Curriculum Training | Inferior to joint pretraining; confirms temporal and spatial dynamics co-evolve naturally |

### Key Findings
- **Antagonistic Modeling is Essential**: Removing the negative prototype key $\mathbf{K}_{\text{neg}}$ produced the sharpest accuracy decline across all ablations, proving that opposing dynamics are prevalent in multivariate systems and that standard non-negative attention is fundamentally constrained.
- **Horizon Stability**: While foundation models perform similarly on short horizons, Falcon-X exhibits superior horizon-wise error stability on medium and long horizons, preventing cumulative autoregressive error propagation.
- **Multivariate Enhancement without Degradation**: Enabling multivariate inference significantly boosts performance on correlated series while preserving identical accuracy on univariate series, overcoming the regression issue where cross-variate models degrade on independent channels.

## Highlights & Insights
- **Differential Prototype Formulation**: Repurposing differential attention to contrast positive synergistic and negative antagonistic prototype keys neatly breaks the $[0, 1]$ non-negative barrier of Softmax attention with minimal computational overhead.
- **Linear Complexity via Decoupling**: Projecting heterogeneous physical channels into a compact prototype space ($C \in [6, 8]$) reduces cross-channel complexity from $\mathcal{O}(M^2)$ to linear $\mathcal{O}(M \cdot C)$, unlocking scalable modeling for high-dimensional systems.
- **Adaptive Gated Fallback**: The gated residual connection adaptively throttles cross-channel context based on individual temporal features, ensuring reliable fallback to univariate modeling when cross-variate dependencies are weak or noisy.

## Limitations & Future Work
- **Strictly Endogenous Modeling**: The current model focuses exclusively on endogenous multivariate series and lacks a dedicated interface for known future exogenous covariates (e.g., promotional calendars, weather forecasts).
- **Static Prototype Capacity**: The prototype count $C$ is a static global hyper-parameter; exploring dynamic, input-adaptive prototype capacities could benefit systems of varying structural complexity.
- **Edge Deployment Distillation**: Pretrained at 591M parameters on massive B200 clusters, compressing Falcon-X into lightweight models for edge and real-time industrial deployment represents a promising future direction.

## Related Work & Insights
- **vs Chronos-2**: Chronos-2 adopts group attention within raw physical spaces, leading to attention collapse and univariate-like behavior; Falcon-X aligns variables into an abstract prototype space with explicit differential dynamics.
- **vs Moirai 1.0**: Moirai flattens multivariate tokens into a monolithic sequence with quadratic cost and no semantic alignment; Falcon-X utilizes two-stage decoupled processing and soft-routing for linear scalability.
- **vs Timer-S1 / TiRex**: Existing channel-independent SOTA foundation models overlook inter-variable synergies; Falcon-X combines independent temporal feature extraction with global cross-variate prototype routing to capture both dimensions effectively.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling heterogeneous channels into differential latent prototypes突破 the non-negative attention bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 1M-iteration pretraining, multi-horizon breakdowns, exhaustive ablations, and qualitative case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, rigorous motivation, and tight alignment between architectural diagrams and key designs.
- Value: ⭐⭐⭐⭐⭐ Establishes an expressive, scalable blueprint for universal multivariate time series foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring](glucofm_a_dual_stream_foundation_model_for_continuous_glucose_monitoring.md)
- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[NeurIPS 2026\] TiRex-2: Generalizing TiRex to Multivariate Data and Streaming](tirex-2_generalizing_tirex_to_multivariate_data_and_streaming.md)
- [\[AAAI 2026\] ProbFM: Probabilistic Time Series Foundation Model with Uncertainty Decomposition](../../AAAI2026/time_series/probfm_probabilistic_time_series_foundation_model_with_uncertainty_decomposition.md)
- [\[ACL 2026\] A Unified Framework for Modeling Heterogeneous Financial Data via Dual-Granularity Prompting](../../ACL2026/time_series/a_unified_framework_for_modeling_heterogeneous_financial_data_via_dual-granulari.md)

</div>

<!-- RELATED:END -->
