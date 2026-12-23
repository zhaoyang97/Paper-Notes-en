---
title: >-
  [Paper Note] STAR: boosting time series foundation models for anomaly detection through STate-aware AdapteR
description: >-
  [NeurIPS 2026][time_series][time series foundation models] STAR introduces a plug-and-play state-aware adapter with an identity-guided state encoder, conditional bottleneck adapter, and numeral-state contrastive matching to effectively exploit discrete state variables for multivariate time series anomaly detection.
tags:
  - NeurIPS 2026
  - time_series
  - time series foundation models
  - anomaly detection
  - state-aware adapter
date: 2026-10-26
content_hash: a38cded3af68a498
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_/) for clean math rendering, diagrams, and cross-venue search.

# STAR: boosting time series foundation models for anomaly detection through STate-aware AdapteR

**Conference**: NeurIPS 2026  
**arXiv**: [2510.16014](https://arxiv.org/abs/2510.16014)  
**Paper**: [arXiv](https://arxiv.org/abs/2510.16014)  
**Area**: Time Series  
**Keywords**: Time Series Foundation Models, Multivariate Time Series Anomaly Detection, State Variables, Conditional Bottleneck Adapter, Multimodal Contrastive Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_/](https://en.papernotes.org/NeurIPS2026/time_series/star_boosting_time_series_foundation_models_for_anomaly_detection_through_state_/)  

## TL;DR

STAR introduces a plug-and-play STate-aware AdapteR for Time Series Foundation Models, combining an identity-guided state memory encoder, dynamic conditional bottleneck adaptation, and patch-level numeral-state matching to unlock discrete state modeling and boost multivariate anomaly detection across cyber-physical systems.

## Background & Motivation

Time Series Foundation Models (TSFMs) have demonstrated impressive performance on Multivariate Time Series Anomaly Detection (MTSAD) by leveraging rich representations learned from large-scale pre-training. However, the standard modeling paradigm implicitly presumes that time series consist almost exclusively of continuous numerical measurements, such as temperature, flow rate, vibration, or voltage. In real-world industrial and cyber-physical systems (CPS), time series routinely contain a substantial proportion of discrete "state variables" that describe operational status, including valve open/close positions, pump switch modes, machine target positions, or day-of-the-week indicators. These state variables do not merely correlate with numerical channels; they act as asymmetric operational preconditions that directly dictate the magnitude and temporal patterns of the continuous measurements.

Existing TSFMs fail to handle these critical state variables effectively due to two primary bottlenecks. First, foundation models typically lack pre-training on categorical state data and project them uniformly into continuous latent spaces via linear layers. This naive projection discards categorical semantics, fails to separate shared behaviors (e.g., switches among identical water pumps) from heterogeneous behaviors (e.g., valves vs. optical sensors), and scales poorly with variable cardinality. Second, current architectures treat all variables symmetrically in attention layers, erroneously assuming bidirectional equivalence rather than condition-based dependency. As a result, directly feeding state variables into models like UniTS often degrades anomaly detection accuracy rather than improving it. Furthermore, reconstruction-based detectors measure only numerical deviations, remaining completely blind to "state-value mismatch" anomalies where continuous variables fluctuate within legal numerical ranges but contradict the active physical state.

Rather than retraining multi-billion-parameter foundation models from scratch, this work tackles the challenge from the perspective of Parameter-Efficient Fine-Tuning (PEFT). By freezing the underlying backbone, the burden of modeling state variables is shifted entirely to an external, lightweight adapter. **Core idea: introduce STAR, a plug-and-play state-aware adapter that extracts categorical semantics via a compact learnable state memory, modulates frozen foundation model weights through state-conditioned low-rank adapters with dynamic bottleneck masking, and detects state-value mismatch anomalies via patch-wise numeral-state contrastive matching.**

## Method

### Overall Architecture

STAR is designed to adapt any frozen TSFM backbone (e.g., DADA, UniTS, Moment, Timer) to complex industrial time series comprising $C_n$ numerical channels $\bm{X}^n \in \mathbb{R}^{T \times C_n}$ and $C_s$ discrete state channels $\bm{X}^s \in \mathbb{R}^{T \times C_s}$. The pipeline comprises three tightly coordinated components: an Identity-guided State Extractor that converts categorical state inputs into patch-level representations capturing both categorical semantics and temporal dynamics; a Conditional Bottleneck Adapter (CB Adapter) that uses state representations to dynamically generate low-rank adaptation parameters and adjust bottleneck capacities for modulating the backbone's numerical transformations; and a Numeral-State Matching module that contrasts patch-level numerical embeddings against state embeddings to capture subtle cross-modal logical contradictions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    InS["Discrete State Channels Xˢ"] --> SE["1. Identity-guided State Extractor<br/>Sinusoidal encoding + memory routing + temporal patch aggregation"]
    SE --> Spatch["Patch-wise State Representation S_patch"]
    
    InN["Numerical Time Series Xⁿ"] --> BB["Frozen TSFM Backbone<br/>Transformer / Encoder layers"]
    
    Spatch --> CBA["2. Conditional Bottleneck Adapter<br/>SVD weight decomposition + state parameter generator + dynamic mask"]
    CBA -.->|Modulates low-rank update ΔW| BB
    
    BB --> RecOut["Reconstructed Numerical Output X̂ⁿ"]
    BB --> Npatch["Patch-wise Numerical Embedding N_patch"]
    
    Spatch --> NSM["3. Numeral-State Matching Module<br/>Cross-modal patch contrastive learning"]
    Npatch --> NSM
    
    RecOut --> ScoreRec["Point-wise Reconstruction Score score_rec"]
    NSM --> ScoreMatch["Patch-wise Cosine Distance score_match"]
    
    ScoreRec --> Fusion["Linear interpolation alignment & multiplicative fusion"]
    ScoreMatch --> Fusion
    Fusion --> Out["Final Composite Anomaly Score score_total"]
```

### Key Designs

**1. Identity-guided State Extractor: Decoupling Categorical Semantics and Multi-Variable Temporal Patterns**

Conventional categorical embeddings assign dedicated learnable vectors to every discrete category across all variables, causing parameter explosions and ignoring semantic similarities across related sensors. STAR addresses this by introducing a compact, learnable State Memory matrix $\bm{S} \in \mathbb{R}^{N \times d}$ containing $N$ $d$-dimensional basis vectors (empirically $N \in [15, 25]$ is sufficient). Using sinusoidal position encodings, the variable index $i$ and its active state value $s(i)$ are transformed into variable identity $\bm{I}_v$ and state identity $\bm{I}_s$. A memory routing network computes routing weights $\bm{W}_s = f(\text{concat}(\bm{I}_v, \bm{I}_s))$ and applies a smoothed top-$K$ soft mask to select a dynamic subset of $K$ memory vectors, yielding point-wise state embeddings $\bm{S}_{\text{point}} = \bm{W}_{\text{mask}} \otimes \bm{S}$. Next, a temporal encoder divides the point-wise sequence into $m$ patches of length $l$, sequentially applying intra-patch aggregation $\bm{P}_{\text{intra}} = f_1(\bm{P})$, inter-patch contextual modeling $\bm{P}_{\text{inter}} = f_2(\bm{P}_{\text{intra}}) + \bm{P}_{\text{intra}}$, and adaptive cross-variable weighted pooling to generate global patch-level state representations $\bm{S}_{\text{patch}} \in \mathbb{R}^{m \times d}$.

To ensure balanced utilization across the State Memory and avoid router collapse, STAR introduces a coefficient-of-variation load-balancing loss $\mathcal{L}_{\text{bal}}$:
$$\mathcal{L}_{\text{bal}} = \left( \frac{\text{var}(\bm{E}_{\text{sel}})}{\text{avg}(\bm{E}_{\text{sel}})} \right)^2 + \left( \frac{\text{var}(\bm{E}_{\text{imp}})}{\text{avg}(\bm{E}_{\text{imp}})} \right)^2$$
where $\bm{E}_{\text{sel}}$ and $\bm{E}_{\text{imp}}$ track the average selection frequency and routing magnitude across all memory slots.

**2. Conditional Bottleneck Adapter: State-Conditioned Dynamic Low-Rank Parameter Generation**

Standard LoRA employs static low-rank weight updates $\Delta \bm{W} = \bm{A}\bm{B}$, which cannot adapt to rapidly changing physical regimes. The Conditional Bottleneck Adapter dynamically generates adaptation parameters conditioned on current system states. To preserve pre-trained knowledge, STAR performs Singular Value Decomposition (SVD) on the pre-trained weight matrix $\bm{W}_0 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ and truncates it to rank $r$, obtaining static orthogonal projection bases $\bm{A} = \bm{U}\bm{\Sigma}_1 \in \mathbb{R}^{d_{\text{in}} \times r}$ and $\bm{B} = \bm{\Sigma}_2\bm{V} \in \mathbb{R}^{r \times d_{\text{out}}}$ which remain frozen during fine-tuning. For the $t$-th patch, a parameter generator maps the state representation $\bm{S}_{\text{patch}}^t$ to patch-specific core parameters $\bm{R} \in \mathbb{R}^{r \times r}$ and channel scales $\bm{D} \in \mathbb{R}^{d_{\text{out}} \times 1}$:
$$\Delta \bm{W} = \bm{A}\bm{R}\bm{B} \odot \bm{D}$$
Furthermore, an adaptive soft mask $\bm{M} = \text{sigmoid}((\bm{R}_{\text{mask}} - \Gamma)/\epsilon)$ modulates the core adaptation matrix $\bm{R} = \bm{M} \odot \bm{R}_{\text{init}}$, where $\bm{R}_{\text{mask}}$ and the dynamic threshold $\Gamma$ are generated from the state embedding. This mechanism dynamically contracts or expands the adapter's information bottleneck, filtering out irrelevant noise during stable regimes while selectively gating anomaly features.

**3. Numeral-State Matching: Patch-Level Contrastive Learning for State-Value Mismatches**

Standard MTSAD frameworks rely exclusively on time series reconstruction. In industrial settings, however, many severe faults occur when continuous signals fluctuate within typical historical amplitudes but violate the active discrete state (e.g., high motor current despite an idle state). Reconstructing discrete indices fails to signal such discrepancies. STAR resolves this by formulating a patch-level Numeral-State Matching module. During fine-tuning, the co-occurring numerical patch embedding $\bm{N}_{\text{patch}}^t$ and state patch embedding $\bm{S}_{\text{patch}}^t$ form a natural positive pair, while all non-aligned pairs in the batch serve as negative examples. The model optimizes an InfoNCE contrastive objective:
$$\mathcal{L}_{\text{match}} = -\frac{1}{M}\sum_{t=1}^{M}\log\left( \frac{\exp(\text{sim}(\bm{N}_{\text{patch}}^t, \bm{S}_{\text{patch}}^t)/\tau)}{\sum_{k=1}^M \exp(\text{sim}(\bm{N}_{\text{patch}}^k, \bm{S}_{\text{patch}}^t)/\tau)} \right)$$
During inference, test sequences produce point-wise numerical reconstruction errors $\text{score}_{\text{rec}} = \text{avg}(\text{mse}(\hat{\bm{X}}_{\text{test}}^n, \bm{X}_{\text{test}}^n))$ and patch-level cross-modal cosine distances $\text{score}_{\text{match}} = 1 - \text{sim}(\bm{N}_{\text{patch}}, \bm{S}_{\text{patch}})$. After aligning temporal resolutions via 1D linear interpolation, both scores are merged multiplicatively:
$$\text{score}_{\text{total}} = \text{score}_{\text{rec}} \times \text{softmax}(\text{score}'_{\text{match}})$$
This joint scoring amplifies anomaly detections when either continuous dynamics deviate significantly or state-value semantics contradict each other.

### A Worked Example

Consider a water treatment testbed (SWaT) featuring a motorized valve switch MV201 and a flow transmitter FIT201. Under normal operation, when the valve is open ($s=0.5$), water flow remains stable at a high level; when closed ($s=0$), flow drops to zero; and during transitioning ($s=1$), flow rapidly surges or drops. In an attack scenario, the valve command is spoofed to remain fully open ($s=0.5$), yet physical flow plummets unexpectedly:
1. The State Extractor receives variable identity $\text{Id}_v(\text{MV201})$ and state value $0.5$. After sinusoidal mapping, the router activates $K=7$ basis vectors from the State Memory ($N=25$), producing a state patch embedding $\bm{S}_{\text{patch}}$ representing the "steady open flow" operational regime.
2. The Conditional Bottleneck Adapter processes $\bm{S}_{\text{patch}}$ to dynamically synthesize adaptation kernel $\bm{R}$, modulating the frozen Transformer layers to expect high, steady flow dynamics.
3. Because the backbone is conditioned on the steady-state regime, it cannot easily reconstruct the rapid decline, resulting in elevated numerical reconstruction errors $\text{score}_{\text{rec}}$.
4. Concurrently, the numerical embedding $\bm{N}_{\text{patch}}$ (reflecting falling flow) exhibits low cosine similarity with $\bm{S}_{\text{patch}}$ (steady open state), causing the mismatch score $\text{score}'_{\text{match}}$ to spike.
5. The multiplicative fusion yields an immediate surge in $\text{score}_{\text{total}}$, detecting the state-value mismatch fault right at onset, whereas unconditioned baselines fail to recognize the drop because sharp decreases appear frequently in other normal training phases.

### Loss & Training

During the adaptation phase, the entire TSFM backbone remains strictly frozen; only STAR parameters (state memory, routing MLP, adapter generation heads, and contrastive projection layers) are updated. The joint training loss is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \lambda_1 \mathcal{L}_{\text{bal}} + \lambda_2 \mathcal{L}_{\text{match}}$$
where $\mathcal{L}_{\text{rec}}$ is the MSE reconstruction loss on numerical variables, $\mathcal{L}_{\text{bal}}$ ensures load-balanced memory routing, and $\mathcal{L}_{\text{match}}$ enforces cross-modal alignment. Models are fine-tuned using just 10% of downstream target data.

## Key Experimental Results

### Main Results

STAR was evaluated across five real-world multivariate datasets containing state variables: MSL, SMAP (NASA rover telemetry), SWaT (water infrastructure), Genesis (cyber-physical production machinery), and NYC (taxi and ride-hailing traffic). Four leading foundation models were used as backbones: task-specific detector DADA, and task-general models UniTS, Moment, and Timer. Baseline adaptation approaches included standard backbone fine-tuning and LoRA fine-tuning.

The primary results across threshold-irrelevant metrics (AUC-ROC as A-R, VUS-ROC as V-R, VUS-PR as V-P) are summarized below:

| Backbone | Adaptation | MSL (A-R / V-R / V-P) | SMAP (A-R / V-R / V-P) | SWaT (A-R / V-R / V-P) | Genesis (A-R / V-R / V-P) | NYC (A-R / V-R / V-P) |
|---|---|---|---|---|---|---|
| **DADA** | Backbone | 0.702 / 0.746 / 0.284 | 0.406 / 0.451 / 0.123 | 0.814 / 0.740 / 0.558 | 0.802 / 0.832 / 0.154 | 0.492 / 0.652 / 0.050 |
|  | + LoRA | 0.721 / 0.765 / 0.298 | 0.420 / 0.463 / 0.129 | 0.807 / 0.735 / 0.562 | 0.784 / 0.818 / 0.153 | 0.514 / 0.666 / 0.052 |
|  | **+ STAR** | **0.787** / **0.803** / **0.323** | **0.447** / **0.490** / **0.129** | **0.838** / **0.753** / **0.577** | **0.896** / **0.911** / **0.165** | **0.571** / **0.701** / **0.065** |
| **UniTS** | Backbone | 0.747 / 0.794 / 0.296 | 0.515 / 0.555 / 0.145 | 0.236 / 0.337 / 0.126 | 0.704 / 0.770 / 0.017 | 0.486 / 0.613 / 0.044 |
|  | + LoRA | 0.748 / 0.796 / 0.298 | 0.529 / 0.567 / 0.148 | 0.235 / 0.336 / 0.125 | 0.706 / 0.777 / 0.018 | 0.508 / 0.622 / 0.049 |
|  | **+ STAR** | **0.776** / **0.810** / **0.332** | **0.535** / **0.575** / **0.154** | **0.242** / **0.355** / **0.137** | **0.809** / **0.850** / **0.038** | **0.595** / **0.717** / **0.082** |
| **Moment** | Backbone | 0.714 / 0.753 / 0.281 | 0.520 / 0.561 / 0.145 | 0.267 / 0.376 / 0.185 | 0.886 / 0.906 / 0.155 | 0.521 / 0.632 / 0.045 |
|  | + LoRA | 0.716 / 0.755 / 0.287 | 0.521 / 0.563 / 0.145 | 0.272 / 0.383 / 0.190 | 0.889 / 0.908 / 0.184 | 0.526 / 0.636 / 0.045 |
|  | **+ STAR** | **0.771** / **0.807** / **0.309** | **0.524** / **0.562** / **0.146** | **0.283** / **0.388** / **0.198** | **0.949** / **0.950** / **0.254** | **0.576** / **0.680** / **0.050** |
| **Timer** | Backbone | 0.749 / 0.793 / 0.299 | 0.530 / 0.571 / 0.149 | 0.226 / 0.326 / 0.125 | 0.842 / 0.854 / 0.100 | 0.517 / 0.628 / 0.043 |
|  | + LoRA | 0.750 / 0.789 / 0.311 | 0.535 / 0.575 / 0.155 | 0.234 / 0.337 / 0.126 | 0.902 / 0.887 / 0.158 | 0.455 / 0.602 / 0.039 |
|  | **+ STAR** | **0.786** / **0.812** / **0.344** | **0.538** / **0.579** / **0.154** | **0.244** / **0.352** / **0.129** | **0.931** / **0.944** / **0.179** | **0.541** / **0.658** / **0.050** |

Extended evaluation across threshold-relevant metrics (ACC, Range-F1, Affiliated-F1) further confirmed STAR's superiority: on MSL, DADA+STAR improved Affiliated-F1 from 0.747 to 0.803 and AUC-ROC from 0.702 to 0.790; on Genesis, DADA+STAR improved Affiliated-F1 from 0.890 to 0.930 and Range-Precision from 0.333 to 0.571.

### Ablation Study

To evaluate each module's contribution, an ablation study was conducted on MSL and Genesis with DADA and UniTS backbones:

| Row | State Encoder | CB Adapter | N-S Matching | MSL DADA (V-R / V-P) | MSL UniTS (V-R / V-P) | Genesis DADA (V-R / V-P) | Genesis UniTS (V-R / V-P) | Note |
|:---:|:---:|:---:|:---:|---|---|---|---|---|
| 1 | ✗ | ✗ | ✗ | 0.746 / 0.284 | 0.794 / 0.296 | 0.832 / 0.154 | 0.770 / 0.017 | Baseline fine-tuning |
| 2 | ✗ | ✓ | ✗ | 0.762 / 0.295 | 0.792 / 0.299 | 0.855 / 0.154 | 0.784 / 0.022 | Adapter without state memory |
| 3 | ✗ | ✗ | ✓ | 0.755 / 0.290 | 0.800 / 0.298 | 0.841 / 0.157 | 0.780 / 0.019 | Matching without state memory |
| 4 | ✓ | ✓ | ✗ | 0.803 / 0.323 | 0.807 / 0.311 | 0.872 / 0.156 | 0.819 / 0.021 | State memory + CB adapter |
| 5 | ✓ | ✗ | ✓ | 0.760 / 0.295 | 0.805 / 0.321 | 0.854 / 0.150 | 0.805 / 0.024 | State memory + matching |
| 6 | ✓ | ✓ | ✓ | **0.807** / **0.331** | **0.810** / **0.332** | **0.911** / **0.165** | **0.850** / **0.038** | Complete STAR |

### Key Findings

- **Synergistic Mutual Reinforcement**: Comparing Rows 1-3 with Rows 4-5 shows that neither the CB Adapter nor Numeral-State Matching yields substantial gains without the Identity-guided State Encoder. Accurate categorical state embedding is the critical prerequisite for effective conditioning. When all three modules are combined (Row 6), contrastive matching sharpens state representations, which in turn enhances the conditioning quality of the adapter, establishing a virtuous performance cycle.
- **Outsized Gains in CPS Physical Systems**: Improvements are most pronounced on datasets featuring clear physical causality between states and continuous signals (Genesis and NYC), where V-R improved by 8.73% and 9.17% on DADA. This validates STAR's ability to model asymmetric operational preconditions.
- **Hyperparameter Robustness**: Sensitivity experiments reveal that routing to $K=7$ vectors provides optimal expressiveness; a compact memory capacity of $N \in [15, 25]$ is sufficient to represent complex state spaces without overfitting; and low-rank compression ratios of $d_{\text{in}}/r \in \{2, 3\}$ achieve the best trade-off between performance and compute efficiency.

## Highlights & Insights

- **Condition-Based Modulation vs. Symmetric Concat**: Instead of feeding state variables symmetrically into self-attention, STAR utilizes states to dynamically generate model weights, aligning with the real-world physical causal flow where discrete states govern continuous behaviors.
- **Parameter-Efficient State Semantics via MoE Memory**: Routing categorical variables into a compact shared memory captures semantic overlap among related components while avoiding the dimensional explosion of traditional embedding lookup tables.
- **Multi-Modal Contrastive Alignment for Non-Reconstructible Faults**: Bypassing artificial anomaly synthesis, STAR contrasts aligned numerical and state patches to effectively expose silent logical mismatches that leave continuous signals within normal numeric bounds.

## Limitations & Future Work

- **Dependence on Explicit State Channel Identification**: STAR currently relies on prior knowledge of which input channels are discrete states. While experiments with discretized pseudo-covariates on numerical datasets (PSM, PUMP, ECG) show potential, automated unsupervised state-channel discovery warrants further investigation.
- **Patch-Level Temporal Granularity**: The contrastive matching module operates at patch resolution, which might slightly smooth out single-timestamp transient spikes or ultra-brief state flips.
- **Future Directions**: Extending state-aware conditioning to multivariate forecasting and imputation tasks, and coupling state memory with LLM text prompts for natural-language industrial diagnosis.

## Related Work & Insights

- **vs Classical Deep MTSAD (TimesNet, Anomaly Transformer, TranAD)**: Traditional architectures train from scratch and treat discrete variables as simple continuous floats, lacking both foundation model pre-trained priors and asymmetric condition modeling. STAR equips general pre-trained backbones with dedicated state perception.
- **vs TSFM Fine-Tuning Adapters (AdaPTS, MSFT)**: Existing foundation model adapters focus primarily on forecasting via multi-scale channel mixing, ignoring categorical state conditioning. STAR provides the first dedicated adapter tailored for discrete state variables and state-value anomaly detection.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Identifies a critical blind spot in TSFMs and provides an elegant MoE-memory and conditional adapter formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 5 real CPS datasets and 4 state-of-the-art foundation backbones across 10+ metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Thorough motivation, rigorous formulation, and clear ablation and case studies.
- Value: ⭐⭐⭐⭐⭐ A practical plug-and-play adapter that bridges the gap between theoretical foundation models and industrial deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] CoRA: Boosting Time Series Foundation Models for Multivariate Forecasting through Correlation-aware Adapter](../../ICLR2026/time_series/cora_boosting_time_series_foundation_models_for_multivariate_forecasting_through.md)
- [\[NeurIPS 2026\] TENET: Time-point Encoding Network for Multivariate Time Series Anomaly Detection](https://en.papernotes.org/NeurIPS2026/time_series/tenet_time-point_encoding_network_for_multivariate_time_series_anomaly_detection/)
- [\[NeurIPS 2026\] VACE: Learning Geometrically Structured Representations for Time Series Anomaly Detection](https://en.papernotes.org/NeurIPS2026/time_series/vace_learning_geometrically_structured_representations_for_time_series_anomaly_d/)
- [\[ICLR 2026\] When Foundation Models Are One-Liners: Limitations and Future Directions for Time Series Anomaly Detection](../../ICLR2026/time_series/when_foundation_models_are_one-liners_limitations_and_future_directions_for_time.md)
- [\[NeurIPS 2026\] Retrieval Over Training: Similarity search-based Model Selection for Time Series Anomaly Detection](https://en.papernotes.org/NeurIPS2026/time_series/retrieval_over_training_similarity_search-based_model_selection_for_time_series_/)

</div>

<!-- RELATED:END -->
