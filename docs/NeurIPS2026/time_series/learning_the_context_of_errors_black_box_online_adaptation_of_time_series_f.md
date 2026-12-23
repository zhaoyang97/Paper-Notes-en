---
title: >-
  [Paper Note] Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models
description: >-
  [NeurIPS 2026][Time Series][Foundation Models] A black-box online adaptation framework for time series foundation models that learns context-conditioned error distributions via linear decomposition and Boltzmann routing.
tags:
  - NeurIPS 2026
  - Time Series
  - Foundation Models
  - Online Adaptation
  - Black-Box Adaptation
date: 2026-10-30
content_hash: ba7fbc489303924d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/) for clean math rendering, diagrams, and cross-venue search.

# Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.14222](https://arxiv.org/abs/2606.14222)  
**Code**: [https://github.com/Fifthky/ORCA](https://github.com/Fifthky/ORCA)  
**Area**: Time Series  
**Keywords**: Time Series Foundation Models, Black-Box Online Adaptation, Context of Errors, Boltzmann Router, Bayesian Update  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/](https://en.papernotes.org/NeurIPS2026/time_series/learning_the_context_of_errors_black_box_online_adaptation_of_time_series_f/)  

## TL;DR
Addressing the challenge where commercialized time series foundation models (TSFMs) are deployed as closed-source APIs with no gradient or weight access, this paper presents ORCA, a black-box online adaptation framework that learns error distributions conditioned jointly on history inputs and base predictions, incorporating a structural-bias linear adapter, decay replay buffer, and a Boltzmann confidence router.

## Background & Motivation
Time series forecasting plays an indispensable role in practical operations spanning energy grid dispatch, traffic routing, and meteorological planning. Following the success of foundation models in natural language processing and computer vision, Time Series Foundation Models (TSFMs)—such as the Chronos series, Moirai, TiRex, TimesFM, and Sundial—have rapidly gained prominence, exhibiting strong zero-shot forecasting capabilities across unseen domains. However, real-world streaming data inherently experiences non-stationary temporal concept drift, and a substantial domain gap persists between general pre-training corpora and the physical dynamics of specific downstream tasks, demanding continuous online adaptation.

As foundation models mature commercially, future enterprise-grade TSFMs will likely be delivered as closed-source cloud API services where users only have black-box inference query privileges. Unfortunately, almost all existing time series test-time adaptation methods depend either on white-box fine-tuning (e.g., SOLID and DSOF require local computation graphs and parameter updates) or grey-box fine-tuning (e.g., TAFAS, ADAPT-Z, and $\delta$-Adapter require gradient backpropagation through frozen backbones). In a strict black-box API setting, both paradigms become infeasible. Existing black-box attempts also suffer from critical drawbacks: parallel ensemble approaches like ELF are bottlenecked by the weak capacity of external lightweight models, while output-only residual correction models like the Ada-Y variant of $\delta$-Adapter learn solely from base model outputs, capturing *what* errors occurred but missing the input context necessary to discern *when* and *under what conditions* they arise.

In black-box online adaptation for TSFMs, what exactly should the adapter learn? The authors uncover a key insight: predictive errors are never isolated Gaussian noise, but are strictly conditioned on both the input sequences and the base model's predictions. **Core idea: formulate black-box online adaptation as learning the conditional error expectation $P(\mathbf{E}_t \mid \mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}})$, utilizing a lightweight linear adapter with inductive decomposition bias and a statistical physics-inspired Boltzmann confidence router to deliver robust, bounded, and plug-and-play streaming residual correction.**

## Method

### Overall Architecture
ORCA (Online Residual Contextual Adaptation) comprises three main components: an error context constructor, a Linear Adapter with strong structural inductive bias, and an energy-based Boltzmann Router. During streaming inference, the historical look-back sequence $\mathbf{X}_t \in \mathbb{R}^{D \times L}$ is passed to the frozen black-box TSFM to generate the base forecast $\mathbf{Y}_t^{\mathrm{base}} \in \mathbb{R}^{D \times H}$. The Linear Adapter takes the concatenated context $\mathbf{C}_t = [\mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}]$ as input to predict the residual correction $\Delta\hat{\mathbf{Y}}_t$, producing an adapted forecast $\mathbf{Y}_t^{\mathrm{ada}}$. Simultaneously, the Boltzmann Router evaluates recent exponential moving average (EMA) error energies to dynamically derive a channel-wise confidence vector $\mathbf{c}_t$, blending base and adapted forecasts into the final output $\mathbf{Y}_t^{\mathrm{comb}}$. When ground truth arrives at step $t+H$, the retrospective snapshot is placed into an exponentially decaying FIFO replay buffer, periodically triggering predictive-space Bayesian updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Historical Input Sequence X_t"] --> B["Black-Box Base TSFM<br/>Generates Base Forecast Y_t^base"]
    A --> C["Error Context Construction<br/>Concatenates C_t = [X_t, Y_t^base]"]
    B --> C
    C --> D["Linear Adapter<br/>MA Decomposition + Trend/Seasonal/Channel Layers"]
    D --> E["Adapted Residual Forecast<br/>Y_t^ada = Y_t^base + ΔY_t"]
    B --> F["Boltzmann Router<br/>Tracks EMA Error Energy to Compute Confidence c_t"]
    E --> F
    F --> G["Final Combined Forecast<br/>Y_t^comb = (1-c_t)⊙Y_t^base + c_t⊙Y_t^ada"]
    G --> H["Ground Truth Horizon Arrival<br/>Snapshot Stored in Decay FIFO Buffer"]
    H --> I["Predictive-Space Bayesian Update<br/>Decay Sampling & Prior Model Anchoring"]
    I -.->|Updates Adapter Parameters| D
```

### Key Designs

**1. Context-Conditioned Error Modeling and Mathematical Equivalence: Answering What to Learn**  
Prior black-box methods often attempt residual autoregression on past errors or condition exclusively on model predictions, divorcing errors from the operational environment that produced them. ORCA posits that true errors $\mathbf{E}_t = \mathbf{Y}_t^{\mathrm{GT}} - \mathbf{Y}_t^{\mathrm{base}}$ depend intimately on the input context. Mathematically, minimizing the expected Mean Squared Error (MSE) risk:
$$\mathcal{R}(f) = \mathbb{E}_{\mathbf{C}_t, \mathbf{E}_t}\left[\|\mathbf{E}_t - f(\mathbf{C}_t)\|_F^2\right] = \mathbb{E}_{\mathbf{C}_t}\left[\mathbb{E}_{\mathbf{E}_t \mid \mathbf{C}_t}\left[\|\mathbf{E}_t - f(\mathbf{C}_t)\|_F^2 \mid \mathbf{C}_t\right]\right]$$
Taking the derivative of the inner expectation with respect to each output element and setting it to zero proves that the optimal deterministic mapping $f^*(\mathbf{C}_t)$ is exactly the conditional expectation:
$$f^*(\mathbf{C}_t) = \mathbb{E}[\mathbf{E}_t \mid \mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}]$$
This foundational property bridges probabilistic modeling with deterministic regression: rather than constructing complex generative density estimators, concatenating the input window $\mathbf{X}_t$ and base output $\mathbf{Y}_t^{\mathrm{base}}$ into $\mathbf{C}_t \in \mathbb{R}^{D \times (L+H)}$ provides the exact sufficient contextual representation needed for expected residual regression.

**2. Structurally Biased Linear Adapter: Regularizing High-Noise Streaming Residuals**  
Residual sequences in non-stationary streaming series exhibit heavy stochastic noise and low signal-to-noise ratios, rendering deep non-linear architectures highly prone to catastrophic overfitting. ORCA deliberately selects a linear decomposition architecture with strong inductive bias. The contextual input $\mathbf{C}_t$ first passes through a Moving Average Decomposition block to isolate low-frequency trend components from high-frequency seasonal dynamics. Dedicated Trend and Seasonal linear layers project these components across time horizons, followed by Channel Mixing layers that capture cross-variable dependencies. Kernel sizes scale dynamically ($25$ for $H > 30$, $7$ for $H \le 30$), imposing effective temporal smoothness constraints with minimal computational footprint.

**3. Boltzmann Confidence Routing Mechanism: Dynamic Guardrails Against Negative Transfer**  
A paramount concern in online adaptation is preventing performance degradation relative to the frozen base model during unexpected distribution shocks. Borrowing from statistical mechanics, ORCA models smoothed predictive error as the "energy state" of an expert: lower error signifies lower energy and higher occupancy probability. The router maintains exponential moving average (EMA) errors for base and adapted models across channels with momentum $\alpha$:
$$\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}} = \alpha \mathbf{e}_{t-1}^{\mathrm{ada}} + (1-\alpha)\hat{\boldsymbol{\varepsilon}}_{t-2}^{\mathrm{ada}}, \quad \hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{base}} = \alpha \mathbf{e}_{t-1}^{\mathrm{base}} + (1-\alpha)\hat{\boldsymbol{\varepsilon}}_{t-2}^{\mathrm{base}}$$
A channel-wise Boltzmann softmax with temperature $\tau$ assigns the routing confidence vector $\mathbf{c}_t \in [0, 1]^D$:
$$\mathbf{c}_t = \frac{\exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}}/\tau)}{\exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{base}}/\tau) + \exp(-\hat{\boldsymbol{\varepsilon}}_{t-1}^{\mathrm{ada}}/\tau)}$$
The combined forecast is computed via channel broadcasting: $\mathbf{Y}_t^{\mathrm{comb}} = \mathbf{Y}_t^{\mathrm{base}} \odot (\mathbf{1}-\mathbf{c}_t) + \mathbf{Y}_t^{\mathrm{ada}} \odot \mathbf{c}_t$. This mechanism connects to the Discounted Exponential Weights (DEW) framework, theoretically establishing a sublinear regret bound $\mathcal{O}(\sqrt{T})$. When distribution shifts impair the adapter ($\mathbf{e}_t^{\mathrm{ada}} \gg \mathbf{e}_t^{\mathrm{base}}$), $\mathbf{c}_t \to \mathbf{0}$, gracefully falling back to the base foundation model.

**4. Predictive-Space Bayesian Update & Decay Replay: Balancing Plasticity and Stability**  
Conventional parameter-space regularizers impose heavy computational overheads and struggle with streaming drift. ORCA casts online adaptation as Maximum a Posteriori (MAP) estimation directly in the predictive space. Under isotropic Gaussian likelihood and prior distributions, the negative log-posterior yields the Bayesian loss:
$$\mathcal{L}(s_t, \theta) = \frac{1}{H \times D} \left( \|\mathbf{Y}_t^{\mathrm{GT}} - \mathbf{Y}_t^{\mathrm{ada}}\|_F^2 + \bar{c}_t \|\mathbf{Y}_t^{\mathrm{ada}} - \mathbf{Y}_t^{\mathrm{prior}}\|_F^2 \right)$$
where $\bar{c}_t = \mathrm{mean}(\mathbf{c}_t)$ from the Boltzmann Router serves as a bounded surrogate in $(0, 1)$ for the theoretical precision ratio $\sigma_{\mathrm{obs}}^2 / \sigma_{\mathrm{prior}}^2$. High adapter confidence anchors the current model firmly to the prior snapshot $\theta_{\mathrm{prior}}$, while declining confidence reduces the penalty, allowing swift adaptation. Combined with an exponential decay probability sampler over a 3000-snapshot FIFO buffer, recent transitions receive priority updates while historical anchors preserve stability.

### Loss & Training
ORCA decouples continuous per-step inference from periodic cycle training. While inference operates at every time step $t$, complete snapshots $s_t = \{\mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}, \mathbf{Y}_t^{\mathrm{GT}}\}$ enter the buffer once ground truth resolves at $t+H$. Every $H$ steps, a training cycle samples batches of size 256 using exponential decay probabilities. An AdamW optimizer ($\text{lr} = 1\times 10^{-4}$, weight decay $1\times 10^{-5}$) performs 10 update steps with an $L_1$ penalty of $1\times 10^{-3}$ on channel mixing weights. The updated adapter parameters are then cloned to update the frozen prior $\theta_{\mathrm{prior}}$ for subsequent cycles.

## Key Experimental Results

### Main Results
The comprehensive evaluation spans 8 benchmark datasets, 5 recent competitive foundation models (Chronos-2, Moirai 2.0, TiRex, TimesFM-2.5, Sundial), and 3 horizons ($H \in \{30, 96, 336\}$). The table below details average normalized MSE and relative error reduction percentages (negative percentages indicate superior performance):

| Dataset | Metric | Chronos-2 (Base/Ref.) | Moirai-2 (Base/Ref.) | TiRex (Base/Ref.) | TimesFM-2.5 (Base/Ref.) | Sundial (Base/Ref.) | Cross-Model Avg. |
|---------|--------|-----------------------|----------------------|-------------------|-------------------------|---------------------|------------------|
| ETTh1   | MSE    | 0.2756 / 0.2605 (-5.5%) | 0.2653 / 0.2579 (-2.8%) | 0.2671 / 0.2579 (-3.5%) | 0.2771 / 0.2634 (-4.9%) | 0.2381 / 0.2460 (+3.3%) | -2.7% |
| ETTh2   | MSE    | 0.0373 / 0.0366 (-1.8%) | 0.0350 / 0.0355 (+1.3%) | 0.0357 / 0.0355 (-0.5%) | 0.0369 / 0.0366 (-0.9%) | 0.0358 / 0.0360 (+0.6%) | -0.3% |
| ETTm1   | MSE    | 0.2197 / 0.2038 (-7.2%) | 0.2538 / 0.2164 (-14.7%)| 0.2564 / 0.2149 (-16.2%)| 0.2229 / 0.2053 (-7.9%) | 0.2103 / 0.2014 (-4.2%) | -10.1% |
| ETTm2   | MSE    | 0.0245 / 0.0224 (-8.7%) | 0.0274 / 0.0232 (-15.3%)| 0.0263 / 0.0233 (-11.4%)| 0.0260 / 0.0231 (-10.9%)| 0.0248 / 0.0232 (-6.5%) | -10.6% |
| Exchange| MSE    | 0.0031 / 0.0031 (-0.0%) | 0.0033 / 0.0034 (+2.0%) | 0.0035 / 0.0032 (-8.5%) | 0.0033 / 0.0032 (-3.1%) | 0.0042 / 0.0037 (-10.4%)| -4.0% |
| Weather | MSE    | 0.0477 / 0.0435 (-8.9%) | 0.0565 / 0.0446 (-21.2%)| 0.0542 / 0.0463 (-14.5%)| 0.0497 / 0.0441 (-11.3%)| 0.0415 / 0.0408 (-1.7%) | -11.5% |
| Electricity | MSE| 0.0571 / 0.0517 (-9.5%) | 0.0576 / 0.0522 (-9.5%) | 0.0549 / 0.0503 (-8.5%) | 0.0579 / 0.0525 (-9.4%) | 0.0484 / 0.0453 (-6.4%) | -8.7% |
| Traffic | MSE    | 0.2239 / 0.2202 (-1.7%) | 0.2246 / 0.2217 (-1.3%) | 0.2462 / 0.2367 (-3.8%) | 0.2219 / 0.2201 (-0.8%) | 0.2564 / 0.2425 (-5.4%) | -2.6% |
| **Average** | MSE| **-5.4%** | **-7.7%** | **-8.4%** | **-6.1%** | **-3.8%** | **-6.3%** |

### Ablation Study
The table below highlights performance under various learning hypotheses (adapter input configurations) and structural components averaged across 6 benchmark datasets, 5 base models, and 3 horizons:

| Configuration / Learning Hypothesis | Relative MSE Drop (%) | Description |
|-------------------------------------|------------------------|-------------|
| **Full Model ORCA** (Input X & Prediction Y) | **+6.51%** | Optimal configuration validating the contextual error hypothesis |
| Past Error Only | -0.70% | Degrades baseline; residual autoregression fails under noise |
| Input X Only | +4.90% | Missing the base model's forward trajectory |
| Prediction Y Only | +4.30% | Analogous to Ada-Y; misses input state where errors occurred |
| Input + Prediction + Past Error (X + Y + Error) | +6.10% | Extra past errors introduce noise and reduce gains |
| w/o Boltzmann Router | +5.23% | Drops 1.28 pp; loses safety guardrails against negative transfer |
| Hard Binary Router (H=96) | +3.80% | Binary switching overreacts to stochastic spikes |
| w/o Channel Mixing | +5.95% | Omits cross-variate residual correlation |
| w/o Bayesian Prior Loss | +6.02% | Lacks predictive anchoring; prone to catastrophic forgetting |
| w/o Decay FIFO Buffer | +5.80% | Uniform buffer loses fast responsiveness to recent drift |

### Key Findings
- **"What to Learn" Matters More than Model Complexity**: Conditioning solely on past errors degrades performance (-0.70%), whereas conditioning jointly on history input and model prediction achieves the peak gain (+6.51%). Errors reflect the base model's structural blind spots within specific context regimes, rather than an isolated stationary sequence.
- **Robustness via Soft Gating**: Across 40 evaluated cases, ORCA reduces forecasting error in 90% of scenarios. In the remaining edge cases where adaptation struggles (e.g., Sundial on ETTh1), degradation is strictly constrained under 3.3%, while positive gains reach up to 21.2%.
- **Negligible Online Latency Overhead**: On a single NVIDIA B200 GPU, ORCA adds only 12–25 ms inference latency per step and 34–62 ms amortized per-step overhead, comfortably supporting minute-level and sub-minute streaming operations.

## Highlights & Insights
- **Grounding Error Context in Expectation Theory**: Proving that MSE minimization seeks the conditional expectation $\mathbb{E}[\mathbf{E}_t \mid \mathbf{X}_t, \mathbf{Y}_t^{\mathrm{base}}]$ provides rigorous theoretical justification for using simple input-output concatenation as context.
- **Energy-Based Safety Guardrails**: Casting tracking errors as thermodynamic Boltzmann energies yields a closed-form, soft confidence score with proven sublinear regret, safeguarding against catastrophic negative adaptation.
- **Predictive-Space Bayesian Formulation**: Using routing confidence as an empirical precision surrogate replaces parameter-space Fisher matrices, neatly harmonizing plasticity and stability without touching backbone weights.

## Limitations & Future Work
- **Reliance on Base Model Competence**: As an additive corrector, ORCA assumes the foundation model outputs reasonable baseline trends; it cannot rectify complete foundational collapse.
- **Deterministic Point Forecast Scope**: The framework operates on mean or median predictions under MSE; extending black-box error context learning to full quantile densities or diffusion trajectories remains an open frontier.
- **Local Smoothing Penalties**: The prior loss introduces mild over-smoothing on extreme level anomalies and high-frequency shockwaves, motivating event-triggered adaptive prior scaling.

## Related Work & Insights
- **vs ELF (ICML 2025)**: ELF relies on parallel ensembling with an independent small forecaster, bottlenecked by the auxiliary model's capacity; ORCA directly models the base model's contextual errors.
- **vs $\delta$-Adapter Ada-Y (ICLR 2025)**: Ada-Y conditions only on base output $Y$, answering "what errors occurred"; ORCA conditions on $X$ and $Y$, capturing "when and why errors occurred".
- **vs TAFAS / SOLID / DSOF**: These white/grey-box methods require backpropagation or internal layer tuning; ORCA operates entirely through input-output queries, making it uniquely viable for closed-source commercial APIs.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pioneers black-box online adaptation for closed-source TSFM APIs with an insightful error context hypothesis and Boltzmann routing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated across 5 modern SOTA foundation models, 8 benchmarks, 3 horizons, multi-seed runs, and baseline adaptations.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured narrative from problem definition to formal mathematical derivations and empirical verification.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, lightweight, and reliable client-side adaptation blueprint for future enterprise time series API deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](ts_icl_a_flexible_time_indexed_foundation_model_for_tim.md)
- [\[NeurIPS 2026\] Why Do Time Series Models Need Long Context Windows?](https://en.papernotes.org/NeurIPS2026/time_series/why_do_time_series_models_need_long_context_windows/)
- [\[NeurIPS 2026\] OATS: Online Data Augmentation for Time Series Foundation Models](https://en.papernotes.org/NeurIPS2026/time_series/oats_online_data_augmentation_for_time_series_foundation_models/)
- [\[NeurIPS 2026\] GlucoFM-Bench: Benchmarking Time-Series Foundation Models for Blood Glucose Forecasting](https://en.papernotes.org/NeurIPS2026/time_series/glucofm_bench_benchmarking_time_series_foundation_models_for_blood_glucose_forec/)
- [\[NeurIPS 2026\] From Retrieval to Recognition: Knowledge-Enhanced Post-training of Time Series Foundation Models for Classification](https://en.papernotes.org/NeurIPS2026/time_series/from_retrieval_to_recognition_knowledge_enhanced_post_training_of_time_seri/)

</div>

<!-- RELATED:END -->
