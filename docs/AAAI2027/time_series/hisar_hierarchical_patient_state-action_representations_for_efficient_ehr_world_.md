---
title: >-
  [Paper Note] HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling
description: >-
  [AAAI 2027][Causal Inference][EHR World Models] HiSAR directly encodes structured ICU records and improves offline action-conditioned forecasts at lower training cost than a controlled text baseline.
tags:
  - AAAI 2027
  - Causal Inference
  - Electronic Health Records
  - World Models
  - Time Series
content_hash: 7277bb41dd84fc00
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_/) for clean math rendering, diagrams, and cross-venue search.

# HiSAR: Hierarchical Patient State-Action Representations for Efficient EHR World Modeling

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.09456](https://arxiv.org/abs/2612.09456)  
**Code**: [https://github.com/jameszhou-gl/HiSAR](https://github.com/jameszhou-gl/HiSAR)  
**Area**: Time Series  
**Keywords**: electronic health records, world models, hierarchical representations, action-conditioned forecasting, time series  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_/](https://en.papernotes.org/AAAI2027/time_series/hisar_hierarchical_patient_state-action_representations_for_efficient_ehr_world_/)  

## TL;DR

HiSAR encodes structured electronic health records (EHRs) directly through a clinical hierarchy to forecast future patient states given recorded actions, improving multi-step forecasts and reducing training cost against a controlled text baseline in offline MIMIC-IV evaluation.

## Background & Motivation

Fixed-endpoint prediction and hourly state forecasting answer different questions. The former can use an entire history to estimate an outcome without representing how one interval follows another. The latter must preserve changes in observations and specify which actions are given when forecasting the next state. Placing observations and actions in a single autoregressive event stream preserves their order but can turn both into tokens to predict rather than using actions to condition state transitions.

One existing approach writes each hour of tabular data as text and extracts vectors from a pretrained language model. Variable identities, units, and even missingness can be written down, but the encoder must recover from strings a structure that the tables already provide. A world model also has to repeat this encoding across many hours. The problem is not simply to make the encoder smaller: averaging all structured variables would discard useful organization among related measurements.

HiSAR keeps native fields, separates what was recorded from how it was observed, and uses clinical groupings at aggregation time. **Core Idea**: build separate state and action vectors through a variable–concept–category hierarchy, then use hourly aligned actions to modulate the state transition predictor.

## Method

### Overall Architecture

The model takes hourly slices of historical EHR and static admission information. Variable Tokenization and Clinical Hierarchical Aggregation encode states and actions separately; Action-Modulated Prediction uses the admission vector as context and forecasts the next hourly latent state from state history and aligned action vectors. Joint-Embedding Training encodes actual observations from the next hour as a target without feeding them to the current prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Hourly observations and actions"] --> B["Variable Tokenization"]
    B --> C["Clinical Hierarchical<br/>Aggregation"]
    C -->|State history and aligned actions| D["Action-Modulated Prediction"]
    S["Static admission vector"] --> D
    D --> E["Next hourly latent state prediction"]
    C -.->|Training only: encode next-hour observations| F["Joint-Embedding Training"]
    E -.-> F
```

### Key Designs

**1. Variable Tokenization: distinguish variable identity, recorded value, and observation process**

The encoder constructs one vector per variable per hour without text tokenization. For schema semantics, it looks up separate embeddings for variable identity, concept, category, value type, role, and unit, then adds them. For recorded content, continuous values go through a shared multilayer perceptron (MLP), whereas categorical and binary values use a lookup table. Both components use the same dimension, so two measurements with identical raw values need not have identical tokens.

The third component is observation context: another MLP projects whether the variable was observed that hour, the time since its most recent observation, and the within-hour count. The sum of the three vectors forms the variable token. This lets the model represent an hour with no new record differently from one with repeated measurements of similar values. It may also capture recording habits, not just patient state.

**2. Clinical Hierarchical Aggregation: pool related variables before pooling clinical categories**

Each concept first uses its own learned query to pool its variables, each high-level category uses its own query to pool its concepts, and a global query pools the category vectors into one hourly vector. The weights come from scaled dot products between the query and member tokens, with a softmax within the current group. The schema fixes the hierarchy, but pooling weights depend on the input: heart rate is considered alongside related vital signs first rather than competing immediately with every observation.

The same architecture runs separately for observations and actions, with independent token encoders and query parameters. Of 178 variables, 124 are observations and 54 are actions, spanning 27 concepts and 6 categories overall; each hour yields a pair of 512-dimensional vectors. The streams can therefore be pooled separately and aligned by hour at the predictor.

**3. Action-Modulated Prediction: condition transitions without adding positions to the state stream**

The predictor starts with a static admission vector followed only by historical states. Rather than inserting extra tokens, each action modulates its aligned state token through AdaLN-Zero in every layer. The action produces separate normalization shift, scale, and residual gate parameters for the attention and feed-forward branches; the residual gates start near zero. The static admission token uses zero action conditioning, and causal masking limits access to static context and states up to the current position. Here, “causal” describes attention ordering, not identification of intervention effects.

With $z_t$ the state at hour $t$, $a_t$ its aligned action, $z_d$ the static admission vector, and $H$ the history length, the next-state prediction is:

$$
\hat z_{t+1}=P_\theta(z_d,z_{t-H+1:t},a_{t-H+1:t}).
$$

Causal masking lets one forward pass produce next-step predictions at each position in a history window. By contrast, multi-step autoregressive rollout at test time feeds predicted states back to the model and continues conditioning on logged actions rather than predicting future actions.

**4. Joint-Embedding Training: predict latent states without collapsing to a constant vector**

The same state encoder maps next-hour observations to the training target. Minimizing prediction error alone is insufficient: if the encoder always emits the same vector, the predictor can look accurate. Sketched Isotropic Gaussian Regularization (SIGReg) projects minibatch states onto random unit directions and uses characteristic-function matching to push the projected distributions toward a standard Gaussian, discouraging collapse.

Training adds latent mean squared error to weighted SIGReg. It does not train a raw-EHR reconstruction decoder or feed next-hour observations to the predictor. Whether a state vector retains decodable observations is a separate evaluation question, not a source of pretraining supervision.

### A Worked Example

Figure 2 illustrates one hourly heart-rate field: 120 bpm, an observation present that hour, recency of 0 hours, and a within-hour count of 2. Content encoding handles the value, schema semantics supplies identity, type, unit, and grouping, and observation context accounts for presence, recency, and count. The combined token goes into the vital-sign concept, then the bedside-measurement category, and ultimately contributes to the hourly state.

The same hour’s action vector comes from the independent encoder and modulates the state token inside the predictor. One-step prediction produces a latent vector, not a heart-rate value. To compare it with actual future observations, a separately trained evaluation decoder maps the vector back to observation space. This example illustrates the data flow, not an individual prediction result.

### Loss & Training

The training history length is $H=12$, the predictor has 4 layers and 8 attention heads, and the SIGReg weight is $\lambda=0.09$. The paper reports training for 10 epochs on one NVIDIA H200 with BF16, AdamW, and a batch size of 128. Learning starts at $10^{-4}$ with 1% linear warmup and cosine decay to $10^{-5}$; the checkpoint with the lowest validation loss is selected.

## Key Experimental Results

### Main Results

MIMIC-IV v2.2 contains 72,208 ICU stays from 50,645 patients in this study. Patient-level splitting yields 50,599 training, 10,676 validation, and 10,933 test stays. Longer stays are segmented with windows capped at 72 hours and a stride of 12 hours. Appendix Table S1 distinguishes 282,260 original windows from the 279,663 that meet the pretraining history requirement.

Table 1 compares models after projecting their latent predictions into the same 124 standardized observation variables. Each model gets an MLP decoder trained independently under a matched protocol and frozen at test time; latent errors are not directly comparable. $R^2=0$ corresponds to a mean-prediction reference, and negative values fall below it.

| Observation-space metric | Clin-JEPA* | Flat-struct | STraTS | HiSAR |
|---|---:|---:|---:|---:|
| 1-hour MSE (lower is better) | 1.042 | 0.982 | 0.709 | 0.631 |
| 1-hour $R^2$ (higher is better) | -0.043 | 0.018 | 0.290 | 0.369 |
| 6-hour $R^2$ | -0.045 | -0.109 | 0.283 | 0.341 |
| 12-hour $R^2$ | -0.095 | -0.223 | 0.246 | 0.269 |
| 24-hour $R^2$ | -0.095 | -0.443 | 0.206 | 0.228 |

In offline rollouts that continue to use recorded actions, HiSAR obtains a 24-hour observation-space $R^2$ of 0.228, versus 0.206 for STraTS.

### Ablation Study

Table 5 always retains recorded content. S, O, and H denote schema semantics, observation context, and hierarchical aggregation. Removing H preserves all token components and substitutes flat attention for hierarchical aggregation; it is not the mean-pooling Flat-struct baseline.

| Config | 1-hour observation-space $R^2$ | Cohen’s $d$ | Mean downstream AUROC |
|---|---:|---:|---:|
| Without S and O | 0.300 | 0.556 | 0.802 |
| Without S | 0.284 | 0.645 | 0.807 |
| Without O | 0.197 | 0.688 | 0.810 |
| Without H | 0.337 | 0.632 | 0.822 |
| Full model | 0.369 | 0.819 | 0.809 |

### Key Findings

- Of the single deletions, removing observation context hurts 1-hour $R^2$ the most, but removing S and O together does not lower it further; their contributions are not additive. Hierarchical aggregation improves forecasting and group separation, but not mean AUROC in the ablation table.
- Table 2 measures displacement as the Euclidean distance between admission and 72-hour latent states. Cohen’s $d$ is the difference in mean displacement between deteriorating and stable groups divided by the pooled standard deviation. HiSAR scores 0.819 versus 0.220 for Clin-JEPA*. Appendix Table S2 includes SOFA-related variables as state features, so separation between SOFA-defined groups shows alignment with an existing clinical measure, not independent clinical validation.
- Across 8 downstream tasks, linear probes on frozen encoders see only representations from the first 12 hours. Mean AUROC/AUPRC is 0.809/0.479 for HiSAR, 0.739/0.376 for Clin-JEPA*, and 0.821/0.491 for LightGBM trained on raw features. The downstream cohort requires at least 36 observed hours, which limits the scope of the comparison.
- In Table 4’s single-H200 BF16 comparison, encoding throughput is 134,389 versus 561 states per second for HiSAR and Clin-JEPA*, respectively. Their best validation checkpoints take approximately 0.56 and 21 GPU-hours. These are measured costs for two training recipes, not a matched timing with only the encoder swapped.
- In the retrospective action-sensitivity check in Figure 4, changing the input separates the fitted trajectories of both models. The direction of HiSAR’s predicted difference in mean arterial pressure matches the authors’ expectation. The check does not observe an actual outcome for the same patient under a different action sequence and does not estimate a treatment effect.

## Highlights & Insights

- An action changes the computation within a state token rather than entering the same stream and leaving the model to infer how the two relate. This makes the boundary between conditioning inputs and prediction targets explicit and makes input-sensitivity checks easier to interpret.
- Forecast accuracy, representation geometry, and downstream probes measure different properties. Flat attention leads in mean AUROC, while the full model leads in rollouts and trajectory separation. Endpoint classification alone is therefore not enough to choose a world-model encoder.

## Limitations & Future Work

- The evidence comes from one ICU data source. Variable mappings, units, and measurement schedules may change across institutions; sensitivity to missingness patterns and cross-site schema mappings should be assessed separately.
- Associations between observed histories and logged actions may reflect illness severity and the process that selects treatments. The paper does not identify causal effects or validate rollouts for clinical decision-making.
- Observation-space performance depends jointly on the predictor, latent representation, and evaluation decoder. Future comparisons could break down errors by variable category and forecasting horizon, and use matched predictors to isolate encoding costs from action-injection design.

## Related Work & Insights

- **vs Clin-JEPA**: both predict patient states in latent space. The original Clin-JEPA uses text encoding, multi-phase co-training, and an interleaved sequence, whereas HiSAR operates on structured fields. This paper’s Clin-JEPA* is a controlled Qwen3-0.6B proxy, not a reproduction of the original 8B checkpoint.
- **vs STraTS**: STraTS represents sparse clinical time series through features and values. The paper adapts it to test flat structured encoding and adds clinical hierarchy in HiSAR. Both beat the mean reference at 24 hours, so the hierarchy does not account for all predictive skill.
- **vs LeWorldModel**: both use decoder-free joint embedding and anti-collapse regularization. HiSAR adapts this idea to irregular records with a clinical variable hierarchy and aligned action modulation.

## Rating

- Novelty: 4/5. Native EHR fields and clinical hierarchy fit directly into action-conditioned prediction.
- Experimental Thoroughness: 4/5. The paper covers multiple horizons, ablations, and efficiency, but not cross-institution generalization.
- Writing Quality: 4/5. The method, training, and observation-space evaluation are clearly separated; the appendix clarifies window counts.
- Value: 4/5. The paper provides a lightweight, comparable structured approach for offline EHR trajectory world models.
