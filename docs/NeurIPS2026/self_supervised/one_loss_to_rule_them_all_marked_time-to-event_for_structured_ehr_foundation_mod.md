---
title: >-
  [Paper Note] One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models
description: >-
  [NeurIPS 2026][Self-Supervised Learning][EHR Foundation Model] ORA introduces a marked time-to-event pretraining objective that jointly models future event timing and continuous measurements across irregular clinical trajectories.
tags:
  - NeurIPS 2026
  - Self-Supervised Learning
  - Electronic Health Records
  - Marked Point Process
  - Foundation Models
date: 2026-10-31
content_hash: 588a4e320d3fbb76
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/) for clean math rendering, diagrams, and cross-venue search.

# One Loss to Rule Them All: Marked Time-to-Event for Structured EHR Foundation Models

**Conference**: NeurIPS 2026  
**arXiv**: [2602.00541](https://arxiv.org/abs/2602.00541)  
**OpenReview**: [https://openreview.net/forum?id=lNy0GEHZYE](https://openreview.net/forum?id=lNy0GEHZYE)  
**Area**: Self-Supervised Learning  
**Keywords**: electronic health records, foundation models, marked time-to-event, self-supervised pretraining, discretized joint likelihood  
**Web**: [https://en.papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/](https://en.papernotes.org/NeurIPS2026/self_supervised/one_loss_to_rule_them_all_marked_time-to-event_for_structured_ehr_foundation_mod/)  

## TL;DR
Addressing the irregular sampling and tightly coupled continuous measurements in structured electronic health records, ORA proposes a marked time-to-event pretraining objective that jointly models event timing and numerical values via a discretized composite code-specific likelihood, markedly outperforming next-token prediction across classification, survival, and regression tasks.

## Background & Motivation
Large-scale foundation models are shifting the paradigm of healthcare machine learning by learning generalizable representations that transfer across clinical tasks, patient cohorts, and health systems. Drawing inspiration from the unprecedented success of large language models, existing electronic health record (EHR) foundation models (such as BEHRT, CEHR-GPT, and Context Clue) typically formulate longitudinal patient encounters as autoregressive token sequences, using natural language next-token prediction (NTP) objectives for self-supervised pretraining. While this formulation delivers solid gains on standard downstream classification benchmarks, it fundamentally mismatches the underlying data-generating process of clinical medicine.

Clinical records are not sequences of discrete natural language tokens. Instead, they consist of irregularly sampled, heterogeneous medical events, where vital observations (e.g., laboratory tests, vital signs, medication dosages) inherently carry continuous numerical values. Conventional EHR foundation models attempt to accommodate these nuances via customized input representations—such as inserting artificial time tokens, learning time and value embeddings, or discretizing values into token bins. Crucially, these modifications focus exclusively on how data should be represented as input while leaving the pretraining loss function untouched. Consequently, next-token prediction fails to explicitly supervise temporal arrival times, assumes arbitrary conditional independencies between event timing and physiological measurements, and entirely ignores right censoring, which introduces structural missingness into patient trajectories.

Recent alternatives based on temporal point processes (TPP) or marked point processes (MTPP) attempt to model time-to-event dynamics (such as MOTOR, SurvivEHR, and ICareFM), but they either impose strict conditional independence between time and value, focus exclusively on abnormal clinical deterioration events, or break down when multiple clinical codes co-occur simultaneously. **Core idea: formulate structured EHR pretraining as a code-specific marked point process that jointly models the continuous distribution of event timing and associated numerical values via non-parametric quantile discretization, unified under a composite likelihood that naturally handles mixed-type events, concurrent occurrences, and right censoring.**

## Method

### Overall Architecture
ORA departs from the standard paradigm of autoregressively predicting the next discrete token by establishing a principled marked temporal point process objective tailored to EHR characteristics. Given a patient's historical trajectory of irregularly sampled medical events, ORA does not merely ask which code appears next; rather, for every potential clinical code in the medical vocabulary, it predicts the waiting time interval $\Delta t$ until its first future occurrence alongside its accompanying continuous numerical measurement $v$.

The pretraining objective is fully architecture-agnostic. It seamlessly integrates with both causal Transformer decoders (equipped with local attention and rotary position embeddings modulated by patient age) and state-space architectures like Mamba (leveraging linear-time sequence modeling over long clinical context). Input events are processed via hierarchical event encoding (summing embeddings of medical codes, quantized value bins, and elapsed time). After passing through the sequence backbone, hidden state representations are projected via an efficient parameter-sharing prediction head into discretized joint probability matrices, optimized end-to-end against the composite marked time-to-event likelihood.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input Clinical Trajectory<br/>(timestamp t, code m, value v)"] --> B["Hierarchical Encoding & Backbone<br/>Transformer / Mamba Hidden States"]
    B --> C["Code-Specific Marked Point Process"]
    subgraph C ["Code-Specific Marked Point Process"]
        direction TB
        C1["Bivariate Quantile Discretization<br/>T×V Joint Grid & Shared Head"]
        C2["Composite Marked TTE Likelihood<br/>Joint Event Modeling + Censoring Survival"]
        C1 --> C2
    end
    C --> D["Downstream Clinical Evaluation<br/>Classification (AUROC) / TTE (C-index) / Regression (R²)"]
```

### Key Designs

**1. Code-Specific Marked Point Process: Decoupling Concurrency and Incorporating Unbiased Survival**

Standard multivariate temporal point processes (TPP) model the intensity function $\lambda(t)$ for the elapsed interval $\Delta t$ to the next single event and its code type $m$. However, in real clinical practice, multiple diagnoses, procedures, and lab panels are recorded concurrently during a single visit, leading to inter-event intervals $\Delta t \approx 0$. This singularity destabilizes the intensity function and causes numerical collapse during pretraining.

To resolve this, ORA reframes the learning target around the **first future occurrence** of each individual medical code: $f_{i,j}^m = (\Delta t_j^m, v, \delta, m)$ after current time index $j$. If an event of code $m$ occurs in the future, the observation indicator is set to $\delta=1$, with $\Delta t_j^m$ denoting the elapsed interval and $v$ denoting its numerical measurement. If code $m$ is never observed before the end of the patient's record, it is treated as right-censored ($\delta=0$), setting $\Delta t_j^m = t_{i,N_i} - t_{i,j}$ as the interval up to the final recorded observation. Assuming all first occurrences of future codes are conditionally independent given patient history $\mathcal{H}_{i,<j}$, ORA defines the composite likelihood:
$$
\tilde{\mathcal{L}}_{\textsc{ORA}}(\theta) = \prod_{i=1}^N \prod_{j \in [1..N_i]} \prod_{(\Delta t, m, v, \delta) \in \mathcal{F}_{i,j}} p_{\theta_m}(\Delta t, v, \delta \mid \mathcal{H}_{i,<j})
$$
This reformulation completely eliminates sensitivity to exact temporal ordering among simultaneous events, avoids intensity explosion, and densely supervises multiple future clinical outcomes at every observation step, dramatically boosting sample efficiency.

**2. Bivariate Quantile Discretization: Non-Parametric Joint Density Estimation**

Directly integrating continuous time-to-event and measurement distributions requires rigid parametric density assumptions (such as Gaussian or Weibull priors), which fail to capture the skewed, multimodal, and heavy-tailed distributions typical of laboratory tests and physiological measurements. Inspired by discrete-time survival analysis (DeepHit), ORA discretizes the joint space into an adaptive non-parametric quantile grid.

Specifically, for each clinical code $m$, empirical quantiles are computed separately across the training cohort to form $T$ time intervals and $V$ value intervals. The neural network's final layer outputs a probability matrix $P^m(x) \in [0, 1]^{T \times V}$, where element $P^m[k, l]$ represents the joint probability of observing code $m$ within the $k$-th time quantile and $l$-th value quantile. The mapping function $q_m(t, v)$ maps continuous observations into their corresponding grid coordinates, while $q_m(t, \cdot)$ denotes the marginal time quantile when values are absent.

**3. Composite Marked TTE Likelihood: Joint Event Modeling with Censoring Marginalization**

Under the bivariate quantile grid, ORA's log-likelihood objective decomposes cleanly into supervised occurrence and right-censored survival terms:
$$
\log \tilde{\mathcal{L}}_{\textsc{ORA}}(\theta) = \sum_{i=1}^N \sum_{j=1}^{N_i} \sum_{(t, m, v, \delta) \in \mathcal{F}_{i,j}} \left[ \delta \log P_{\theta}^m[q_m(t,v)](\mathcal{H}_{i,<j}) + (1-\delta) \log \left( 1 - \sum_{k=1}^{q_m(t,\cdot)} \sum_{l=1}^V P_{\theta}^m[k,l](\mathcal{H}_{i,<j}) \right) \right]
$$
For observed clinical events ($\delta=1$), the objective maximizes the joint probability assigned to the ground-truth time-value bin, behaving as a standard cross-entropy loss. For unobserved, right-censored events ($\delta=0$), it enforces a low cumulative probability of observing the event prior to the end of follow-up, summing over all possible value quantiles $l \in [1..V]$ to marginalize out unobserved continuous values. For non-numeric events (e.g., diagnostic ICD codes or procedure codes), the value dimension is naturally integrated out, unifying heterogeneous event modalities within a single mathematical framework.

### Loss & Training
To maintain parameter efficiency despite vocabulary scaling, ORA employs a two-stage prediction head: hidden representations of dimension $D$ are first projected to an intermediate bottleneck $D_2$, and then routed to distinct heads for numeric versus non-numeric codes. The code vocabulary is filtered using an empirical entropy criterion to retain the most informative clinical events across the dataset. Experiments evaluate an 11-layer Transformer (hidden size 768, context length 8192, 119M parameters) and a 28-layer Mamba backbone (hidden size 768, intermediate size 1536, 120M parameters). Training utilizes AdamW with cosine learning rate scheduling and optimal grid settings $T=8$ time bins and $V=5$ value bins across hundreds of millions of clinical events.

## Key Experimental Results

### Main Results
Evaluation spans two major health systems: the public ICU dataset MIMIC-IV (364,000 patients) and the Columbia University Irving Medical Center repository CUMC (6.7 million patients across inpatient, outpatient, and emergency care). Downstream evaluation encompasses 15 clinically meaningful tasks: 7 binary classifications (in-hospital mortality, length of stay > 7 days, 30-day readmission, acute myocardial infarction AMI, steatotic liver disease MASLD, ischemic stroke, celiac disease), 4 time-to-event survival tasks (C-index), and 4 laboratory regression tasks (Creatinine, Platelets, PaO2/SpO2, Glucose). All foundation models are evaluated via linear probing on frozen embeddings.

The table below summarizes performance across representative clinical tasks on MIMIC-IV using the Transformer backbone:

| Model | Clf: Mortality (AUROC) | Clf: AMI (AUROC) | TTE: AMI (C-index) | TTE: Stroke (C-index) | Reg: Creatinine ($R^2$) | Reg: Platelets ($R^2$) |
|-------|------------------------|------------------|--------------------|-----------------------|-------------------------|------------------------|
| Baseline (XGBoost / Last Value) | 0.882 | 0.807 | 0.651 (DeepHit) | 0.574 (DeepHit) | 0.877 (Last Val) | 0.910 (Last Val) |
| CC-Llama (NTP) | 0.901 | 0.796 | 0.810 | 0.843 | 0.319 | 0.290 |
| MOTOR (TTE) | 0.954 | 0.825 | 0.811 | 0.832 | 0.556 | 0.298 |
| SurvivEHR (MTPP) | 0.898 | 0.803 | 0.756 | 0.832 | 0.607 | 0.437 |
| ICareFM (Abnormal TTE) | 0.935 | 0.802 | 0.757 | 0.809 | **0.784** | **0.844** |
| **ORA (Transformer)** | **0.965** | **0.827** | **0.833** | **0.890** | 0.603 | 0.605 |
| **ORA (Mamba)** | 0.939 | 0.832 | 0.856 | 0.849 | 0.645 | 0.659 |

On the external CUMC cohort, ORA demonstrates consistent superiority, achieving the highest average binary classification AUROC (0.834) and leading time-to-event prediction (0.755 C-index), confirming cross-institutional robustness.

### Ablation Study
To isolate the true causal impact of the pretraining loss function from confounding factors such as tokenization strategies or backbone capacities, an ablation was conducted under a fixed tokenizer and Transformer backbone (119M parameters):

| Config / Pretraining Loss | Mean Binary Classification | Mean Time-to-Event (C-index) | Mean Lab Regression ($R^2$) | Note |
|---------------------------|----------------------------|------------------------------|-----------------------------|------|
| **ORA (Full Marked TTE)** | **Best (AUROC 0.800)** | **Best (C-index 0.815)** | **Dominates NTP/TPP (0.415)** | Joint time and continuous value modeling |
| **TPP (Time Interval Only)** | Strong (AUROC 0.794) | Near Top (C-index 0.817) | Depressed (Mean $R^2$ ~0.325) | Marginalizes continuous values; value-blind |
| **NTP (Next-Token Prediction)** | Weakest (AUROC 0.776) | Significant Lag (C-index 0.735) | Lowest (Mean $R^2$ ~0.310) | Ignores continuous time intervals & censoring |

Hyperparameter search over time and value discretization bins ($T \in \{8, 16\}$, $V \in \{5, 10\}$) showed that $T=8, V=5$ achieved the lowest average rank (1.33) across downstream tasks, balancing fine-grained density estimation with stable optimization compared to overly fine bins ($T=8, V=10$ averaged 3.33).

### Key Findings
- **Pretraining loss is the primary driver of representation transferability**: Holding the architecture and tokenizer strictly constant, switching the objective from NTP to ORA yields massive performance jumps across tasks, proving that training losses aligned with data physical structure matter far more than model scaling alone.
- **Joint value modeling preserves time discrimination**: In contrast to pure TPP objectives that discard numeric values, ORA nearly doubles physiological regression accuracy ($R^2$ gains from ~0.32 to ~0.61 on key labs) without incurring any performance penalty on survival time prediction.
- **Pathology of narrow surrogate objectives**: Models like ICareFM, which optimize solely over extreme abnormal measurements, achieve inflated scores on specific lab regression benchmarks at the expense of severe degradation in general classification (AUROC drops to 0.719) and time-to-event calibration. ORA provides the most balanced foundation representation across all clinical modalities.

## Highlights & Insights
- **Principled incorporation of right censoring into self-supervised learning**: By casting survival analysis into non-parametric cumulative marginalization loss, ORA eliminates estimation bias caused by censored follow-ups and equips foundation models with native zero-shot survival capabilities.
- **Robust concurrency and mixed-type event handling**: By formulating future code occurrences as conditionally independent code-specific survival processes, ORA avoids the numerical breakdown of classical point processes on simultaneous events and seamlessly supports both discrete codes and continuous measurements.
- **Comprehensive multi-modal clinical benchmark paradigm**: The study establishes a much-needed benchmark protocol by extending EHR evaluation far beyond simple binary classification to include fine-grained survival horizons and continuous physiological regression.

## Limitations & Future Work
- **Quantile discretization resolution bounds**: Relying on static empirical quantile bins can limit precision when modeling sharply peaked or highly non-stationary physiological variables, suggesting a need for dynamic adaptive binning or continuous likelihood parameterizations.
- **Conditional independence simplification across codes**: While assuming conditional independence of first occurrences given patient history enables extreme computational efficiency and dense supervision, it overlooks intricate real-time cross-code clinical dependencies (e.g., acute respiratory failure triggering rapid multi-organ decline).
- **Physiological dynamics modeling in high-frequency regimes**: On highly volatile ICU lab measurements such as PaO2, static discrete likelihood representations still trail specialized dynamical differential models or recent-value heuristics.

## Related Work & Insights
- **vs. NTP Models (Context Clue / BEHRT)**: NTP forces clinical events into arbitrary linear token streams, relying on artificial discretization tokens. ORA directly optimizes marked temporal point processes, capturing irregular intervals and continuous measurements with substantially higher downstream transferability.
- **vs. Pure Time-to-Event Models (MOTOR)**: MOTOR pioneered unbiased temporal event pretraining but completely neglected continuous laboratory measurements. ORA extends this paradigm to joint time-value modeling, unlocking strong physiological regression capabilities.
- **vs. Specialized Marked Point Process Models (SurvivEHR / ICareFM)**: SurvivEHR assumes conditional independence between time and values and fails on concurrent events; ICareFM ignores non-numeric clinical events entirely. ORA solves both issues within a unified, well-behaved composite likelihood.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Principled integration of marked point processes and non-parametric survival analysis into self-supervised EHR pretraining.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 6.7M+ patients, 15 diverse clinical tasks, strict controlled-variable ablations, and dual backbone architectures.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and compelling empirical justification.
- Value: ⭐⭐⭐⭐⭐ Sets a new gold standard for EHR foundation model objective design, demonstrating that training objectives must match data structure.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Calibrating Scientific Foundation Models with Inference-Time Stochastic Attention](https://en.papernotes.org/NeurIPS2026/self_supervised/calibrating_scientific_foundation_models_with_inference_time_stochastic_attentio/)
- [\[ICML 2026\] Towards One-for-All Anomaly Detection for Tabular Data](../../ICML2026/self_supervised/towards_one-for-all_anomaly_detection_for_tabular_data.md)
- [\[CVPR 2026\] Scaling Dense Event-Stream Pretraining from Visual Foundation Models](../../CVPR2026/self_supervised/scaling_dense_event-stream_pretraining_from_visual_foundation_models.md)
- [\[NeurIPS 2026\] Can 4D Foundation Models Remember?](https://en.papernotes.org/NeurIPS2026/self_supervised/can_4d_foundation_models_remember/)
- [\[NeurIPS 2026\] CanViT: Toward Active-Vision Foundation Models](https://en.papernotes.org/NeurIPS2026/self_supervised/canvit_toward_active_vision_foundation_models/)

</div>

<!-- RELATED:END -->
