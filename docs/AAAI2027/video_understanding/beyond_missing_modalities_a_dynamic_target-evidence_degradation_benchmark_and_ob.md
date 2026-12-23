---
title: >-
  [Paper Note] Beyond Missing Modalities: A Dynamic Target-Evidence Degradation Benchmark and Observability-Tempered State Innovation Diffusion for RGB-T Tracking
description: >-
  [AAAI 2027][LLM Safety directory][Robustness] A controlled benchmark separates the presence of a sensor reading from the strength of the evidence it provides.
tags:
  - AAAI 2027
  - LLM Safety
  - Multimodal Robustness
  - Observability
  - State Estimation
date: 2026-12-10
content_hash: d931adc2dc4a8c13
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Missing Modalities: A Dynamic Target-Evidence Degradation Benchmark and Observability-Tempered State Innovation Diffusion for RGB-T Tracking

**Conference**: AAAI 2027 (acceptance author-reported only; not independently verified)  
**arXiv**: [2612.08791](https://arxiv.org/abs/2612.08791)  
**Area**: Video Understanding  
**Keywords**: multimodal robustness, observability, state estimation, innovation, controlled degradation  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob/](https://en.papernotes.org/AAAI2027/video_understanding/beyond_missing_modalities_a_dynamic_target-evidence_degradation_benchmark_and_ob/)  

## TL;DR
RGBT-TED separates observation availability from evidence quality, and OTSID uses evidence strength to regulate corrections to a temporal prediction, retaining an author-reported 96.2% of its Standard success rate on LasHeR-TED under Extreme degradation.

## Background & Motivation
It is easy to tell whether an input is present, but presence alone does not establish that it describes the current state. In a benign sensor-quality test, for example, a stream may continue sending a reading that simply repeats the previous one. An estimator that treats every delivery as fresh evidence can repeatedly override a sensible prediction with stale information.
Discarding the entire stream instead can waste the parts that are still credible.

Standard evaluations report overall performance, while hard-missingness protocols ask what happens when inputs disappear altogether. Neither readily distinguishes gradual weakening, plausible but stale readings, and recovery.
This also obscures the role of training versus inference: a harder input does not necessarily mean the model needed to see the same distortion in training. It may instead lack a way to defer an unreliable correction at inference time.

**Core idea**: Keep the benchmark reference state fixed while changing how the evidence evolves, and separate the history-based prediction from the current correction so observation strength can regulate the latter.

## Method

### Overall Architecture
On the evaluation side, the **Evidence Lifecycle** changes observation conditions while retaining the reference annotations. The estimator starts with **Temporal Prediction**, then uses **Observation Discriminability** to summarize current inputs into evidence content and evidence strength.
**Tempered Innovation** represents a correction to the historical prediction. Reference annotations used for training are not inputs at inference time. The diagram shows information relationships in the experiment only.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Benchmark inputs<br/>and annotations"] --> B["Evidence Lifecycle"]
    B --> D["Observation<br/>Discriminability"]
    C["Temporal Prediction"] --> E["Tempered Innovation"]
    D --> E
    E --> F["State estimate"]
    B -. "Unchanged annotations" .-> G["Aggregate evaluation"]
    F --> G
```

### Key Designs

**1. Evidence Lifecycle: Weak evidence is not zero evidence**

RGBT-TED distinguishes evidence that is weaker but useful, evidence that looks plausible but no longer reflects the current state, and absence of useful evidence.
One controlled episode has onset, persistence, and recovery rather than treating frames of different quality as independent anomalies.
Severity grades share an episode structure, and a higher grade can mean longer exposure as well as stronger degradation; the grades are not a dose curve for a single physical variable.

Fixed reference annotations allow the same task to be compared under different observation qualities.
Standard means the protocol did not modify the samples, not that readings were ideal or noise-free; milder conditions need not score below Standard.

**2. Temporal Prediction: Specify what to expect without new evidence**

The estimator predicts the current state from recent estimates. This establishes a reference for the correction instead of asking the current observation to produce the final answer directly.
Making that reference explicit helps distinguish errors in historical extrapolation from errors caused by the current evidence.
If the underlying state changes while evidence is missing, the prior cannot determine how much it changed.

**3. Observation Discriminability: Separate evidence content from correction strength**

The paper distinguishes whether an input exists, whether it appears repetitive, how relevant it is to the task, and how distinct its response is relative to alternatives. Neither the delivery of a reading nor a strong local response is sufficient to establish reliability.
The same evidence provides a summary of content and a measure of strength. Content determines the direction of the correction, while strength determines how much weight that direction should carry.
Normalizing weights alone can make uniformly strong and uniformly weak evidence look the same, which motivates retaining a separate strength term.

**4. Tempered Innovation: Estimate the deviation from a temporal prediction**

The innovation is the difference between state and temporal prediction, $r_t=s_t-\bar{s}_t$; it does not regenerate the whole state.
In the paper's diffusion formulation, denoising separates a history-only branch from an observation-induced correction. As observation strength falls, the latter fades, while the history-based branch can still yield an innovation.
Zero observation strength therefore means no observation-induced correction, not an unchanged state or the absence of uncertainty.

### Loss & Training
Training supervises the state, innovation denoising, and evidence relevance. Labels for relevance do not directly calibrate observation strength, which is mainly constrained through estimation performance.
Validity flags that exclude inappropriate supervision during training are not provided at inference time. Degradation labels can structure a training comparison without implying that the model knows those conditions at test time.

## Key Experimental Results

### Main Results
Cached Table 1: LasHeR / LasHeR-TED. Both precision rate (PR) and success rate (SR) are percentages; higher is better.
The figures are benchmark-wide aggregates, not scores for any specific civilian subset.

| Condition | OTSID PR / SR | CADTrack PR / SR | Difference (points) |
|---|---:|---:|---:|
| Standard | 76.2 / 61.1 | 75.8 / 60.2 | +0.4 / +0.9 |
| Moderate | 76.6 / 61.5 | 72.2 / 57.8 | +4.4 / +3.7 |
| Extreme | 72.9 / 58.8 | 69.2 / 55.5 | +3.7 / +3.3 |

The paper reports 96.2% SR retention under Extreme, meaning the ratio to the model's own Standard SR, not its absolute SR.
CADTrack is the baseline with an official release used here for comparison, not necessarily the runner-up for every condition and metric.

### Ablation Study
Cached Table 4 compares variants under the same benchmark conditions; differences are not evidence of real-world deployment performance.

| Config | Standard PR / SR | Extreme PR / SR |
|---|---:|---:|
| Full OTSID | 76.2 / 61.1 | 72.9 / 58.8 |
| Without temporal-validity cue | 76.3 / 61.2 | 71.1 / 57.2 |
| Without relative reliability | 76.3 / 60.7 | 70.6 / 56.1 |
| Without relevance and its supervision | 73.9 / 58.9 | 66.8 / 53.6 |
| Previous state as prior | 76.0 / 60.4 | 67.3 / 54.2 |
| Without tempering observation corrections | 76.4 / 61.4 | 69.1 / 55.4 |

### Key Findings
- Without tempering, Standard performance improves slightly but Extreme performance drops; Standard rankings cannot substitute for a robustness comparison.
- Removing relevance also removes its supervision, so the row cannot isolate the effect of the relevance factor itself.
- In Table 2, OTSID scores 71.2 / 57.7 under Extreme without degradation augmentation and 72.9 / 58.8 with it. This better isolates the role of model structure than reporting only the augmented result, but it does not establish causality across distributions.

## Highlights & Insights
- Reusing the reference state separates changes in the task from changes in observation quality.
- The most useful distinction is between whether evidence is worth trusting and what it says. The former regulates correction relative to a historical prediction rather than merely ranking sources.
- Reporting absolute performance and retention side by side avoids confusing a high starting score with a smaller decline.

## Limitations & Future Work
- The cache supports only benchmark-wide comparisons, not conclusions about arbitrary benign settings, devices, or subsets.
- A historical prior can accumulate errors when multiple inputs provide no useful evidence for a prolonged period. Reducing the observation weight does not create new evidence.
- Controlled distortion varies both magnitude and duration. Separating their contributions requires separate reporting in a closed evaluation, not reverse-engineering the current severity curves.

## Related Work & Insights
- **vs hard-missingness benchmarks**: Hard missingness tests what happens without an input; RGBT-TED also tests inputs that remain present but are no longer informative.
- **vs absolute-state diffusion**: Both can denoise, but OTSID estimates a deviation from history, separating the prior from the observation-induced correction.

## Rating
- Novelty: 4/5; organizes evaluation and estimation around evidence lifecycle and innovation.
- Experimental Thoroughness: 4/5; includes main comparisons, training-distribution controls, and ablations, but external validity is unproven.
- Writing Quality: 4/5; clearly separates availability from observation strength.
- Value: 4/5; offers a useful way to compare multimodal robustness under controlled degradation.
