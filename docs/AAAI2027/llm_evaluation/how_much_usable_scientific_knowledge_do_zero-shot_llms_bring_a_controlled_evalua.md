---
title: >-
  [Paper Note] How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones
description: >-
  [AAAI 2027][Time Series][LLM Evaluation] With evidence and actions matched, a zero-shot forecasting office was equivalent to a static track prior, while supervised fine-tuning matched a bounded gate.
tags:
  - AAAI 2027
  - Time Series
  - LLM Evaluation
  - Zero-Shot Reasoning
  - Tropical Cyclones
content_hash: cf70e48ec351a100
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_evaluation/how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_evaluation/how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua/) for clean math rendering, diagrams, and cross-venue search.

# How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.07644](https://arxiv.org/abs/2612.07644)  
**Code**: [https://github.com/USTC-AI4EEE/StormDesk](https://github.com/USTC-AI4EEE/StormDesk)  
**Area**: LLM Evaluation  
**Keywords**: LLM evaluation, zero-shot reasoning, tropical cyclones, forecast combination, equivalence testing  
**Web**: [https://en.papernotes.org/AAAI2027/llm_evaluation/how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua/](https://en.papernotes.org/AAAI2027/llm_evaluation/how_much_usable_scientific_knowledge_do_zero-shot_llms_bring_a_controlled_evalua/)  

## TL;DR

The paper compares large language models (LLMs) with statistical policies under the same evidence and action constraints for tropical cyclone forecasting: the zero-shot office was practically equivalent to the static track prior, whereas supervised fine-tuning of the same model matched the bounded track gate.

## Background & Motivation

Cyclone forecasting has no shortage of candidate answers; what is harder is deciding which to trust when they disagree. AI weather prediction (AIWP) members tend to give better tracks, but intensities derived from their wind fields tend to be too weak. Statistical members have smaller intensity biases, but their track errors are less stable. An LLM that can discuss wind shear, sea surface temperature, and steering flow might look well suited to this task. Even a low final error, however, may simply reflect a strong default combination of forecasts.

Conversely, an LLM's failure to beat static weights under a bounded interface does not by itself establish that the LLM adds nothing: the action constraints might leave no room for improvement. The evaluation needs to establish what can be done with basin and lead time alone, and how much more case-specific evidence can buy under the same constraints. That separates usable quantitative judgment from the gains attributable to existing tools and safeguards.

**Core Idea**: Give all policies shared evidence and a bounded action space, then measure the marginal contribution of a zero-shot LLM on frozen samples using a ladder of baselines and paired tests.

## Method

### Overall Architecture

The shared briefing turns each cyclone's known state and tool forecasts into a common input. The bounded action contract converts proposed adjustments into verifiable numbers; the reference ladder runs static, basin-conditioned, and supervised policies and uses matched-call-budget and same-input fine-tuning controls to account for differences. Finally, frozen-sample paired evaluation compares errors on identical storms and forecast cycles, reporting differences by lead, equivalence decisions, and how much of the available headroom each policy realizes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cyclone and tool outputs"] --> B["Shared Briefing"]
    B --> C["Bounded Action Contract"]
    C --> D["Reference Ladder"]
    D -->|Matched inputs and bounds| E["Frozen-Sample Paired Evaluation"]
    T["Historical season supervision"] -.->|Fit references and fine-tuned policy only| D
    E --> F["Error differences and equivalence decisions"]
```

### Key Designs

**1. Shared Briefing: Fix the evidence available to every policy**

For each forecast cycle, deterministic tools compile storm state and motion, ERA5 environmental diagnostics, GridSat-B1 infrared features, and historical analogs. The briefing includes the 12 closest historical analogs and their outcomes, plus six guidance members: Pangu-Weather, FengWu, their mean, a GRU, a Transformer, and a CLIPER5-class model. It also lists member error and bias profiles fitted on 2018–2020. Outputs are positions and intensities at 24, 48, and 72 h and the probability of 24-h rapid intensification (RI), defined as an increase of at least 30 kt.

The briefing indicates the relative reliability of the tools without labeling how to adjust their weights for a particular case. Static policies use only a few fields, while the supervised gate uses case environment and member geometry. The evidence comes from the same source; policies need not use the same representation.

**2. Bounded Action Contract: Separate physical safeguards from policy skill**

Prior track weights are proportional to the inverse squares of each member's historical mean absolute error (MAE). A policy outputs trust factors in $[0.25,4]$, with 1 as the default. Code multiplies the prior weights by these factors and normalizes them to combine member tracks, with an optional nudge of up to 60 km. Free coordinate generation is a deliberately relaxed interface control, not a bounded policy.

Intensity starts from a bias-corrected consensus prior. The contract clips the policy correction to ±25 kt, applies lead-specific affine shrinkage, adds an audit correction bounded to ±20 kt, and imposes limits on the intensity range, 24-h rate of change, and maximum potential intensity. Shrinkage can keep a large predicted intensification below the event threshold, so RI has a separate probability channel with Platt calibration and a pre-frozen classification threshold. Zero-shot refers to frozen LLM weights, not a system with no fitted components: intensity shrinkage and probability calibration use historical seasons, while track has no LLM-specific fitting.

**3. Reference Ladder: Identify which step accounts for the gain**

The static hybrid prior sets a case-independent baseline. Global convex weights and a basin-by-lead table test static reweighting and regime knowledge, respectively. The supervised gate predicts member errors from environment and member geometry, weights members using inverse squared predicted error, and enforces the same bounds on trust factors. If the gate beats the basin table within those bounds, knowledge of the basin alone is insufficient; shuffling case environment features tests whether gains depend on matching the right evidence to the case. Intensity has a gradient-boosted tree (GBT) residual stack and a raw AIWP wind post-processor, and RI has references such as logistic regression.

StormDesk uses five calls to set the agenda, assess track and intensity separately, audit, and synthesize the forecast discussion. Deterministic code assembles all forecast numbers. The five-call single agent replaces role specialization with one draft and four revision rounds to control for call budget. The supervised control applies LoRA to the Qwen2.5-14B Track Specialist on 1,378 cycles from 2018–2020, targeting out-of-fold trust factors from the bounded gate. The zero-shot Track Specialist keeps the same prompt, briefing, and contract. This comparison tests whether the same text supports learned quantitative actions, not whether the supervised model can exploit more test evidence.

**4. Frozen-Sample Paired Evaluation: Distinguish practical equivalence from insufficient evidence**

Data through 2015 train the specialized forecasting models and populate the analog library, 2016–2017 provide validation, 2018–2020 fit statistical components and LoRA, and 2021–2022 are held out for testing. The test pool contains 1,433 cycles from 180 storms. At each lead, point forecasts are evaluated only on cycles with ground truth and a forecast from every included policy; RI uses its own common sample. Track uses great-circle distance error, intensity uses MAE and bias, and the RI critical success index (CSI) divides hits by the sum of hits, misses, and false alarms.

The authors fixed three primary comparisons in versioned code before testing (14B office vs. static prior, bounded supervised gate vs. prior, and office RI vs. logistic regression), without external preregistration. The two one-sided tests (TOST) procedure declares equivalence when the 90% interval of the paired difference from 4,000 storm-cluster bootstrap resamples lies entirely within the prespecified margin. The three track margins are ±10, ±15, and ±20 km; the intensity margin is ±1 kt. Paired error differences are the primary evidence. Headroom utilization $U$ summarizes the improvement a policy achieves relative to the supervised reference under the same contract. For a fixed target and lead, let $L$ be the corresponding error:

$$
U=\frac{L_{\mathrm{static}}-L_{\mathrm{policy}}}{L_{\mathrm{static}}-L_{\mathrm{learned}}}.
$$

When the supervised reference improves on the prior, $U=1$ means the policy realizes the reference gain and $U\leq 0$ means it does not improve the prior. The denominator is itself estimated from the sample, so the ratio can be unstable when headroom is small. The paper treats it as descriptive rather than as a substitute for paired inference.

## Key Experimental Results

### Main Results

Selected track results from main Table 2 use 1,282, 1,102, and 907 common cycles at 24, 48, and 72 h, respectively. Values are mean track errors in km; lower is better.

| Policy | 24 h | 48 h | 72 h |
|---|---:|---:|---:|
| Static hybrid prior | 70.0 | 124.1 | 213.7 |
| Basin-by-lead convex combination | 65.9 | 117.0 | 197.5 |
| Bounded gate + intensity stack | 65.5 | 117.6 | 179.5 |
| Zero-shot StormDesk 14B | 71.5 | 127.4 | 209.7 |
| Equal-budget single agent, self-refine | 71.3 | 126.3 | 212.5 |
| Zero-shot 14B Track Specialist | 70.1 | 126.2 | 208.2 |
| LoRA-tuned 14B Track Specialist | 65.3 | 115.9 | 180.6 |

The 14B office was equivalent to the static prior on track at all three leads, but at 72 h the bounded gate lowered error by 18.0 km relative to the basin table (90% interval −36.7 to −1.8 km for gate minus basin table). This is the paired statistic from main Table 3, not a difference calculated from the rounded means in Table 2. The LoRA Track Specialist was equivalent to the bounded gate at all leads; the fine-tuning result does not cover intensity or RI.

### Ablation Study

These controls probe mechanisms and interventions rather than removing modules one at a time under a single protocol. Unless otherwise noted, paired track differences and intervals come from main Table 3 or supplementary Table S2 and are reported as target minus reference.

| Control | Observation | Interpretation |
|---|---|---|
| Free coordinate generation | 43–45% of positions were over 2,000 km from truth (§5.1) | Free numeric output can produce catastrophic errors; this is not a matched score for a bounded policy |
| 72-h LoRA Track Specialist vs. matched-input zero-shot Track Specialist | −27.7 km, 90% interval [−40.2, −17.2] | Historical supervision improved track decisions with the briefing and contract unchanged |
| 72-h gpt-oss-120b vs. static prior | +30.0 km, 90% interval [+13.2, +45.9] | A larger reasoning model did not improve weighting decisions in this setup |
| 14B office vs. logistic regression (RI) | CSI 0.169 vs. 0.204 (Figure 5) | The 1,287 common cycles contain 87 events; high detection at a frozen threshold did not translate into better overall skill |
| Intensity audit replay | After per-pipeline recalibration, the unaudited draft beats the LLM audit; the GBT auditor is best at every lead (Figure 7) | The replay applies only range limits and is not directly comparable to deployed numbers in Table 2 |

### Key Findings

- Specifying signed decimal coordinates or switching to bearing and distance reduced free-generation failures but did not catch the static weighting policy. Safeguards reduce avoidable errors; that does not mean the LLM learned which guidance members to trust.
- Office intensity is equivalent to the prior at 24 and 48 h. At 72 h the MAE difference is +0.65 kt, and the 90% interval [+0.13, +1.20] exceeds the ±1 kt equivalence bounds, so equivalence is not established. For RI, logistic regression reduces false alarms at a matched detection rate, making detection alone misleading.
- The basin table captures most short-lead track improvement, while additional case-specific gains are evident at 72 h. The zero-shot 14B office trails even the basin table. The equal-budget single agent does not support attributing the office's performance to role specialization.

## Highlights & Insights

- The bounded gate is a positive control for whether the contract is too restrictive. It improves track under the same action bounds, particularly at long lead, so clipping alone cannot account for the zero-shot policy's failure to reach it.
- Evaluating detection alongside thresholds and false alarms separates probability quality from the choice of operating point. Reporting detection alone at one threshold can make a more aggressive alarm policy look like a better probabilistic forecast.
- Domain explanations can be audited separately but cannot replace decision metrics. In the Noru case, the office's calibrated RI probability of 0.21 exceeded the 0.14 threshold, but its deterministic forecast showed only 12 kt of strengthening over 24 h, versus the observed 87 kt (Figure 8). Probability alerts, point forecasts, and explanations each require verification.

## Limitations & Future Work

- The result is specific to these two seasons, this briefing and contract, and the tested models and prompts. It does not show that zero-shot LLMs add nothing in every scientific setting. Removing storm names and shifting years is a useful memorization control, but the remaining features could still identify familiar events.
- The common sample enables fair pairing but excludes some cycles with unavailable tools. Prospective evaluation could stratify by missing observations and unavailable members, distinguishing which gains survive with real-time rather than retrospectively curated inputs.
- Track LoRA distills gate actions; it does not demonstrate that the model learned new physical laws. Joint supervision for intensity and RI remains to be tested. The controlled evaluation also does not measure benefits for forecaster coordination or risk communication.

## Related Work & Insights

- **vs FFORMA**: FFORMA uses case features to learn how to combine forecasters. This paper uses a similar idea to build a supervised track reference and measure zero-shot headroom under matched evidence, not to propose a new general ensemble algorithm.
- **vs FLAIRR-TS**: FLAIRR-TS iterates retrieval and refinement on raw time series. StormDesk fixes the tool briefing and controls for call budget to ask how LLMs use existing evidence rather than how they model time series end to end.
- **vs TCBench**: TCBench standardizes verification of AIWP cyclone track and intensity. This study tests policy choices on top of tool outputs, matching the action interface as well as the evaluation sample.

## Rating

- Novelty: 4/5. The reference ladder separates zero-shot contributions from those of tools and constraints.
- Experimental Thoroughness: 4/5. The controls are extensive and use frozen samples, but cover only two held-out seasons.
- Writing Quality: 4/5. Protocol and results map clearly onto one another, although intensity replay and deployment use different settings.
- Value: 4/5. The study offers a transferable way to test the marginal benefit of LLMs in scientific workflows.
