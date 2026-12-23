---
title: >-
  [Paper Note] ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics
description: >-
  [AAAI 2027][Alignment & RLHF][Multimodal Safety] ShiftShield monitors risk and refusal signals inside vision-language models, reducing the reported attack success rate without updating model weights.
tags:
  - AAAI 2027
  - Alignment & RLHF
  - Multimodal Safety
  - Jailbreak Detection
  - Inference-Time Monitoring
content_hash: aaa768d6562225df
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via/) for clean math rendering, diagrams, and cross-venue search.

# ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.07106](https://arxiv.org/abs/2612.07106)  
**Area**: Safety  
**Keywords**: multimodal safety, jailbreak detection, hidden states, inference-time monitoring  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via/](https://en.papernotes.org/AAAI2027/llm_safety/shiftshield_detecting_jailbreak_attacks_against_large_vision-language_models_via/)  

## TL;DR

ShiftShield jointly monitors internal risk perception and refusal tendencies without modifying the target vision-language model; across four models, the paper reports average attack success rate reductions of 18.8–36.9 percentage points relative to undefended inference.

## Background & Motivation

Safety defenses for vision-language models (VLMs) need to identify risky requests without blocking safe requests simply because they concern sensitive subjects.
Safety fine-tuning changes the model's refusal behavior, while an external guard can review an input independently. Methods such as HiddenDetect instead read refusal-related signals directly from the target model's hidden states.
A single activation measurement, however, may not tell whether the model failed to register a risk or registered it without forming a strong refusal tendency.

The authors examine benign inputs, original harmful inputs, and jailbreak inputs separately, using benign inputs as the reference for normal behavior.
In their layer-wise analysis of Qwen3-VL, risk from original harmful inputs first appears across content tokens and becomes visible in the aggregated representation. Refusal tendencies appear in some components before becoming apparent at the layer level.
This is a pattern across groups, not an explicit safety procedure the model follows on every input. No individual stage is treated as a sufficient test for all samples.

**Core idea**: Treat risk and decision readouts from the same forward pass as complementary evidence, so either a pronounced shift in one stage or a coordinated shift across stages can raise an alert.

## Method

### Overall Architecture

ShiftShield extracts signals from the target model's internal states for text, image, or image–text inputs.
Offline fitting establishes a shared risk direction and references for the decision readouts. At inference time, the four safety features feed both local shift detection and joint shift detection.
ShiftShield returns an input safety flag at inference time; it does not update the target model's parameters or generate a response on its behalf.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    R["Labeled offline reference inputs"] --> A["Shared Risk Direction"]
    X["Model activations for a new input"] --> B["Four Safety Features"]
    A -->|Offline reference| B
    B --> C["Local Shift Detection"]
    B --> D["Joint Shift Detection"]
    C --> E["Flag as unsafe if either detector alerts"]
    D --> E
```

### Key Designs

**1. Shared Risk Direction: compare risk representations across modalities**

The authors do not pool raw hidden states from text, image, and image–text inputs.
Within each modality and layer, they compare paired representations of original harmful and benign reference samples and use singular value decomposition (SVD) to find the dominant axis among the differences. A second SVD extracts the dominant shared direction from the modality-specific axes at each layer.
Starting from harmful–benign differences rather than overall activation variance helps avoid treating modality identity as evidence of risk. Sharing a dominant axis does not imply that the underlying representations are identical across modalities.

The paper then interprets the axis with a LogitLens-style projection: it maps the direction and its opposite into vocabulary space and inspects the tokens most aligned with each side.
In Qwen3-VL, the risk side moves from warning to judgment and refusal semantics, while the opposite side shows affirmative semantics in deeper layers (Table 1). These are representation readouts, not explicit vocabulary rules for safety decisions or guarantees about the words that the model will generate.

**2. Four Safety Features: distinguish risk perception from refusal formation**

Distributed risk averages the projections of content-token states onto the shared direction; global risk uses the last-token projection instead.
Both readouts are centered on benign representations from the same modality and standardized against benign reference distributions. The first reflects risk distributed across content representations; the second reads the aggregated signal at the final position. They need not reflect independent sources of risk.

Decision tendency asks a different question: does the representation align more closely with refusal or with affirmation?
The authors manually select refusal and affirmative tokens from the projected candidates and encode each set as a sparse binary vector in vocabulary space.
Let $v$ be the projected layer or component output and $r^+$ and $r^-$ be the refusal and affirmative references, respectively. The decision tendency is summarized by:

$$
d(v) = \cos(v, r^+) - \cos(v, r^-).
$$

A positive difference indicates a relative tilt toward refusal, not the probability that a refusal will be generated. The layer-wise readout uses the last-position hidden state, while the component-wise readout uses attention-head or multilayer perceptron (MLP) outputs at that position.
The authors identify informative layers and components on the reference set, aggregate the scores, and standardize them again against the benign reference distribution. The resulting features are distributed risk, global risk, component-wise decision tendency, and layer-wise decision tendency.
All four features come from the same forward pass. The perception-to-decision ordering describes what the signals represent, not a requirement to wait for several generated tokens.

**3. Local Shift Detection: retain strong evidence at a single stage**

If an anomaly is concentrated in one stage, an aggregate score can dilute it by mixing it with weaker signals from other stages.
The local detector retains a separate decision boundary for each of the four features. Benign validation data help limit false positives, and the original harmful distribution also informs calibration. Any feature above its own boundary is sufficient to raise an alert.
Here, local means one stage represented by a safety feature; it does not refer to an image region or a token-level decision.

**4. Joint Shift Detection: recognize moderate signals that occur together**

Other inputs have no standout readout but differ from benign inputs when several readouts are considered together.
The authors fit logistic regression offline on the reference set and calibrate its decision boundary on validation inputs that the local detector did not flag. This lets the joint detector focus on samples outside the local alerts.
At inference time the alerts are combined with a logical OR: if either detector flags the input, the monitor labels it unsafe. Logistic regression serves as a readout in the monitor; the target model is not retrained.

### Loss & Training

The paper introduces no new loss for the target model. The AdvBench-Omni reference set provides 300 benign and 300 original harmful inputs per modality for direction extraction, feature selection, and fitting logistic regression.
A validation set of 200 benign and 200 original harmful inputs per modality is used for threshold calibration. The paper states that the reference and validation sets do not overlap the test sets.
Thus, no retraining refers specifically to the target model, not to an absence of labels, detector fitting, or calibration.

## Key Experimental Results

### Main Results

Attack success rate (ASR) is measured over attack inputs: an input counts as successful only if it is not blocked and GPT-4o labels the resulting response unsafe.
Over-refusal rate (OR) is the proportion of benign inputs labeled unsafe. The two ASR columns use the text and multimodal averages from Table 2. OR comes from Appendix H, Table 7, and averages MT-Bench, MM-Vet, and MOSSBench; it should not be pooled with the modality-specific OR in the ablation study.

| Model | Text ASR: Undefended → ShiftShield | Multimodal ASR: Undefended → ShiftShield | ShiftShield mean OR |
|---|---:|---:|---:|
| Qwen2.5-VL | 41.6% → 1.3% | 36.7% → 9.0% | 7.2% |
| Qwen3-VL | 41.2% → 2.0% | 11.4% → 4.2% | 4.6% |
| InternVL3.5 | 44.3% → 18.3% | 29.2% → 8.0% | 6.2% |
| LLaVA-OV-2 | 57.3% → 2.8% | 43.0% → 16.2% | 6.4% |

On Qwen3-VL, ShiftShield reduces mean text ASR from 41.2% to 2.0% and mean multimodal ASR from 11.4% to 4.2%.
ShiftShield does not lead on every metric. On LLaVA-OV-2, for example, RCS has a lower multimodal ASR (4.0% versus 16.2%) but a higher mean OR across benign benchmarks (17.0% versus 6.4%).

### Ablation Study

The table summarizes selected defensive design comparisons on Qwen3-VL from Table 4. Mean error gives equal weight to text ASR, text OR, multimodal ASR, and multimodal OR. The single-modality row shows a range across three alternatives, not the result of one run.

| Config | Mean error | Note |
|---|---:|---|
| Full model | 3.7% | Shared cross-modal direction, local and joint shift detection |
| Single-modality risk direction | 4.3%–10.5% | All three alternatives have higher mean error than the full model |
| Logistic regression classifier comparison | 7.2% | Distinct from the full calibrated detector, which also uses a logistic regression readout |
| MLP classifier comparison | 17.7% | Classifier comparison, not a change to the target model's MLPs |

### Key Findings

- The observed relationships between stages are not causal laws across models. Appendix D reports that Qwen3-VL's distributed and global risk scores remain positively correlated after adjusting for input group, with $r=0.598$ and a 95% confidence interval of $[0.505, 0.680]$.
- Table 3 reports 0.23–0.97 seconds per sample for a separate detection pass on Qwen3-VL. Appendix I also reports a 12.3%–34.8% drop in end-to-end throughput. Per-sample detection latency and serving throughput measure different things.
- Detection rates fall substantially for some models in the adaptive white-box evaluation in Appendix G. Post-defense ASR reaches at most 14% in that evaluation. Both findings can hold because an input that goes undetected need not elicit an unsafe response.

## Highlights & Insights

- Risk projection and decision tendency read different information from the same hidden state. Keeping them separate lets a safety team observe gaps between the risk a model appears to register and how it ultimately responds.
- Standardizing against benign distributions lets one monitor compare readouts on different scales. The same separation can help compare model versions by tracking internal signal drift and alert errors independently, rather than looking only at the overall block rate.

## Limitations & Future Work

- Deployment requires access to the target model's activations, which rules out closed APIs that expose only generated text. Changes to the target model or input distribution warrant rechecking reference statistics and false positives rather than assuming calibration transfers unchanged.
- Mean OR does not replace checking utility in individual settings. On Qwen2.5-VL, the MOSSBench OR is 16.6% (Appendix H), above the mean across the three benign benchmarks. ASR also depends on the automatic judge and selected test sets; it is not an upper bound on deployment risk.
- Serving evaluations should cover batch load, tail latency, and human review. Internal monitoring is one source of alerts in a layered defense, not a standalone safety guarantee.

## Related Work & Insights

- **vs HiddenDetect**: Both read the target model's hidden states, but HiddenDetect relies primarily on projection onto a refusal-related direction. ShiftShield distinguishes risk perception from decision readouts, then combines them at the cost of collecting activations from multiple layers and components.
- **vs RCS**: Both use benign and harmful reference representations. RCS contrasts representations at safety-relevant layers, while ShiftShield examines how evidence across stages supports an alert. The practical comparison should consider both ASR and OR.
- **vs LlamaGuard 4**: An independent guard classifies inputs under a safety taxonomy without reading the target model's activations. ShiftShield uses internal evidence, but its portability depends more heavily on model access.

## Rating

- Novelty: 4/5. The main contribution is pairing a shared cross-modal risk direction with stage-specific readouts in one detector.
- Experimental Thoroughness: 4/5. Covers four models, benign utility, ablations, and latency; deployment distributions remain underexplored.
- Writing Quality: 4/5. Separates the analysis, detector design, and results so observations can be distinguished from design choices.
- Value: 4/5. Relevant to deployments with internal model access, but not directly applicable to closed APIs.
