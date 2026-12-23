---
title: >-
  [Paper Note] Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness
description: >-
  [AAAI2027][LLM Safety][Patient Simulation] CLiPS uses text conditioning, knowledge-guided fine-tuning, and constrained decoding to improve patient-level agreement in retrospective MIMIC-IV simulations.
tags:
  - AAAI2027
  - LLM Safety
  - Patient Simulation
  - Electronic Health Records
  - Clinical Faithfulness
date: 2026-12-10
content_hash: 74b537a170086064
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s/) for clean math rendering, diagrams, and cross-venue search.

# Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness

**Conference**: AAAI2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.09457](https://arxiv.org/abs/2612.09457)  
**Code**: [https://github.com/jameszhou-gl/CLiPS](https://github.com/jameszhou-gl/CLiPS)  
**Area**: Safety  
**Keywords**: autoregressive patient simulation, electronic health records, clinical faithfulness, constrained decoding  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s/](https://en.papernotes.org/AAAI2027/llm_safety/simulating_the_patient_not_just_the_population_aligning_autoregressive_patient_s/)  

## TL;DR

CLiPS adds patient-specific text conditioning, knowledge-guided fine-tuning, and demographic constraints to an autoregressive patient simulator, improving diagnosis agreement and treatment coverage in retrospective MIMIC-IV experiments and eliminating diagnosis conflicts covered by predefined rules.

## Background & Motivation

Electronic health records (EHRs) can be serialized into discrete events so a Transformer predicts the next event much as it predicts the next token. Simulators such as Coogee can generate full admission trajectories containing diagnoses, procedures, medications, and lab observations. A language model can then select more coherent trajectories after sampling. But a synthetic cohort can reproduce event frequencies while assigning events to the wrong individuals; filtering changes which samples survive without giving the model access to patient history during generation.

The paper breaks this gap into three measurable questions: Do generated diagnoses match the context of the same patient? Do diagnoses and medications support each other within a trajectory? Do diagnoses or procedures conflict with recorded age or sex? These questions do not exhaust clinical correctness, and they call for different interventions. Patient context should change the relative likelihood of plausible trajectories, while a conflict explicitly covered by a hard rule need not be left to sampling.

**Core Idea: supply patient context at the input, favor verifiably coherent trajectories during training, and reserve hard decoding constraints for predefined demographic conflicts.**

## Method

### Overall Architecture

CLiPS takes a demographic prefix and short text extracted from a clinical note, then samples structured admission events rather than writing a narrative. Context Conditioning is used in both training and inference; Knowledge-Guided Fine-Tuning adds supervision only after training on the full cohort; Demographic-Constrained Decoding changes the sampling distribution only at inference time. The sampled event is appended to the prefix for the next prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Short text and event prefix"] --> B["Context Conditioning"]
    B --> C["Knowledge-Guided Fine-Tuning"]
    K["Graph-curated trajectories"] -.->|Training supervision only| C
    C -->|Trained parameters| L["Autoregressive event decoder"]
    B -->|Inference input| L
    L --> D["Demographic-Constrained Decoding"]
    G["Fixed age and sex"] --> D
    D --> E["Sample next event"]
    E -->|Append to event prefix| L
```

### Key Designs

**1. Context Conditioning: add patient history without changing the generation target**

The structured branch serializes diagnoses, procedures, medications, and lab observations, retaining quantized lab values and discretized time gaps. The main text lists age, sex, and admission year as demographic prefix information. The vocabulary contains 30,025 atomic tokens, and a boundary or mortality token ends each trajectory. In the text branch, Qwen3-4B extracts the chief complaint, past medical history, and recorded sex from the selected discharge summary for each admission, with instructions to omit discharge diagnoses, labs, medications, and hospital-course details. The generator sees only the extracted paragraph, not the original summary. This restricts information retrospectively; it does not establish that the same information would be available prospectively.

A frozen BioClinicalBERT preserves a representation per text token. A residual adapter with GELU and layer normalization refines those representations before projecting them into the event decoder's embedding space. Each event token combines a learned ID embedding with a frozen description embedding, the latter using the same projection as the text branch. This lets the chief complaint and patient history keep their token positions while entering the decoder through the same projection interface. Event positions can attend to the full text and demographic prefixes but cannot see future events. Text prefix positions are not prediction targets.

**2. Knowledge-Guided Fine-Tuning: shift the generation distribution by changing the supervision data**

Likelihood training on the full cohort learns from sparsely documented and inconsistently coded trajectories as well as coherent ones. Rather than issuing a graph-based reward for each sampled event, this stage chooses higher-confidence admissions from the training set. It first retains admissions with more than 100 structured events and at least one diagnosis, then maps diagnoses and medications to PrimeKG. Among admissions with at least three mapped medications, a record is excluded if at least half the mapped medications have a graph-annotated conflict.

The curation score is the fraction of mapped medications supported by at least one diagnosis and contradicted by none. The authors select the top quartile by score and use the 2,500 highest-ranked admissions for fine-tuning out of 260,705 training admissions. Graph relations are a signal for selecting relatively trustworthy examples, not an exhaustive clinical standard. A relation missing from the graph should not be read as invalid in practice. Inference neither queries the graph nor rejects completed trajectories.

**3. Demographic-Constrained Decoding: prevent sampling of conflicts covered by the rules**

Context Conditioning and Knowledge-Guided Fine-Tuning can shift probabilities but cannot force an incompatible code's probability to zero. The authors use Qwen3-4B to assist in building an offline conflict dictionary covering 1,191 diagnosis tokens, 400 procedure tokens, and 1,851 invalid token–demographic pairs. Recorded age and sex are fixed within a trajectory, so the allowed set $A(g)$ can be retrieved before sampling and reused throughout the trajectory.

Let $h$ denote the current conditioning information and generated event prefix, and $v$ a candidate event token. The constraint zeros probabilities outside the allowed set and renormalizes the remainder:

$$
\hat p_\theta(v\mid h)=\frac{p_\theta(v\mid h)\mathbf{1}[v\in A(g)]}{\sum_{u\in A(g)}p_\theta(u\mid h)}.
$$

This step does not modify model parameters or make guarantees about conflicts outside the dictionary. Fine-tuning shifts the model's learned preferences, whereas the mask directly changes the support of the current distribution.

### Loss & Training

Full-cohort multimodal training and knowledge-guided supervised fine-tuning (SFT) both minimize next-token negative log-likelihood on structured events. The architecture, vocabulary, and loss stay fixed; fine-tuning changes only the supervision data. The context budget is 2,048 positions: up to 128 for clinical text and 1,920 for structured tokens. The event decoder has 6 layers, 6 attention heads, and 2 key-value heads. The main text calls the decoder hidden size 384; Table S3 lists a generic Hidden dim of 1,024 and distinguishes `nembd = 384` from `nhid = 1024` in the parameter breakdown. These should not be read as the same field.

The authors use AdamW with weight decay 0.1, a peak learning rate of $3\times10^{-4}$, and batch size 32. Full-cohort training runs for up to 200 epochs, followed by 3 SFT epochs. Generation uses nucleus sampling with a probability threshold of 0.98 and temperature 1.0.

## Key Experimental Results

### Main Results

The final MIMIC-IV v2.2 cohort contains 143,480 patients and 322,103 admissions, split by patient into training, validation, and test sets at 81% / 9% / 10%. The context experiment fixes the checkpoint, demographic prefix, and sampling seed for 1,000 held-out admissions and changes only the text. Replacement text comes from another patient matched on age, sex, and text length. The metric is admission-level F1 between generated and recorded diagnosis category sets. The context-excluded variant removes categories explicitly named in the target text from both sets.

| Text input or model (Table 1) | All categories F1 | Context-named categories excluded F1 |
|---|---:|---:|
| Context-only mapping (no generation) | 0.333 | — |
| Correct context | 0.284 | 0.166 |
| Other-patient context | 0.092 | 0.060 |
| Empty context | 0.059 | 0.041 |
| Event-only model (trained separately) | 0.101 | 0.066 |
| Correct minus other-patient context | +0.192 | +0.106 |

Correct context improves F1 by +0.192 over matched other-patient context (95% CI [0.180, 0.205]); the paired gain is still +0.106 after removing explicitly named categories (95% CI [0.095, 0.117]). Direct text mapping achieves higher all-category F1 than the generator, but it does not produce a trajectory and has no result for the context-excluded comparison.

Diagnosis–treatment coherence is assessed in both directions on the same source-blinded cohort. Within each admission, the clean-supported rate measures the share of medications with at least one supporting diagnosis and no definite contradiction. DeepSeek assesses omission and zero coverage: the former is the within-admission share of diagnoses judged to warrant medication for which no plausible medication is identified, and the latter is the share of eligible admissions where none of those diagnoses is covered. Both demographic columns are diagnosis-only and count admissions with at least one potential conflict or at least one rule-covered conflict, respectively.

| Model (Tables 2–4) | Clean-supported rate: Gemini / Kimi / DeepSeek | Omission rate | Zero-coverage rate | Judge-flagged rate | Rule-conflict rate |
|---|---:|---:|---:|---:|---:|
| Real records (reference) | 45.5% / 66.4% / 50.4% | 23.5% | 2.3% | 0.2% | 0.0% |
| ETHOS | 26.9% / 47.2% / 31.5% | 50.4% | 20.7% | 8.1% | 5.4% |
| Coogee (raw) | 30.7% / 47.8% / 36.3% | 43.7% | 15.0% | 8.6% | 7.3% |
| Coogee (audited) | 30.9% / 50.6% / 36.2% | 42.9% | 16.2% | 7.7% | 6.5% |
| CLiPS | 34.1% / 53.1% / 38.3% | 36.5% | 10.3% | 1.5% | 0.0% |

In the source-blinded evaluation, the diagnosis-level treatment omission rate is 36.5% for CLiPS, 42.9% for audited Coogee, and 23.5% for the real-record reference. The paper separately reports a paired estimate of −6.3 percentage points against audited Coogee (95% CI [−11.7, −1.2]); this is the reported paired value, not a recalculation from rounded table entries. All three judges rank CLiPS above the synthetic baselines on the clean-supported rate, but most paired intervals against Coogee include zero.

### Ablation Study

| Cumulative component removal (Table 6) | Recorded-Dx F1 | Clean-supported rate | Omission rate | Judge-flagged rate |
|---|---:|---:|---:|---:|
| Full model | 0.284 | 32.9% | 36.5% | 1.54% |
| Remove mask | 0.273 | 31.0% | 37.5% | 5.56% |
| Also remove SFT | 0.268 | 29.7% | 39.6% | 5.87% |
| Also remove text (event-only model) | 0.101 | 29.2% | 43.7% | 8.62% |

Clean-supported rates in the ablation come from a separate Gemini evaluation, so 32.9% and the main table's 34.1% are not readings from the same run. Removing text uses a separately trained event-only model. The table therefore compares a cumulative removal sequence rather than estimating three independent marginal effects.

### Key Findings

- Removing the mask raises the judge-flagged rate from 1.54% to 5.56%. The zero rule-conflict rate in the main experiment is guaranteed by the constraint, not by agreement with the independent judge that no conflicts remain.
- The prose accompanying Figure 2 reports that for the same 128-token input, a variant using a single `[CLS]` state achieves 0.059 F1 versus 0.270 for the token-level prefix. This window comparison runs without the mask and is not directly comparable with Table 1.
- In Table 5, CLiPS generates a median of 211 tokens versus 200 for real records. Its unigram, bigram, and DimWise $R^2$ values are 0.993, 0.979, and 0.987. Reported membership inference accuracy / F1 are 0.498 / 0.492, and attribute inference F1 is 0.129. These results only show that this set of privacy tests did not detect increased risk.

## Highlights & Insights

- Matched other-patient context tests patient specificity more directly than empty text. It keeps the text modality present and asks whether the correct patient's text is more useful than text with similar surface characteristics.
- Supporting a medication with a diagnosis and covering a diagnosis with medication are distinct questions. Reporting them separately shows that the evidence is stronger on the coverage side rather than collapsing different judgments into one score.

## Limitations & Future Work

- The study uses one EHR dataset, derives context retrospectively from discharge summaries, and excludes admissions whose structured sequences exceed the budget. A stronger validation would use text available at the time and examine transfer across institutions, longer trajectories, and patient subgroups.
- Blinded medical review covers sampled medication-support and demographic judgments, but not treatment omission. Gemini, Kimi, and DeepSeek agree with the reviewer on 76.0%, 61.3%, and 62.0% of medication-support judgments, respectively, so their outputs are not a clinical gold standard.
- Static rules depend on recorded fields and dictionary coverage and do not establish broader temporal dependencies, multimorbidity, or interventional validity. The outputs are simulated trajectories for research, not clinical advice or causal counterfactuals.

## Related Work & Insights

- **vs Coogee**: Coogee audits generated trajectories with a language model; CLiPS makes changes before or during sampling. Independent auditing can still help identify issues outside the predefined rules.
- **vs ConSequence**: Both apply explicit constraints during generation. The CLiPS hard mask targets predefined demographic conflicts, while patient text and graph-selected supervision change the probability distribution rather than its support.
- **vs Foresight**: Foresight recognizes and links medical concepts in text. CLiPS preserves token-level representations as a continuous prefix while continuing to generate only structured events.

## Rating

- Novelty: 4/5. The main contribution is assigning different faithfulness gaps to input conditioning, supervision selection, and hard constraints.
- Experimental Thoroughness: 4/5. Matched comparisons, cumulative ablations, and blinded review are present; cross-institutional and prospective validation are missing.
- Writing Quality: 4/5. It distinguishes patient-level reliability from cohort resemblance and states where hard rules stop applying.
- Value: 4/5. The evaluation design is useful for retrospective event simulation but does not support clinical deployment.
