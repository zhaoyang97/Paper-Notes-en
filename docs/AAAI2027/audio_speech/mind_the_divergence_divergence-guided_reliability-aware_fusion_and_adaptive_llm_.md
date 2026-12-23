---
title: >-
  [Paper Note] Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition
description: >-
  [AAAI 2027, author-reported][Audio & Speech][Conversational Emotion Recognition] MiD-ERC adapts feature exchange, fusion, and LLM prompting to disagreement among text, audio, and vision predictions.
tags:
  - AAAI 2027
  - Audio & Speech
  - Conversational Emotion Recognition
  - Predictive Divergence
  - Multimodal Fusion
content_hash: 3c8bd31eff0a39c7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_/) for clean math rendering, diagrams, and cross-venue search.

# Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition

**Conference**: AAAI 2027 (acceptance author-reported only)  
**arXiv**: [2611.08860](https://arxiv.org/abs/2611.08860)  
**Code**: [https://github.com/ECNU-RAIL/MiD-ERC-AAAI2027](https://github.com/ECNU-RAIL/MiD-ERC-AAAI2027)  
**Area**: Audio & Speech  
**Keywords**: conversational emotion recognition, predictive divergence, modality reliability, cross-modal fusion, adaptive prompting  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_/](https://en.papernotes.org/AAAI2027/audio_speech/mind_the_divergence_divergence-guided_reliability-aware_fusion_and_adaptive_llm_/)  

## TL;DR

MiD-ERC uses disagreement among text, speech, and vision emotion predictions to regulate feature exchange, fusion, and large language model (LLM) prompting, reaching weighted F1 scores of 73.38% and 70.60% in offline evaluations on IEMOCAP and MELD, respectively.

## Background & Motivation

The words, tone of voice, and facial expression in one utterance need not point to the same emotion. Text-only InstructERC cannot directly use vocal or facial cues; Causal-ERC feeds acoustic and visual representations into a language model but does not explicitly condition fusion on disagreement among unimodal predictions. Mixing features heavily from the outset can let weak cues change an otherwise useful representation. Always trusting the most confident branch, on the other hand, can discard counterevidence.

Drawing on the Brunswik lens model, the paper treats the three observations as cues whose predictive value changes from one utterance to the next. Rather than deciding whether disagreement comes from sarcasm, ambiguity, or noise, it asks two measurable questions: how far apart the predictions are overall, and which modality is more likely to support the correct label on this sample. The first cannot answer the second: two modalities may agree without being more trustworthy than the third.

**Core idea: treat predictive divergence as a global control signal and reliability as modality-specific evidence, then assign them distinct roles in feature exchange, weight allocation, and final interpretation.**

## Method

### Overall Architecture

The input is a sequence of utterances with speaker identifiers and pre-extracted text, acoustic, and visual features; the output is a predefined emotion class for the target utterance. Unimodal context encoding first preserves evidence independently; predictive divergence and reliability then inform divergence-guided gating and divergence-tempered fusion. Divergence-conditioned prompting passes the gated features, the fused representation, and the dialogue history to the LLM in one forward pass, without using training labels at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Three modalities<br/>Speakers and history"] --> B["Unimodal context<br/>encoding"]
    B --> C["Predictive divergence<br/>and reliability"]
    C --> D["Divergence-guided gating"]
    D --> E["Divergence-tempered fusion"]
    C -->|Divergence and reliability| E
    C -->|Divergence selects policy| F["Divergence-conditioned<br/>prompting"]
    D -->|Modality representations| F
    E -->|Fused representation| F
    F --> G["LLM: emotion label"]
    Y["Training only: emotion labels"] -.->|Classification and reliability supervision| C
```

### Key Designs

**1. Unimodal context encoding: model speaker and history separately within each modality**

Each modality uses its own DialogueRNN with speaker embeddings to model the utterance sequence, then adds local history with a single-layer speaker-aware causal graph convolutional network (GCN). Incoming graph edges originate only from preceding utterances within a fixed window. Edge attention considers source and target representations, whether the speaker is the same, and relative temporal distance. Separate linear maps for same-speaker and cross-speaker messages distinguish emotional continuity from reactions to another speaker. Weighted messages and a self-projection feed into a residual update and normalization. The graph does not read future utterances, but this constraint alone does not validate streaming deployment of the whole system.

**2. Predictive divergence and reliability: separate overall disagreement from the strength of individual cues**

Each modality independently predicts a distribution over the same label set. Let $p_i^\xi$ denote the predicted distribution of modality $\xi$ for utterance $i$, and $\bar p_i$ the mean of the three. The method normalizes generalized Jensen–Shannon divergence by its upper bound $\log 3$:

$$
\mathrm{Div}_i=\frac{1}{3\log 3}\sum_{\xi\in\{t,a,v\}}\mathrm{KL}(p_i^\xi\|\bar p_i).
$$

This score lies in $[0,1]$ and compares entire distributions rather than just their top labels. Each reliability head concatenates the modality representation, the mean representation, its predicted distribution, maximum predicted probability, predictive entropy, and global divergence. A modality-specific MLP and sigmoid produce a reliability score $q_i^\xi$. The target is the probability the branch assigns to the annotated label, not the probability it assigns to its own preferred label. Gradients are stopped through the regression target during training; the head estimates it without access to the true label at inference time. The score is not a calibrated probability of correctness.

**3. Divergence-guided gating: control how much information other modalities inject**

For text, the target utterance's representation separately queries the acoustic and visual hidden-state sequences. The two cross-attention outputs are concatenated and projected into an enhancement term. The other modalities repeat the same pattern. Predictive divergence, mean reliability, and the spread of reliability scores determine a shared gate that scales each enhancement term before it is added to the original representation. The cached notation for dispersion in Eq. (9) is incomplete, so only its stated role is retained here.

The gate controls the amount of cross-modal enhancement; it does not select the most reliable modality. Figure 4 associates higher predictive divergence with a smaller gate, while average reliability and reliability dispersion play distinct roles. This is an observation about the trained gate, not a monotonic constraint built into its architecture. The residual connection preserves each branch's own representation even when the gate is small.

**4. Divergence-tempered fusion: keep the reliability ranking without discarding counterevidence early**

Reliability scores determine the order of the fusion weights, while divergence raises the softmax temperature to narrow the weight gaps. A more reliable modality remains ahead, but the fusion layer is less likely to drive other modalities' weights toward zero when their predictions disagree.

$$
\tau_i=\tau_0(1+\alpha\,\mathrm{Div}_i),\qquad w_i^\xi=\frac{\exp(q_i^\xi/\tau_i)}{\sum_{\xi'\in\{t,a,v\}}\exp(q_i^{\xi'}/\tau_i)}.
$$

The gated representations are summed with these weights and normalized to form the fused representation. The paper also penalizes negative weight entropy more strongly on high-divergence samples to discourage single-modality dominance. These two responses to high divergence are compatible: gating limits how much the branches alter one another, while weighting keeps the fused view from becoming a substitute for one branch when the LLM compares the evidence.

**5. Divergence-conditioned prompting: change how the same model interprets the evidence**

Separate linear layers map the fused and three gated representations into the LLM embedding space at positions defined in a static prompt. The prompt also contains speaker-tagged history, the target utterance, and candidate labels. Below the threshold, the consistency policy uses the fused representation and context as primary evidence, with the separate branches as support. At or above the threshold, the comparison policy asks the model to weigh the individual branches against the dialogue context rather than trusting only the fused representation or the most confident branch. Only one relation prompt is selected; the model does not compare the outputs of two passes.

### A Worked Example

In Figure 8, the text and visual branches favor Neutral with low estimated reliability on a sarcastic utterance, while audio favors Angry with higher reliability. The larger divergence reduces cross-modal injection. Audio still gets the highest fusion weight but does not dominate the representation. The comparison policy presents the separate cues alongside the context, and the LLM selects the annotated label, Angry. This example is not an independent evaluation of sarcasm recognition.

### Loss & Training

Training jointly minimizes LLM classification cross-entropy, average unimodal cross-entropy, reliability regression mean squared error, and divergence-weighted negative weight entropy, with coefficients of 1.0, 0.8, 0.15, and 0.05, respectively. Stop-gradient blocks the route through the reliability target; it does not prevent the main classification loss from updating the multimodal modules. The Qwen2.5-7B-Instruct backbone is frozen, low-rank adaptation (LoRA) is applied to all its linear layers, and the trainable multimodal modules are updated. Appendix D gives a base temperature of 0.5 and a temperature coefficient of 2.0. The policy threshold is 0.05, selected on validation data and then held fixed.

## Key Experimental Results

### Main Results

Table 2 reports utterance-level accuracy (Acc) and class-support-weighted F1 (W-F1). Section 4.3 states that results are averaged over six random seeds; Table 2 mixes reproductions with numbers from original papers, so not every baseline was rerun under identical settings. All values below are percentages.

| Method | IEMOCAP Acc | IEMOCAP W-F1 | MELD Acc | MELD W-F1 |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct (task-specific supervised fine-tuning only) | 70.61 | 70.75 | 68.85 | 66.98 |
| Causal-ERC (reproduced) | 71.60 | 71.46 | 70.08 | 69.02 |
| PRC-Emo (original report) | 71.03 | 71.95 | Not reported | 69.73 |
| BiosERC (original report) | Not reported | 71.19 | Not reported | 69.83 |
| MiD-ERC | 73.44 | 73.38 | 71.79 | 70.60 |

MiD-ERC exceeds reproduced Causal-ERC by 1.92 and 1.58 W-F1 percentage points on IEMOCAP and MELD, respectively; against the highest previously reported values in Table 2 for each dataset, the gaps are 1.43 and 0.77 points. Per-utterance inference times in Table 3 fall from 0.34 to 0.18 and from 0.28 to 0.15, respectively. This compares one LLM forward pass with two in the reported implementation, not a general throughput guarantee.

### Ablation Study

The results below are from Table 4. Parentheses show changes in W-F1 from the full model, in percentage points.

| Config | IEMOCAP W-F1 (%) | MELD W-F1 (%) | Note |
|---|---:|---:|---|
| Full model | 73.38 | 70.60 | Three modalities |
| Text only | 71.35 (−2.03) | 69.15 (−1.45) | No audio or vision |
| Text and audio | 72.51 (−0.87) | 69.55 (−1.05) | No vision |
| Without unimodal supervision | 71.05 (−2.33) | 69.72 (−0.88) | No constraint to fit emotion labels per modality |
| Without reliability regression | 72.43 (−0.95) | 69.35 (−1.25) | No reliability supervision |
| Without relation prompt | 71.36 (−2.02) | 69.54 (−1.06) | Static prompt retained |
| Without cross-modal gate | 72.12 (−1.26) | 69.16 (−1.44) | Inject enhancements directly |

### Key Findings

- Adding acoustics to text improves W-F1 by 1.16 points on IEMOCAP and 0.40 on MELD. Vision improves on the combination of text and audio. These are modality ablations, not a ranking of standalone modalities.
- Splitting samples into three equal groups by ranked predictive divergence, MiD-ERC outperforms Causal-ERC on the high-divergence group by 2.87 W-F1 points on IEMOCAP and 3.88 on MELD (Figure 3). The low-divergence advantage is smaller and reverses on MELD. The tertile boundaries are not the fixed threshold used to select the prompt policy.
- Weight–Reliability Alignment (WRA) is the proportion of samples for which the modality weight ranking exactly matches the ranking of probabilities assigned to the annotated label by the unimodal branches (§4.6). Forcing alignment with the label yields higher W-F1, but is an offline oracle comparison, not a deployable inference procedure.

## Highlights & Insights

- **Mixing less does not mean retaining less.** Under high divergence, limiting feature exchange and retaining competing cues in the fused representation address different stages of the pipeline.
- **Existing labels provide reliability supervision.** The probability assigned to the annotated class distinguishes a confident prediction from support for the correct class better than taking confidence as its own target, without needing conflict labels.

## Limitations & Future Work

- Divergence measures disagreement between classifiers, not whether the cause is sarcasm, noise, or annotation uncertainty. The branches can agree and still be wrong. Testing errors under false consensus and missing modalities, alongside calibration of the reliability head, would clarify these cases.
- The evidence is limited to two labeled offline corpora and pre-extracted features. It does not establish performance in natural conversations, across languages, or in real time. The output is a benchmark label, not verification of the speaker's internal state.
- The static-only ablation supports the use of a relation prompt, but does not isolate whether threshold switching beats always using one policy. Comparing fixed consistency, fixed comparison, and divergence-based switching would be more informative.

## Related Work & Insights

- **vs Causal-ERC**: Both feed multimodal representations into an LLM. Causal-ERC uses bidirectional cross-modal interaction and peak–end rule prompting; MiD-ERC conditions evidence exchange and interpretation on predictive divergence.
- **vs CFN-ESA**: CFN-ESA performs text-centered cross-modal interaction and models emotion shifts, and it supplies the pre-extracted features used here. MiD-ERC compares predictions in a shared label space before choosing how to fuse the evidence and prompt the LLM.

## Rating

- Novelty: 4/5. The main contribution is assigning divergence distinct roles in three stages of the pipeline.
- Experimental Thoroughness: 4/5. Component ablations and divergence strata are informative, but the corpus coverage is narrow.
- Writing Quality: 4/5. The method can be read alongside the prompt templates in the appendix.
- Value: 4/5. The design is useful for studying how to preserve evidence when acoustic cues disagree with other modalities.
