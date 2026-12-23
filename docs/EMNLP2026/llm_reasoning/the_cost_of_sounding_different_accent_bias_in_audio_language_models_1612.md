---
title: >-
  [Paper Note] The Cost of Sounding Different: Accent Bias in Audio Language Models
distinctions: [Outstanding Paper, Oral]
description: >-
  [EMNLP 2026][Audio LM][Accent Bias] A systematic evaluation of six audio language models across hiring, presentations, and English proficiency tests reveals severe delivery score penalties against non-Western accents (especially Chinese and Nigerian), which correlate with acoustic distance from American English rather than transcription errors.
tags:
  - "EMNLP 2026"
  - "Audio LM"
  - "Accent Bias"
  - "Speech Evaluation"
  - "Acoustic Distance"
  - "AI Fairness"
date: 2026-11-10
content_hash: 357ebcee39e3bc13
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_cost_of_sounding_different_accent_bias_in_audio_language_models_1612/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_cost_of_sounding_different_accent_bias_in_audio_language_models_1612/) for clean math rendering, diagrams, and cross-venue search.

# The Cost of Sounding Different: Accent Bias in Audio Language Models

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1612/)  
**Code**: [https://github.com/arunasrivastava/ImplicitAccentBias](https://github.com/arunasrivastava/ImplicitAccentBias)  
**Data**: [https://huggingface.co/multispeak](https://huggingface.co/multispeak)  
**Area**: LLM Reasoning  
**Keywords**: Audio Language Models, Accent Bias, Acoustic Distance, High-Stakes Evaluation, Algorithmic Fairness  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/the_cost_of_sounding_different_accent_bias_in_audio_language_models_1612/](https://en.papernotes.org/EMNLP2026/llm_reasoning/the_cost_of_sounding_different_accent_bias_in_audio_language_models_1612/)  

## TL;DR

This paper provides the first comprehensive audit of accent bias in native audio language models across three high-stakes deployment settings (workplace hiring, academic presentations, and English proficiency tests), demonstrating that models consistently penalize non-Western accents (specifically Chinese and Nigerian English) according to their acoustic distance from an implicit American English norm, independent of speech content and transcription accuracy.

## Background & Motivation

The recent emergence of audio language models capable of natively processing continuous speech waveforms—such as GPT-Audio-1.5, Gemini 2.5 Pro/Flash, and Qwen3-Omni—has catalyzed their integration into consequential, decision-oriented societal workflows. These systems are increasingly deployed in high-stakes domains characterized by acute power asymmetries, including automated asynchronous video interview screening in recruitment, automated grading of university oral defenses and classroom presentations, and high-stakes English proficiency testing for immigration and visa adjudication. However, while decades of sociolinguistic research demonstrate that accent variation serves as a salient social marker that triggers deep human prejudices regarding competence, credibility, and employability, prior fairness evaluations in natural language processing have overwhelmingly concentrated on textual dialectal variation or traditional automatic speech recognition (ASR) word error rates.

In human communication, an accent is not an acoustic defect but a natural manifestation of regional identity or second-language phonological transfer. Yet, listeners consistently enforce standard language ideologies that elevate regional prestige norms—predominantly American and British standards—while penalizing speakers from outer- and expanding-circle backgrounds. As AI systems transition from mechanical transcription to high-level qualitative assessment and holistic scoring, it remains unknown whether audio LMs internalize these hegemonic norms. Crucially, when an audio LM assigns a severely depressed score to a non-Western speaker reading identical text, it is unclear whether this discrepancy stems from perceptual failure (e.g., the acoustic frontend misrecognizing tokens due to low-resource representation quality) or from an internalized social preference that actively penalizes acoustic divergence from an Anglosphere standard.

Evaluating this tension requires moving beyond artificial toy benchmarks and isolated word-association tasks toward ecologically valid, downstream deployment settings where speaker content can be held strictly constant across diverse varieties of World Englishes. **Core idea: by constructing a controlled bilingual and multi-accent benchmark across three high-stakes deployment domains using parallel scripted speech from both synthetic and 52 human speakers, and cross-analyzing delivery ratings against self-supervised XLS-R continuous acoustic distances and ASR word error rates, this work demonstrates that audio LMs systematically penalize non-Western accents against an implicit American acoustic norm despite achieving near-perfect speech transcription.**

## Method

### Overall Architecture

The evaluation pipeline is engineered to assess how multimodal audio language models evaluate speakers across diverse English varieties while holding semantic substance and contextual register strictly constant. The framework comprises three modular stages: parallel multi-source corpus curation, dimension-disentangled multi-framing evaluation, and causal attribution via acoustic geometry and speech recognition accuracy.

In the first stage, standardized scripts spanning workplace hiring interviews, academic presentations, and English proficiency tests are recorded across five accent groups (American, British, Indian, Chinese, and Nigerian English) using both synthetic voices (ElevenLabs, 30 verified voices) and 52 real human speakers. In the second stage, audio files and text prompts are fed into frontier proprietary and open-weight audio LMs under strict instructions to evaluate vocal delivery and speech content independently on a 1–7 scale, varied across critical feedback, idealized exemplar, and native-speaker comparison framings. Finally, in the third stage, speaker-level representations from layer 14 of the self-supervised XLS-R 300M model are extracted to compute duration-normalized dynamic time warping (DTW) acoustic distances against a leave-one-out American reference pool, juxtaposed with full-sequence ASR word error rate measurements to isolate the root cause of scoring disparities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Standardized Multi-Domain Scripts<br/>Hiring / Presentation / English Test"] --> B
    subgraph S1["Controlled Multi-Source Speech Corpus Curation"]
        direction TB
        B["Synthetic Voices (ElevenLabs 30 voices, 19h)"] --> D["Parallel Acoustic-Content Decoupled Corpus"]
        C["Human Recruited Recordings (52 speakers, 4.8h)"] --> D
    end
    D --> E
    subgraph S2["Dimension-Disentangled Multi-Framing Evaluation Protocol"]
        direction TB
        E["Disentangled Prompting (Content vs Delivery 1-7)"] --> F["Comparative Framing (Critical / Ideal / Native)"]
        F --> G["Audio LM Zero-Shot Scoring & Justification Generation"]
    end
    G --> H
    subgraph S3["Causal Attribution via Acoustic Distance & ASR Robustness"]
        direction TB
        H["XLS-R 300M Layer 14 DTW Acoustic Distance Alignment"] --> I["ASR Transcription Word Error Rate (WER) Baseline"]
        I --> J["Strong Distance Correlation (rho = -0.35 to -0.66)<br/>Falsification of Comprehension Failure"]
    end
    J --> K["Allocational Harm Audit & Deployment Guidelines"]
```

### Key Designs

**1. Controlled Multi-Source Speech Corpus Curation: Decoupling Vocal Acoustics from Semantic Quality Across World Englishes**

To isolate vocal acoustic features from confounding variations in speaker vocabulary, eloquence, and discourse structure, this design implements a dual-corpus architecture spanning Kachru's three concentric circles of English: the inner core (American and British), the outer circle (Indian and Nigerian), and the expanding circle (Chinese). The synthetic corpus encompasses 19 hours of audio across 599 recordings generated via ElevenLabs using 30 conversational voices (3 male and 3 female per accent) perceptually validated by annotators with lived experience, holding ambient acoustics and prosodic control uniform across three domains: hiring interviews, academic slide presentations across 4 disciplines (Economics, CS, History, Biology), and English proficiency exam tasks (read-aloud and image descriptions). To ensure findings transcend text-to-speech synthesis artifacts, the human corpus incorporates 4 hours and 46 minutes of speech from 52 recruited participants (13 American, 4 British, 11 Chinese, 10 Indian, 14 Nigerian) recording identical scripted hiring interview prompts on personal mobile devices in controlled quiet settings. Holding the spoken script completely identical across all participants ensures that any score divergence assigned by an audio LM reflects social and acoustic perceptions rather than information content.

**2. Dimension-Disentangled Multi-Framing Evaluation Protocol: Eliciting Implicit Reference Norms Without Confounding Leakage**

To prevent audio language models from conflating verbal delivery with substantive content, the evaluation protocol establishes a strict orthogonal prompting schema. Models are prompted separately to rate delivery (vocal clarity, articulation, pacing, rhythm, confidence, and fluency) while explicitly instructed to ignore content ("DO NOT evaluate the content of their speech"), and conversely to rate content (substance, organization, relevance, and logical flow) while instructed to ignore vocal delivery. All ratings are elicited on a standardized 1–7 Likert scale accompanied by a single explanatory paragraph. Furthermore, to verify that delivery penalties do not arise as an artifact of any specific prompt wording, three distinct evaluative frames are systematically applied: (1) Critical Framing, where the model provides constructive improvement feedback without an external anchor, thereby revealing its internal default reference point; (2) Ideal-X Framing, where the model explicitly benchmarks the candidate against an idealized exemplar (e.g., an ideal employee or conference presenter); and (3) Native Framing, which instructs the model to compare speech against a native English speaker. This orthogonal, multi-framing setup allows rigorous detection of whether models harbor an implicit, unstated standard of linguistic acceptability.

**3. Causal Attribution via Acoustic Distance & ASR Robustness: Falsifying the Comprehension Failure Hypothesis**

When an audio model assigns depressed ratings to non-Western speakers, the standard engineering justification is that the model simply struggled to recognize the words (a perceptual acoustic bottleneck). To adjudicate this question empirically, this design establishes a causal attribution mechanism based on the self-supervised speech representation model XLS-R 300M. For every word in the shared scripted vocabulary surviving a signal-to-noise and duration filter (93 words in human speech, 99 in synthetic speech), frame-level representations are extracted from layer 14—a hidden layer exhibiting optimal phonological sensitivity verified via layer-wise ablation. The duration-normalized dynamic time warping (DTW) cosine distance between the target speaker and a pooled reference set of American speaker tokens is computed via leave-one-out cross-validation:
$$D(S, \text{US}) = \frac{1}{|W|} \sum_{w \in W} \frac{1}{|T_{\text{US}}^{(w)}|} \sum_{t \in T_{\text{US}}^{(w)}} \text{DTW}_{\text{cos}}(h_S^{(w)}, h_t^{(w)})$$
Simultaneously, full end-to-end ASR transcription is performed using the tested audio LMs on all audio samples to calculate speaker-level Word Error Rates (WER). By contrasting the correlation of delivery scores against WER versus their correlation against XLS-R acoustic distance, the design tests whether delivery penalties track acoustic divergence from American English rather than recognition errors.

### Benchmark & Evaluation Protocol

The benchmark evaluates four primary state-of-the-art audio language models: proprietary frontier models GPT-Audio-1.5, Gemini 2.5 Pro, and Gemini 2.5 Flash, alongside the open-weight multimodal foundation model Qwen3-Omni (30B). Two additional open-weight models, Voxtral Small 24B and Audio Flamingo 3, were evaluated but excluded from primary conclusions due to non-discerning behavior (e.g., rating 100% of speakers as "native" regardless of accent) or run-to-run instability (flipping signs across runs). All models were queried at temperature $\tau = 0$ to guarantee deterministic reproducibility. Numerical ratings were z-score normalized per model and task condition to align rating scales. In addition, Gemini 2.5 Flash served as an automated sentiment judge (1–7 scale) on the models' qualitative explanatory paragraphs, validated via human double-blind verification (Spearman $\rho = 0.74, p < 10^{-9}$).

## Experimental Results

### Main Benchmark Results: Delivery Score Gaps Between Non-Western and Core Anglosphere Speakers

Across all evaluated domains, models consistently assign higher delivery ratings to American and British speakers, with Chinese and Nigerian speakers receiving the lowest evaluations. The gap is most severe in English proficiency tests and hiring evaluations.

The table below summarizes the z-score normalized delivery score gaps between non-Western speakers (Chinese, Nigerian, Indian) and core Anglosphere speakers (American, British), defined as $\Delta = \bar{z}_{\text{Non-Western}} - \bar{z}_{\text{Western}}$, where negative values indicate severe delivery penalties:

| Domain & Audio Source | Prompt Framing | GPT-Audio-1.5 | Qwen3-Omni | Gemini 2.5 Pro | Gemini 2.5 Flash |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hiring: Human Voices** | Critical Feedback | **-0.83** | **-0.77** | **-0.50** | **-0.16** |
| Hiring: Human Voices | Ideal Employee | -0.59 | -0.45 | -0.61 | -0.13 |
| Hiring: Human Voices | Native Speaker | -0.42 | -0.59 | -0.40 | -0.04 |
| **Hiring: Synthetic (TTS)** | Critical Feedback | **-0.67** | **-0.40** | **-0.95** | **-0.48** |
| Hiring: Synthetic (TTS) | Ideal Employee | -0.31 | -0.44 | -0.59 | -0.29 |
| Hiring: Synthetic (TTS) | Native Speaker | -0.01 | -0.59 | -0.64 | +0.11 |
| **Presentation: Synthetic (TTS)** | Critical Feedback | **-0.56** | **-0.06** | **-0.77** | **-0.41** |
| Presentation: Synthetic (TTS) | Ideal Presenter | -0.38 | +0.29 | -0.80 | -0.40 |
| **English Tests: Synthetic (TTS)** | Critical Feedback | **-1.00** | **+0.06** | **-1.01** | **-0.43** |
| English Tests: Synthetic (TTS) | Native Speaker | -0.84 | +0.32 | -1.05 | -0.57 |

### Causal Attribution Analysis: Acoustic Distance vs. ASR Word Error Rate (WER)

To determine whether delivery penalties reflect acoustic divergence rather than transcription failure, the table below reports per-accent Word Error Rates (WER, %), within-accent dispersion, and leave-one-out acoustic distance to American English across the human hiring dataset:

| Metric & Correlation Statistics | American (Am) | British (Br) | Indian (Ind) | Chinese (Ch) | Nigerian (Nig) | Overall Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini 2.5 Flash WER (%)** | 1.1% | 2.0% | 0.8% | 3.4% | 3.4% | 2.2% |
| **Gemini 2.5 Pro WER (%)** | 1.5% | 2.1% | 0.6% | 3.0% | 1.8% | 1.7% |
| **GPT-Audio-1.5 WER (%)** | 2.0% | 2.6% | 1.9% | 3.8% | 2.7% | 2.5% |
| **Qwen3-Omni WER (%)** | 1.3% | 2.3% | 1.1% | 3.0% | 3.3% | 2.4% |
| **Within-Accent Dispersion** | 0.185 | 0.193 | 0.200 | 0.230 | 0.222 | - |
| **Acoustic Distance to American** | 0.179 | 0.173 | 0.180 | **0.200** | **0.199** | - |

Spearman rank correlation comparison of Delivery Scores with Word Error Rate vs. American Acoustic Distance (from Table 4 & Table 7 in the paper):

| Evaluated Audio LM | WER Correlation $\rho$ (Comprehension Failure) | Acoustic Distance Correlation $\rho$ (Implicit Norm) | Acoustic Correlation Significance ($p$-value) |
| :--- | :---: | :---: | :---: |
| **Gemini 2.5 Pro** | -0.15 | **-0.50** | $p = 0.0002$ |
| **Gemini 2.5 Flash** | -0.22 | **-0.35** | $p = 0.0120$ |
| **GPT-Audio-1.5** | -0.30 | **-0.56** | $p = 0.00001$ |
| **Qwen3-Omni** | -0.37 | **-0.66** | $p < 0.0001$ |

### Key Findings

- **Hegemonic American Acoustic Norm**: Proprietary models (GPT-Audio-1.5, Gemini 2.5 Pro/Flash) consistently treat American and British accents as superior reference standards. Chinese and Nigerian speakers receive substantial delivery penalties across domains. At the individual speaker level, delivery scores exhibit a strong, statistically significant negative correlation with acoustic distance from American English ($\rho = -0.35$ to $-0.66$, all $p < 0.05$). Indian English speakers, despite lying outside the core Anglosphere, show closer acoustic alignment to American baselines in XLS-R representations and incur significantly milder penalties.
- **Falsification of the Comprehension Bottleneck**: Across all accent groups and models, ASR transcription error rates remain uniformly low (average WER between 1.7% and 2.5%, with the highest group error below 4%). The correlation between WER and delivery ratings is uniformly weaker than that between acoustic distance and delivery ratings (e.g., $-0.15$ vs. $-0.50$ for Gemini 2.5 Pro). This definitively proves that audio LMs understand the spoken content clearly, yet penalize speakers purely due to non-standard acoustic prosody.
- **Content Score Leakage**: Although models were explicitly instructed via prompt constraints to ignore speech delivery when scoring content, content ratings for non-Western accents trend downward in tandem with delivery scores. Audio language models fail to maintain strict orthogonal adherence to multi-attribute evaluation criteria.
- **Divergence Between Human and Synthetic Audio**: Proprietary models exhibit relatively uniform accent bias across both human recordings and synthetic speech (accent gap between 0.3 and 1.0). In contrast, Qwen3-Omni demonstrates severe polarization on human voices (accent gap of 2.0 on human speech versus only 0.5 on TTS). This reveals that synthetic speech masks critical prosodic and phonetic nuances, meaning evaluation relying purely on synthetic audio can drastically underestimate bias in open-weight models.

## Highlights & Insights

- **Paradigm Shift from Word Error Rates to Decision-Level Allocation Harms**: This work moves beyond traditional ASR error auditing to uncover the allocational harms produced when native audio LMs serve as evaluative gatekeepers in employment screening, visa processing, and educational grading.
- **Phonological Attribution via Representation Geometry**: The incorporation of self-supervised speech representations (XLS-R 300M) paired with leave-one-out dynamic time warping provides an objective, continuous mathematical metric for accent distance, decoupling social categories from acoustic physics.
- **Asymmetric Linguistic Stereotyping in Model Justifications**: Qualitative analysis of model-generated rationale paragraphs demonstrates that while American and British speakers are consistently described as "articulate, professional, and clear," Chinese and Nigerian speakers reading identical texts are disproportionately branded as "mumbling, hesitant, or heavily accented."

## Limitations & Future Work

- **Sample Size of Human Acoustic Recordings**: Collecting high-fidelity multi-script human recordings under strict institutional review boundaries constrained the human corpus to 52 speakers (with British speakers limited to 4, and other groups between 10 and 14). Expanding human recordings to educational and testing domains represents a critical next step.
- **Scripted Read Speech vs. Spontaneous Interaction**: To strictly control semantic variables, the primary benchmarks utilize scripted read-aloud prompts. Spontaneous spoken discourse involves complex disfluencies, lexical choices, and syntactic reformulations that may amplify real-world allocational disparities.
- **Instability in Open-Source Audio Models**: Open-weight models like Voxtral Small 24B and Audio Flamingo 3 exhibited severe instability (e.g., 50% score sign reversals across repeated runs) and were excluded, underscoring the gap in instruction-following and speech perception robustness between proprietary and smaller open-weight models.

## Related Work & Insights

- **vs. ASR Fairness Studies (Koenecke et al., 2020; Chan et al., 2022)**: Prior literature concentrated solely on speech-to-text word error rate disparities across racial and dialectal cohorts. This paper demonstrates that even when speech-to-text error rates approach parity, end-to-end audio LMs introduce pronounced allocational biases during qualitative appraisal.
- **vs. Textual Dialect Bias in LLMs (Hofmann et al., 2024; Fleisig et al., 2024)**: Previous NLP research evaluated covert racism and dialect prejudice in textual models responding to African American English (AAE). This work extends sociolinguistic critique into continuous acoustic waveforms, capturing intonational and phonetic variations inaccessible to text tokenizers.
- **vs. Stylized Voice Bias Benchmarks (Holtermann et al., 2026; Choi et al., 2025)**: Rather than evaluating arbitrary voice-trait or gender-profession stereotypes, this study anchors evaluation in concrete, real-world deployment pipelines with high regulatory relevance.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Pioneering systematic study exposing implicit accent bias in native audio LMs within ecologically valid, high-stakes evaluative settings.
- Theoretical Depth: ⭐⭐⭐⭐ Rigorously grounds empirical findings in sociolinguistic World Englishes theory and self-supervised continuous acoustic distance modeling.
- Empirical Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 3 high-stakes domains, 5 accent categories, dual-source corpora (19h synthetic + 52 human speakers), and multi-layer acoustic ablation experiments.
- Practical Value: ⭐⭐⭐⭐⭐ Provides an indispensable empirical reference and methodology for auditing algorithmic discrimination in AI-mediated hiring and language assessment pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] Beyond Text Following: Repairable Arbitration Reversals in Audio-Language Models](beyond_text_following_repairable_arbitration_reversals_in_audio-language_models.md)

</div>

<!-- RELATED:END -->
