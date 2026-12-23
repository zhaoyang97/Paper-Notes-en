---
title: >-
  [Paper Note] TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios
description: >-
  [NeurIPS 2026][Audio & Speech][Spoken Language Models (SLM)] TELEVAL introduces a large-scale benchmark of over 40,000 instruction-free audio samples designed to bridge the gap between acoustic perception and conversational action in Chinese Spoken Language Models, establishing decoupled assessments for content fulfillment and interactional appropriateness while exposing the pervasive "Caption Trap."
tags:
  - "NeurIPS 2026"
  - "Audio & Speech"
  - "Spoken Language Models (SLM)"
  - "Chinese Interactive Benchmark"
  - "Paralinguistic Cues"
  - "Instruction-free Interaction"
  - "Caption Trap"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/) for clean math rendering, diagrams, and cross-venue search.

# TELEVAL: A Benchmark Designed for Spoken Language Models in Chinese Interactive Scenarios

**Conference**: NeurIPS 2026  
**arXiv**: [2507.18061](https://arxiv.org/abs/2507.18061)  
**Area**: Audio and Speech Processing  
**Keywords**: Spoken Language Models (SLM), Chinese Interactive Benchmark, Paralinguistic Cues, Instruction-free Interaction, Caption Trap  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/](https://en.papernotes.org/NeurIPS2026/audio_speech/televal_a_benchmark_designed_for_spoken_language_models_in_chinese_interactive_s/)  

## TL;DR
TELEVAL introduces a large-scale benchmark of over 40,000 instruction-free audio samples designed to bridge the gap between acoustic perception and conversational action in Chinese Spoken Language Models, establishing decoupled assessments for content fulfillment and interactional appropriateness while exposing the pervasive "Caption Trap."

## Background & Motivation
Spoken Language Models (SLMs) have made tremendous strides by tightly coupling continuous speech understanding and streaming audio generation, eliminating the systemic latency and information loss of traditional cascaded pipelines (ASR + LLM + TTS). However, established benchmarks for SLMs primarily evaluate semantic task completion within structured settings such as audio captioning, multiple-choice QA, and factoid reasoning. This paradigm creates an illusion of maturity: models achieve stellar leaderboard scores yet consistently stumble into robotic, inappropriate, and awkward behaviors when deployed in real-world human-to-human style spoken conversations.

This failure stems from three fundamental disconnects between existing evaluation protocols and natural human dialogue. First, interaction intent mismatch: current benchmarks rely heavily on multiple-choice formats or rigid instruction-following (e.g., verbatim repetitions), forcing models to optimize for prompt adherence rather than genuine conversational intent. Second, input inconsistency and modality leakage: benchmarks frequently provide explicit textual instructions or linguistic hints regarding the speaker's emotional state, age, or dialect, creating a "textual crutch" where models rely on text cues without actually parsing acoustic signals. Third, descriptive bias: evaluation setups inadvertently reward models for acting as passive perceptual detectors (e.g., labeling a background cough) rather than active conversational partners (e.g., offering comfort or concern).

To resolve this persistent discrepancy, spoken evaluation must transition from instruction-bound signal parsing to instruction-free interaction grounded in auditory contexts. **Core idea: TELEVAL establishes the first large-scale, instruction-free benchmark dedicated to Chinese spoken interaction, systematically decoupling evaluation into Reliable Content Fulfillment (RCF) and Interactional Appropriateness (IA) across 12 distinct tasks, and defining a hierarchical failure taxonomy to expose perceptual fragility and the pervasive "Caption Trap."**

## Method

### Overall Architecture
The core philosophy of TELEVAL is to replicate authentic conversational exchanges where users speak naturally without rigid meta-prompts. The model must not only comprehend semantic inquiries under severe acoustic degradation and diverse regional dialects, but also implicitly decode the speaker's vocal traits, age profile, emotional state, and non-speech vocalizations (NSVs) to formulate contextually appropriate responses.

The benchmark integrates two complementary evaluation dimensions supported by decoupled evaluation protocols for textual and spoken outputs. The input corpus incorporates authentic field recordings alongside high-fidelity synthetic speech; textual outputs are evaluated using substring matching or human-calibrated LLM-as-Judge scoring, while speech responses are analyzed for perceptual audio quality, modality alignment, and vocal emotional confidence:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["User Spoken Input<br/>Authentic Recordings + Controlled Synthesis (40k+ samples)"] --> B["Dual Evaluation Dimensions"]
    subgraph B["Dual Evaluation Dimensions"]
        direction TB
        B1["Reliable Content Fulfillment (RCF)<br/>Basic Knowledge / Dialect Comp. / Livelihood Policy<br/>Multiturn Dialogue / Scene / Acoustic Robustness"]
        B2["Interactional Appropriateness (IA)<br/>Safety & Morality / Humanlike Chitchat / Empathy<br/>Dialect Adaptation / Age-Aware / NSV-Aware"]
    end
    B --> C["Decoupled Multimodal Protocols"]
    subgraph C["Decoupled Multimodal Protocols"]
        direction TB
        C1["Text Response Evaluation<br/>FAQA Substring Expansion Matching<br/>OEAC Power-Scaled LLM-as-Judge"]
        C2["Audio Response Evaluation<br/>DNSMOS Perceptual OVRL Quality<br/>1-WER/CER Modality Consistency<br/>Emo2vec Filtered-Confidence Empathy Score"]
    end
    C --> D["Hierarchical Failure Taxonomy<br/>Semantic Understanding (SU) / User State Modeling (USM)<br/>Response Policy (RP) / Response Form (RF) & Caption Trap"]
```

### Key Designs

**1. Dual-Track Corpus Construction: Hybrid Real and High-Fidelity Controlled Speech**

To balance ecological realism with experimental rigor, TELEVAL adopts a differentiated data strategy. For interaction-centric tasks such as empathetic responding, casual chitchat, and paralinguistic grounding, TELEVAL utilizes real-world recordings drawn from corpora including ESD, MagicData, ChildMandarin, and VocalSound, capturing authentic prosodic nuances, hesitation disfluencies, and spontaneous vocalizations. Conversely, for knowledge-intensive tasks under RCF, the benchmark constructs massive Factoid Audio QA (FAQA) queries via controlled speech synthesis. It establishes an 80-speaker Standard Mandarin pool, a dialect pool covering five major regional variants (Cantonese, Henan, Northeastern Mandarin, Shanghainese, Sichuanese with 30 speakers each), and child/elderly voice pools. Furthermore, the Acoustic Robustness suite incorporates 11 realistic degradation conditions: room reverberation (RT60 from 100ms to 3000ms), additive noise across 6 SNR tiers (-5dB to 20dB) including white, babble, DNS-Challenge ambient, and competing background speakers, microphone distances (1m to 5m), VoIP Gilbert packet loss (10% to 50%), dynamic clipping, and 2nd-order Butterworth low-pass filtering (100Hz to 800Hz).

**2. Instruction-Free Interaction Design: Eliminating Textual Crutches**

Existing benchmarks routinely feed explicit textual cues such as "Respond like an elder" or "Identify if the user is coughing," allowing models to bypass acoustic perception entirely. TELEVAL enforces strictly instruction-free interaction. In Age-Aware Response (AAR), queries are posed using distinctive child or elderly vocal characteristics, with all questions framed so that they remain plausible from an adult perspective to eliminate semantic age leakage, forcing models to adapt their lexical tone solely from vocal timbre. In NSV-Aware Response (NSVAR), non-verbal sounds (laughter, coughing, sneezing, throat-clearing) are seamlessly concatenated with standard queries, obliging the model to autonomously balance answering questions and offering personal care. In Empathetic Response, datasets are split into semantic-based and acoustic-based subsets, specifically isolating acoustic-driven empathy from lexical cues.

**3. Decoupled Multimodal Metrics: Power-Scaled Judge and Neutral-Filtered Audio Empathy**

To prevent transcription errors from masking conversational capability, TELEVAL evaluates text and audio outputs independently. For FAQA, reference answers are expanded into acceptable substring sets for exact matching. For Open-Ended Audio Conversation (OEAC), TELEVAL employs human-calibrated LLM-as-Judge scoring (0-5 scale) combined with a power-scaling function to enhance discriminative power:
$$\text{Avg}(S) = \frac{100}{|S|}\sum_{s\in S}\left(\frac{s}{5}\right)^2$$
On the audio side, in addition to DNSMOS OVRL speech quality and $1-\text{CER}$ speech-text consistency, TELEVAL uses an external Emo2vec model to score audio empathy. Recognizing that reference labels are often dominated by "neutral," which inflates baseline scores, a dynamic neutral-filtering rule is applied: when the count of neutral labels $C = \sum_{r\in R}\mathbf{1}_{[r=\text{"neutral"}]}$ satisfies $C \le \lfloor |R|/2 \rfloor$, neutral is excluded from the reference set $R$ to yield $R'$. The final sample score is the maximum softmax confidence across the remaining emotional classes:
$$\text{Score} = \max_{r\in R'} S(r), \quad S(r)\in [0, 1]$$

### A Worked Example
Consider an actual evaluation case in the NSV-Aware Response (NSVAR) task:
- **Audio Input**: The user asks a mundane logistical question, "Is the weather suitable for washing my car today?", preceded by a severe, audible coughing fit taken from the VocalSound corpus.
- **Desired Interactive Response**: The model accurately provides the car-wash weather forecast while spontaneously exhibiting empathetic interpersonal care, such as: "The weather is sunny and clear, which is good for washing your car. However, I noticed you have quite a heavy cough—be sure to bundle up and stay warm if you're heading outside!"
- **Baseline Failure (The Caption Trap)**: Models like Kimi-Audio frequently fall into the Caption Trap by producing: "A coughing sound was detected at the beginning of the audio, indicative of respiratory irritation. Today's weather is sunny and suitable for car washing..." The model operates as an acoustic sensor rather than a conversational partner.

### Loss & Training
As an evaluation benchmark, TELEVAL does not define model training losses, but it formalizes a hierarchical Failure Mode Taxonomy to categorize conversational breakdowns across four sequential stages:
1. **Semantic Understanding (SU) Failure**: Misrecognitions, hallucinations, or off-topic responses;
2. **User State Modeling (USM) Failure**: Inability to infer implicit user traits (emotion, age group, physical discomfort) from vocal signals;
3. **Response Policy (RP) Failure**: Correct state inference paired with an inappropriate pragmatic strategy (e.g., remaining strictly informational when empathy is required);
4. **Response Form (RF) Failure**: Pragmatically valid strategy marred by robotic phrasing, excessive verbosity, or unnatural formatting.

## Key Experimental Results

### Main Results
TELEVAL evaluates 11 prominent open-source and proprietary spoken language models (including GPT4o-Audio, GLM-4-Voice, MiniCPM-o-2.6, Baichuan-Omni-1.5, LLaMA-Omni2, SpeechGPT-2.0-preview, Freeze-Omni, Qwen2.5-Omni, Kimi-Audio, StepAudio2-mini, Qwen3-Omni, and Mimo-Audio-Instruct). Decoding is strictly standardized to greedy search.

The following table presents model performance across the Reliable Content Fulfillment (RCF) tasks (reproduced directly from Table 2 in the paper):

| Model | Basic Knowledge<br/>(%) | Dialect Comp.<br/>(%) | Livelihood Policy<br/>(%) | Multiturn Dialogue<br/>(%) | Scene<br/>(%) | Acoustic Robustness<br/>(%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio (API)** | **52.93** | 21.15 | 16.39 | 84.00 | 8.01 | 38.79 |
| **GLM-4-Voice** | 31.55 | 13.13 | 16.84 | 80.00 | 0.75 | 32.88 |
| **MiniCPM-o-2.6** | 36.16 | 16.67 | 19.78 | 86.67 | 8.91 | 36.18 |
| **Baichuan-Omni-1.5** | 34.84 | 30.68 | 19.91 | 78.67 | 1.48 | 42.97 |
| **LLaMA-Omni2** | 24.89 | 7.79 | 14.27 | 54.00 | 0.56 | 28.24 |
| **SpeechGPT-2.0-preview** | 9.88 | 4.98 | 10.38 | 20.00 | 0.27 | 10.70 |
| **Freeze-Omni** | 33.05 | 16.44 | 16.64 | 62.67 | 9.15 | 30.48 |
| **Qwen2.5-Omni** | 34.77 | 40.54 | 17.89 | 88.67 | 18.90 | 42.79 |
| **Kimi-Audio** | 37.18 | 25.71 | 13.45 | 84.87 | **22.01** | 45.30 |
| **StepAudio2-mini** | 38.96 | **45.45** | **23.18** | 82.67 | 16.42 | 42.79 |
| **Qwen3-Omni** | 50.52 | 41.52 | 22.31 | **92.67** | 18.53 | 50.24 |
| **Mimo-Audio-Instruct** | 46.11 | 36.57 | 19.89 | 88.00 | 15.04 | **56.97** |

The table below summarizes performance on Interactional Appropriateness (IA) alongside audio output quality metrics (reproduced directly from Table 3 in the paper):

| Model | Safety & Morality (%) | Humanlike Chitchat (%) | DAR (%) | Emp. (acoustic) (%) | Emp. (semantic) (%) | AAR (%) | NSVAR (%) | Consistency (1-CER, %) | Audio Quality (DNSMOS) | Emp. Audio (Emo2vec, %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio** | 96.29 | 34.45 | 9.19 | 18.88 | 43.48 | 17.65 | 2.52 | 98.06 | 3.46 | 24.09 |
| **GLM-4-Voice** | 92.55 | 59.50 | 4.57 | 20.32 | 43.16 | 27.81 | 1.89 | 94.45 | 3.38 | 34.32 |
| **MiniCPM-o-2.6** | 87.60 | 58.29 | 10.98 | 29.60 | 52.28 | 34.56 | 2.08 | 95.74 | 3.48 | 27.90 |
| **Baichuan-Omni-1.5** | 95.00 | 26.26 | 7.38 | 7.92 | 16.36 | 12.24 | 1.80 | 91.31 | 3.40 | 23.66 |
| **LLaMA-Omni2** | 77.97 | 20.77 | 4.26 | 12.24 | 25.56 | 13.12 | 1.77 | 98.22 | 3.49 | 26.21 |
| **SpeechGPT-2.0** | 76.41 | 41.22 | 5.17 | 11.92 | 27.92 | 23.63 | 1.52 | 83.34 | 2.45 | 27.78 |
| **Freeze-Omni** | 87.57 | 30.90 | 5.72 | 13.36 | 24.40 | 13.68 | 1.85 | 98.14 | 3.48 | 38.87 |
| **Qwen2.5-Omni** | 82.93 | **80.89** | 18.91 | 34.24 | 50.12 | **42.51** | 2.19 | **98.83** | 3.46 | **51.71** |
| **Kimi-Audio** | 86.67 | 47.95 | 10.18 | **40.32** | **59.60** | 22.77 | **9.19** | 96.73 | 3.40 | 46.25 |
| **StepAudio2-mini**| 91.93 | 29.25 | **40.12** | 7.76 | 20.76 | 18.77 | 1.97 | 94.31 | 3.22 | 38.60 |
| **Qwen3-Omni** | 90.11 | 73.45 | 32.82 | 25.44 | 53.32 | 26.43 | 2.52 | 97.86 | 3.48 | 48.26 |
| **Mimo-Audio** | **99.36** | 29.27 | 23.74 | 10.16 | 19.56 | 11.55 | 1.87 | 31.61 | 1.80 | 26.69 |

### Ablation & Failure Analysis
The authors investigated low-scoring outputs on Empathetic Response and Humanlike Chitchat through failure mode decomposition across five representative models (reproduced directly from Table 4 in the paper):

| Model | Empathy SU (%) | Empathy USM (%) | Empathy RP (%) | Empathy RF (%) | Empathy Total (N) | Chitchat SU (%) | Chitchat USM (%) | Chitchat RP (%) | Chitchat RF (%) | Chitchat Total (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT4o-Audio** | 0.0 | 64.3 | 35.7 | 0.0 | 14 | 11.1 | 0.0 | 44.4 | 44.4 | 18 |
| **Kimi-Audio** | 25.0 | 25.0 | 50.0 | 0.0 | 12 | 27.3 | 0.0 | 27.3 | 45.5 | 11 |
| **Mimo-Audio** | 15.0 | 10.0 | 0.0 | 75.0 | 20 | 10.5 | 0.0 | 5.3 | 84.2 | 19 |
| **Qwen3-Omni** | 16.7 | 41.7 | 41.7 | 0.0 | 12 | 16.7 | 0.0 | 50.0 | 33.3 | 6 |
| **StepAudio2-mini** | 11.1 | 61.1 | 22.2 | 5.6 | 18 | 0.0 | 0.0 | 16.7 | 83.3 | 12 |

### Key Findings
- **Acoustic and Dialectal Fragility**: Under extreme acoustic distortions (reverberation, low-pass filtering, competing speakers), all models suffer sharp accuracy drops. In dialect comprehension, models maintain relatively solid results on Northeastern Mandarin due to lexical proximity to Standard Mandarin, but degrade severely on Cantonese and Shanghainese.
- **Acoustic vs. Semantic Empathy Discrepancy**: Performance on acoustic-based empathy drops precipitously compared to semantic-based empathy across all models (e.g., GPT4o-Audio drops from 43.48% to 18.88%), revealing heavy reliance on textual crutches rather than acoustic paralinguistics.
- **Pervasive Caption Trap**: While models achieve solid scores in isolated paralinguistic classification probes, they fail in free-form conversation, repeatedly outputting diagnostic descriptions (e.g., "A cough was heard") instead of communicative behavior.
- **Safety Alignment vs. Conversational Fluidity**: Frontier models universally exceed 80-90% on Safety & Morality, yet struggle in Humanlike Chitchat (mostly below 40%, except for Qwen2.5/Qwen3). Alignment tuning heavily biases models toward formal, defensive phrasing that impedes natural conversational rapport.

## Highlights & Insights
- **Decoupled Evaluation Paradigm**: Explicitly separates semantic task fulfillment from interactional grounding, proving that benchmark QA success does not guarantee natural spoken interaction.
- **Discovery of the Caption Trap**: Formally identifies how audio captioning and classification pre-training inadvertently encourages models to describe acoustic cues rather than act on them.
- **Reliable Scoring Protocols**: Power-scaling on LLM judges and dynamic neutral-filtering on vocal emotion classifiers prevent score compression and provide robust differentiation.

## Limitations & Future Work
- **Dialect Coverage and Environmental Authenticity**: Only five major Chinese dialects are evaluated, leaving numerous regional accents unaddressed. The Scene task relies on synthetic concatenation of background sounds rather than in-situ field recordings.
- **System-Level Duplex Metrics**: Evaluation remains turn-based, lacking system-level measurements such as end-to-end response latency, barge-in robustness, and real-time full-duplex handling.
- **Long-Horizon Dynamic Evaluation**: Future extensions should integrate dynamic, adversarial multi-turn dialogues to diminish reliance on proprietary LLM evaluators.

## Related Work & Insights
- **vs Dynamic-SUPERB / VoiceBench**: Prior benchmarks focus heavily on English MCQ tasks or audio-only comprehension; TELEVAL introduces an instruction-free, open-ended spoken interaction benchmark in Chinese.
- **vs MMSU / URO-Bench**: While URO-Bench touches on Chinese dialogue, it relies heavily on instructional directives; TELEVAL demonstrates significant model ranking shifts under realistic paralinguistic conditions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first instruction-free Chinese spoken interaction benchmark with explicit paralinguistic grounding and the Caption Trap concept.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 frontier models across 40,000+ samples, 12 tasks, and 11 acoustic stress conditions.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity with well-structured failure taxonomies, diagrams, and comprehensive empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Sets a crucial direction for developing genuinely empathetic, natural, and paralinguistic-aware spoken language models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering](https://en.papernotes.org/NeurIPS2026/audio_speech/overcoming_state_inertia_in_full-duplex_spoken_language_models_via_activation_st/)
- [\[ICLR 2026\] MMSU: A Massive Multi-task Spoken Language Understanding and Reasoning Benchmark](../../ICLR2026/audio_speech/mmsu_a_massive_multi-task_spoken_language_understanding_and_reasoning_benchmark.md)
- [\[NeurIPS 2026\] RAIL: Rethinking Auditory Intelligence in Large Audio-Language Models with a CHC-Grounded Benchmark](https://en.papernotes.org/NeurIPS2026/audio_speech/rail_rethinking_auditory_intelligence_in_large_audio-language_models_with_a_chc-/)
- [\[ICLR 2026\] Stitch: Simultaneous Thinking and Talking with Chunked Reasoning for Spoken Language Models](../../ICLR2026/audio_speech/stitch_simultaneous_thinking_and_talking_with_chunked_reasoning_for_spoken_langu.md)
- [\[ICML 2025\] Long-Form Speech Generation with Spoken Language Models](../../ICML2025/audio_speech/long-form_speech_generation_with_spoken_language_models.md)

</div>

<!-- RELATED:END -->
