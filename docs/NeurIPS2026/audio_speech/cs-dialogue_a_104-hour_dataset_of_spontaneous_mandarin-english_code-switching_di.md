---
title: >-
  [Paper Note] CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition
description: >-
  [NeurIPS 2026][audio_speech][code-switching] Introduces CS-Dialogue, an open-source 104-hour dataset of spontaneous Mandarin-English code-switching dialogues across 200 speakers, establishing comprehensive benchmarks for scratch-trained and foundation ASR models.
tags:
  - Audio & Speech
  - audio_speech
  - speech recognition
  - code-switching
  - spontaneous dialogue
date: 2026-10-27
content_hash: db3a94c9705f0fed
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di/) for clean math rendering, diagrams, and cross-venue search.

# CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition

**Conference**: NeurIPS 2026  
**arXiv**: [2502.18913](https://arxiv.org/abs/2502.18913)  
**OpenReview**: [https://openreview.net/forum?id=S7MdGXCTY0](https://openreview.net/forum?id=S7MdGXCTY0)  
**Area**: Audio & Speech
**Keywords**: Speech Recognition, Code-Switching, Multilingual Dialogue, Spontaneous Speech, Speech Dataset  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di/](https://en.papernotes.org/NeurIPS2026/audio_speech/cs-dialogue_a_104-hour_dataset_of_spontaneous_mandarin-english_code-switching_di/)  

## TL;DR
Introduces CS-Dialogue, the first freely accessible 104-hour large-scale speech dataset of spontaneous Mandarin-English code-switching dialogues with complete transcriptions from 200 speakers, and establishes comprehensive ASR benchmarks across scratch-trained architectures and state-of-the-art foundation models.

## Background & Motivation
Code-switching (CS)—the alternation between two or more languages within a single conversation or utterance—is a ubiquitous linguistic phenomenon across multilingual societies. With growing global communication, seamless mixing of Mandarin Chinese and English has become standard in technology, academia, and daily life. However, state-of-the-art automatic speech recognition (ASR) systems are predominantly optimized on monolingual datasets. When deployed on code-switched speech, they suffer from severe acoustic and linguistic mismatches: phoneme inventory transitions between languages are abrupt and challenging to model, cross-lingual syntactic variations confuse language models, and speakers exhibit variable speaking rates, co-articulation, and reductions, causing sharp spikes in character and word error rates.

Training robust code-switching ASR models fundamentally requires large-scale, naturalistic multilingual corpora; however, existing open resources suffer from critical bottlenecks in scale, spontaneity, and full-dialogue integrity. Early corpora such as CECOS, OC16-CE80, and DOTA-ME-CS predominantly consist of pre-scripted read speech, which lacks natural conversational hesitations, discourse fillers, and disfluencies. Conversely, large-scale educational corpora like TALCS (587 hours) are heavily skewed toward structured online classroom environments, exhibiting significant domain biases. Among conversational datasets, the prominent SEAME corpus is paywalled and modest in scale (30 hours), Li et al. lacks full ASR transcriptions, and the recently released open-source ASCEND contains only 10.62 hours, which is insufficient for training modern end-to-end models from scratch. Crucially, nearly all existing datasets segment speech into isolated short utterances, stripping away full-length conversational context and long-term dialogue dependencies.

To resolve the longstanding scarcity of open-access, continuous spontaneous dialogues with full transcriptions, researchers from Nankai University and BAAI constructed the CS-Dialogue dataset. **Core idea: construct an open-source, 104-hour naturalistic Mandarin-English code-switching corpus featuring full-length dialogue transcriptions across 200 speakers via a controlled multi-topic protocol and verbatim annotation guidelines, establishing systematic speaker-independent benchmarks across from-scratch architectures and foundation models.**

## Method

### Overall Architecture
The construction and benchmark evaluation pipeline of CS-Dialogue spans participant selection, structured multi-topic paired recordings, multi-tier verbatim annotation with non-lexical event tracking, rigorous quality assurance, speaker-independent data splitting, and multi-model benchmark evaluation. The framework preserves the spontaneity of authentic communication while maintaining strict acoustic engineering standards.

During acquisition, 200 fluent bilingual speakers were paired to engage in conversations guided by a structured protocol covering seven everyday and philosophical topics. For annotation, professional annotators adhered to verbatim transcription rules, preserving regional accents and speech disfluencies, and annotating non-speech events with specialized tokens. Finally, the dataset was partitioned under a speaker-independent protocol into training, development, and test sets to benchmark both CTC-AED models trained from scratch and fine-tuned speech foundation models.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Speaker Recruitment & Audition<br/>200 fluent bilingual native speakers"] --> B["Paired Dialogue Recording Protocol<br/>7-topic guided sequential discussions"]
    B --> C["Verbatim Transcription & Acoustic Events<br/>Word fidelity + accents + non-lexical tokens"]
    C --> D["Two-Tier Quality Control<br/>Discrepancy resolution & standardization"]
    D --> E["Speaker-Independent Data Splits<br/>Train: 68.97h / Dev: 18.30h / Test: 16.74h"]
    E --> F["Code-Switching ASR Benchmarking<br/>Scratch CTC-AED + foundation model evaluation"]
```

### Key Designs

**1. Paired dialogue recording protocol and multi-topic guidance: eliminating read-speech and domain biases**
To bridge the gap between artificial read speech and domain-restricted corpora, CS-Dialogue implements a paired recording protocol with structured topical guidance. The authors recruited 200 native Chinese speakers with certified English proficiency (e.g., IELTS $\ge$ 6.0, TEM-4, or overseas study experience). Participants were paired in quiet recording environments using individual smartphone microphones to record separate channels at 16 kHz, 16-bit mono uncompressed PCM WAV. Each conversation unit was structured into an approximately 20-minute topic discussion with mild pacing cues from a timekeeper: 8 minutes of Mandarin Chinese, 6 minutes of code-switching, and 6 minutes of English. Across the corpus, seven diverse themes were discussed (Personal Topics, Entertainment, Technology, Education, Job, Philosophy, and Sports), with at least 15 distinct speaker pairs per topic. This design eliminated single-domain terminology biases and captured continuous 1.5-hour sessions without pre-segmentation, preserving multi-turn conversational context.

**2. Verbatim transcription guidelines with fine-grained non-lexical event annotation: capturing conversational disfluencies**
To ensure transcriptions faithfully mirror acoustic reality rather than standardized grammar, the authors instituted a rigorous transcription protocol. At the lexical level, strict word-for-word fidelity was enforced; partial pronunciations and repetitions were transcribed verbatim (e.g., repeating words), and regional accents (retroflex/non-retroflex contrasts, nasal distinctions, and /h/-/f/ variations) were preserved without standardisation. Acronyms were spaced in uppercase (e.g., "I B M"), with acronyms of three or fewer letters categorized within Chinese syntactic contexts. At the acoustic level, five specialized symbols were introduced: `**` for unintelligible segments, `<FIL/>` for hesitation filled pauses, `<SPK/>` for speaker-generated noises (throat clearing, laughter, lip smacking), `<NON/>` for environmental noises (door knocks, telephone rings), and `<NPS/>` for background speech from non-target individuals. An independent quality control team conducted multi-pass cross-verification to resolve discrepancies and ensure millisecond-level precision.

**3. Speaker-independent benchmark splits and unified code-switching evaluation: dual-track modeling paradigm**
To establish unbiased evaluation, the 104.02 hours (comprising 100 complete dialogues, 200 raw recordings, and 38,917 utterances) were partitioned into speaker-independent splits: Training (140 speakers, 26,428 utterances, 68.97 hours), Development (30 speakers, 6,196 utterances, 18.30 hours), and Test (30 speakers, 6,293 utterances, 16.74 hours). Performance was evaluated using Mixture Error Rate (MER) as the primary unified metric, combining Chinese character edits and English word edits over total reference tokens:

$$
\text{MER} = \frac{S + D + I}{N} \times 100\%
$$

where $S$, $D$, and $I$ denote substitution, deletion, and insertion counts, and $N$ is the total reference token count (Chinese characters plus English words). English Word Error Rate (WER) and Chinese Character Error Rate (CER) were computed alongside error breakdowns ($S, D, I$). The benchmark establishes performance for models trained from scratch under WeNet (Transformer, Conformer, Branchformer across four decoding strategies) and evaluates representative speech foundation models (Whisper Large-V2, Qwen2-Audio, Paraformer, SenseVoice-Small) in zero-shot and fine-tuned settings.

### A Worked Example
The following sample from an entertainment session illustrates how CS-Dialogue captures code-switching boundaries and conversational acoustic phenomena:
- **Audio Segment**:
- **Annotated Reference**:
  `对，因为我们都想表现的自己非常的 courage, 但其实我小的时候也看着也非常 frighten，然后我会直接<FIL/>放学到 home 之后就一直坐坐在 sofa 上面看到十点都 can't move`
- **Annotation Mechanisms Illustrated**:
  1. Conversational disfluencies: Verbatim repetitions such as "看着也非常" and "坐坐在" are preserved.
  2. Acoustic markers: `<FIL/>` marks hesitation during the clause transition.
  3. Syntactic switching: Mixed syntactic structures are faithfully transcribed, including adverb-adjective mixing ("非常的 courage") and prepositional phrases ("到 home", "在 sofa 上面").
  4. Scoring alignment: Under MER scoring, Chinese characters contribute individually to reference length $N$, while English tokens ("courage", "frighten", "home", "can't", "move") are evaluated at the word level.

### Loss & Training
For scratch-trained models, a hybrid Connectionist Temporal Classification (CTC) and Attention-based Encoder-Decoder (AED) joint loss was employed:

$$
\mathcal{L} = \alpha \mathcal{L}_{\text{CTC}} + (1 - \alpha) \mathcal{L}_{\text{AED}}
$$

Scratch models were trained on 4 $\times$ NVIDIA GTX 3090 GPUs using WeNet with dynamic batching, an initial learning rate of $1.0 \times 10^{-3}$, and 150 epochs. For Whisper fine-tuning across sizes (Tiny, Base, Small, Medium), dynamic batching capped at 60,000 frames was trained for 20 epochs with a learning rate of $1.0 \times 10^{-5}$ and batch size 16.

## Key Experimental Results

### Main Results
The authors evaluated scratch-trained models across four decoding strategies (greedy decoding, beam search, attention decoding, attention rescoring) and benchmarked zero-shot performance across leading speech foundation models.

The table below summarizes scratch-trained models on the test set under the optimal Attention Rescoring decoding strategy (parameter count ~29M–31M):

| Model | # Params | Decoding Strategy | CER (%) | WER (%) | MER (%) |
|-------|----------|-------------------|---------|---------|---------|
| Transformer | 29M | Attention Rescoring | 21.60 | 43.44 | 26.06 |
| Branchformer | 29M | Attention Rescoring | 18.29 | 37.55 | 22.23 |
| Conformer | 31M | Attention Rescoring | 15.45 | 32.36 | 18.91 |

The table below presents the zero-shot evaluation of state-of-the-art foundation ASR models on the CS-Dialogue test set:

| Model | # Params | CER (%) | WER (%) | S (%) | D (%) | I (%) | MER (%) |
|-------|----------|---------|---------|-------|-------|-------|---------|
| Whisper Large-V2 | 1,550M | 10.70 | 31.11 | 6.00 | 7.60 | 1.69 | 15.29 |
| Qwen2-Audio | 8.2B | 7.15 | 19.82 | 4.32 | 1.82 | 3.62 | 9.76 |
| Paraformer | 220M | 3.70 | 32.02 | 6.30 | 0.98 | 2.37 | 9.65 |
| SenseVoice-Small | 234M | 4.42 | 15.57 | 3.44 | 1.42 | 1.85 | 6.71 |

### Ablation Study
To assess domain adaptation benefits on foundation models, the authors conducted fine-tuning across Whisper variants on CS-Dialogue:

| Whisper Variant | # Params | Zero-shot CER (%) | Zero-shot WER (%) | Zero-shot MER (%) | FT CER (%) | FT WER (%) | FT MER (%) |
|-----------------|----------|-------------------|-------------------|-------------------|------------|------------|------------|
| Tiny | 38M | 27.83 | 41.69 | 31.11 | 19.24 | 29.64 | 21.38 |
| Base | 74M | 19.90 | 37.21 | 23.90 | 15.36 | 27.20 | 17.80 |
| Small | 244M | 12.82 | 30.81 | 16.76 | 7.51 | 16.09 | 9.26 |
| Medium | 769M | 11.34 | 32.57 | 15.88 | 6.12 | 13.02 | 7.53 |

### Key Findings
- **Conformer architecture dominates scratch training**: Conformer, which combines convolution for local context and self-attention for global dependencies, consistently outperformed Transformer and Branchformer. Attention rescoring further reduced Conformer MER from 19.54% (greedy) to 18.91%.
- **Translation hallucination degrades Whisper zero-shot accuracy**: Despite pre-training on 680,000 hours, Whisper Large-V2 (1.55B parameters) achieved an MER of 15.29% and a WER of 31.11%, lagging far behind the non-autoregressive SenseVoice-Small (MER 6.71%). Qualitative analysis revealed that Whisper's dual-task pre-training (ASR + S2TT) causes it to occasionally translate code-switched Chinese utterances into English rather than transcribing them verbatim.
- **Fine-tuning gains scale with model capacity**: In-domain fine-tuning delivered substantial improvements across all Whisper variants. For Whisper Medium, MER dropped from 15.88% to 7.53% (a 52.5% relative error reduction), demonstrating the value of in-domain conversational data for aligning multitask foundation models.
- **Topic difficulty correlates with terminology and utterance length**: Topic breakdown indicated that Sports and Philosophy incurred the highest MERs across all models due to specialized jargon and longer average utterances (e.g., 12.95s in test set Philosophy), whereas Job and Technology exhibited significantly lower error rates.

## Highlights & Insights
- **First open-access 100+ hour full-dialogue code-switching corpus**: CS-Dialogue addresses a critical data void by releasing 104 hours of fully transcribed, continuous spontaneous dialogues across 200 speakers without commercial paywalls or domain restrictions.
- **Empirical evidence of multi-task decoding failure in multilingual LLMs**: The paper pinpoints the exact failure mode of Whisper-style models—spontaneous translation drift—during code-switched recognition, offering key empirical insights for future multilingual decoding algorithms.
- **Reusable conversational data collection protocol**: The multi-topic phased dialogue pacing protocol and verbatim non-lexical annotation taxonomy provide a standardized blueprint for constructing conversational corpora in other language pairs (e.g., Cantonese-English, Japanese-English).

## Limitations & Future Work
- **Single language pair**: The corpus is restricted to Mandarin Chinese and English; expanding to other prevalent code-switching pairs (e.g., Spanish-English, Hindi-English) remains an open challenge.
- **Homogeneous speaker demographics**: All participants were native Chinese speakers with high English proficiency; native English speakers code-switching into Mandarin were not included, leaving directional asymmetry unexplored.
- **Controlled acoustic conditions**: Recordings were conducted in quiet indoor environments using smartphone microphones; real-world acoustic complexities such as heavy ambient noise, overlapping multi-talker chatter, and reverberation were not captured.

## Related Work & Insights
- **vs SEAME (Lyu et al., 2010)**: SEAME is a foundational 30-hour spontaneous Mandarin-English corpus, but access requires commercial licensing fees, and speaker accents are concentrated in Singapore and Malaysia. CS-Dialogue is more than 3$\times$ larger, completely open-source, and focuses on mainland Chinese bilingual speakers.
- **vs ASCEND (Lovenia et al., 2022)**: ASCEND introduced open conversational code-switching data but is limited to 10.62 hours across 23 speakers. CS-Dialogue provides 104 hours across 200 speakers, supplying sufficient volume to train 30M-parameter ASR models from scratch.
- **vs TALCS (Li et al., 2022)**: While TALCS is large (587 hours), it is constrained to online educational instruction with rigid teacher-student interaction patterns. CS-Dialogue spans seven everyday and intellectual themes, capturing genuine conversational dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Fills a long-standing void by open-sourcing a 104-hour full-dialogue spontaneous code-switching speech corpus with fine-grained event transcriptions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking covering four decoding strategies for scratch models, zero-shot evaluations of foundation models, and multi-scale Whisper fine-tuning.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive demographic/duration/topic statistics, and perceptive error analysis.
- Value: ⭐⭐⭐⭐⭐ An indispensable benchmark resource for multilingual conversational ASR and speech language modeling research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Breaking Adversarial Transferability in Fine-Tuned Speech Recognition](https://en.papernotes.org/NeurIPS2026/audio_speech/breaking_adversarial_transferability_in_fine-tuned_speech_recognition/)
- [\[NeurIPS 2026\] Predictive–Generative Drift Decomposition for Speech Enhancement and Separation](https://en.papernotes.org/NeurIPS2026/audio_speech/predictivegenerative_drift_decomposition_for_speech_enhancement_and_separation/)
- [\[NeurIPS 2026\] X-AVDD: Cross-Attentive Audio-Visual Dataset Distillation](https://en.papernotes.org/NeurIPS2026/audio_speech/x-avdd_cross-attentive_audio-visual_dataset_distillation/)
- [\[ACL 2026\] Speech-Hands: A Self-Reflection Voice Agentic Approach to Speech Recognition and Audio Reasoning with Omni Perception](../../ACL2026/audio_speech/speech-hands_a_self-reflection_voice_agentic_approach_to_speech_recognition_and_.md)
- [\[ACL 2025\] ChildMandarin: A Comprehensive Mandarin Speech Dataset for Young Children Aged 3-5](../../ACL2025/audio_speech/childmandarin_a_comprehensive_mandarin_speech_dataset_for_young_children_aged_3-.md)

</div>

<!-- RELATED:END -->
