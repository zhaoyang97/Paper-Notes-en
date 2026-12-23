---
title: >-
  [Paper Note] Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos
description: >-
  [NeurIPS 2026][Audio & Speech][Audio-Visual LLM] Presents AV-Flamingo, an open-source audio-visual LLM trained on the 7M AV-Skills dataset with temporal interleaved CoT (TAVIT) for long-form video reasoning.
tags:
  - Audio & Speech
  - Audio & Speech
  - Audio-Visual LLM
  - Long Video Understanding
  - Temporal Interleaved CoT
date: 2026-10-27
content_hash: 3eeef974874f88a4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos/) for clean math rendering, diagrams, and cross-venue search.

# Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos

**Conference**: NeurIPS 2026  
**arXiv**: [2607.16107](https://arxiv.org/abs/2607.16107)  
**OpenReview**: [https://openreview.net/forum?id=H4Lfwx7aXK](https://openreview.net/forum?id=H4Lfwx7aXK)  
**Area**: Audio & Speech
**Keywords**: Audio-Visual LLM, Long-Form Video Understanding, Cross-Modal Temporal Alignment, Temporal Interleaved Chain-of-Thought, Open Multimodal Foundation Model  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos/](https://en.papernotes.org/NeurIPS2026/audio_speech/audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos/)  

## TL;DR
Addressing the short-clip bias and deep-layer visual dominance of existing multimodal LLMs, AV-Flamingo introduces a fully open-source audio-visual foundation model trained on the 7M-instance AV-Skills dataset with a three-stage curriculum and timestamp-grounded Temporal Audio-Visual Interleaved CoT (TAVIT), matching frontier proprietary models across 15+ long-form omnimodal benchmarks.

## Background & Motivation
Video constitutes more than 80% of global internet traffic, and humans naturally perceive the physical world as a continuous, synchronized stream of visual and auditory events. In cinema and real-world media, sound often provides half the narrative experience through spoken dialogue, environmental acoustics, and musical pacing. However, conventional video understanding models overwhelmingly discard the audio stream entirely, relying exclusively on sampled visual frames. Even among the recent wave of omnimodal and audio-visual large language models (AV-LLMs), the majority of architectures and training regimes are tightly restricted to short video clips under one minute, leaving them ill-equipped to comprehend and reason over medium- and long-form media such as films, lectures, sports broadcasts, and documentary footage.

The fundamental bottleneck hindering long-form audio-visual intelligence stems from severe data scarcity and structural representation imbalances. Publicly accessible datasets are predominantly unimodal (audio-only or vision-only) or revolve around simplistic perception tasks like audio-visual speech recognition (AVSR) and shallow event categorization. When exposed to complex videos, existing models suffer from a well-documented visual bias where deeper transformer layers privilege dense visual tokens and actively suppress auditory representations. Furthermore, standard recipes train single-modality adapters in isolation and passively hope for cross-modal reasoning to emerge implicitly. The few proprietary models exhibiting competitive long-horizon omnimodal capabilities (such as the Gemini 1.5/2.5 family) remain closed-source black boxes with undisclosed training data and recipes, severely constraining community reproducibility.

This paper establishes a scalable and fully transparent blueprint for next-generation open audio-visual intelligence. **Core idea: Curate AV-Skills, an internet-scale dataset of 7 million cross-modal instances across short and long horizons, execute a three-stage curriculum scaling context up to 15 minutes, and introduce Temporal Audio-Visual Interleaved Chain-of-Thought (TAVIT) to ground intermediate multi-step reasoning steps to exact physical timestamps.**

## Method

### Overall Architecture
AV-Flamingo is structured to process arbitrary combinations of video frames, audio waveforms, and textual instructions, outputting grounded natural language explanations or streaming synthesized speech. The visual pathway utilizes a pre-trained SigLip encoder followed by a multi-scale Dynamic S2 spatial compression module to preserve fine spatial details while bounding sequence length. The auditory pathway uses AF-Whisper with a 30-second non-overlapping sliding-window mechanism over 128-channel log-mel spectrograms to handle extended audio tracks without truncation. Projected features are segmented into synchronized time chunks, interleaved chronologically, augmented with Constrained Rotary Time Embeddings (CRTE), and processed by a Qwen2.5-7B language backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Video Input<br/>Video frames + 16kHz audio waveform"] --> B["Modality Encoders & Compression<br/>SigLip (Dynamic S2) + AF-Whisper sliding window"]
    B --> C["Temporal Interleaving & CRTE Injection<br/>Time-chunk synchronization + rotary temporal pos-enc"]
    C --> D["Three-Stage Curriculum Backbone<br/>Qwen2.5-7B with hybrid sequence parallelism"]
    D --> E["Timestamp-Grounded Reasoning<br/>TAVIT interleaved CoT + GRPO reinforcement learning"]
    E --> F["Multimodal Task Generation<br/>Temporal QA / Hallucination mitigation / Streaming TTS"]
```

### Key Designs

**1. Audio-Visual-Skills Dataset: Targeted High-Level Cross-Modal Supervision**
To eliminate the superficial heuristics of talking-head vlogs that dominate standard corpora, the authors curated AV-Skills, comprising 240,000 video hours and approximately 7 million annotation instances (including 4.8 million QA pairs). The data is split into two specialized regimes: AV-Skills-Short ($\le 60$ seconds, 100K hours, 3.8M instances) targeting fine-grained relational reasoning, emotional transition tracking, causality, spatial directionality, and separate audio/video counting; and AV-Skills-Long (60 seconds to 15 minutes, 140K hours, 3.2M instances) emphasizing needle-in-the-haystack localization, sub-scene temporal referring, holistic narrative synthesis, audio-visual event alignment, and detailed video captioning. This explicit dual-modality supervision forces the language backbone to bridge sound and imagery bidirectionally.

**2. Chronological Interleaving and Constrained Rotary Time Embeddings (CRTE): Countering Visual Dominance and Drift**
Instead of concatenating entire visual sequences followed by separate audio token sequences, AV-Flamingo partitions both modal streams into synchronized temporal bins and interleaves them chronologically. Projected video tokens $v = \mathcal{V}(h_v)$ and audio tokens $a = \mathcal{A}(h_a)$ within the same physical duration are placed in adjacent positions within the context window, enabling the causal attention mechanism to attend directly across co-occurring sounds and visuals. To preserve absolute physical chronology across multi-event sequences, the interleaved sequence is augmented with Constrained Rotary Time Embeddings (CRTE):
$$R_{\Theta, t} = \text{diag}\left( R_{\theta_1, t}, R_{\theta_2, t}, \dots, R_{\theta_{d/2}, t} \right)$$
These sinusoidal rotary transformations encode exact timestamp information, allowing the model to distinguish chronological event order and duration even when processing long, dense contexts.

**3. Three-Stage Progressive Training Curriculum: Scaling from Short Perception to 15-Minute Horizons**
Direct end-to-end tuning on complex long-horizon videos frequently triggers optimization instability and catastrophic forgetting of fine-grained perceptual skills. AV-Flamingo deploys a structured three-stage curriculum:
- **Stage 1 (Initialization & Short-Context Pre-training)**: Initialized from the pre-aligned OmniVinci checkpoint, the model is fine-tuned on unimodal corpora and AV-Skills-Short, with video duration capped at 5 minutes and context length set to 16K tokens;
- **Stage 2 (Long-Context Mid-training)**: The training mixture is expanded with AV-Skills-Long and downsampled short clips to prevent forgetting. Video duration extends to 15 minutes and context length expands to 32K tokens using hybrid sequence parallelism (combining DeepSpeed Ulysses for intra-node and Ring-Attention for inter-node communication) on 512 H100 GPUs, yielding **AVF-Instruct**;
- **Stage 3 (Post-training Reasoning Specialization)**: Post-training on the AV-Think dataset with supervised fine-tuning and Group Relative Policy Optimization (GRPO), producing **AVF-Think**.

**4. Temporal Audio-Visual Interleaved CoT (TAVIT) and Policy Optimization: Timestamp-Anchored Rationales**
Standard multimodal CoT approaches produce shallow textual rationales detached from temporal evidence, often exacerbating hallucinations. TAVIT mandates that intermediate reasoning traces cite explicit timestamps in both audio and visual tracks before stating final conclusions (e.g., verifying that a visual collision at [04:12] matches a screeching sound in the audio track at [04:10-04:13]). Using the 24K-sample AV-Think dataset (average reasoning length of 635.7 words), the model is optimized with GRPO. For a sampled group of candidate reasoning paths, relative advantages are computed based on factual correctness and temporal grounding precision, significantly suppressing cross-modal hallucinations.

### Loss & Training
During pre-training and mid-training, standard autoregressive next-token prediction cross-entropy is minimized:
$$\mathcal{L}_{\text{NTP}} = -\sum_{i=1}^{T} \log P(y_i \mid y_{<i}, \mathbf{v}, \mathbf{a}, \mathbf{x}_{\text{prompt}})$$
In Stage 3, supervised fine-tuning on AV-Think is followed by GRPO reinforcement learning. For sampled reasoning trajectories $\{o_1, \dots, o_G\}$, policy advantages are normalized:
$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\})}$$
The objective incorporates a clipped surrogate reward alongside KL divergence regularization against the reference model $\pi_{\text{ref}}$, incentivizing structured, temporally grounded deduction.

## Key Experimental Results

### Main Results
AV-Flamingo was evaluated across omnimodal understanding, dedicated audio/speech comprehension, pure video reasoning, and standard ASR benchmarks:

| Task Category | Benchmark Dataset | Baseline Model & Type | Metric | Baseline Score | AVF-Instruct | AVF-Think (Ours) |
|---|---|---|---|---|---|---|
| **Omnimodal Understanding** | WorldSense | Qwen2.5-Omni (Open) / OmniVinci | ACC ↑ | 45.4 / 48.2 | 50.3 | **51.6** |
| Omnimodal Understanding | DailyOmni | OmniVinci (Open) | ACC ↑ | 66.5 | 72.4 | **73.9** |
| Omnimodal Understanding | OmniBench | Gemini-1.5 Pro (Proprietary) | ACC ↑ | 47.6 | 48.5 | **50.6** |
| Long-Video Omnimodal | MMOU | Gemini-2.5 Pro (Proprietary) / MiniCPM-o 4.5 | ACC ↑ | 64.2 / 46.8 | 56.9 | **60.2** |
| Hallucination Benchmarks | AVHBench (A→V / V→A) | Gemini-2.0 Flash (Proprietary) | ACC ↑ | 83.3 / 63.3 | 77.0 / 81.1 | **79.0 / 85.9** |
| **Audio & Music Understanding** | MMAR | OmniVinci (Open) | ACC ↑ | 58.4 | **60.1** | - |
| Audio & Spoken Understanding | MMSU | Gemini-1.5 Pro (Proprietary) | ACC ↑ | 60.7 | **61.5** | - |
| Comprehensive Audio Bench | MMAU (Sound/Music/Speech/Avg) | Audio Flamingo 3 (Open) | Avg ACC ↑ | 72.42 | **73.49** | - |
| Audio Hallucination | CMM Hallucination | Gemini-2.5 Pro (Proprietary) | ACC ↑ | 82.0 | **86.7** | - |
| **Video Understanding** | Video-MME (w/o sub / w/ sub) | OmniVinci (Open) / NVILA | ACC ↑ | 67.3 / 68.6 | **70.7 / 71.2** | - |
| Long Video Benchmark | LongVideoBench | NVILA (Open) / OmniVinci | ACC ↑ | 58.7 / 62.0 | 60.1 | - |
| Video Hallucination | MVHBench | OmniVinci (Open) | ACC ↑ | 70.6 | **71.7** | - |
| **Speech Recognition (ASR)** | LibriSpeech (test-clean / other) | Phi-4-mm / Qwen2.5-Omni | WER ↓ | 1.67 / 3.40 | **1.64** / 3.50 | - |
| Speech Recognition (ASR) | SPGISpeech (en) | Qwen2-Audio-Instruct | WER ↓ | 3.00 | **2.80** | - |
| Speech Recognition (ASR) | VoxPopuli (en) | Phi-4-mm | WER ↓ | 5.90 | **5.80** | - |

### Ablation Study
The table below isolates the incremental contributions of the training curriculum stages, explicit timestamp grounding, and GRPO post-training:

| Training Configuration | WorldSense (ACC ↑) | MMOU Long Video (ACC ↑) | DailyOmni (ACC ↑) | AVHBench V→A Hallucination (ACC ↑) | Configuration Notes |
|---|---|---|---|---|---|
| OmniVinci Baseline Checkpoint | 48.2 | 43.1 | 66.5 | 62.4 | Pre-aligned foundation prior to AV-Skills |
| + Stage 1: AV-Skills-Short Fine-tuning | 49.5 | 47.8 | 69.1 | 71.3 | 3.8M short instances introduce cross-modal causality |
| + Stage 2: AV-Skills-Long Mid-training (AVF-Instruct) | 50.3 | 56.9 | 72.4 | 81.1 | 32K context scaling expands temporal horizon to 15m |
| + Stage 3: TAVIT SFT (Timestamped CoT) | 51.0 | 58.7 | 73.0 | 83.5 | Intermediate timestamps resolve temporal drift |
| + Stage 3: GRPO RL (AVF-Think Final) | **51.6** | **60.2** | **73.9** | **85.9** | Policy optimization enforces rigorous factual verification |

### Key Findings
- **Long-context supervision is essential for temporal reasoning**: Transitioning from short-context pre-training to Stage 2 mid-training with AV-Skills-Long produced a dramatic gain on MMOU (47.8% $\to$ 56.9%, +9.1% absolute improvement), demonstrating that scaling architectural context windows alone is insufficient without targeted long-form annotations.
- **Timestamped reasoning suppresses visual hallucinations**: On the visual-to-audio hallucination evaluation of AVHBench, AVF-Think achieves 85.9% accuracy, drastically outperforming Gemini-2.0 Flash (63.3%). Forcing the model to produce verifiable timestamps compels it to actively query the acoustic track rather than hallucinating audio from visual cues.
- **Preservation of unimodal acoustic mastery**: Despite being optimized for joint multimodal synthesis, AV-Flamingo establishes state-of-the-art results on MMAU (73.49% average accuracy) and maintains leading transcription performance on LibriSpeech clean (1.64 WER), disproving the assumption that cross-modal training degrades unimodal fidelity.

## Highlights & Insights
- **Open-Access Data Foundation**: Provides the open-source community with the first 7M-instance, skill-categorized dataset curated specifically for joint audio-visual temporal reasoning.
- **Temporally Grounded Chain-of-Thought**: Replaces ungrounded textual reasoning with time-anchored evidence traces, converting CoT into a verifiable audit trail for long-form video understanding.
- **Robust Parallel Training Architecture**: Leverages hybrid sequence parallelism (Ulysses and Ring-Attention) to train a 7B omnimodal model on 32K sequence lengths over 512 H100 GPUs efficiently.

## Limitations & Future Work
- **Ultra-Sparse Needle Retrieval in Dense Media**: In feature-length documentaries where relevant audio-visual evidence spans mere fractions of a second across hour-long durations, the model occasionally misses subtle cues compared to specialized visual-only models.
- **Synthetic Data Artifacts**: Portions of AV-Skills and AV-Think rely on synthetic pipelines driven by proprietary LLMs, which may inherit latent distributional biases.
- **Future Directions**: Exploring dynamic sparse attention mechanisms to scale context windows toward feature-length films (1-2 hours) and incorporating test-time compute scaling for complex multi-event deduction.

## Related Work & Insights
- **vs OmniVinci / Qwen2.5-Omni**: These models primarily focus on short-clip speech-text interactions and exhibit visual dominance; AV-Flamingo is built around long-context reasoning with explicit cross-modal temporal interleaving and timestamped CoT.
- **vs Gemini 1.5 / 2.5 Series**: While Gemini models provide strong long-context reasoning, they remain closed-source; AV-Flamingo delivers competitive performance at the 7B scale with complete transparency across weights, data recipes, and training code.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers a comprehensive audio-visual skills taxonomy and timestamp-grounded CoT for long-form video reasoning]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 15+ omnimodal, audio, video, and speech benchmarks against top open and closed baselines]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear technical exposition detailing data curation, parallel training architecture, and empirical ablations]
- Value: ⭐⭐⭐⭐⭐ [A seminal contribution providing a fully reproducible foundation for open-source audio-visual video intelligence]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Native Audio-Visual Alignment for Generation](native_audio-visual_alignment_for_generation.md)
- [\[CVPR 2025\] Towards Open-Vocabulary Audio-Visual Event Localization](../../CVPR2025/audio_speech/towards_open-vocabulary_audio-visual_event_localization.md)
- [\[NeurIPS 2026\] X-AVDD: Cross-Attentive Audio-Visual Dataset Distillation](https://en.papernotes.org/NeurIPS2026/audio_speech/x-avdd_cross-attentive_audio-visual_dataset_distillation/)
- [\[NeurIPS 2026\] Asymmetric Hierarchical Anchoring for Robust Audio–Visual Cross-Modal Generalization](https://en.papernotes.org/NeurIPS2026/audio_speech/asymmetric_hierarchical_anchoring_for_robust_audiovisual_cross-modal_generalizat/)
- [\[NeurIPS 2026\] OmniCapBench: A Deep-Structured Evaluation Framework for Fine-Grained Audio-Visual Captioning](https://en.papernotes.org/NeurIPS2026/audio_speech/omnicapbench_a_deep-structured_evaluation_framework_for_fine-grained_audio-visua/)

</div>

<!-- RELATED:END -->
