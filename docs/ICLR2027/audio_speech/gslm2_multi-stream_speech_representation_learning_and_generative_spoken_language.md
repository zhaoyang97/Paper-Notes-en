---
title: >-
  [Paper Note] GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling
description: >-
  [ICLR 2027][Audio & Speech][Spoken Language Modeling] GSLM2 pairs SpidR 2.0's differentiable multi-layer speech tokenization with a multi-stream SLM trained via transition-level self-distillation, shrinking the data-efficiency gap to text LMs by roughly two orders of magnitude.
tags:
  - ICLR 2027
  - Audio & Speech
  - Spoken Language Modeling
  - Multi-Stream Speech Representation
  - Self-Supervised Learning
date: 2026-12-19
content_hash: 12095c3863888014
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/) for clean math rendering, diagrams, and cross-venue search.

# GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling

**Conference**: ICLR 2027  
**arXiv**: [2611.01143](https://arxiv.org/abs/2611.01143)  
**OpenReview**: [https://openreview.net/forum?id=y7pGlnqLdE](https://openreview.net/forum?id=y7pGlnqLdE)  
**Code**: [https://github.com/facebookresearch/gslm2](https://github.com/facebookresearch/gslm2)  
**Area**: Audio & Speech  
**Keywords**: Spoken Language Modeling, Multi-Stream Speech Representation, Self-Supervised Learning, Differentiable Tokenization, Discrete Speech Units  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/](https://en.papernotes.org/ICLR2027/audio_speech/gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language/)  

## TL;DR
This paper introduces GSLM2, a textless spoken language modeling framework that induces stable discrete speech units across multiple encoder layers via SpidR 2.0's shared differentiable heads and entropy regularization, then jointly models those complementary streams with a multi-stream SLM using transition-level self-distillation and a depth-Transformer generative head, shrinking the data-efficiency gap to text LMs by about two orders of magnitude up to 6M hours and 6.5B parameters.

## Background & Motivation
Generative spoken language modeling (GSLM) aims to learn linguistic structure directly from raw audio via sequences of discrete speech units without relying on text transcriptions. This speech-native paradigm extends naturally to unwritten languages and retains phonetic variation that written transcripts discard. Yet textless spoken language models (SLMs) lag far behind text LMs in both linguistic competence and scaling efficiency: earlier HuBERT- and SpidR-based SLMs can require up to four orders of magnitude more training data than text LMs to match comparable lexical, syntactic, and semantic accuracy.

Prior efforts largely attributed this gap to the high frame rate and low information density of speech units, pursuing coarser word-like, syllable-like, or latent-patch tokenizers to shorten sequences and expand effective context. Compression alone, however, leaves a deeper representational bottleneck unresolved. Almost all existing SLMs inherit the text-inspired assumption of a single discrete unit stream extracted from one fixed layer of a self-supervised speech encoder (typically via post-hoc k-means). Probing studies have repeatedly shown that shallow and deep encoder layers specialize in complementary phonetic/lexical and syntactic/semantic cues; forcing a single sequence to preserve fine phonetic contrasts while simultaneously exposing high-level semantic regularities creates competing demands that hinder language modeling.

Rather than searching for a single compromise granularity, this paper restructures both speech tokenization and spoken language modeling around parallel levels of abstraction. **Core idea: jointly induce stable, complementary discrete unit spaces across multiple encoder depths during self-supervised pretraining with shared differentiable prediction heads and entropy regularization (SpidR 2.0), and model the resulting multi-layer streams jointly via cross-stream deduplication, a shared temporal backbone, transition-level self-distillation on stream-specific heads, and an autoregressive depth-Transformer generative head (GSLM2).**

## Method

### Overall Architecture
GSLM2 consists of two core stages: the SpidR 2.0 self-supervised speech encoder that extracts multi-level discrete unit streams from raw 16 kHz waveforms, and the multi-stream SLM that jointly models these time-aligned streams (paired with a separate multi-stream duration predictor and HiFi-GAN unit vocoder when synthesizing speech continuations). After extracting discrete units from selected encoder layers and applying cross-stream deduplication, the SLM averages per-stream embeddings at each retained step into a shared temporal Transformer, whose context representations feed both lightweight stream-specific heads for transition modeling/scoring and a depth-Transformer generative head for autoregressive within-tuple sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Speech Waveform (16 kHz)"] --> B["Layer-Wise Differentiable Tokenization<br/>Shared student-teacher heads on layers 5–12"]
    B --> C["Entropy Regularization for Multi-Layer Codebooks<br/>Teacher-side min conditional + max marginal entropy"]
    C --> D["Cross-Stream Deduplication & Shared Backbone<br/>Deduplicate layers 5–10 union of changes<br/>Mean stream embeddings into temporal Transformer"]
    D --> E["Dual Output Heads & Transition Self-Distillation<br/>Stream-specific heads for distillation & scoring<br/>Depth Transformer for autoregressive sampling"]
    E -->|Paired Scoring| F["Lexical / Syntactic / Semantic Eval"]
    E -->|Speech Continuation| G["Duration Predictor + Unit Vocoder"]
```

### Key Designs

**1. Layer-Wise Differentiable Tokenization: Inducing multi-layer discrete spaces end to end during pretraining**

Conventional GSLM pipelines extract units via post-hoc, non-differentiable k-means clustering on a single encoder layer, while online-clustering encoders such as DinoSR and the original SpidR maintain separate EMA teacher codebooks that still peak sharply at a single layer and often trail post-hoc k-means on downstream SLM benchmarks. SpidR 2.0 retains the 12-layer student-teacher masked-prediction setup (masked input to the student, unmasked input to an EMA teacher), but removes separate online codebooks on selected layers $\mathcal{K}=\{5,6,\dots,12\}$ and attaches a single shared prediction head per layer. Each head applies parameter-free channel layer normalization followed by a linear projection onto $C=256$ unit-norm codewords constrained to the unit sphere.

Teacher hidden states undergo time-axis instance normalization before passing through the same head as the student states to produce soft code distributions, and the self-supervised loss minimizes cross-entropy between detached teacher targets and student predictions on masked frames. Because gradients flow directly through the shared heads, the learned centroids are optimized not merely to partition the latent space, but to form discrete assignments that are predictable from masked context. At inference time, taking argmax over the student heads directly yields multi-layer discrete units without any k-means stage, while outperforming k-means on downstream SLM tasks.

**2. Entropy Regularization for Multi-Layer Codebooks: Preventing collapse and slashing cross-seed variance**

Replacing EMA teacher clustering with shared differentiable heads introduces two trivial collapsed equilibria: collapsing all frames onto a single code, or emitting near-uniform, uninformative distributions. Inspired by the ME-MAX principle from self-supervised vision, SpidR 2.0 regularizes the teacher code distributions by jointly minimizing conditional entropy (sharpening per-frame assignments) and maximizing marginal entropy (encouraging broad codebook utilization across frames):

$$\mathcal{L}_{\mathsf{reg}} = \frac{1}{|\mathcal{K}|}\sum_{l\in\mathcal{K}}\Bigl[\mu\,\mathbb{E}_{t}\bigl[H_{c}(\mathbf{p}_{l,t})\bigr]-\lambda\,H_{c}\bigl(\mathbb{E}_{t}[\mathbf{p}_{l,t}]\bigr)\Bigr]$$

Crucially, this loss is applied only to the teacher branch, so its gradients constrain the shared unit space without directly distorting the encoder backbone. The conditional weight is fixed at $\mu=0.1$, whereas the marginal weight starts at $\lambda=0.1$ for the first 20k steps to establish codebook coverage and then drops to $0.001$ to lower bitrate and lengthen unit durations. Combined with head normalization, SpidR 2.0 sustains high representation quality across layers 5–12 and reduces the cross-seed ABX standard deviation (across 8 seeds) by roughly 10x relative to SpidR.

**3. Cross-Stream Deduplication & Shared Backbone: Preserving cross-layer alignment without sequence blowup**

Extracting 50 Hz frame-level units from six selected layers $\mathcal{J}=\{5,6,\dots,10\}$ presents a sequence-alignment dilemma: deduplicating each stream independently breaks cross-stream synchronization, whereas keeping raw frames leaves long, redundant sequences. GSLM2 resolves this with cross-stream deduplication: a frame is dropped only if every selected stream matches its previous frame, retaining the exact union of change points across streams (achieving a 1.36x compression ratio for 6 streams).

Each stream maps its discrete units through a dedicated embedding table into the SLM hidden dimension, and the six embeddings at each retained step are averaged before entering a shared OPT-style decoder-only Transformer (scaled from 90M to 6.5B parameters). Averaging keeps the temporal sequence length fixed while allowing the shared backbone to fuse shallow phonetic/lexical transitions with deeper semantic boundaries.

**4. Dual Output Heads & Transition Self-Distillation: Balancing clean transition modeling with coherent multi-stream generation**

A side effect of cross-stream deduplication is that whenever one stream changes and another stays constant, the unchanged stream exhibits consecutive repeated units; naive multi-stream cross-entropy spends excessive capacity predicting unit persistence rather than linguistic transitions. GSLM2 addresses this by pairing two output heads atop the shared temporal Transformer: per-stream linear heads that predict each stream's next unit independently from multi-stream history, and a 6-layer depth-Transformer generative head (~6M parameters across all backbone scales) that autoregressively predicts the units within each tuple in ascending layer-wise bitrate order $(10,5,6,9,8,7)$—inducing a coarse-to-fine schedule for generation (paired with within-tuple temperature annealing to curb sampling noise accumulation).

To transfer clean transition dynamics into the noisier multi-stream context, training samples one stream per utterance, applies independent single-stream deduplication, and runs it through the same shared backbone and stream-specific head to obtain a repetition-free reference distribution. At the aligned positions in the multi-stream sequence where that stream actually changes, a KL-divergence self-distillation loss aligns the multi-stream head to the detached single-stream prediction:

$$\mathcal{L}_{\mathsf{distill}} = \mathbb{E}_{l\sim\mathrm{Unif}(\mathcal{J})}\!\left[\frac{1}{\bar{U}_{l}}\sum_{u=1}^{\bar{U}_{l}}\mathrm{KL}\Bigl(\mathrm{sg}\bigl(p_{l}^{\mathsf{ss}}(\cdot\mid\bar{q}_{l,1},\ldots,\bar{q}_{l,u-1})\bigr)\,\|\,p_{l}^{\mathsf{ms}}\bigl(\cdot\mid\mathbf{q}_{1},\ldots,\mathbf{q}_{a_{l,u}-1}\bigr)\Bigr)\right]$$

For paired-stimulus linguistic scoring, GSLM2 averages log-probabilities from the stream-specific heads strictly over unit-change positions per stream (matching single-stream deduplicated scoring), while speech continuation uses the depth-Transformer generative head followed by a multi-stream Conformer duration predictor and HiFi-GAN vocoder.

### Loss & Training
SpidR 2.0 is pretrained on 960h LibriSpeech for 400k steps (16 H200 GPUs, 63-minute global batch, AdamW, peak LR $2\times10^{-4}$, freezing the convolutional front-end and teacher after 200k steps) under $\mathcal{L}_{\mathsf{enc}} = \mathcal{L}_{\mathsf{ssl}} + \mathcal{L}_{\mathsf{reg}}$.

The multi-stream SLM combines single-stream cross-entropy $\mathcal{L}_{\mathsf{single}}$, transition-level self-distillation $\mathcal{L}_{\mathsf{distill}}$, and multi-stream generative cross-entropy $\mathcal{L}_{\mathsf{gen}}$:

$$\mathcal{L}_{\mathsf{slm}} = (1-\alpha)\bigl[(1-\beta)\mathcal{L}_{\mathsf{single}} + \beta\mathcal{L}_{\mathsf{distill}}\bigr] + \alpha\mathcal{L}_{\mathsf{gen}}$$

Both $\alpha$ and $\beta$ are set to $0.1$. SLMs are trained on Libri-Light (600h/90M, 6Kh/300M, 60Kh/1.2B) and internet conversational English speech (up to 6Mh/6.5B), with matched-scale Text LM toplines trained on aligned or ASR transcripts using 4,096-token BPE vocabularies.

## Key Experimental Results

### Main Results
Accuracy (%; chance = 50%) across three Libri-Light data/parameter scales on ZeroSpeech'21 (sWuggy, sBLIMP), StoryCloze (tSC, sSC), and LongTail-Swap (WS, IS, AS):

| Scale (Data / Params) | Model | sWuggy | sBLIMP | tSC | sSC | LT-WS | LT-IS | LT-AS |
|---|---|---|---|---|---|---|---|---|
| 600h / 90M | Text LM (topline) | 73.4 | 61.7 | 75.4 | 53.4 | 73.5 | 80.6 | 62.2 |
| 600h / 90M | SpidR SLM | 67.4 | 54.2 | 65.4 | 52.4 | 54.3 | 57.9 | 54.2 |
| 600h / 90M | SpidR 2.0 SLM | 69.2 | 57.7 | 68.1 | 52.7 | 58.0 | 63.5 | 55.0 |
| 600h / 90M | **GSLM2 (Ours)** | **71.5** | **59.8** | **74.1** | 52.0 | **62.4** | **68.2** | **59.1** |
| 6Kh / 300M | Text LM (topline) | 79.5 | 66.8 | 84.8 | 52.2 | 80.1 | 90.9 | 79.1 |
| 6Kh / 300M | SpidR SLM | 71.1 | 59.3 | 71.4 | 50.7 | 62.0 | 63.0 | 58.5 |
| 6Kh / 300M | SpidR 2.0 SLM | 73.9 | 65.1 | 74.7 | 52.2 | 67.5 | 69.0 | 64.9 |
| 6Kh / 300M | **GSLM2 (Ours)** | **76.3** | **67.2** | **78.9** | **52.5** | **75.6** | **75.5** | **69.8** |
| 60Kh / 1.2B | Text LM (topline) | 83.8 | 71.5 | 89.2 | 54.6 | 87.3 | 94.2 | 85.4 |
| 60Kh / 1.2B | SpidR SLM | 73.9 | 62.4 | 75.1 | 52.8 | 66.4 | 65.5 | 60.7 |
| 60Kh / 1.2B | SpidR 2.0 SLM | 76.7 | 69.6 | 81.0 | 56.2 | 74.8 | 72.5 | 66.6 |
| 60Kh / 1.2B | **GSLM2 (Ours)** | **79.3** | **71.8** | **84.5** | **57.6** | **79.5** | **78.5** | **69.9** |

Against prior SLMs, speech-only GSLM2 at 1.2B/60Kh already outperforms the 7B/7Mh speech-only Moshi on all four metrics (sWuggy 79.3 vs. 74.8, sBLIMP 71.8 vs. 59.9, tSC 84.5 vs. 80.9, sSC 57.6 vs. 56.9). Scaled to 6.5B/6Mh conversational speech, GSLM2 reaches **80.7 sWuggy / 72.9 sBLIMP / 90.5 tSC / 63.2 sSC**, surpassing even text-initialized and speech-text systems such as Moshi (72.6 / 58.8 / 83.0 / 60.8), SpiRit-LM (69.0 / 58.3 / 82.9 / 61.0), and Align-SLM (77.9 / 62.3 / 86.8 / 61.1). On prompted speech continuation (60Kh/1.2B, calibrated temperature), GSLM2 lowers ASR-PPL from 259.4 (SpidR SLM) to **189.1** (approaching Text LM's 172.7) and achieves an LLM-judge score of **3.05**, beating both SpidR 2.0 SLM (2.89) and Text LM (2.87).

### Ablation Study
Ablations of GSLM2 objectives and layer-diversity controls (Libri-Light 6Kh / 300M), alongside cumulative SpidR 2.0 encoder ablations (mean ± std across 8 seeds):

| Config (GSLM2 6Kh / 300M) | sWuggy | sBLIMP | tSC | Note |
|---|---|---|---|---|
| Full GSLM2 (A0, layers 5–10) | 76.3 | 67.2 | 78.9 | Full dual-head + self-distillation + 6 layers |
| w/o self-distillation ($\mathcal{L}_{\mathsf{distill}}\to\mathcal{L}_{\mathsf{ce}}$, A1) | 68.5 | 57.3 | 70.1 | Drops by 7.8 / 9.9 / 8.8 pts |
| w/o single-stream loss ($\beta=0$, A2) | 67.9 | 55.8 | 65.4 | Further -4.7 pts on tSC |
| Halve context length & batch size (A3) | 75.7 | 66.8 | 78.3 | 10% fewer FLOPs, only 0.4–0.6 pt drop |
| Single-stream SpidR 2.0 SLM (layer 7, A4) | 73.9 | 65.1 | 74.7 | Matching GSLM2 FLOPs (A5) does not help (73.3/64.5/75.1) |
| 6-stream repeated layer-7 control | 73.7 | 65.3 | 74.4 | Multi-head ensembling alone fails to match |
| 6-stream sampled layer-7 control | 69.9 | 61.0 | 68.4 | Stochastic tokenization at matched dedup hurts |

| Encoder Cumulative Ablation (8 seeds) | Best-Layer ABX (↓) | Best-Layer MAP (↑) | Downstream SLM Avg. (↑) | Note |
|---|---|---|---|---|
| SpidR (reproduced) | 5.16 ± 1.37 | 58.3 ± 2.5 | 63.9 ± 0.6 | High deep-layer variance (layer-10 ABX 10.90) |
| + shared prediction heads | 4.82 ± 0.57 | 61.3 ± 3.4 | 58.3 ± 0.7 | Unregularized discrete codes collapse |
| + entropy regularization (Eq. 3) | 4.12 ± 0.34 | 68.0 ± 1.6 | 66.7 ± 0.9 | Beats SpidR with lower bitrate & variance |
| + head normalizations & unit-sphere weights | 3.58 ± 0.31 | 72.3 ± 0.3 | 69.1 ± 0.7 | 5x lower MAP variance, strong overall jump |
| + lower LR $2\times10^{-4}$ (SpidR 2.0) | **2.88 ± 0.12** | 69.2 ± 0.3 | **70.1 ± 0.7** | Compact codebook, best ABX & SLM accuracy |

### Key Findings
- **Encoder upgrade and multi-stream modeling improve scaling differently**: Fitting power laws $\mathrm{error}=a N^{-\gamma}$ on conversational speech (600h to 6Mh) raises the average exponent $\gamma$ from 0.040 (SpidR SLM) to 0.055 (SpidR 2.0 SLM) and 0.060 (GSLM2), versus 0.073 for Text LM. Upgrading to SpidR 2.0 accounts for +0.016 of the slope gain (compounding with scale), while multi-stream modeling delivers a nearly constant multiplicative error reduction (+0.005 slope), together cutting the data needed to match Text LM from ~4 orders of magnitude to ~2.
- **Transition-level self-distillation is essential**: Replacing $\mathcal{L}_{\mathsf{distill}}$ with hard-label cross-entropy at the same change positions (A1) collapses performance by 7.8–9.9 points, falling below the single-stream baseline; soft single-stream targets are crucial to prevent multi-stream repetition context from diluting transition learning.
- **Gains stem from genuine cross-layer complementarity**: Neither repeating layer 7 across six streams (73.7 / 65.3 / 74.4) nor sampling six stochastic streams from layer 7 (69.9 / 61.0 / 68.4) matches layers 5–10 (76.3 / 67.2 / 78.9). Layer probing confirms shallow layers excel on sWuggy/sBLIMP while deeper layers excel on tSC, and SpidR 2.0's 128 learned codes at layer 7 outperform 960h-fitted k-means on discrete ABX (5.56 vs. 6.75) and all three SLM metrics.
- **Cross-lingual consistency with sensitivity to acoustic noise**: On 6Kh VoxPopuli in English, French, and German, GSLM2 consistently beats SpidR 2.0 SLM and SpidR SLM; however, noisier acoustic conditions in English VoxPopuli widen the gap to Text LM on sWuggy and sBLIMP while leaving the tSC gap largely unchanged.

## Highlights & Insights
- **Adapting vision self-supervised tokenization to speech**: Combining shared unit-sphere prediction heads with teacher-only ME-MAX entropy regularization eliminates post-hoc k-means and transforms single-peak speech encoders into stable multi-layer tokenizers with 10x lower cross-seed ABX variance.
- **Repurposing multi-stream modeling from acoustic reconstruction to semantic abstraction**: Whereas AudioLM and Moshi dedicate extra streams to residual acoustic codecs, GSLM2 demonstrates that parallel streams drawn from different encoder depths directly boost linguistic competence across scales.
- **Transferable transition-level self-distillation**: Any multi-rate or multi-view discrete sequence task where union-of-changes deduplication creates local stream repetitions (e.g., multimodal sensors or hierarchical video/action tokens) can adopt single-stream soft-target KL distillation at aligned change points.

## Limitations & Future Work
- **No explicit prosody or speaker modeling**: GSLM2 targets linguistic and phonetic content and does not preserve prosody, emotion, or speaker identity, which remain necessary for expressive speech resynthesis and full-duplex dialogue.
- **Higher compute footprint**: At 1.2B/60Kh, GSLM2 requires ~3.1x the training FLOPs ($2.39\times10^{21}$ vs. $7.72\times10^{20}$) and ~2.6x the inference FLOPs per audio second of single-stream SpidR 2.0 SLM; sparse stream routing or adaptive frame skipping could reduce overhead.
- **Persistent gap on rare words and fine morphosyntax**: On LongTail-Swap (especially InflectionSwap and AgreementSwap), GSLM2 still trails Text LM by over 15 points at 60Kh/1.2B, and evaluation relies on synthetic minimal pairs and ASR-mediated generation metrics that can conflate LM errors with TTS/vocoder/ASR artifacts.

## Related Work & Insights
- **vs SpidR / DinoSR**: Prior methods maintain EMA online codebooks on the teacher branch that peak at a single layer with high deep-layer seed variance; SpidR 2.0 replaces them with shared differentiable unit-sphere heads and teacher-only ME-MAX regularization, yielding stable multi-layer discrete units without post-hoc k-means.
- **vs Moshi / AudioLM**: Both adopt temporal + depth Transformer factorizations, but apply them to semantic-plus-residual-acoustic codec hierarchies; GSLM2 applies this factorization to parallel semantic abstraction levels from encoder depth and adds transition self-distillation, enabling a 1.2B/60Kh speech-only model to outperform 7B/7Mh speech-only Moshi on linguistic benchmarks.
- **vs SyllableLM / ZeroSyl / LST**: Coarser single-stream tokenizers shorten sequences to aid semantics but risk losing fine phonetic and lexical contrasts; GSLM2 preserves complementary granularities in parallel streams with cross-stream deduplication, advancing tSC without sacrificing sWuggy or sBLIMP.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the single-layer single-stream bottleneck in textless SLMs and resolves it cohesively with SpidR 2.0's differentiable multi-layer tokenization and transition-level self-distillation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Scales rigorously from 90M/600h to 6.5B/6Mh across read, conversational, and multilingual speech with 8-seed variance analysis, power-law fits, and strong layer-diversity controls.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp main exposition backed by remarkably thorough appendices covering ablations, compute costs, calibration, and statistical significance.
- Value: ⭐⭐⭐⭐⭐ Open-sources code and checkpoints while narrowing the speech-to-text LM data-efficiency gap by roughly two orders of magnitude, setting a strong foundation for speech-native models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] AudioFM: Towards General Purpose Audio Representation Learning](audiofm_towards_general_purpose_audio_representation_learning.md)
- [\[ICML 2025\] NTPP: Generative Speech Language Modeling for Dual-Channel Spoken Dialogue via Next-Token-Pair Prediction](../../ICML2025/audio_speech/ntpp_generative_speech_language_modeling_for_dual-channel_spoken_dialogue_via_ne.md)
- [\[ACL 2026\] Privacy-preserving Prosody Representation Learning](../../ACL2026/audio_speech/privacy-preserving_prosody_representation_learning.md)
- [\[CVPR 2026\] SAVE: Speech-Aware Video Representation Learning for Video-Text Retrieval](../../CVPR2026/audio_speech/save_speech-aware_video_representation_learning_for_video-text_retrieval.md)
- [\[ICLR 2026\] TASTE: Text-Aligned Speech Tokenization and Embedding for Spoken Language Modeling](../../ICLR2026/audio_speech/taste_text-aligned_speech_tokenization_and_embedding_for_spoken_language_modelin.md)

</div>

<!-- RELATED:END -->
