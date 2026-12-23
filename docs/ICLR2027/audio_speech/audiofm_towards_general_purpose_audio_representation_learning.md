---
title: >-
  [Paper Note] AudioFM: Towards General Purpose Audio Representation Learning
description: >-
  [ICLR 2027][Audio & Speech][Audio Self-Supervised Learning] AudioFM combines complementary-view recording-level contrast with cross-recording masked latent discrimination and mask-aware temporal neighborhood supervision, achieving SOTA across general, bioacoustic, medical, emotion, and event detection tasks.
tags:
  - ICLR 2027
  - Audio & Speech
  - Audio Self-Supervised Learning
  - Audio Foundation Models
  - Sound Event Detection
date: 2026-12-19
content_hash: 15f15879299b74b5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/) for clean math rendering, diagrams, and cross-venue search.

# AudioFM: Towards General Purpose Audio Representation Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.34183](https://arxiv.org/abs/2610.34183)  
**OpenReview**: [https://openreview.net/forum?id=7RpZD4ii4y](https://openreview.net/forum?id=7RpZD4ii4y)  
**Area**: Audio & Speech  
**Keywords**: Audio Self-Supervised Learning, Audio Foundation Models, Masked Latent Discrimination, Cross-Domain Transfer, Sound Event Detection  
**Web**: [https://en.papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/](https://en.papernotes.org/ICLR2027/audio_speech/audiofm_towards_general_purpose_audio_representation_learning/)  

## TL;DR
AudioFM pairs recording-level contrast across complementary time- and frequency-masked views with cross-recording, same-coordinate masked latent discrimination (MLD) and mask-aware temporal neighborhood supervision, achieving state-of-the-art performance across general audio, bioacoustics, medical acoustics, speech emotion, and frame-level sound event detection despite pretraining on ~13% fewer AudioSet clips.

## Background & Motivation
Audio encodes far more than spoken language, capturing ambient scenes, animal vocalizations, and human physiological states. Training dedicated supervised models for each acoustic application is costly and requires domain expertise, motivating audio self-supervised learning (SSL) to extract general-purpose representations from unlabeled recordings. Yet real-world recordings blend sustained backgrounds, overlapping sources, and brief transient events: scene recognition relies on holistic context, whereas distinguishing animal species, heart murmurs, or sleep apnea subtypes hinges on subtle local time-frequency cues. Recording-level contrastive methods such as AudioMosaic align global semantics across views but offer no explicit supervision for local patches, while earlier local contrastive methods (e.g., SSAST, MAE-AST, SPIRAL) sample negatives from other positions within the same recording, mistakenly pushing apart acoustically similar background or repeated events solely because they occur at different coordinates.

At the same time, how genuinely general existing audio SSL encoders are remains under-characterized. Prior studies evaluate fragmented subsets of domains and lean heavily on full fine-tuning numbers, which conflate pretrained representation quality with downstream training recipes such as augmentation and optimization schedules. A unified frozen-encoder benchmark spanning both general and specialized acoustic domains—paired with empirical scaling evidence across model size and data volume—is still missing.

AudioFM addresses both representation granularity and negative construction directly: it retains complementary-view global contrast while supervising masked patches against full-view momentum-teacher targets using cross-recording negatives at the exact same grid coordinate, supplemented by shortcut-free temporal neighborhood targets. **Core idea: jointly optimize recording-level complementary-view contrast with cross-recording same-coordinate masked latent discrimination (MLD) and mask-aware temporal neighborhood supervision so a single ViT encoder captures both global acoustic consistency and fine-grained local discriminability.**

## Method

### Overall Architecture
AudioFM uses a shared student encoder and an EMA full-view teacher encoder trained jointly under global and local objectives. Each recording in a batch undergoes two independent waveform augmentations and is converted into $128 \times 1024$ log-Mel spectrograms tokenized into non-overlapping $16 \times 16$ patches on a $T \times F$ grid, followed by complementary time-only and frequency-only structured masking. The shared ViT-Base student encodes only visible patches (plus a class token) and splits into two parallel branches: a global branch for recording-level contrast across the two masked views, and a local branch where a lightweight 2D Transformer predictor reconstructs masked patch embeddings and discriminates their corresponding full-view EMA teacher targets against candidates from other recordings. After pretraining, the predictor, projection heads, and teacher are discarded, and only the student encoder is transferred downstream.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Audio<br/>Dual Waveform Aug + Log-Mel Patchify"] --> B["Complementary Structured Masking<br/>View 1: 60% Time Mask / View 2: 40% Freq Mask"]
    A --> T["EMA Teacher Encoder (stop-grad)<br/>Full Unmasked Spectrograms"]
    B --> S["Shared ViT-Base Student Encoder<br/>Visible Patches + CLS"]
    S --> G["Complementary Time-Frequency Masking & Global View Contrast<br/>Global Projector + Symmetric NT-Xent"]
    S --> L1["Cross-Recording Same-Coordinate Masked Latent Discrimination (MLD)<br/>Restore Grid → 2D Predictor → Cross-Recording InfoNCE"]
    T --> L1
    L1 --> L2["Mask-Aware Temporal Neighborhood Supervision<br/>Keep Only Masked Temporal Neighbors + Renormalize"]
    G --> J["Joint Loss Updates Student<br/>EMA Updates Teacher"]
    L2 --> J
    J --> O["Downstream Transfer: Student Encoder Only"]
```

### Key Designs

**1. Complementary Time-Frequency Masking & Global View Contrast: learning holistic recording-level alignment robust to partial observability**

To capture whole-recording semantics without labels, AudioFM builds complementary views from two independently augmented spectrograms: view 1 masks 60% of temporal slices across all frequency bands, while view 2 masks 40% of frequency bands across all time steps. Pooled student outputs pass through a shared global projection head with $\ell_2$ normalization to yield 128-dimensional recording embeddings.

Global supervision uses a symmetric NT-Xent loss (temperature $\tau_g = 0.1$) where the two complementary masked views of the same recording form the positive pair and both views of all other recordings in the batch serve as negatives. Because one view loses large stretches of time while the other loses entire frequency bands, the encoder is forced to infer shared recording-level content from orthogonal cues.

**2. Cross-Recording Same-Coordinate Masked Latent Discrimination (MLD): local patch supervision without intra-recording false negatives**

Global contrast alone leaves individual time-frequency patches unsupervised, whereas drawing local negatives from other positions within the same clip (as in SSAST or SPIRAL) penalizes similarity across sustained backgrounds or recurring sound events. AudioFM resolves this with masked latent discrimination (MLD). In the local branch, the class token is removed, visible patch embeddings are placed back at their $T \times F$ coordinates, and masked slots are filled with a shared learnable mask token. A shared 4-layer Pre-LN 2D Transformer predictor (bottleneck dimension $D_{\mathrm{pred}} = 384$, 6 heads, axis-separated 2D sinusoidal positional encodings, and a view-specific masking-branch embedding) performs full time-frequency self-attention, followed by a two-layer MLP with LayerNorm ($768 \to 512 \to 128$) and $\ell_2$ normalization to output masked-patch predictions $\mathbf{p}_{i,t,f}^{v}$.

An EMA teacher encoder and local projection head (momentum annealed from 0.990 to 0.9995, gradients stopped) encode the full unmasked spectrogram of each view to produce normalized targets $\mathbf{q}_{i,t,f}^{v}$. For every masked anchor $(t,f)$, same-position cross-recording contrast is computed as:

$$\ell_{i}^{v}(\mathbf{p}_{i,t,f}^{v};(t,f)) = -\log \frac{\exp\!\left((\mathbf{p}_{i,t,f}^{v})^{\top}\mathbf{q}_{i,t,f}^{v}/\tau_{p}\right)}{\sum_{j=1}^{B}\exp\!\left((\mathbf{p}_{i,t,f}^{v})^{\top}\mathbf{q}_{j,t,f}^{v}/\tau_{p}\right)}$$

with local temperature $\tau_p = 0.2$. Crucially, the denominator aggregates negatives strictly from *other recordings* $j \neq i$ at the *same* grid coordinate $(t,f)$, never from other positions within the same recording. Because unrelated recordings share no semantic alignment at a given coordinate, this provides clean discriminative pressure without distorting intra-recording acoustic coherence.

**3. Mask-Aware Temporal Neighborhood Supervision: encouraging local temporal consistency without feature-copying shortcuts**

Acoustic events typically span multiple consecutive temporal patches (160 ms per patch step here), so supervising only the center coordinate neglects local temporal continuity. AudioFM extends MLD along the time axis with frequency fixed over a radius-$K$ window $\mathcal{T} = \{-K, \dots, 0, \dots, K\}$, assigning the primary weight to the center target and smaller nonnegative prior weights to neighbors (default $K=1$, $\pm 160\text{ ms}$, with prior weights $(0.1, 0.8, 0.1)$).

However, if a neighboring offset $(t+\delta, f)$ is visible in the student view, the 2D predictor can trivially copy its observed representation instead of inferring the masked anchor from context. AudioFM prevents this shortcut via **mask-aware neighbor selection**: an offset contributes to the loss only if it lies within grid bounds and is *also masked* in the student view, defining the valid offset set $\mathcal{V}_{i,t,f}^{v} = \{\delta \in \mathcal{T} : (t+\delta, f) \in \mathcal{M}_{i}^{v}\}$. Under frequency masking, all in-bounds temporal neighbors remain masked and valid; under temporal masking, visible neighbors are automatically excluded. Remaining prior weights are renormalized to sum to one ($\tilde{w}_{i,t,f,\delta}^{v}$, e.g., $8/9$ and $1/9$ when only one side neighbor is valid) to aggregate the cross-recording offset losses:

$$\ell_{i,t,f}^{v} = \sum_{\delta \in \mathcal{V}_{i,t,f}^{v}} \tilde{w}_{i,t,f,\delta}^{v}\,\ell_{i}^{v}(\mathbf{p}_{i,t,f}^{v};(t+\delta,f))$$

This couples temporal smoothness directly to the masking pattern, sharpening frame-level localization without leaking visible features.

### Loss & Training
The student encoder, 2D predictor, and both projection heads are jointly optimized with:

$$\mathcal{L} = \mathcal{L}_{\mathrm{global}} + \lambda_{\mathrm{local}}\mathcal{L}_{\mathrm{MLD}}$$

using $\lambda_{\mathrm{local}} = 1.0$, where $\mathcal{L}_{\mathrm{MLD}}$ averages anchor losses over all masked patches within each view and then averages the two views equally. Pretraining uses an unlabeled AudioSet subset of ~1.68M valid clips (~4,665 hours, ~13% smaller than the 1.91M–2.0M clips used by prior baselines due to YouTube attrition), resampled to 16 kHz mono with 10.24-second windows. Both student and teacher use ViT-Base/16 (94M pretraining parameters, 86M downstream encoder parameters), trained for 125,000 steps with batch size 6,144 on a Cloud TPU v4-128 slice (64 chips) using AdamW (weight decay 0.05, peak LR $6\times 10^{-4}$, 2,500 warm-up steps, half-cycle cosine decay to $10^{-6}$, gradient clipping 1.0).

## Key Experimental Results

### Main Results

**1. Supervised Fine-Tuning on Standard Audio & Speech Benchmarks (Table 2)**

AS-20K, AS-2M, and FSD50K report mAP (%); ESC-50 and Speech Commands V1/V2 (SPC-1/2) report accuracy (%). AS-2M baseline entries show published / re-evaluated mAP on the retained evaluation subset.

| Model | PT Data | AS-20K | AS-2M (Pub / Re-eval) | FSD50K | ESC-50 | SPC-2 | SPC-1 |
|-------|---------|--------|----------------------|--------|--------|-------|-------|
| BEATs_iter3 | AS (~2M) | 38.0 | 48.0 / 46.7 | 57.6 | 95.6 | 98.3 | 97.7 |
| AudioMAE | AS (~2M) | 35.5 | 47.3 / 46.5 | 57.3 | 94.1 | 98.3 | 96.9 |
| EAT | AS (~2M) | 40.5 | 48.6 / 48.8 | 67.5 | 95.9 | 98.3 | - |
| SSLAM | AS (~2M) | 39.3 | 50.2 / 50.0 | 66.6 | 96.2 | 98.1 | 98.8 |
| BAT | AS (~2M) | 40.3 | 48.9 / - | 68.0 | 96.0 | 98.2 | 98.8 |
| AudioMosaic | AS (~2M) | 41.8 | 50.2 / 49.2 | 70.5 | 97.5 | 98.4 | 99.0 |
| **AudioFM (Ours)** | **AS\* (1.68M)** | **42.3** | **50.2** | **71.4** | **98.2** | **98.5** | **99.1** |

**2. Frozen-Encoder Linear Probing Across 4 Acoustic Domains & 12 Tasks (Table 3, 3-seed mean, %)**

Under Strict Bare Probing (raw features without normalization), AudioFM achieves the best or joint-best score on 10 of 12 tasks. Key comparisons against representative baselines:

| Domain | Dataset | Metric | AudioMAE (Bare/LN) | BAT (Bare/LN) | AudioMosaic (Bare/LN) | AudioFM (Bare/LN) |
|--------|---------|--------|-------------------|---------------|----------------------|-------------------|
| General | AudioSet-20K | mAP | 13.9 / 11.9 | 18.1 / 28.5 | 28.7 / 33.4 | **31.2 / 35.0** |
| General | FSD50K | mAP | 32.7 / 33.8 | 53.9 / 53.3 | 53.7 / 55.4 | **55.3 / 58.6** |
| General | ESC-50 | Acc | 77.5 / 77.0 | 92.7 / 92.4 | 93.2 / 93.8 | **94.5 / 94.7** |
| Bioacoustics | BEANS-Watkins | Acc | 81.9 / 70.7 | 57.1 / 82.2 | 88.9 / **89.3** | **89.1** / 85.9 |
| Bioacoustics | BEANS-Dogs | Acc | 86.1 / 74.6 | 59.5 / 82.5 | **88.7** / 85.1 | 85.9 / 83.5 |
| Bioacoustics | BirdSet-HSN | mAP | 12.4 / 9.6 | 5.0 / 9.4 | **13.1** / 11.8 | 11.7 / **11.9** |
| Medical | PSG-Audio (Binary) | Bal. Acc | 71.8 / 69.7 | 75.1 / 77.5 | 77.2 / 75.6 | **79.1 / 78.1** |
| Medical | PSG-Audio (Subtype) | Macro-F1 | 30.4 / 26.4 | 26.7 / 35.5 | 34.7 / 31.4 | **37.9 / 33.1** |
| Medical | CirCor Murmur | Macro-F1 | 68.0 / 68.1 | 52.2 / 65.8 | 66.7 / 62.0 | **72.7 / 68.9** |
| Speech Emotion | CREMA-D | Macro-F1 | 64.6 / 56.7 | 52.1 / **69.8** | 68.2 / 63.6 | **68.7** / 64.9 |
| Speech Emotion | RAVDESS | Macro-F1 | 57.5 / 47.0 | 40.5 / **62.2** | 53.5 / 53.8 | **58.9** / 56.8 |
| Speech Emotion | TESS | Macro-F1 | 99.0 / 91.2 | 84.1 / 99.1 | **99.8 / 99.5** | **99.8 / 99.5** |

In addition, AudioFM outperforms all baselines across frame mAP, PSDS1, and PSDS2 on **AudioSet Strong** frozen-encoder sound event detection, achieves **79.9% mAP** (rank 1) on zero-shot **RealDESED** cross-dataset tagging, and ranks first on 3 of 4 (and second on 1 of 4) cross-corpus and cross-speaker zero-shot emotion transfer tasks.

### Ablation Study
Figures 4 and 6 evaluate the local objective, masking sensitivity, and scaling behavior on AS-20K and AudioSet Strong (reported graphically in the paper without full numeric tables):

| Ablation Axis | Compared Configs | Key Outcome |
|---------------|-----------------|-------------|
| Local loss weight $\lambda_{\mathrm{local}}$ | $0$ (global-only) vs positive weights (best $1.0$) | Every positive weight improves AS-20K frozen probing over global-only training, peaking at $\lambda_{\mathrm{local}} = 1.0$ |
| Temporal radius $K$ | $K=0$ (center-only) vs $K=1$ (default) vs $K=2$ | $K=1$ ($\pm 160\text{ ms}$, weights $0.1/0.8/0.1$) outperforms $K=0$ on both AS-20K probing and AS-Strong frame mAP / PSDS1 / PSDS2; widening to $K=2$ degrades performance by spreading weight to distant offsets |
| Masking ratios $(r_t, r_f)$ | Varying $r_t$ or $r_f$ around $(0.60, 0.40)$ | Increasing $r_t$ above $0.60$ preserves performance while lowering it hurts; deviating $r_f$ either way from $0.40$ drops performance, especially at higher ratios |
| Model & data scaling | ViT-Small / Base / Large; 1%–100% pretraining data | Monotonic AS-20K fine-tuning gains across encoder capacities and two orders of magnitude of pretraining data |

### Key Findings
- **Superior raw linear separability**: Under Strict Bare Probing (no downstream LayerNorm), regression-based models such as EAT and SSLAM nearly collapse on AS-20K (0.9–1.1% mAP), whereas AudioFM reaches 31.2% mAP directly and beats the strongest baseline on PSG-Audio Subtype (+3.2 Macro-F1) and CirCor Murmur (+4.7 Macro-F1), showing that discriminative local supervision yields better-conditioned feature geometry.
- **Strong transfer to medical acoustics**: Even though pretrained solely on general AudioSet clips, AudioFM produces visibly cleaner separation of the four sleep apnea subtypes in t-SNE projections than AudioMosaic. For 4 kHz CirCor phonocardiograms, feeding native samples directly into the 16 kHz frontend ($4\times$ rate shift) maps the 20–600 Hz cardiac band into 80–2,400 Hz where pretrained Mel filterbanks have high resolution—a practical domain-adaptation trick.
- **Domain-specific trade-offs in bioacoustics**: AudioFM trails global-only AudioMosaic slightly on BEANS-Dogs individual identification and BirdSet-HSN bare probing, suggesting that fine-grained voiceprint or brief high-frequency avian tasks may benefit from tuning the global-local trade-off.

## Highlights & Insights
- **Cross-recording same-coordinate negatives fix a core flaw in local audio contrast**: Sampling negatives from other positions inside the same recording conflicts with sustained backgrounds and repeated acoustic events; contrasting against other recordings at the exact same $(t,f)$ coordinate eliminates intra-recording false negatives while preserving high discriminative pressure.
- **Mask-aware neighbor filtering cleanly blocks predictor shortcuts**: Automatically retaining all in-bounds temporal neighbors under frequency masking while excluding visible neighbors under temporal masking (and renormalizing weights) is an elegant, generalizable mechanism that transfers naturally to 2D spatiotemporal masked SSL in video, physiological biosignals (EEG/ECG), and radar spectrograms.
- **Rigorous, standardized cross-domain evaluation**: Pairing 6 standard fine-tuning benchmarks with 12 unified frozen-encoder probing tasks across 4 acoustic domains, frame-level SED, zero-shot transfer, and scaling curves establishes a much cleaner picture of audio foundation-model generality than fine-tuning tables alone.

## Limitations & Future Work
- **Single-corpus, single-channel pretraining scope**: As the authors note, pretraining and scaling analyses are limited to mono AudioSet clips and a narrow set of ViT capacities; scaling to larger, more diverse multi-domain corpora and multichannel audio preserving spatial cues remains open.
- **Limited stress testing under severe channel/device shifts**: While cross-corpus and cross-speaker transfer are evaluated, robustness to heavy channel distortion, compression artifacts, or controlled microphone/stethoscope shifts is still underexplored.
- **High batch-size dependency and graphical-only ablations**: Pretraining relies on a 6,144 batch size across 64 TPU v4 chips—which directly supplies the cross-recording negative pool—and key ablations (Figures 4 and 6) lack exact numerical tables; exploring memory banks or queue-based negatives for smaller-batch regimes is a practical next step.

## Related Work & Insights
- **vs AudioMosaic (Huang et al., 2026)**: AudioMosaic performs recording-level contrast between complementary time- and frequency-masked views without local supervision; AudioFM adds cross-recording MLD and mask-aware temporal neighborhood supervision, outperforming AudioMosaic on FSD50K (+0.9 mAP), re-evaluated AS-2M (+1.0 mAP), medical probing, and frame-level SED using ~13% fewer training clips.
- **vs EAT / SSLAM (Chen et al., 2024; Alex et al., 2025)**: Both combine global and local objectives, but rely on continuous latent regression (MSE) locally; AudioFM shows that regression targets produce poorly scaled raw features under bare linear probing (~1% AS-20K mAP without LayerNorm), whereas contrastive MLD yields immediately separable off-the-shelf representations.
- **vs SSAST / SPIRAL / ConMIM**: Prior masked contrastive methods draw negatives from other positions within the same recording or image, risking false negatives across acoustically similar regions; AudioFM draws negatives strictly across recordings at the same coordinate and adds mask-aware temporal neighborhood supervision tailored to continuous audio events.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean, well-motivated synthesis of complementary-view global contrast, cross-recording same-coordinate MLD, and mask-aware temporal neighborhood supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning 12 frozen-encoder tasks across 4 acoustic domains, 6 fine-tuning benchmarks, frame-level SED, zero-shot transfer, and scaling curves.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure, concrete motivation, and thorough appendix protocols; only exact numerical tables for the ablation plots are missing.
- Value: ⭐⭐⭐⭐⭐ Strong, scalable pretraining recipe for general-purpose audio foundation models with compelling transfer to clinical/medical acoustics and temporal event detection.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] GSLM2: Multi-Stream Speech Representation Learning and Generative Spoken Language Modeling](gslm2_multi-stream_speech_representation_learning_and_generative_spoken_language.md)
- [\[CVPR 2026\] Unlocking Strong Supervision: A Data-Centric Study of General-Purpose Audio Pre-Training Methods](../../CVPR2026/audio_speech/unlocking_strong_supervision_a_data-centric_study_of_general-purpose_audio_pre-t.md)
- [\[ACL 2026\] Privacy-preserving Prosody Representation Learning](../../ACL2026/audio_speech/privacy-preserving_prosody_representation_learning.md)
- [\[CVPR 2026\] SAVE: Speech-Aware Video Representation Learning for Video-Text Retrieval](../../CVPR2026/audio_speech/save_speech-aware_video_representation_learning_for_video-text_retrieval.md)
- [\[ICLR 2026\] Physics-Informed Audio-Geometry-Grid Representation Learning for Universal Sound Source Localization](../../ICLR2026/audio_speech/physics-informed_audio-geometry-grid_representation_learning_for_universal_sound.md)

</div>

<!-- RELATED:END -->
