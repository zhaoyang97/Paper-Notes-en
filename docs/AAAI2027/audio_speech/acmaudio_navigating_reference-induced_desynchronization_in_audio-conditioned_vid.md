---
title: >-
  [Paper Note] ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation
description: >-
  [AAAI2027][Audio & Speech][Video-to-Audio] ACMAudio redistributes conditioning tokens to transfer acoustic character from a reference while preserving audiovisual synchronization.
tags:
  - AAAI2027
  - Audio & Speech
  - Video-to-Audio
  - Reference Audio
  - Audiovisual Synchronization
content_hash: b6f9e1c02860f694
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/audio_speech/acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/audio_speech/acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid/) for clean math rendering, diagrams, and cross-venue search.

# ACMAudio: Navigating Reference-Induced Desynchronization in Audio-Conditioned Video-to-Audio Generation

**Conference**: AAAI2027 (acceptance reported by the authors)  
**arXiv**: [2612.10648](https://arxiv.org/abs/2612.10648)  
**Code**: [https://github.com/inseong00/ACMAudio](https://github.com/inseong00/ACMAudio)  
**Area**: Audio & Speech  
**Keywords**: video-to-audio, reference audio, audiovisual synchronization, Foley, flow matching  
**Web**: [https://en.papernotes.org/AAAI2027/audio_speech/acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid/](https://en.papernotes.org/AAAI2027/audio_speech/acmaudio_navigating_reference-induced_desynchronization_in_audio-conditioned_vid/)  

## TL;DR

ACMAudio uses cross-modally aligned encoders and query tokens that do not follow the reference timeline to generate Foley sound, achieving the lowest desynchronization scores on two benchmarks when a reference is provided, without eliminating the synchronization cost of adding one.

## Background & Motivation

Video-to-audio generation must recognize what happens on screen and produce the sound at the right moment. MMAudio separates semantic video features from fine-grained synchronization features, then generates audio from noise. Foley production adds another requirement: a sound designer might want the movements of a flute player to sound like a trumpet. Text can name the instrument, but a recording conveys its timbre more directly. The timing of the notes in that recording, however, usually has nothing to do with the video.

Existing methods use reference recordings in different ways. AC-Foley injects pooled audio reconstruction latents outside joint attention. ControlFoley uses a global timbre condition and a single CLAP reference token, while its other conditions come from encoders not jointly pretrained with it. Sending more reference information into attention could strengthen timbre control, but it can also let the reference's timing override visual cues. The authors call the drop in audiovisual synchronization after adding a reference Reference-Induced Desynchronization (RID).

**Core Idea**: Encode video, reference audio, and text in an aligned representation space, then transfer part of the budget spent on text padding to learned queries that extract sound characteristics without passing the reference to the generator in its original temporal order.

## Method

### Overall Architecture

The model takes a video, a reference recording, and optional text; at inference, it generates only a 44.1 kHz audio waveform aligned to events in the video. Frozen PEAV encoders provide three conditions, with adaptive token resampling compressing text and reference audio while keeping video in frame order. Joint attention and dual-path modulation inject reference acoustics and visual timing into the latent velocity predictor; target audio is used only in training, while inference starts from Gaussian noise.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Video / Reference / Text"] --> P["Aligned condition encoding<br/>PEAV"]
    P -->|Text and reference sequences| R["Adaptive token resampling<br/>32 queries per stream"]
    P -->|Video sequence and global summaries| J["Joint attention and dual-path modulation<br/>MMDiT → DiT → velocity"]
    R --> J
    I -->|Video synchronization features| J
    N["Latents initialized from noise"] --> J
    J -->|Inference: integrate and decode| O["Generated audio waveform"]
    J -. Training: predicted velocity .-> L["Velocity regression loss"]
    T["Target audio latents and noise"] -. Training: target velocity .-> L
    T -. Training: interpolation replaces noise-only input .-> J
```

### Key Designs

**1. Aligned condition encoding: start with comparable representations across conditions**

PEAV is contrastively pretrained on paired data spanning video, audio, and captions. Its three frozen encoders each emit local tokens and a global `[CLS]` token. Video is sampled at 10 FPS instead of the original encoder's 30 FPS, yielding 80 frame tokens for 8 seconds; references are encoded at 25 Hz, yielding 200 tokens for 8 seconds. Local video and text features are 1024-dimensional, and local reference features are 1792-dimensional; all are linearly projected to width 896 before entering the generator. Alignment comes from pretraining, not merely from projecting vectors to a common width.

The authors test this design by swapping only the reference encoder for BEATs, or by keeping the reference pathway unchanged and swapping the video and text encoders for CLIP. Even in the latter case, L-CLAP drops, pointing to the interaction between the reference and the other streams. The swaps also change the features and the global pooling method, however, so they support the role of alignment without fully isolating it from other encoder differences.

**2. Adaptive token resampling: expand the reference stream without copying its timeline**

The Adaptive Token Resampler (ATR) takes its design from Q-Former. Each stream starts with learnable queries and refines them through two pre-norm blocks with query self-attention, cross-attention to the projected inputs, and an MLP. The updated queries, not frames sampled by interpolation along the timeline, go to joint attention. An 8-second reference and a shorter one can therefore produce the same number of tokens. This does not guarantee that all reference timing information is removed; it changes how output token order relates to input frame order.

The full model uses 32 queries each for text and reference audio. Training captions average only 11.27 valid tokens, with a 99th percentile of 29 and a maximum of 70, so a fixed 77-position text stream often spends most of its budget on padding. ACMAudio uses $80+32+32=144$ conditioning tokens across video, text, and reference audio, close to the baselines' 141–142 tokens. The freed positions go to both video and reference audio. Short captions motivate compression but do not make it lossless: in the AudioCaps text-only experiment, Table 11 reports L-CLAP / MS-CLAP of 34.67 / 41.70 versus MMAudio's 36.88 / 45.00.

**3. Joint attention and dual-path modulation: keep visual timing available to the audio latents**

Seven multimodal diffusion Transformer (MMDiT) blocks perform joint attention over the current audio latents, video, reference audio, and text. Audio latents and video have a time axis and use rotary positional encoding (RoPE) and ConvMLP; resampled reference and text tokens receive no additional RoPE and use plain MLPs. The condition sequences are then discarded. Fourteen unimodal DiT blocks update only the audio latents, and a one-dimensional convolution modulated by adaptive layer normalization (adaLN) predicts velocity. The main text describes the generation network as roughly 1.1B parameters, and Appendix Table 9 measures it at 1,174M; the full inference stack with frozen components is 3,904M, a different count.

Outside joint attention, the model sums the three projected `[CLS]` tokens, fuses them through an MLP, and adds a flow timestep embedding to form the global condition. This condition modulates the MMDiT condition streams through adaLN. A separate path extracts Synchformer features from the video at 25 FPS, upsamples them to the audio latent rate, and adds them to the global condition. The resulting frame-level condition modulates the latent stream through adaLN in both MMDiT and DiT. The reference can thus change the sound while fine-grained visual timing remains available after joint attention.

### A Worked Example

Appendix Figure 7 pairs a flute-playing video with a trumpet recording. In the model's 8-second setup, the video sequence provides 80 ordered positions; an 8-second reference yields 200 acoustic features resampled into 32 query tokens. The video pathway provides cues for when notes change, while the reference pathway provides the trumpet's harmonic character without requiring the same note changes in the same order. The authors use onsets from ground-truth audio to illustrate the result, not as inputs at inference. The example does not show that every timbre can be transferred this way.

### Loss & Training

Training uses conditional rectified flow matching. Let $x_1$ be the VAE latent of the target audio and $x_0\sim\mathcal{N}(0,I)$ be noise, so that the intermediate state is $x_t=(1-t)x_0+tx_1$. Given condition set $C$, the network regresses the velocity along that straight path:

$$
\mathcal{L}_{\mathrm{CFM}}=\mathbb{E}_{t,x_0,x_1}\bigl\|v_\theta(x_t,t,C)-(x_1-x_0)\bigr\|_2^2.
$$

Training uses about 180,000 video–audio–text triplets from VGGSound and about 1 million audio–text pairs from AudioCaps, Clotho, and WavCaps. Only the first 8 seconds of each 10-second crop enter the pool of targets and candidate references; the last 2 seconds are withheld. LAION-CLAP retrieves the closest segment from a different source in the training splits. Below a cosine similarity of 0.77, no reference is supplied; the appendix reports that 96.05% of targets retain a retrieved reference. This retrieval is for preparing training data, not for selecting a recording on the user's behalf at inference.

Training runs for 300k steps with a global batch size of 512 and logit-normal timestep sampling. In Appendix A.1, video and synchronization features are dropped together with probability 0.1, while reference audio and text are dropped independently, each with probability 0.1. Learned null embeddings represent dropped and missing conditions. At inference, the model uses joint classifier-free guidance (CFG) with a single scale of 4.5 and 25 steps, integrates from $t=0$ to $t=1$, and synthesizes the waveform with a frozen VAE decoder and BigVGAN. A missing modality is null in both the conditional and unconditional velocity predictions.

## Key Experimental Results

### Main Results

FoleyBench (about 5k samples) and VGGSound-test (about 15k) cover three conditions: Searched retrieves a similar recording from a different source using ground-truth target audio; GT Last-2s uses the non-overlapping final 2 seconds of the same recording; No reference supplies none. Models share samples within each condition, but filters differ across conditions. FoleyBench, the primary benchmark, is fully disjoint from the retrieval pool. Automatic evaluation supplies text, whereas the listening study does not. In Searched, AC-Foley receives only the first 2 seconds of the 8-second reference to match its training input; the other two models receive the full reference.

DeSync averages Synchformer's estimates of audiovisual misalignment over the first and last 4.8-second windows of each 8-second generation; lower is better. IB measures audiovisual semantic similarity with ImageBind. The PEAV score compares the audio and video `[CLS]` embeddings and is reported for context because the model also consumes PEAV features. L-CLAP and MS-CLAP use different encoders to compare generated and reference audio. The scores are multiplied by 100, unlike the retrieval threshold, and are not pure timbre measures.

| Dataset | Reference condition | Model | DeSync ↓ | IB ↑ | L-CLAP ↑ | MS-CLAP ↑ |
|---|---|---|---:|---:|---:|---:|
| FoleyBench | Searched | AC-Foley | 0.6152 | 22.93 | 65.59 | 68.01 |
| FoleyBench | Searched | ControlFoley | 0.5133 | 23.87 | 71.39 | 73.30 |
| FoleyBench | Searched | ACMAudio | 0.5095 | 29.64 | 73.90 | 70.97 |
| VGGSound-test | Searched | AC-Foley | 0.5748 | 29.02 | 74.94 | 73.85 |
| VGGSound-test | Searched | ControlFoley | 0.5159 | 28.85 | 77.20 | 78.53 |
| VGGSound-test | Searched | ACMAudio | 0.5133 | 33.44 | 80.94 | 76.16 |

Data are from Tables 1–3. With retrieved references, ACMAudio has the highest L-CLAP on both benchmarks but trails ControlFoley on MS-CLAP in both. Its DeSync leads are only 0.0038 and 0.0026, with no uncertainty intervals given in those tables. Under GT Last-2s, its DeSync scores of 0.4867 / 0.5132 are still the lowest among the compared models; without a reference, it trails ControlFoley on FoleyBench (0.4728 vs. 0.4030).

### Ablation Study

The results below are for Searched on FoleyBench (Table 5). $M$ is the number of reference tokens in joint attention; $M=0$ still retains the global reference condition and is not equivalent to withholding the recording. Linear resampling replaces ATR only in the reference stream.

| Config | Reference / video and text encoders | DeSync ↓ | IB ↑ | L-CLAP ↑ | MS-CLAP ↑ |
|---|---|---:|---:|---:|---:|
| $M=0$, global reference only | PEAV / PEAV | 0.4720 | 31.13 | 70.41 | 67.38 |
| $M=1$, ATR | PEAV / PEAV | 0.4906 | 30.75 | 73.21 | 70.34 |
| $M=8$, ATR | PEAV / PEAV | 0.4947 | 30.41 | 73.28 | 70.24 |
| $M=32$, ATR | BEATs / PEAV | 0.5004 | 30.03 | 72.75 | 69.52 |
| $M=32$, ATR | PEAV / CLIP | 0.5010 | 30.18 | 73.23 | 70.11 |
| $M=32$, linear resampling | PEAV / PEAV | 0.5194 | 30.44 | 71.97 | 68.59 |
| $M=32$, ATR (full model) | PEAV / PEAV | 0.5095 | 29.64 | 73.90 | 70.97 |

### Key Findings

- On FoleyBench with retrieved references, raising the reference token count from 0 to 32 lifts L-CLAP from 70.41 to 73.90 but worsens DeSync from 0.4720 to 0.5095. All-PEAV at $M=8$ beats both $M=32$ encoder swaps on those two axes. The full model favors reference adherence over synchronization among the tested configurations. MS-CLAP does not increase monotonically with the budget.
- At 32 reference tokens, ATR improves both L-CLAP and DeSync over linear resampling with retrieved references, but IB drops from 30.44 to 29.64. This two-axis improvement does not hold for every reference: with same-recording GT Last-2s, the linear variant has lower DeSync (0.4678 vs. 0.4867, Appendix G).
- Across the three conditions on FoleyBench, ACMAudio's DeSync range is 0.0367 versus 0.1237–0.1573 for the two reference-capable baselines (Figure 3). On the shared set of 2,448 samples, it remains 0.0153 versus 0.0949–0.1348 (Appendix F). A training-budget sweep provides another control: with no reference at inference, DeSync still rises from 0.4467 to 0.4728 as $M$ increases from 0 to 32 (Appendix Table 16).
- Twenty-one listeners scored 32 video–reference pairs (16 each within and across classes). ACMAudio's aggregate synchronization MOS is $3.62\pm0.09$, versus $3.26\pm0.09$ for AC-Foley and $3.15\pm0.10$ for ControlFoley (95% confidence interval half-widths). Its advantage in reference similarity is less clear: the aggregate interval overlaps ControlFoley's, and the within-class mean is lower than AC-Foley's.

## Highlights & Insights

- The key result is not that more tokens are better. The same recording contains acoustic features worth borrowing and timing that should not be copied; an equal-budget linear resampling control makes that distinction testable.
- Comparing the score ranges across conditions on the same samples tests stability beyond a single retrieved-reference result. Appendix H adds a counterexample: adding the representation alignment loss REPA on FoleyBench Searched raises IB from 29.64 to 31.55 but worsens DeSync from 0.5095 to 0.5184, so the authors leave it out of the main model.

## Limitations & Future Work

- RID persists. Even without a reference, training with a wide reference stream can hurt synchronization. The method does not handle every creative transfer: in Appendix Figure 8, the sustained timbre of a cat's meow conflicts with the short calls in an owl video, and the generation misses both the timbre and the onsets.
- Retrieval queries ground-truth audio and filters by similarity. That makes for a controlled evaluation but does not represent arbitrary user uploads. Fixed-10-FPS internal ablations support the reference-path explanation, though comparisons with external 8-FPS baselines do not strictly control frame rate.
- One direction is to explicitly separate timbre from the temporal envelope, letting video set event boundaries while reference audio controls acoustic properties. The test should include hard conflicts such as sustained-to-transient transfers rather than selecting samples solely by overall CLAP similarity.

## Related Work & Insights

- **vs MMAudio**: ACMAudio keeps flow matching and Synchformer frame-level guidance and adds a controllable reference stream to the audio generator. Gains with a reference do not imply gains in a reference-free workflow.
- **vs AC-Foley / ControlFoley**: AC-Foley injects pooled VAE latents, while ControlFoley combines a global timbre condition with a single CLAP token. ACMAudio uses aligned, multi-token conditions in joint attention, but synchronization and reference similarity still need to be evaluated separately.

## Rating

- Novelty: 4/5. The measurable account of reference-induced desynchronization is more distinctive than any one architectural component.
- Experimental Thoroughness: 4/5. Two benchmarks, common subsets, ablations, and listening tests are covered; arbitrary user references are not well represented.
- Writing Quality: 4/5. The two-axis comparisons are clear, and the paper reports a counterexample for the resampler.
- Value: 4/5. The results can guide reference-controlled Foley, but very dissimilar sounds still do not transfer reliably.
