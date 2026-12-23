---
title: >-
  [Paper Note] Lost in Translation, Found in Embeddings: Sign Language Translation and Alignment
description: >-
  [NeurIPS 2026][Human Understanding][Sign Language Translation] A unified sign language understanding model coupling lightweight pose-lip visual backbones and a Sliding Perceiver mapping network to jointly optimize translation and alignment under Flan-T5.
tags:
  - NeurIPS 2026
  - Human Understanding
  - Sign Language Translation
  - Sign-Subtitle Alignment
  - Sliding Perceiver
date: 2026-10-26
content_hash: b4392c5ab33950f9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment/) for clean math rendering, diagrams, and cross-venue search.

# Lost in Translation, Found in Embeddings: Sign Language Translation and Alignment

**Conference**: NeurIPS 2026  
**arXiv**: [2512.08040](https://arxiv.org/abs/2512.08040)  
**Code**: [https://www.robots.ox.ac.uk/~vgg/research/litfie/](https://www.robots.ox.ac.uk/~vgg/research/litfie/)  
**Area**: Human Understanding  
**Keywords**: Sign Language Translation, Sign-Subtitle Alignment, Pose and Lip Backbones, Sliding Perceiver, Cross-Lingual Generalisation  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment/](https://en.papernotes.org/NeurIPS2026/human_understanding/lost_in_translation_found_in_embeddings_sign_language_translation_and_alignment/)  

## TL;DR
This paper introduces a unified sign language understanding model that integrates a lightweight decoupled pose-lip visual backbone, a Sliding Perceiver mapping network aggregating local lexical visual context, and a multi-task training curriculum with soft-decoding alignment, achieving state-of-the-art performance on both sign language translation (SLT) and sign-subtitle alignment (SSA) across BOBSL and How2Sign.

## Background & Motivation
Sign languages are fully fledged natural languages governed by distinct grammatical and morphological systems. Semantic transmission relies not merely on manual gestures—such as hand configurations, spatial trajectories, and orientations—but critically on non-manual signals including facial expressions, mouthings, and upper-body postures. Comprehensive sign language understanding hinges on two fundamentally complementary tasks: sign language translation (SLT), which decodes continuous signing video into spoken-language sentences to bridge Deaf communities and non-signers; and sign-subtitle alignment (SSA), which grounds subtitles into precise temporal video intervals. Robust temporal alignment is indispensable for constructing large-scale parallel multi-modal corpora, training assistive educational technologies, and enabling fine-grained sign retrieval.

However, scaling SLT and SSA models to open-domain applications has encountered three stubborn bottlenecks. First, training representative visual backbones typically requires isolated signs or pseudo-gloss annotations. Popular benchmarks like Phoenix14T, How2Sign, and BOBSL feature only dozens of unique signers. Heavy RGB video encoders such as I3D and Video Swin Transformer severely overfit background appearance and lighting while imposing immense memory footprints that prevent end-to-end joint training with large language models (LLMs); conversely, sparse 3D skeletons fail to capture fine-grained mouthing patterns. Second, conventional mapping layers employ naïve frame-wise MLPs or linear projections, failing to bundle multi-frame gestures into discrete lexical tokens and exacerbating the granularity mismatch with LLM input spaces. Finally, manual subtitle alignment is labor-intensive, while existing approaches isolate SLT and SSA into separate silos rather than exploiting cross-task synergies.

This work addresses these challenges by devising an efficient, privacy-preserving dual-stream backbone that directly interfaces with an instruction-tuned LLM for end-to-end multi-task learning. **Core idea: combine a lightweight MediaPipe pose graph convolutional network and a pretrained grayscale lip encoder with a Sliding Perceiver mapping network to aggregate continuous signing into lexical latent representations, jointly optimizing SLT text generation and SSA timestamp soft-decoding alignment within Flan-T5 via prompt conditioning.**

## Method

### Overall Architecture
Given a 20-second continuous signing video (500 frames at 25 fps), the overall execution pipeline consists of three sequential phases:
1. **Lightweight Dual-Stream Visual Backbone**: Simultaneously extracts 3D full-body keypoints and cropped grayscale lip image sequences. The pose branch processes facial, body, and hand joints through articulator-specific adaptive graph convolutional networks (AGCN) with Squeeze-and-Excitation (SE) blocks, followed by Conformer temporal modeling. The lip branch feeds mouth patches through a frozen Auto-AVSR network followed by a trainable Conformer.
2. **Sliding Perceiver Mapping Network**: Concatenates pose and lip features, projects them to the LLM embedding dimension, and uses a sliding temporal window with learnable latent queries to compress local frame features via cross-attention into a compact sequence of word-level latents $L'$.
3. **Prompt-Conditioned Multi-Task LLM**: Inserts latent sequence $L'$ into task-specific prompt templates at the `<SignHere>` marker. The model utilizes Flan-T5-XL adapted with DoRA. In SLT mode, it auto-regressively generates target spoken-language text; in SSA mode, it predicts start and end frame indices, supervised by an expected-value soft-decoding loss to ensure numeric proximity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Continuous Signing Video<br/>20s 500 frames"] --> B["Dual-Stream Visual Backbone<br/>MediaPipe 3D Pose + Grayscale Lip"]
    B --> C["Cross-Modal Feature Fusion<br/>Concatenate fp and fl"]
    C --> D["Sliding Perceiver Mapping<br/>Sliding Cross-Attention Latent Compression"]
    D --> E["Prompt-Conditioned LLM<br/>Flan-T5-XL + DoRA Adapters"]
    E -->|SLT Prompt Mode| F["Spoken Language Translation<br/>Auto-regressive Text Generation"]
    E -->|SSA Prompt Mode| G["Sign-Subtitle Alignment<br/>Soft-Decoding Timestamp Regression"]
```

### Key Designs

**1. Dual-stream decoupled pose and lip backbone: balancing privacy, efficiency, and non-manual fidelity**
Full-frame RGB video models consume excessive GPU memory on long sequences and easily overfit to studio backgrounds and signer identities. Conversely, pure 3D skeleton keypoints lack phonetic mouthings, leading to high ambiguity among homophenous or visually similar manual signs. To resolve this trade-off, the authors build a dual-stream modular architecture. The pose stream extracts 203 MediaPipe 3D landmarks (128 face, 33 body, 21 per hand) normalized by shoulder width. Landmarks are partitioned into four articulators (face, body, left hand, right hand), with left and right hands sharing an encoder after x-axis reflection. Each articulator is modeled by a 4-layer AGCN with SE channel attention, progressively scaling channel dimensions to $C=384$. Rather than collapsing joint features via average pooling, the model flattens the frame feature matrix to $F \times (J_m \times C)$ and projects it linearly to $F \times C$, preserving fine-grained multi-joint coordination. The concatenated articulator features pass through a 4-layer Conformer and attentive pooling to produce pose embedding $f_p$. The lip stream feeds grayscale lip clips into a frozen Auto-AVSR network to exploit pre-trained audio-visual phonetic priors, followed by a trainable 4-layer Conformer producing lip embedding $f_l$. Crucially, for 500-frame video training, feeding all frames through the initial AGCN and applying sliding windows only in the Conformer reduces GPU memory from 29.6 GB to 5.6 GB per batch, making end-to-end training with LLMs computationally practical.

**2. Sliding Perceiver mapping network: preserving local temporal causality and word-level compositionality**
Standard Perceiver Resamplers apply global cross-attention over an entire sequence, destroying the temporal ordering and short duration bounds inherent to sign language gestures. In natural signing, sequences of adjacent frames aggregate into individual lexical units (glosses). The Sliding Perceiver resolves this by projecting concatenated multimodal features $X = [f_p; f_l]$ to the LLM dimension $D=2048$, injecting learnable global positional encodings to produce $X'$. It then slides a temporal window (size 8, stride 2) across the sequence. Inside each local window, learnable latent vectors $L$ act as queries while local visual tokens provide keys and values across 2 cross-attention and feed-forward layers. This operation compresses 250 dense temporal frames into 122 compact latent tokens $L'$. This localized inductive bias maintains gesture chronology while bridging the representational density gap between continuous visual frames and discrete text tokens.

**3. Unified prompt multi-tasking with continuous timestamp soft-decoding**
A single unified LLM handles both SLT and SSA via instruction prompting. For SLT, prompts specify the segment boundary `{start}` and `{end}` along with the target ISO language code `{lang}`, eliciting translated text. For SSA, the prompt supplies candidate text `{sentence}` (with optional prior audio timestamps), tasking the LLM to output a 6-digit string representing start and end frame indices. Standard cross-entropy classification on digits treats minor deviations (e.g., predicting 149 instead of 150) with the same penalty as severe errors (predicting 550). The authors introduce a soft-decoding mechanism: each digit position is constrained to tokens 0–9, yielding a 10-way softmax distribution $\mathbf{p}_d \in \mathbb{R}^{10}$. The continuous numeric expectation is computed as:
$$\tilde{y}_d = \sum_{k=0}^{9} k \cdot \mathbf{p}_d(k)$$
An $L_1$ regression loss is then calculated between the expected values $\tilde{y}_{i,d}$ and ground-truth digit targets $y_{i,d}$. At test time, to resolve overlapping prediction intervals between consecutive subtitles, predicted spans are smoothed using a plateau-decay function with central preservation parameter $\beta=0.2$ and cosine roll-offs, allowing dynamic time warping (DTW) to compute globally optimal non-overlapping boundaries.

### A Worked Example
Consider a 20-second broadcast segment containing the target sentence "how to visually identify prescription drugs" evaluated under SSA:
1. The 20-second clip is sampled at 25 fps (500 frames). MediaPipe extracts 203 3D coordinates per frame, and the signer's mouth region is cropped to grayscale patches.
2. The pose network runs 4-articulator AGCNs, flattens joint features, and concatenates them with lip Auto-AVSR features before passing through Conformer blocks to yield 250 feature steps.
3. The Sliding Perceiver processes features with a window of 8 and stride of 2, producing 122 latent tokens $L'$.
4. The system constructs the SSA prompt: `Given sign language video <SignHere>, find timestamps for sentence: "how to visually identify prescription drugs".` Latents $L'$ are injected at `<SignHere>`.
5. Flan-T5-XL auto-regressively predicts 6 digit tokens (e.g., start frame 062, end frame 145). In training, soft-decoding evaluates the expected values against target indices via $L_1$ loss. During inference, predicted intervals are mapped onto smooth plateau-cosine probability profiles ($\beta=0.2$) and resolved via DTW, generating clean non-overlapping boundaries `[062, 145]` (2.48s to 5.80s).

### Loss & Training
The training protocol is structured across three stages:
1. **Isolated Sign Language Recognition (ISLR) Pretraining**: Pose and lip backbones are pretrained on BOBSL-SIGN (8K pseudo-glosses, 3.5M samples) for 20 epochs. The pose stream optimizes cross-entropy $\mathcal{L}_{\text{CE}}(\hat{y}_p, y)$, a 4-articulator auxiliary Conformer loss $\mathcal{L}_{aux}$, and a visual-text contrastive loss $\mathcal{L}_{contra}$ against frozen LLM word embeddings (batch size $B$, temperature $\tau=0.1$), with random masking of up to two articulators. The lip stream optimizes classification and contrastive losses:
$$\mathcal{L}_{pose} = \mathcal{L}_{\text{CE}}(\hat{y}_p, y) + \mathcal{L}_{aux} + \mathcal{L}_{contra}, \quad \mathcal{L}_{lip} = \mathcal{L}_{\text{CE}}(\hat{y}_l, y) + \mathcal{L}_{contra}$$
2. **Large-Scale Multi-Task Pretraining**: Conducted over 2,700 hours of ASL and BSL from YouTube-SL-25 and BOBSL via curriculum learning (100K iterations per phase): Stage 1 freezes visual backbones and trains the Sliding Perceiver and DoRA adapters ($r=32, \alpha=64$) on SLT; Stage 2 trains the full model end-to-end on SLT; Stage 3 introduces multi-task training mixing SLT (80%) and SSA (20%) samples.
3. **Downstream Target Finetuning**: Finetuning preserves the 8:2 multi-task mix on target datasets. The SSA loss combines categorical cross-entropy with soft-decoding $L_1$ regression ($\lambda = 0.01$):
$$\mathcal{L}_{\text{SSA}} = \mathcal{L}_{\text{CE}} + \lambda \sum_{d=1}^{6} |\tilde{y}_{i,d} - y_{i,d}|$$

## Key Experimental Results

### Main Results
The primary SLT benchmark results on the BOBSL-SENT (BSL) and How2Sign (ASL) test sets demonstrate that the proposed model establishes new state-of-the-art translation accuracy without requiring external subtitle history or auxiliary prompt annotations.

| Dataset | Model | Pretraining | BLEU-4 ↑ | BLEURT ↑ | ROUGE-L ↑ | CIDEr ↑ |
|---------|-------|-------------|----------|----------|-----------|---------|
| BOBSL-SENT (BSL) | LiTFiC (Vid) [41] | None | 2.6 | 37.8 | 15.6 | 37.5 |
| BOBSL-SENT (BSL) | LiTFiC (Full) [41] | None | 3.3 | 40.3 | 16.9 | 41.9 |
| BOBSL-SENT (BSL) | Ours (SLT, w/o PT) | None | 6.0 | 46.4 | 23.1 | 73.4 |
| BOBSL-SENT (BSL) | Ours (Multitask) | 2.7K hrs | **6.8** | **47.0** | **23.7** | **77.0** |
| How2Sign (ASL) | LiTFiC [41] | None | 12.7 | 45.3 | 32.5 | 100.8 |
| How2Sign (ASL) | Uni-Sign [49] | 1.9K hrs | 14.9 | 49.4 | 36.0 | - |
| How2Sign (ASL) | SSLT [92] | 6.6K hrs | 21.1 | 55.7 | - | - |
| How2Sign (ASL) | Ours (w/o PT) | None | 17.5 | 49.5 | 38.4 | 147.5 |
| How2Sign (ASL) | Ours (Full) | 2.7K hrs | **24.6** | **58.7** | **48.1** | **219.0** |

For sign-subtitle alignment (SSA) on the BOBSL-SENT test set, our model delivers superior boundary precision and class-balanced recall compared to dedicated alignment frameworks:

| Model | Objective | Frame Acc ↑ | CB-Acc ↑ | F1@0.10 ↑ | F1@0.25 ↑ | F1@0.50 ↑ |
|------|-----------|-------------|----------|-----------|-----------|-----------|
| SAT [10] | SSA | 71.0 | 57.3 | 71.0 | 74.2 | 53.4 |
| SAT+ [39] | SSA | **77.2** | 65.0 | 81.4 | 75.0 | 63.8 |
| Ours (SSA) | SSA only | 75.7 | 66.9 | 83.7 | 79.7 | 67.0 |
| Ours (Multitask) | SLT + SSA | 77.1 | **67.5** | **84.4** | **80.3** | **68.9** |

### Ablation Study
A systematic component-level ablation on the BOBSL-Sent validation set demonstrates the cumulative performance gains from each design choice (starting from a LiTFiC baseline with LLaMA-8B, frozen Swin, and MLP):

| Config / Step | Backbone Update | Mapping Net | Decoding | BLEU-4 | BLEURT | ROUGE-L | CIDEr |
|---------------|-----------------|-------------|----------|--------|--------|---------|-------|
| (1) Baseline (LLaMA-8B + LoRA r=4 + SAT) | Frozen Swin | MLP | Greedy | 3.4 | 41.0 | 18.6 | 48.9 |
| (2) Swap to FLAN-T5-XL (3B) | Frozen Swin | MLP | Greedy | 3.7 | 42.0 | 19.2 | 51.0 |
| (4) Upgrade to DoRA (r=32, α=64) | Frozen Swin | MLP | Greedy | 4.6 | 43.0 | 20.8 | 56.8 |
| (5) Switch alignment supervision to SAT+ | Frozen Swin | MLP | Greedy | 4.8 | 43.3 | 21.0 | 58.0 |
| (7) Adopt proposed Pose+Lip backbone (20s) | Frozen Ours | MLP | Greedy | 5.7 | 45.4 | 23.2 | 70.9 |
| (8) Adopt Sliding Perceiver | Frozen Ours | Sliding Perceiver | Greedy | 6.6 | 47.6 | 25.6 | 82.5 |
| (9) End-to-end backbone joint finetuning | **Trained** Ours | Sliding Perceiver | Greedy | 7.4 | 48.6 | 26.6 | 90.2 |
| (10) Enable Beam Search (beam size 5) | **Trained** Ours | Sliding Perceiver | Beam (5) | **7.9** | **49.4** | **27.4** | **95.2** |

Evaluating mapping networks in isolation (with frozen backbones) demonstrates that the Sliding Perceiver (BLEU-4: 6.6) outperforms MLP (5.7), 1D Convolution with pooling (5.9), and Token Shuffle (6.3).

### Key Findings
- **End-to-end optimization drives major translation gains**: Enabling end-to-end backpropagation through the visual backbone boosts BLEU-4 from 6.6 to 7.4 (+0.8), showing that spoken-language gradients effectively refine visual sign representations.
- **Sliding Perceiver captures lexical compositionality**: Local cross-attention improves BLEU-4 by +0.9 and CIDEr by +11.6 over standard MLPs, underscoring the importance of preserving chronological boundaries rather than applying global pooling.
- **Multitask learning rectifies noisy alignment labels**: Multitask training achieves an F1@0.50 of 68.9 on SSA, surpassing both single-task SSA (67.0) and the SAT+ pseudo-ground truth (63.8), proving that semantic translation signals actively denoise subtitle boundaries.
- **Strong zero-shot cross-lingual transferability**: Under strict zero-shot evaluation on How2Sign (ASL) and FLEURS-ASL, the model achieves BLEURT scores of 51.3 and 59.5, outperforming supervised models trained on thousands of hours of out-of-domain data.

## Highlights & Insights
- **Orthogonal pose-lip synergy**: Integrating 203 3D keypoints with a grayscale lip stream removes visual noise and preserves signer privacy while recovering vital non-manual mouthings. Running at just 1.05 GFLOPs (under half of Video Swin), it breaks the computational barrier for end-to-end LLM sign translation.
- **Sliding Perceiver for video-language grounding**: Rather than using monolithic frame stacking or unconstrained global Perceiver pooling, sliding-window latent cross-attention offers an elegant, principled inductive bias for mapping temporal video gestures to linguistic tokens.
- **Soft decoding for continuous timestamp regression**: Transforming discrete digit distributions into differentiable continuous expectations via softmax expectation bridges categorical language generation with continuous temporal boundary regression.

## Limitations & Future Work
- **Fixed temporal window constraint**: The model operates strictly over 20-second clips. When subtitle durations or audio-to-signing delays exceed 20 seconds, the alignment supervision breaks down, limiting long-discourse comprehension.
- **Susceptibility to non-gestural visual context**: Because the backbone filters out scene background, the model occasionally misidentifies objects that require visual scene cues (e.g., confusing background "jellyfish" with "sharks").
- **Future directions**: Integrating streaming memory into the Sliding Perceiver alongside dynamic chunking could support real-time, arbitrary-length two-way sign communication.

## Related Work & Insights
- **vs LiTFiC [41]**: LiTFiC freezes heavy Video Swin backbones and relies on auxiliary textual inputs (prior subtitles, glosses, background captions). Our model takes only video input yet more than doubles its BLEU-4 on BOBSL (6.8 vs 3.3).
- **vs Video-Swin-ISLR [64]**: Video Swin requires over 96 GB of VRAM for dense 500-frame extraction, preventing joint tuning. Our dual-stream backbone cuts memory to 5.6 GB, halves GFLOPs, and improves Top-1 accuracy from 75.2% to 78.4%.
- **vs SAT / SAT+ [10, 39]**: Whereas previous frameworks treat SSA as heuristic frame-level classification, this work pioneers unified multi-task modeling with an LLM, boosting F1@0.50 beyond the SAT+ pseudo-labels.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant combination of privacy-preserving dual-stream backbones, Sliding Perceiver mapping, and soft-decoding multi-task alignment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across ISLR, SLT, and SSA spanning BSL and ASL, with extensive zero-shot and component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear pedagogical flow, rigorous formulations, and transparent empirical analyses.
- Value: ⭐⭐⭐⭐⭐ A landmark step toward scalable, end-to-end sign language translation and automated parallel corpus curation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Lost in Translation, Found in Context: Sign Language Translation with Contextual Cues](../../CVPR2025/human_understanding/lost_in_translation_found_in_context_sign_language_translation_with_contextual_c.md)
- [\[ECCV 2026\] Video-Text Alignment Model for Sign Language Translation](https://en.papernotes.org/ECCV2026/human_understanding/video-text_alignment_model_for_sign_language_translation/)
- [\[NeurIPS 2026\] ReSCUE: Re-translation with Sentence Commitment for Unsegmented Long-Form Simultaneous Sign Language Translation](https://en.papernotes.org/NeurIPS2026/human_understanding/rescue_re-translation_with_sentence_commitment_for_unsegmented_long-form_simulta/)
- [\[ECCV 2026\] Q-BridgeNet: A Quantization Network for Cross-Lingual Sign Language Translation](https://en.papernotes.org/ECCV2026/human_understanding/q-bridgenet_a_quantization_network_for_cross-lingual_sign_language_translation/)
- [\[ECCV 2026\] Event Stream-based Sign Language Translation: A High-Definition Benchmark Dataset and A Novel Baseline](https://en.papernotes.org/ECCV2026/human_understanding/event_stream-based_sign_language_translation_a_high-definition_benchmark_dataset/)

</div>

<!-- RELATED:END -->
