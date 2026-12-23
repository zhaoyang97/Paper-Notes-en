---
title: >-
  [Paper Note] Native Audio-Visual Alignment for Generation
description: >-
  [NeurIPS 2026][Audio & Speech][Audio-Visual Generation] Proposes NAVA with Align-then-Fuse MMDiT and Timbre-in-Context Conditioning to achieve native audio-visual alignment and controllable generation.
tags:
  - Audio & Speech
  - Audio & Speech
  - Audio-Visual Generation
  - Multimodal Diffusion
  - Timbre Control
date: 2026-10-27
content_hash: 333ebdf3b5332892
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/native_audio-visual_alignment_for_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/native_audio-visual_alignment_for_generation/) for clean math rendering, diagrams, and cross-venue search.

# Native Audio-Visual Alignment for Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30073](https://arxiv.org/abs/2605.30073)  
**OpenReview**: [https://openreview.net/forum?id=teLwLWInBc](https://openreview.net/forum?id=teLwLWInBc)  
**Code**: [https://ernie-research.github.io/NAVA](https://ernie-research.github.io/NAVA)  
**Area**: Audio & Speech
**Keywords**: Joint Audio-Video Generation, Native Audio-Visual Alignment, MMDiT, Timbre-in-Context Conditioning, Classifier-Free Guidance  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/native_audio-visual_alignment_for_generation/](https://en.papernotes.org/NeurIPS2026/audio_speech/native_audio-visual_alignment_for_generation/)  

## TL;DR
Addressing the trade-offs of late-stage cross-modal alignment in dual-tower designs and semantic-synchronization entanglement in unified tri-modal models, NAVA proposes a native audio-visual alignment framework with an Align-then-Fuse MMDiT and Timbre-in-Context Conditioning, achieving state-of-the-art synchronization, visual quality, and multi-speaker timbre control with only 6.3B parameters.

## Background & Motivation
Joint audio-video generation aims to synthesize visually compelling and acoustically faithful content that maintains strict temporal synchronization and cross-modal semantic coherence. Compared with cascaded pipelines that generate video first and add Foley audio post-hoc or vice versa, joint generation couples the visual dynamics and acoustic patterns inside a shared denoising process, fundamentally mitigating unidirectional error accumulation. However, existing open-source paradigms are divided into two suboptimal architectures: dual-tower architectures such as Ovi, LTX, and MoVA that maintain separate audio and video generation streams connected only by late-stage cross-attention, and fully unified tri-modal architectures such as daVinci-MagiHuman that place textual context, audio tokens, and video tokens into a single shared attention space.

The dual-tower paradigm limits the co-evolution of visual motions and acoustic waveforms during the denoising trajectory, making fine-grained temporal alignment—such as lip-sync and transient impact sound timing—overly reliant on auxiliary interaction modules rather than internal representations. Conversely, while fully unified tri-modal modeling allows unrestricted interaction among all modalities, it tightly entangles high-level semantic conditioning with low-level temporal and physical synchronization within the same representation space. This entanglement creates representational interference between semantic concepts and acoustic-visual waveforms, hindering the model from forming a dedicated synchronization geometry. Furthermore, existing controllable generation approaches inject speaker timbre as global embeddings or via auxiliary controller branches, failing to support flexible multi-speaker assignments across distinct speech spans.

To resolve these tensions, this paper decouples internal audio-visual correspondence from external context conditioning: audio and video establish native correspondence in a dedicated interaction space, while textual context and reference timbre are applied as external conditions. **Core idea: build a native audio-visual alignment framework via an Align-then-Fuse MMDiT that transitions from modality-aware alignment to unified collaborative denoising, complemented by Timbre-in-Context Conditioning for segment-level speaker control.**

## Method

### Overall Architecture
NAVA formulates joint audio-video generation as context-conditioned native audio-visual alignment. Input video and audio are encoded into continuous latent tokens by Wan2.2-VAE and LTX2.3-VAE, respectively, while prompt text and reference timbre recordings form external condition tokens. The generative backbone consists of 30 MMDiT blocks structured into two progressive stages: the first 10 blocks are Hierarchical Alignment Layers (HAL) preserving modality-aware projections to reconcile heterogeneous latents, and the subsequent 20 blocks are Unified Fusion Layers (UFL) using shared projection parameters for compact collaborative denoising. Audio rotary positional embeddings (RoPE) are scaled by the video-to-audio token rate ratio to reconcile temporal discretization disparities. Textual context and reference timbre embeddings modulate the aligned multimodal features exclusively via cross-attention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input: Multimodal Latents<br/>(Video VAE + Audio VAE)"] --> B["Rate-Aware Temporal Rescaling<br/>RoPE Frequency Alignment"]
    B --> C["Hierarchical Alignment Layers (HAL, 1-10)<br/>Modality-Decoupled Projections + Joint Self-Attn"]
    D["Context Construction: Text Prompt<br/>+ Timbre-in-Context Conditioning (TICC)"] -->|External Cross-Attn Injection| C
    C --> E["Unified Fusion Layers (UFL, 11-30)<br/>Shared Projections + Compact Joint Denoising"]
    D -->|External Cross-Attn Modulation| E
    E --> F["Condition-Factorized CFG Guidance<br/>(Δtext, Δalign, Δtimbre)"]
    F --> G["Output: Synchronized Audio-Visual Content<br/>(High-Fidelity Video, Audio & Timbre)"]
```

### Key Designs

**1. Context-Decoupled Native Audio-Visual Alignment: Isolating Synchronization from Semantic Entanglement**

Targeting the late-stage detachment in dual towers and the semantic-physical entanglement in tri-modal spaces, this design re-architects the multimodal computational flow. Instead of projecting text context, audio tokens, and video tokens into a single self-attention block $[\tilde{h}_a, \tilde{h}_v, \tilde{c}] = \mathrm{SelfAttn}([h_a, h_v, c])$, NAVA decomposes interaction into native audio-visual self-attention followed by context cross-attention. Audio tokens $h_a$ and video tokens $h_v$ first interact in a dedicated synchronization space:
$$[h'_a, h'_v] = \mathrm{SelfAttn}([h_a, h_v])$$
Here, attention concentrates exclusively on modeling physical correlations, event correspondences, and acoustic-visual co-evolution without competition from high-level abstract textual tokens. Context tokens $c$ are subsequently injected via cross-attention $[\tilde{h}_a, \tilde{h}_v] = \mathrm{CrossAttn}([h'_a, h'_v], c)$. To reconcile the temporal token rate difference between video latents and audio spectrogram latents, the base frequency of rotary positional embeddings for audio is rescaled by $\theta_{\mathrm{rope}} = TR_v / TR_a$, mapping both modalities onto an aligned physical timeline.

**2. Align-then-Fuse MMDiT: Bridging Modality-Aware Alignment to Compact Shared Fusion**

Directly sharing network projections across audio and video from the initial layers severely hurts training stability because audio spectrogram features and video latents exhibit substantially different structural characteristics, statistics, and dimensional dynamics. Early parameter sharing prematurely suppresses modality-specific representations. NAVA implements a progressive Align-then-Fuse schedule: the initial 10 Hierarchical Alignment Layers (HAL) utilize modality-decoupled linear projections to preserve modality-specific manifolds while enabling joint self-attention to gradually bridge cross-modal discrepancies. Once representations are sufficiently aligned, the subsequent 20 Unified Fusion Layers (UFL) transition to modality-shared projections and Transformer blocks. This parameter sharing encourages compact high-level representations and collaborative denoising, eliminating stream redundancy while stabilizing cross-modal convergence.

**3. Timbre-in-Context Conditioning (TICC): Segment-Level Speaker Binding via Prompt Inlining**

Conventional controllable speech systems inject speaker timbre as global embeddings or through auxiliary network modules, which fails to handle multi-speaker dialogues where distinct utterances require distinct timbres. Timbre-in-Context Conditioning (TICC) represents reference speaker timbre cues directly as context tokens and binds them in-place within the prompt sequence. For a prompt $\mathcal{P}$ containing speech spans $\{\mathcal{S}_i\}_{i=1}^N$ and reference speech recordings $\mathcal{R}_i$, timbre embeddings $\mathbf{s}_i = E_{\mathrm{tim}}(\mathcal{R}_i)$ are extracted and formatted into the text prompt using boundary tokens:
$$\mathcal{S}_i \rightarrow [\langle\mathrm{S}\rangle,\, \mathbf{s}_i,\, \mathrm{Text}(\mathcal{S}_i),\, \langle\mathrm{E}\rangle]$$
The augmented context sequence $\mathbf{c} = \mathrm{Augment}(\mathcal{P}; \{(\mathcal{S}_i, \mathbf{s}_i)\}_{i=1}^N)$ is ingested through the standard cross-attention pathway. Exploiting the inherent positional structure of the prompt, the cross-attention mechanism naturally grounds specific voice attributes to their target speech spans without requiring auxiliary speaker branches or modifications to the diffusion backbone.

**4. Structured Dropout & Condition-Factorized Classifier-Free Guidance (CFG): Decoupled Inference Controls**

To provide fine-grained, independent steering knobs during inference for prompt fidelity, synchronization strictness, and timbre resemblance without retraining, NAVA introduces structured dropout during multi-task training. Specifically, random cross-modality attention masking (20% probability) breaks audio-visual cross-attention while preserving intra-modal processing, and random timbre context dropping (20% probability) replaces timbre tokens with null tokens. At inference step $t$ given noisy latent $z_t$, the model computes three orthogonal guidance vectors:
$$\Delta_{\mathrm{text}} = \mathbf{v}_\theta^{c, a, \tau}(z_t) - \mathbf{v}_\theta^{\varnothing, a, \tau}(z_t), \quad \Delta_{\mathrm{align}} = \mathbf{v}_\theta^{c, a, \tau}(z_t) - \mathbf{v}_\theta^{c, \varnothing, \tau}(z_t), \quad \Delta_{\mathrm{timbre}} = \mathbf{v}_\theta^{c, a, \tau}(z_t) - \mathbf{v}_\theta^{c, a, \varnothing}(z_t)$$
The final predicted velocity combines these terms linearly: $\hat{\mathbf{v}}_\theta(z_t) = \mathbf{v}_\theta^{c, a, \tau}(z_t) + s_{\mathrm{text}}\Delta_{\mathrm{text}} + s_{\mathrm{align}}\Delta_{\mathrm{align}} + s_{\mathrm{timbre}}\Delta_{\mathrm{timbre}}$. Users can selectively boost temporal sync or timbre preservation via $s_{\mathrm{align}}$ and $s_{\mathrm{timbre}}$ without distorting overall visual quality.

### Loss & Training
NAVA is trained under a progressive multi-task flow-matching scheme spanning T2AV, TI2AV, T2A, T2V, and TIA2AV tasks across 128 NVIDIA H100 GPUs using AdamW (learning rate $5 \times 10^{-5}$, effective batch size 512, 70K steps total). Stage 1 employs a 3:1 sampling ratio of audio-only to audio-visual data to warm up the acoustic pathway and preserve Wan2.2 visual priors. Stage 2 shifts the ratio to 1:2 on full audio-visual datasets to sharpen audio-visual synchronization and acoustic quality. Stage 3 conducts high-quality instruction tuning on curated multi-speaker dialogue and complex dynamic motion datasets.

## Key Experimental Results

### Main Results
On Verse-Bench, NAVA is evaluated against leading open-source dual-tower models (Ovi-1.1, MoVA, LTX-2.3) and unified tri-modal models (daVinci-MagiHuman). On Seed-TTS, timbre controllability is assessed against audio and audio-video baselines.

| Model | Params | Resolution | Sync-C ↑ | Sync-D ↓ | IB-Score ↑ | Video Quality ↑ | WER ↓ | PQ ↑ | FD ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Ovi 1.1 | 10B | 720p | 7.484 | 7.979 | 0.199 | 0.636 | 0.102 | 5.843 | 0.942 |
| MoVA | 18B (32B) | 720p | 7.289 | 7.808 | 0.269 | 0.603 | 0.126 | 7.233 | 0.922 |
| daVinci | 15B | 540p | 7.149 | 7.816 | 0.269 | 0.600 | 0.151 | 5.956 | 0.931 |
| LTX 2.3 | 19B | 512p | 7.248 | 7.690 | 0.337 | 0.576 | 0.106 | 6.946 | 0.829 |
| **NAVA (Ours)** | **6.3B** | **720p** | **7.791** | **7.566** | 0.313 | **0.659** | **0.099** | 6.861 | 0.833 |

On Seed-TTS (English subset) reference-timbre generation:
- Audio-video baseline DreamID-Omni achieves WER 31.76% and speaker similarity 35.7%.
- **NAVA** achieves WER **4.20%** and speaker similarity **66.7%**, surpassing dedicated audio-only speech models CosyVoice (60.9%) and Qwen2.5-Omni (63.2%).

### Ablation Study
Ablation of Align-then-Fuse MMDiT architecture variants on Verse-Bench:

| Config | Params | Sync-C ↑ | IB-Score (×100) ↑ | Video Quality (×100) ↑ | PQ ↑ | WER ↓ | Note |
|---|---|---|---|---|---|---|---|
| UFL-only (0 HAL + 30 UFL) | 5.0B | 7.643 | 33.22 | 67.53 | 5.296 | 0.182 | Early shared projection without alignment hurts synchronization |
| **Full NAVA (10 HAL + 20 UFL)** | **6.3B** | **7.684** | **34.34** | **67.67** | **5.377** | **0.177** | Optimal balance of modality alignment and compact fusion |
| HAL-only (30 HAL + 0 UFL) | 7.7B | 7.030 | 30.91 | 66.62 | 5.347 | 0.167 | Persistent separate projections cause redundancy and weaker fusion |

Ablation of condition-factorized CFG components:
- Adding Alignment CFG $\Delta_{\mathrm{align}}$ boosts Sync-C from 6.170 to 7.791, lowers Sync-D offset from 8.755 to 7.566, increases IB score from 0.355 to 0.402, and decreases WER from 0.126 to 0.099.
- Adding Timbre CFG $\Delta_{\mathrm{timbre}}$ increases speaker similarity (ASV) on Seed-TTS from 65.5 to 66.7 with minimal impact on intelligibility (WER 3.78% vs 4.20%).

### Key Findings
- **Progressive Align-then-Fuse maximizes synergy**: Premature parameter sharing (UFL-only) forces heterogeneous modalities into a shared parameter space too early, diminishing synchronization and semantic consistency. Conversely, purely decoupled projections (HAL-only) incur high parameter bloat (7.7B) and degrade high-level visual-audio fusion.
- **Superior parameter efficiency**: At 6.3B parameters, NAVA outperforms models up to 32B in size, securing the highest lip-sync confidence (Sync-C 7.791) and best visual fidelity (0.659).
- **Strong human preference in user study**: Under the GSB protocol on T2AV, NAVA achieves win rates of 62.5%, 65.0%, and 72.5% in audio-visual alignment over Ovi-1.1, LTX-2.3, and daVinci, respectively.

## Highlights & Insights
- **Decoupled synchronization and conditioning space**: Isolating low-level physical temporal synchronization from high-level semantic cross-attention eliminates mutual optimization interference in joint generation.
- **In-context timbre conditioning without extra branches**: Formulating speaker identity as inlined prompt context enables segment-level speaker binding for multi-speaker dialogues with zero extra architectural complexity.
- **Condition-factorized CFG as orthogonal inference controls**: Decoupling text, alignment, and timbre guidance vectors empowers users to tune lip-sync precision and timbre preservation independently at test time.

## Limitations & Future Work
- **Long-tail complex acoustic events**: Performance on highly compositional sound scenes, rare animal vocalizations, singing voices, and polyphonic musical instruments remains constrained, requiring richer datasets with fine-grained annotations.
- **Separated latent tokenizers**: The framework still relies on separate video VAE and audio VAE pipelines. Exploring unified native audio-visual tokenizers is a promising future trajectory.

## Related Work & Insights
- **vs Dual-Tower Architectures (Ovi / LTX / MoVA)**: Dual towers restrict cross-modal interaction to late stages, limiting joint feature co-evolution. NAVA enforces early joint self-attention across modalities, delivering superior synchronization.
- **vs Fully Unified Tri-Modal Architectures (daVinci-MagiHuman)**: daVinci mixes prompt text, audio, and video tokens into a single self-attention space, entangling semantic conditioning with physical alignment. NAVA keeps context conditioning external, achieving higher video quality and alignment accuracy with fewer parameters.
- **vs Controllable Speech Systems (DreamID-Omni)**: DreamID-Omni requires auxiliary identity branches and provides only global conditioning, whereas NAVA's TICC achieves arbitrary multi-speaker binding directly in prompt space, lowering WER from 31.76% to 4.20% and doubling speaker similarity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant decoupling of native audio-visual alignment from context conditioning, paired with intuitive Timbre-in-Context Conditioning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations on Verse-Bench, Seed-TTS, paired GSB user studies, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Method formulation is clean and self-consistent; architectural design and empirical results are well presented.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, high-performance 6.3B foundation architecture for open-source controllable joint audio-video synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Audio-Visual Flamingo: Open Audio-Visual Intelligence for Long and Complex Videos](audio-visual_flamingo_open_audio-visual_intelligence_for_long_and_complex_videos.md)
- [\[CVPR 2026\] AMUSE: Audio-Visual Benchmark and Alignment Framework for Agentic Multi-Speaker Understanding](../../CVPR2026/audio_speech/amuse_audio-visual_benchmark_and_alignment_framework_for_agentic_multi-speaker_u.md)
- [\[NeurIPS 2025\] LeVo: High-Quality Song Generation with Multi-Preference Alignment](../../NeurIPS2025/audio_speech/levo_high-quality_song_generation_with_multi-processing_refined_supervision.md)
- [\[NeurIPS 2026\] X-AVDD: Cross-Attentive Audio-Visual Dataset Distillation](https://en.papernotes.org/NeurIPS2026/audio_speech/x-avdd_cross-attentive_audio-visual_dataset_distillation/)
- [\[NeurIPS 2026\] Asymmetric Hierarchical Anchoring for Robust Audio–Visual Cross-Modal Generalization](https://en.papernotes.org/NeurIPS2026/audio_speech/asymmetric_hierarchical_anchoring_for_robust_audiovisual_cross-modal_generalizat/)

</div>

<!-- RELATED:END -->
