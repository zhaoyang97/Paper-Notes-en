---
title: >-
  [Paper Note] The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models
description: >-
  [NeurIPS 2026][Audio & Speech][Spatial Audio] Proposes TWNM, a spatial audio-language model that formalizes auditory scene analysis across perception, relational binding, and cognitive reasoning using First-Order Ambisonics, slot-regularized spatial encoding, and preference optimization.
tags:
  - Audio & Speech
  - Audio & Speech
  - Spatial Audio
  - Auditory Scene Analysis
  - Multimodal LLM
date: 2026-10-27
content_hash: 73f06a9a0bbe2f55
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod/) for clean math rendering, diagrams, and cross-venue search.

# The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2601.02954](https://arxiv.org/abs/2601.02954)  
**OpenReview**: [https://openreview.net/forum?id=51hFveUNno](https://openreview.net/forum?id=51hFveUNno)  
**Paper**: [https://arxiv.org/abs/2601.02954](https://arxiv.org/abs/2601.02954)  
**Area**: Audio & Speech
**Keywords**: Spatial Audio-Language Model, Auditory Scene Analysis, First-Order Ambisonics, Multi-Task Learning, Alignment & Preference Optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod/](https://en.papernotes.org/NeurIPS2026/audio_speech/the_world_is_not_mono_enabling_spatial_understanding_in_large_audio-language_mod/)  

## TL;DR
Addressing the collapse of multichannel audio into monaural semantic streams in large audio-language models, this paper formalizes a three-level Auditory Scene Analysis (ASA) task and introduces TWNM, combining First-Order Ambisonics physical simulation, slot-regularized spatial encoding, dense hybrid projection, and progressive preference optimization to enable multi-source attribute binding and spatial cognitive reasoning.

## Background & Motivation
Large audio-language models (LALMs) have achieved impressive milestones in speech transcription, environmental sound recognition, and open-ended audio question answering. However, the vast majority of current architectures collapse incoming multichannel acoustic signals into a monophonic semantic stream. While these models excel at identifying "what sound events are present", they provide virtually no grounding for "where they occur", their distance relative to the listener, how simultaneous sources are topologically arranged, or whether an answer is physically consistent with room geometry. In embodied interaction, assistive robotics, and augmented reality, intelligent agents fundamentally require joint reasoning over spatial coordinates, semantic labels, and acoustic physical constraints.

The core tension impeding spatial audio-language understanding lies in the scarcity of reliable, multi-source spatial-semantic annotations in real-world recordings. In-the-wild captures rarely provide precise source identities, 3D Cartesian coordinates, metric distances, room reverberation parameters, and fine-grained multi-source association labels simultaneously, while large-scale semantic datasets almost completely lack spatial metadata. Conversely, classical Sound Event Localization and Detection (SELD) approaches stop at discrete numeric regression and cannot engage in open-ended language reasoning. Prior attempts directly fine-tuning binaural models on single-source spatial audio rapidly degrade toward chance when tested on multi-source spatial reasoning due to catastrophic attribute misbinding.

To resolve these challenges, this paper formalizes spatial audio-language understanding as a classical Auditory Scene Analysis (ASA) hierarchy comprising atomic perception ($\mathcal{L}_1$), relational integration ($\mathcal{L}_2$), and cognitive reasoning ($\mathcal{L}_3$), and leverages physically grounded acoustic simulation to unlock scalable supervision. **The core idea is to synthesize controllable, verifiable auditory scenes using First-Order Ambisonics (FOA) geometric acoustic simulation, extract spatial representations via a slot-regularized spatial encoder, fuse them with frozen semantic streams via a dense hybrid projector, and align the language decoder through progressive multi-stage training ending in Soft Adaptive Policy Optimization (SAPO).**

## Method

### Overall Architecture
TWNM (The World is Not Mono) ingests 4-channel B-format First-Order Ambisonics (FOA) signals $\mathbf{x}(t)=[W(t), Y(t), Z(t), X(t)]^T$, where $W$ is the omnidirectional acoustic pressure channel, and $\{X, Y, Z\}$ correspond to first-order pressure-gradient directional components. The pipeline establishes a decoupled dual-stream architecture: a frozen semantic branch processes the $W$ channel using a Whisper-small encoder to extract high-level speech and event representations, while a trainable spatial branch processes 8-channel complex Short-Time Fourier Transform (STFT) maps to extract directional, distance, and room-acoustic features. Both streams are temporally aligned and concatenated through a dense hybrid projector, which outputs continuous soft audio tokens into the text prompt of an Audio-Flamingo-3 Qwen2.5-7B causal language decoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["4-Channel FOA Signal<br/>[W, Y, Z, X]"] --> B["Dual-Stream Acoustic Processing<br/>W Semantic + 4-Ch Complex STFT"]
    B --> C["Slot-Regularized Spatial Encoder<br/>Multi-Band Modeling + LSTM Attractor"]
    B --> D["Semantic Encoder (Whisper-small)<br/>Frozen Speech & Event Features"]
    C --> E["Dense Hybrid Projector<br/>Semantic + 4 Spatial + Interaction Experts"]
    D --> E
    E --> F["Continuous Audio Soft Tokens<br/>Anchor at &lt;AcousticTokens&gt;"]
    F --> G["Four-Stage Progressive Training<br/>Pretrain→Projector→SFT→SAPO RL"]
    G --> H["Three-Level ASA Output<br/>Perception / Binding / Reasoning"]
```

### Key Designs

**1. Slot-Regularized Spatial Encoder: Disentangling Multi-Source Geometry via Explicit Slots**

Targeting the limitation that single-channel encoders fail to perceive direction-of-arrival (DOA), metric distance, and spatial overlapping topologies, the spatial branch converts 44.1 kHz FOA audio into 8-channel complex STFT representations. Stacked cross-band, full-band, and narrow-band convolutional blocks capture frequency-dependent wave interactions, followed by an LSTM attractor module that instantiates up to $K=3$ discrete source slots. Each slot predicts azimuth, elevation, distance, event class, and object existence, while a global context token predicts room area and energy absorption. The encoder is optimized in Stage 1 via Hungarian bipartite assignment between predicted slots and simulator ground-truth sources:
$$\mathcal{L}_{\text{spat}}=\lambda_{\text{dir}}\mathcal{L}_{\text{dir}}+\lambda_{\text{dist}}\mathcal{L}_{\text{dist}}+\lambda_{\text{cls}}\mathcal{L}_{\text{cls}}+\lambda_{\text{obj}}\mathcal{L}_{\text{obj}}+\lambda_{\text{cnt}}\mathcal{L}_{\text{cnt}}+\lambda_{\text{room}}\mathcal{L}_{\text{room}}$$
Crucially, unpooled dense 768-dimensional feature maps—rather than isolated discrete prediction heads—are projected and temporally synchronized with Whisper embeddings, preserving full physical wave-field context.

**2. Dense Hybrid Projector: Balancing Independent Spatial Channels and Cross-Modal Interaction**

A naive linear layer or single MLP projector easily causes fragile spatial gradient cues to be overwhelmed by dominant monaural semantic representations. TWNM introduces a dense hybrid projector consisting of 1 semantic expert, 4 dedicated spatial experts, and 1 combined interaction expert operating on the element-wise sum $\mathbf{H}_{sem}+\mathbf{H}_{spat}$. Let $\mathbf{O}_{sp}=\mathrm{Concat}_{k=1}^{4}[\mathcal{E}_{sp}^{k}(\mathbf{H}_{spat})]$ denote the concatenated spatial expert representations. The continuous audio tokens are generated by:
$$\mathbf{E}_{audio}=\mathbf{W}_{2}\,\mathrm{GELU}\left(\mathbf{W}_{1}\,\mathrm{LN}\left(\mathrm{Concat}[\mathcal{E}_{sem}(\mathbf{H}_{sem}),\mathbf{O}_{sp},\mathcal{E}_{comb}(\mathbf{H}_{sem}+\mathbf{H}_{spat})]\right)\right)$$
This structure preserves distinct spatial directional features while establishing rich cross-modal pathways, allowing the language decoder to associate semantic categories directly with geometric coordinates.

**3. Progressive Multi-Stage Alignment and Preference Optimization: From Physical Grounding to Cognitive Consistency**

To overcome spatial hallucination, option bias, and attribute misbinding, the system is optimized through four sequential training phases. Stage 1 pretrains the spatial encoder and adapts to real-world STARSS23 FOA data with a 7:3 simulation-to-real mixture; Stage 2 trains only the dense hybrid projector; Stage 3 applies answer-only Supervised Fine-Tuning (SFT) over projector and decoder LoRA adapters; Stage 4 executes Soft Adaptive Policy Optimization (SAPO), sampling 8 rollouts per query under a comprehensive reward function derived from objective simulator metadata:
$$R(y)=2.0\,r_{\text{fmt}}+1.0\,r_{\text{val}}+3.0\,r_{\text{cor}}+0.5\,r_{\text{len}}+0.5\,r_{\text{evd}}+0.2\,r_{\text{ref}}$$
An adaptive KL penalty bound ($\beta \in [0.0, 0.2]$) prevents policy drift, grounding open-ended reasoning strictly in perceived acoustics rather than linguistic hallucinations.

### Loss & Training
The spatial encoder uses AdamW with learning rates of $1\times 10^{-4}$ (warm-up) and $3\times 10^{-5}$ (sim-to-real adaptation). The LALM stages utilize Qwen2.5-7B with Audio-Flamingo-3 architecture. Stages 2 and 3 adopt a learning rate of $5\times 10^{-5}$, with LoRA rank $r=8$ and scaling $\alpha=32$. Stage 4 SAPO optimization employs a reduced learning rate of $1\times 10^{-6}$, rollout temperatures $\tau_+=1.0, \tau_-=1.05$, and token-level importance sampling to ensure reliable convergence across multi-choice options.

## Key Experimental Results

### Main Results
Evaluation is conducted on the 1,000-question held-out ASA benchmark (comprising 385 $\mathcal{L}_1$ atomic perception, 279 $\mathcal{L}_2$ relational integration, and 336 $\mathcal{L}_3$ cognitive reasoning items), with a random baseline of 25.00%. Baselines include binaural BAT-SFT and prominent monaural frontier models.

| Model | Input | Audit Protocol | $\mathcal{L}_1$ Perception (%) | $\mathcal{L}_2$ Integration (%) | $\mathcal{L}_3$ Reasoning (%) | Overall (%) |
|---|---|---|---|---|---|---|
| Random Guess | – | Analytic | 25.00 | 25.00 | 25.00 | 25.00 |
| BAT-SFT | Binaural | Semantic Judge | 26.23 | 21.51 | 27.08 | 25.20 |
| Qwen2-Audio-7B | Mono (W) | Semantic Judge | 52.40 | 42.40 | 48.80 | 48.40 |
| Qwen2.5-Omni-7B | Mono (W) | Exact Avg. (Shuffled) | 58.44 | 49.64 | 66.97 | 58.85 |
| Step-Audio-R1.1 | Mono (W) | Exact Parse | 59.22 | 48.03 | 71.13 | 60.10 |
| Gemini-3.1-Pro Preview | Mono (W) | Exact Parse | 57.92 | 54.12 | 74.11 | 62.30 |
| **TWNM-SAPO (Ours)** | **4-Ch FOA** | **Exact MCQA** | **63.64** | **69.89** | **79.76** | **70.80** |

When deconstructed into spatial-heavy (556 questions) versus semantic-heavy (444 questions) families, Gemini-3.1-Pro reaches 78.60% on semantic items (vs. 76.35% for TWNM), but drops sharply to 49.28% on spatial items, whereas TWNM achieves 66.37%, highlighting the decisive value of multichannel directional representations.

### Ablation Study
Systematic ablations across training stages and architectural choices (projector types and attractor modules) are detailed below:

| Config / Stage | $\mathcal{L}_1$ (%) | $\mathcal{L}_2$ (%) | $\mathcal{L}_3$ (%) | Overall (%) | Note |
|---|---|---|---|---|---|
| Stage 2: TWNM-Align | 53.25 | 29.39 | 43.15 | 43.20 | Projector alignment only; binding fails |
| Stage 3: TWNM-SFT | 65.19 | 70.61 | 51.19 | 62.00 | SFT enables multi-source binding ($\mathcal{L}_2$ +41.22%) |
| Stage 4: TWNM-SAPO | 63.64 | 69.89 | 79.76 | 70.80 | SAPO boosts cognitive scene reasoning ($\mathcal{L}_3$ +28.57%) |
| Projector P0 (Single MLP) | 37.76 | 27.11 | 51.64 | 39.20 | Fails to project multichannel spatial features |
| Projector P1 (Dual Tower) | 44.88 | 34.55 | 59.10 | 46.40 | Lacks explicit spatial-semantic cross interaction |
| Projector P2 (Dense Hybrid) | 56.43 | 41.88 | 56.55 | 52.10 | Full dense hybrid projector design (Pre-SAPO) |
| P2 w/o Attractor | 45.09 | 36.23 | 52.08 | 44.50 | Removing slots impairs multi-source disentanglement |

### Key Findings
- **Relational Integration ($\mathcal{L}_2$) is the True Bottleneck of Spatial Intelligence**: Without directional channels, monaural frontier models plateau between 48% and 54% due to the inability to resolve spatial-semantic binding. BAT collapses to 21.51% (below random), proving that single-source inductive priors cause confident catastrophic misbinding when multiple sound sources co-occur.
- **Complementary Roles of SFT and SAPO**: Stage 3 supervised tuning drives the primary breakthrough in source-location binding ($\mathcal{L}_2$ leaps from 29.39% to 70.61%), while Stage 4 preference optimization refines multi-hop logical reasoning and counterfactual deduction ($\mathcal{L}_3$ surges from 51.19% to 79.76%).
- **Acoustic Perturbation Confirms True Physical Grounding**: Replacing audio with silence, deranging question-audio pairs, or keeping only the monaural W channel drops TWNM-SAPO accuracy to 43.10%, 40.40%, and 41.80%, confirming that the 70.80% overall score relies on genuine multichannel physical cues rather than linguistic option shortcuts.

## Highlights & Insights
- **Dense Hybrid Multi-Expert Projection**: Decoupling spatial, semantic, and combined representations within the projector prevents delicate spatial cues from being diluted by dominant monaural text/speech embeddings.
- **Zero-Cost Verifiable Ground Truth via Physical Simulation**: Utilizing Pyroomacoustics geometric simulation to generate Rich Text Scene Descriptions (RTSDs) with exact Sabine RT60 and 3D coordinates bypasses the intractable cost of real-world multi-source spatial annotation.
- **Auditory Scene Analysis Task Formalization**: Structuring spatial audio understanding into atomic perception, relational integration, and cognitive reasoning provides a rigorous benchmark paradigm for embodied and multimodal spatial AI.

## Limitations & Future Work
- **Dry-Clip Overlap & Real-World Sim-to-Real Gap**: While spatial configurations and rendered scenes are strictly held out, individual dry sound clips partially overlap with training corpora. Furthermore, diagnostic evaluation on real STARSS23 recordings reaches 44.00%, reflecting challenges with real-world acoustic noise and reverberation.
- **Elevation and Fine Angular Resolution**: Performance on elevation localization (47.27%) and relative direction (45.45%) remains constrained by the limited spatial aperture of First-Order Ambisonics.
- **Future Directions**: Scaling to Higher-Order Ambisonics (HOA), incorporating dynamic moving source tracking, and integrating embodied audio-visual navigation (Audio-Visual Embodied AI).

## Related Work & Insights
- **vs BAT (Zheng et al., 2025)**: BAT relies on binaural audio and targets single-source QA; TWNM uses 4-channel First-Order Ambisonics and models complex multi-source auditory scene analysis, resolving the catastrophic failure of single-source models under polyphonic scenes.
- **vs Classical SELD (Shimada et al., 2022 / EINV2)**: SELD models regress isolated numerical trajectories and cannot follow instructions or perform commonsense reasoning; TWNM bridges continuous physical spatial embeddings with LLM reasoning via slot regularization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the ASA hierarchy for LALMs and introduces a dedicated FOA dual-stream spatial architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous 1,000-question benchmark, real STARSS23 transfer diagnostic, extensive audio perturbation controls, and per-family ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical formulation, rigorous task definitions, and transparent reporting of baseline audit protocols.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational milestone for spatial audio reasoning in robotics, XR, and multimodal intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] OWL: Geometry-Aware Spatial Reasoning for Audio Large Language Models](../../ICLR2026/audio_speech/owl_geometry-aware_spatial_reasoning_for_audio_large_language_models.md)
- [\[NeurIPS 2026\] RAIL: Rethinking Auditory Intelligence in Large Audio-Language Models with a CHC-Grounded Benchmark](https://en.papernotes.org/NeurIPS2026/audio_speech/rail_rethinking_auditory_intelligence_in_large_audio-language_models_with_a_chc-/)
- [\[ACL 2025\] Benchmarking Open-ended Audio Dialogue Understanding for Large Audio-Language Models](../../ACL2025/audio_speech/audio_dialogue_benchmark.md)
- [\[NeurIPS 2026\] Enhancing Speech Large Language Models through Reinforced Behavior Alignment](https://en.papernotes.org/NeurIPS2026/audio_speech/enhancing_speech_large_language_models_through_reinforced_behavior_alignment/)
- [\[ICLR 2026\] Music Flamingo: Scaling Music Understanding in Audio Language Models](../../ICLR2026/audio_speech/music_flamingo_scaling_music_understanding_in_audio_language_models.md)

</div>

<!-- RELATED:END -->
