---
title: >-
  [Paper Note] UniFlow-Audio: Unified Flow Matching for Audio Generation from Omni-Modalities
description: >-
  [NeurIPS 2026][audio_speech][Flow Matching] UniFlow-Audio unifies time-aligned and non-time-aligned audio generation tasks across omni-modalities using a non-autoregressive flow matching framework with dual-fusion Transformer blocks.
tags:
  - NeurIPS 2026
  - audio_speech
  - Flow Matching
  - Audio Generation
  - Omni-Modalities
date: 2026-10-26
content_hash: c0c7787d3a317a31
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities/) for clean math rendering, diagrams, and cross-venue search.

# UniFlow-Audio: Unified Flow Matching for Audio Generation from Omni-Modalities

**Conference**: NeurIPS 2026  
**arXiv**: [2509.24391](https://arxiv.org/abs/2509.24391)  
**Code**: [https://wsntxxn.github.io/uniflow_audio](https://wsntxxn.github.io/uniflow_audio)  
**Area**: Speech and Audio  
**Keywords**: Flow Matching, Unified Audio Generation, Omni-Modalities, Non-Autoregressive Generation, Dual-Fusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities/](https://en.papernotes.org/NeurIPS2026/audio_speech/uniflow-audio_unified_flow_matching_for_audio_generation_from_omni-modalities/)  

## TL;DR
UniFlow-Audio proposes the first flow-matching-based non-autoregressive universal audio generation framework that simultaneously unifies both time-aligned and non-time-aligned tasks across text, audio, and visual modalities using a disentangled dual-fusion mechanism.

## Background & Motivation
Audio generation—encompassing speech synthesis (TTS), text-to-audio (T2A), text-to-music (T2M), and synchronized Foley sound generation—has achieved dramatic quality improvements in recent years. Historically, however, systems have adhered to task-specific architectures, fragmenting the cohesive auditory landscape into isolated modeling silos. Pioneering attempts toward unified audio generation have emerged, yet they remain bifurcated by structural paradigms: autoregressive (AR) models like UniAudio rely on discrete tokenizers and sequential auto-attention, which incur substantial decoding latencies, representational degradation, and immense data budgets (e.g., 165K hours of training audio); on the other hand, non-autoregressive (NAR) diffusion architectures like AudioX cater strictly to coarse, non-time-aligned tasks, completely unable to perform duration-controlled variable-length speech generation.

The core tension preventing unified non-autoregressive audio generation lies in the divergent temporal alignment requirements inherent to auditory tasks. Time-aligned (TA) tasks—such as text-to-speech, singing voice synthesis (SVS), speech enhancement (SE), audio super-resolution (SR), and video-to-audio (V2A)—exhibit rigorous temporal correspondence between input and target frames (e.g., monotonic phoneme-to-latent alignments or frame-locked visual cues). Conversely, non-time-aligned (NTA) tasks like T2A and T2M feature unaligned descriptions describing a holistic soundscape where semantic consistency matters over local alignment. Standard NAR frameworks cannot bridge this divide: pure cross-attention architectures collapse on strict timing tasks, while pure frame concatenation fails on unaligned semantic prompts.

To resolve this conflict without sacrificing inference efficiency or requiring hundreds of thousands of data hours, this paper re-conceptualizes universal audio generation through the lens of continuous flow matching. **The core idea is to bifurcate omni-modal audio generation into time-aligned (TA) and non-time-aligned (NTA) categories, incorporating a unified duration adapter alongside a block-wise dual-fusion flow matching Transformer equipped with learnable dummy embeddings to eliminate cross-task condition interference.**

## Method

### Overall Architecture
UniFlow-Audio comprises four integrated components: a multi-domain waveform Variational Autoencoder (VAE) that compresses raw audio into continuous latents, modality-specific content and instruction encoders, a unified duration adapter, and a dual-fusion flow-matching Transformer backbone.

The end-to-end pipeline operates as follows: omni-modal inputs (phonemes/MIDI, degraded waveforms, raw text, or video frames) are transformed into continuous representations by modality-specific encoders and conditioned on task descriptions via a cross-attention content adapter to form task-aware content embeddings. A duration adapter predicts sequence and clip durations, expanding content embeddings into frame-aligned representations for TA tasks. Within each block of the flow matching backbone, the audio latent is conditioned via temporal addition with time-aligned features and cross-attention with global semantic features, guarded by task-dependent dummy embeddings. Finally, the estimated vector field drives continuous flow integration, and the predicted latent is reconstructed into high-fidelity 24 kHz audio via the waveform VAE decoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Omni-Modal Inputs<br/>Text / Phoneme / MIDI / Audio / Video"] --> Enc["Modality Encoders & Instruction Adapter<br/>Extract continuous representations C & instruction I"]
    Enc --> Dur["Unified Duration Adapter & Expansion<br/>Predict clip duration dc and sequence duration ds"]
    Dur --> DiT["Dual-Fusion Flow Matching DiT Backbone<br/>Inject TA additions and NTA cross-attentions per block"]
    DiT --> Out["Waveform VAE Decoder<br/>Parallel synthesis of 24 kHz raw waveform"]
```

### Key Designs

**1. Disentangled Dual-Fusion Mechanism: Decoupling Temporal Frame Alignment from Global Semantics**

In a multi-task unified backbone, naively mixing global cross-attention and temporal feature addition induces severe mutual interference: time-aligned tasks lose frame-precise grounding under soft attention, while non-time-aligned generation is destabilized by arbitrary temporal expansion. UniFlow-Audio resolves this by introducing a dual-fusion mechanism within every DiT block. The audio latent $A$, conditioned on flow step $\tau$ via adaptive layer norm (AdaLN), first undergoes element-wise addition with the expanded time-aligned embedding $C_T^I$: $A \leftarrow A + C_T^I$. It is subsequently passed through a cross-attention layer driven by the unexpanded content representation $C^I$: $A \leftarrow \text{Attn}(A, C^I, C^I) + A$, followed by an AdaLN feed-forward network.

To eliminate cross-task contamination, UniFlow-Audio incorporates **learnable dummy embeddings**. For TA tasks where explicit temporal addition carries the primary generative guidance, the cross-attention condition $C^I$ is replaced with a fixed learnable dummy embedding. Conversely, for NTA tasks where content-to-frame alignment does not exist, the time-aligned representation $C_T^I$ is substituted with its corresponding dummy placeholder. This explicit disentanglement preserves a unified network topology while routing gradients cleanly according to task characteristics.

**2. Unified Duration Adaptation with Block-Wise Progressive Injection**

Handling arbitrary generation lengths in an NAR setting requires explicit duration modeling. The framework incorporates a unified duration adapter that simultaneously predicts overall clip length $d_c \in \mathbb{R}^+$ and unit-level sequence duration $d_s \in (\mathbb{R}^+)^L$. For TTS and SVS, $d_s$ represents phoneme durations, and the adapter replicates each token embedding $(d_s)_i$ times to match the target latent sequence length. For frame-locked tasks such as SE and V2A, $d_s$ is fixed to the constant downsampling ratio. For NTA tasks, $d_s$ is assigned a dummy constant.

Crucially, instead of concatenating the aligned features exclusively at the initial input layer—as commonly practiced in prior flow-matching models like F5-TTS—UniFlow-Audio enforces **block-wise fusion**. Because cross-attention and self-attention operate throughout all 12 to 24 layers, an input-only injection is rapidly washed out in deeper representations. Injecting the expanded representation $C_T^I$ directly into each Transformer block maintains tight temporal constraints throughout the generative trajectory.

**3. Task-Balanced Data Sampling and Adaptive Classifier-Free Guidance**

Training a single model across 7 diverse tasks introduces extreme data imbalance: NTA tasks like T2M comprise nearly 5,800 hours, whereas SVS comprises only 30 hours, with TA tasks holding a 5-to-2 task-count majority. Standard uniform or round-robin sampling severely biases the backbone toward time-aligned tasks, degrading text-driven acoustic synthesis. The authors devise a task-balanced sampling strategy that upsamples T2M by 3× and T2A by 2× within training batches, stabilizing the optimization dynamics across both paradigms.

During inference, classifier-free guidance (CFG) exhibits contradictory behaviors across task categories. While pure generative tasks (T2A, T2M, TTS) benefit significantly from strong guidance ($w = 5.0$) to enforce prompt compliance, restoration tasks (SE and SR) degrade drastically as $w$ increases (PESQ dropping from 2.91 to 1.75). Because restoration inputs naturally contain noise and acoustic artifacts, amplifying the conditional vector field inadvertently scales the background noise. Consequently, UniFlow-Audio adopts an adaptive CFG strategy: setting $w = 1.0$ (disabling CFG) for restoration tasks, while applying $w = 5.0$ to generative tasks.

### A Worked Example
Consider generating synchronized Foley audio from an input video showing a drum hit (V2A):
1. **Encoding**: The raw video frames are encoded via frozen CLIP, and the user instruction "Generate high-fidelity audio synchronized to video" is mapped into instruction embedding $I$. The content adapter cross-attends the visual features with $I$ to output task-conditioned visual tokens $C^I$.
2. **Alignment**: Since the video frame rate maps to target audio VAE latents at a constant ratio, the duration adapter outputs uniform expansion counts, repeating each visual embedding into a frame-locked sequence $C_T^I$.
3. **Flow Matching Denoising**: Standard Gaussian noise $z_1 \sim \mathcal{N}(0, I)$ is integrated from $\tau = 1$ to $\tau = 0$. In each DiT block, the latent state directly absorbs the rhythmic drum-hit features via $A + C_T^I$, while the cross-attention input is masked with the dummy embedding to prevent unaligned semantic drift.
4. **Waveform Synthesis**: The integrated latent vector $z_0$ is decoded in a single parallel pass by the convolutional VAE decoder into 24 kHz audio, placing the transient sound of the drum strike in frame-accurate synchronization with the visual impact.

### Loss & Training
The overall training objective combines conditional flow matching with duration regression. The flow-matching objective $\mathcal{L}_{\text{FM}}$ supervises the predicted vector field $v_\theta$:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{\tau, z_0, z_1} \big\| v_\theta(z_\tau, \tau, C^I, C_T^I) - (z_1 - z_0) \big\|^2$$

where $\tau \in [0, 1]$ and $z_\tau = (1 - \tau) z_0 + \tau z_1$. The duration predictors are jointly trained with clip-level and sequence-level mean squared error:

$$\mathcal{L}_{\text{dur-clip}} = \mathbb{E} \| d_c - \hat{d}_g \|^2, \quad \mathcal{L}_{\text{dur-seq}} = \mathbb{E}_i \| (d_s)_i - (\hat{d}_s)_i \|^2$$

To prevent duration loss gradients from destabilizing the generative Transformer backbone, a gradient scaling factor $\lambda = 0.1$ is applied to duration backpropagation. The model is trained using AdamW with a constant learning rate of $5 \times 10^{-5}$, a 10K-step warmup, and 400K total steps on 8× A100 GPUs. Conditional dropouts at a 20% ratio are applied during training to support CFG.

## Key Experimental Results

### Main Results
UniFlow-Audio (Large, 847M) is evaluated against task-specific state-of-the-art baselines across 7 distinct benchmarks using only 7.7K hours of public training audio.

| Task | Baseline Model | Baseline Objective | UniFlow-Audio Objective | Baseline Subjective | UniFlow-Audio Subjective |
|---|---|---|---|---|---|
| **TTS** (LibriTTS) | NaturalSpeech 2 | WER: 9.94% / SIM: 34.8 | **WER: 3.09% / SIM: 55.8** | MOS: 2.72 / SMOS: 3.43 | **MOS: 3.79** / SMOS: 3.21 |
| **SVS** (M4Singer) | DiffSinger | F0-RMSE: 0.144 / SA: 58.0% | F0-RMSE: 0.147 / **SA: 59.9%** | MOS: 4.26 / SMOS: 4.43 | MOS: 4.05 / SMOS: 4.31 |
| **T2A** (AudioCaps) | AudioLDM 2 | FD: 21.8 / CLAP: 0.476 | **FD: 17.2 / CLAP: 0.476** | OVL: 3.57 / REL: 3.48 | OVL: 3.41 / **REL: 3.54** |
| **T2M** (MusicCaps) | MusicGen | FD: 29.5 / CLAP: 0.245 | **FD: 27.1** / CLAP: 0.241 | OVL: 3.45 / REL: 3.08 | OVL: 3.37 / **REL: 3.09** |
| **SE** (VoiceBank) | DOSE | PESQ: 2.50 / STOI: 0.931 | **PESQ: 2.91 / STOI: 0.944** | MOS: 3.43 | **MOS: 4.76** |
| **SR** (VCTK) | AudioSR | LSD: 1.75 | **LSD: 1.49** | MOS: 3.58 | **MOS: 4.19** |
| **V2A** (VisualSound)| DiffFoley | IB: 22.7 / SYNC: 922 | **IB: 28.6 / SYNC: 1145** | OVL: 2.80 / SYNC: 2.94 | **OVL: 3.61 / SYNC: 3.55** |

Model scaling behavior across Small (208M), Medium (395M), and Large (847M) variants:

| Architecture | Trainable Params | TTS (WER↓) | SVS (SA↑) | T2A (FD↓) | T2M (FD↓) | SE (PESQ↑) | SR (LSD↓) | V2A (IB↑) |
|---|---|---|---|---|---|---|---|---|
| Prior Baselines | Specialized | 9.94 | 58.0 | 21.8 | 29.5 | 2.50 | 1.75 | 22.7 |
| **UniFlow-Audio Small** | **208M** | **3.23** | 56.6 | **19.7** | **26.2** | **2.60** | **1.58** | **25.5** |
| **UniFlow-Audio Medium**| 395M | 3.03 | 58.4 | 17.8 | 26.6 | 2.72 | 1.53 | 26.5 |
| **UniFlow-Audio Large** | 847M | 3.09 | 59.9 | 17.2 | 27.1 | 2.91 | 1.49 | 28.6 |

### Ablation Study
Ablations on UniFlow-Audio Small evaluate architectural components and sampling strategies:

| Configuration | TTS (WER↓) | SVS (SA↑) | SE (PESQ↑) | SR (LSD↓) | V2A (IB↑) | T2A (FD↓) | T2M (FD↓) | Note |
|---|---|---|---|---|---|---|---|---|
| **UniFlow-Audio Small** | **3.23** | 56.6 | **2.60** | **1.58** | **25.5** | **19.7** | **26.2** | Full proposed architecture |
| w. cross attention | 27.6 | 55.0 | 1.10 | 2.42 | 24.5 | 30.1 | 37.2 | Pure cross-attention collapses on TA tasks |
| w. double fusion | 3.42 | **56.9** | 2.65 | 1.58 | 25.5 | 22.3 | 30.5 | Without dummy embeddings; cross-task interference |
| w. input fusion | 42.0 | 41.8 | 1.07 | 1.59 | 13.7 | 20.9 | 28.7 | Input-only concat fails to maintain temporal flow |
| w/o. balanced sampling | 3.30 | 56.5 | 2.54 | 1.53 | 26.0 | 22.9 | 27.9 | Without upsampling, NTA tasks degrade |

### Key Findings
- **Dual-fusion with dummy masking is vital**: Replacing dual fusion with standard cross-attention degrades TTS WER from 3.23% to 27.6% and SE PESQ from 2.60 to 1.10. Omitting dummy embeddings (double fusion) causes significant performance degradation on NTA tasks (T2A FD worsens from 19.7 to 22.3), confirming that unmasked temporal tokens introduce severe noise into holistic generation.
- **Block-wise injection preserves temporal flow**: Feeding time-aligned tokens solely at the input layer causes catastrophic failure on speech and video tasks (TTS WER spikes to 42.0%, V2A IB drops to 13.7), indicating that deeper layers require persistent temporal anchors.
- **Exceptional parameter and data efficiency**: The 208M Small model trained on under 8K hours of public audio surpasses specialized state-of-the-art baselines across nearly all tasks, highlighting positive transfer in multi-task continuous flow modeling.

## Highlights & Insights
- **Temporal Alignment Taxonomy**: Reframing heterogeneous omni-modal audio generation through the lens of temporal alignment (TA vs. NTA) provides a principled blueprint for unifying non-autoregressive architectures.
- **Zero-Cost Dummy Decoupling**: Introducing learnable dummy embeddings prevents gradient interference between time-aligned and unaligned modalities without altering Transformer layer connectivity or incurring inference overhead.
- **Divergent CFG Dynamics**: Empirically establishing that classifier-free guidance benefits open-ended semantic generation but degrades signal restoration provides a vital design guideline for multi-task audio foundation models.

## Limitations & Future Work
- **Multi-Condition Entanglement**: The framework currently handles one primary input modality at a time; compound tasks requiring multiple concurrent conditions (such as voice conversion with reference audio plus source speech) remain unexplored.
- **Zero-Shot Task Generalization**: Emergent capabilities on unseen tasks or modality combinations have not been systematically verified due to current scale boundaries (<1B parameters).
- **Multi-Track Mixing**: The model synthesizes single-channel unified audio; multi-stem production (e.g., generating speech with background music tracks) requires further development.

## Related Work & Insights
- **vs. UniAudio**: UniAudio relies on an autoregressive language model over discrete audio tokens requiring 165K hours of data; UniFlow-Audio leverages non-autoregressive continuous flow matching, achieving superior quality and low latency with under 8K hours and <1B parameters.
- **vs. AudioX**: AudioX relies on non-autoregressive DiTs but restricts itself to non-time-aligned tasks; UniFlow-Audio successfully incorporates duration adaptation and block-wise dual-fusion to encompass strict time-aligned tasks like TTS and V2A.
- **vs. NaturalSpeech 2 / F5-TTS**: Specialized speech flow-matching models lack the flexibility to process visual or music conditions; UniFlow-Audio demonstrates that a unified flow model can surpass dedicated speech models while supporting omni-modalities.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering unification of time-aligned and non-time-aligned audio generation via continuous flow matching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7 tasks, 3 model sizes, objective/subjective metrics, and rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, consistent taxonomy, and transparent analysis of empirical nuances.
- Value: ⭐⭐⭐⭐⭐ Serves as a highly practical, open-source foundation model for efficient, unified non-autoregressive audio synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] JAM-Flow: Joint Audio-Motion Synthesis with Flow Matching](https://en.papernotes.org/ECCV2026/audio_speech/jam-flow_joint_audio-motion_synthesis_with_flow_matching/)
- [\[ICLR 2026\] Flow2GAN: Hybrid Flow Matching and GAN with Multi-Resolution Network for Few-step High-Fidelity Audio Generation](../../ICLR2026/audio_speech/flow2gan_hybrid_flow_matching_and_gan_with_multi-resolution_network_for_few-step.md)
- [\[NeurIPS 2026\] DUET: Unified Dual-Space Emotion Control for Diffusion and Flow-Matching Driven Text-to-Speech](https://en.papernotes.org/NeurIPS2026/audio_speech/duet_unified_dual-space_emotion_control_for_diffusion_and_flow-matching_driven_t/)
- [\[ACL 2026\] ZipVoice-Dialog: Non-Autoregressive Spoken Dialogue Generation with Flow Matching](../../ACL2026/audio_speech/zipvoice-dialog_non-autoregressive_spoken_dialogue_generation_with_flow_matching.md)
- [\[ICLR 2026\] TangoFlux: Super-Fast and Faithful Text-to-Audio Generation with Flow Matching and CLAP-Ranked Preference Optimization](../../ICLR2026/audio_speech/tangoflux_super_fast_and_faithful_text_to_audio_generation_with_flow_matching_an.md)

</div>

<!-- RELATED:END -->
