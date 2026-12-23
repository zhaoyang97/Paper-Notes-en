---
title: >-
  [Paper Note] FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization
description: >-
  [NeurIPS 2026][Human Understanding][Video Customization] FashionChameleon presents a real-time (23.8 FPS) streaming autoregressive framework for interactive human-garment video customization with training-free KV cache rescheduling.
tags:
  - NeurIPS 2026
  - Human Understanding
  - Video Customization
  - Virtual Try-On
  - Autoregressive Video Generation
date: 2026-11-30
content_hash: c7a94e8b31d8e62f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/human_understanding/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/human_understanding/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi/) for clean math rendering, diagrams, and cross-venue search.

# FashionChameleon: Towards Real-Time and Interactive Human-Garment Video Customization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15824](https://arxiv.org/abs/2605.15824)  
**Area**: Human Understanding  
**Keywords**: Video Customization, Virtual Try-On, Autoregressive Video Generation, Interactive Generation, Model Distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/human_understanding/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi/](https://en.papernotes.org/NeurIPS2026/human_understanding/fashionchameleon_towards_real-time_and_interactive_human-garment_video_customi/)  

## TL;DR
Addressing the high latency and lack of interactive garment control in conventional video customization, FashionChameleon introduces an in-context hybrid autoregressive framework featuring gradient-reweighted distribution matching distillation and training-free KV cache rescheduling, enabling 720p streaming video generation at 23.8 FPS on a single H200 GPU with seamless interactive garment switching.

## Background & Motivation
Subject-to-video (S2V) customization has made significant strides with the evolution of Diffusion Transformers (DiT), allowing users to preserve subject identity and scene attributes across video frames. However, current video customization paradigms predominantly concentrate on coarse, human-centric identity consistency, largely overlooking fine-grained and dynamic attribute control—most notably garment-level customization. In practical scenarios such as digital fashion, e-commerce, and interactive filmmaking, users demand not only high-fidelity clothing transfer but also low-latency streaming generation and the interactive ability to switch garments on the fly during generation.

Translating hybrid autoregressive video generation into an interactive garment customization framework uncovers three fundamental tensions. First, single-to-multiple generalization is severely hampered by data scarcity: real-world video sequences capturing a single person seamlessly transitioning through multiple garments are virtually impossible to acquire at scale, requiring models to infer multi-garment dynamics purely from single-garment pairs. Second, achieving high efficiency via bidirectional-to-autoregressive distillation inevitably introduces error accumulation during self-rollout; in human-centric generation, this manifest as severe motion collapse, limb distortion, and identity drift across extended temporal ranges. Third, interactive switching faces an inherent conflict between historical inertia and motion continuity: dynamically injecting a new garment during generation tends to be ignored due to strong historical attention, while abruptly dropping historical context fractures ongoing human motion.

To overcome these roadblocks, FashionChameleon dispenses with cumbersome external adapter encoders and instead embeds both reference portraits and discrete garment images into a unified backbone via in-context token concatenation. **The core idea is to instill implicit garment-switching priors via an in-context teacher model, suppress extrapolation error accumulation with gradient-reweighted distribution matching distillation, and achieve seamless, motion-coherent multi-garment switching at inference time through training-free KV cache rescheduling (garment refresh, historical withdraw, and reference disentanglement).**

## Method

### Overall Architecture
The architecture of FashionChameleon comprises three interconnected pillars: a Teacher Model with In-Context Learning, Streaming Distillation with In-Context Learning, and Training-Free KV Cache Rescheduling during inference, supported by an end-to-end data curation pipeline that constructs high-quality triplets (reference person $I^{\text{src}}$, target garment $I^{\text{gar}}$, and ground-truth video $\mathcal{V}$).

In the forward pipeline, clean reference and garment images alongside noisy video latents are mapped by a shared VAE into a common latent representation and concatenated along the token dimension. The in-context teacher model learns bidirectional generation while enforcing an Image-to-Video (I2V) prior with mismatched reference-target garments. The streaming distillation stage utilizes an in-context teacher forcing mask to bypass expensive ODE initialization, followed by reward-guided distribution matching distillation that adaptively penalizes degraded frames. During real-time streaming rollout, the training-free KV cache rescheduling mechanism dynamically manages historical and conditional memory slots to execute instant garment swaps without fracturing human posture continuity.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Reference Image $I^{\text{src}}$ + Target Garment $I^{\text{gar}}$"] --> B["In-Context Teacher Model<br/>Shared latent space & multi-modal self-attention"]
    B --> C["In-Context Teacher Forcing Mask<br/>Symmetric clean history concatenation, bypassing ODE init"]
    C --> D["Gradient-Reweighted DMD<br/>Aesthetic reward weighting against motion collapse"]
    D --> E["Training-Free KV Cache Rescheduling<br/>Garment refresh + historical withdraw + reference disentangle"]
    E --> F["Output: 23.8 FPS Streaming Real-Time Interactive Customization"]
```

### Key Designs

**1. In-Context Teacher Model: Shared Latent Space and Implicit Switching Prior**
Rather than introducing auxiliary control encoders or cross-attention adapters that bloat parameter counts and fracture multi-modal alignment, FashionChameleon reuses the pretrained VAE encoder $\mathcal{E}$ to project the reference image $I^{\text{src}}$, target garment image $I^{\text{gar}}$, and video sequence $\mathcal{V}$ into a unified latent space: $z_0^{\text{src}}, z_0^{\text{gar}}, z_0^v$. While flow-matching noise is added to the video latent $z_t^v$, the reference and garment latents remain noise-free. They are concatenated along the token dimension into $z_t^{\text{uni}}$ and processed via shared projection matrices $W_q, W_k, W_v$ under unified multi-modal self-attention:
$$
\mathcal{O}=\text{Softmax}\left(\frac{(\mathcal{W}_q \cdot z_t^{\text{uni}})(\mathcal{W}_k \cdot z_t^{\text{uni}})^\top}{\sqrt{d_k}}\right)(\mathcal{W}_v \cdot z_t^{\text{uni}})
$$
Crucially, the training data ensures that the reference person wears clothing distinct from $I^{\text{gar}}$, while enforcing the image-to-video prior where the initial synthesized frame matches the reference subject's posture and background. This architectural design compels the Transformer to implicitly master the single-garment switching dynamic—retaining non-garment identity, scene context, and pose while swapping the outfit—establishing the foundation for multi-garment generalization.

**2. In-Context Teacher Forcing Mask: Causal Conditioning without ODE Overhead**
Standard distillation methods transition from bidirectional to autoregressive generation by synthesizing extensive trajectory rollouts via ODE solvers, which is computationally prohibitive. Because FashionChameleon introduces conditions via token concatenation rather than adapters, vanilla teacher forcing is inapplicable. The authors formulate an in-context teacher forcing mask by symmetrically appending clean historical ground-truth tokens $\langle z_0^{\text{src}}, z_0^{\text{gar}}, z_0^v \rangle$ alongside the noisy sequence $\langle z_0^{\text{src}}, z_0^{\text{gar}}, z_t^v \rangle$. A tailored causal attention mask allows all generated frames to attend bidirectionally to clean conditioning latents $z_0^{\text{src}}$ and $z_0^{\text{gar}}$, while prohibiting conditioning tokens from observing future generated frames. This enables the student model to seamlessly learn causal frame prediction conditioned on ground-truth history and prompts without performing trajectory integration.

**3. Gradient-Reweighted DMD: Counteracting Autoregressive Extrapolation Drift**
Distilling the autoregressive student into few sampling steps via Distribution Matching Distillation (DMD) with Self-Forcing aligns inference and training distributions. However, self-rollout incurs error accumulation across long horizons, where later frames suffer significantly greater degradation and anatomical collapse than earlier frames. Standard DMD penalizes all rollout frames uniformly, failing to rectify compounding distortion. FashionChameleon introduces an adaptive gradient-reweighted DMD formulation (Reweight-DMD), employing an aesthetic reward model $\mathcal{R}$ to compute frame-wise quality weights $\mathcal{A}^i(G(\epsilon))$:
$$
\nabla\mathcal{L}_{\text{Reweight-DMD}}=-\mathbb{E}_{t}\Biggl[\int\mathcal{A}^{1:f}(G(\epsilon))\cdot\big(s_{\text{real}}^{1:f}(\phi(G(\epsilon),t),t)-s_{\text{fake}}^{1:f}(\phi(G(\epsilon),t),t)\big)\cdot\frac{dG_{\theta}(\epsilon)}{d\theta}\cdot d\epsilon\Biggr]
$$
$$
\mathcal{A}^{i}(G(\epsilon))=\frac{\exp(-\mathcal{R}(G^{i}(\epsilon))/\tau)}{\sum_{j=1}^{f}\exp(-\mathcal{R}(G^{j}(\epsilon))/\tau)},\quad i=1,\dots,f
$$
Here, temperature $\tau$ balances relative importance (optimally set to $\tau=0.2$). Reweight-DMD heavily penalizes deteriorating, structurally malformed frames while attenuating gradient updates on stable, high-quality initial frames, successfully extinguishing limb duplication and visual degradation during long-video extrapolation.

**4. Training-Free KV Cache Rescheduling: Garment Refresh, History Withdraw, and Reference Disentanglement**
At inference time, interactive garment switching encounters a critical bottleneck: empirical attention heatmaps reveal that the autoregressive model attends overwhelmingly to historical generated video tokens rather than conditional tokens. As a result, simply updating garment features (Garment KV Refresh) leaves the generated character wearing the outdated historical outfit. FashionChameleon addresses this through a tri-fold rescheduling protocol:
- **Garment KV Refresh**: The new garment $I^{\text{gar}_2}$ is encoded by VAE and passed through a single forward projection to replace $KV^{\text{gar}}$ in the cache.
- **Historical KV Withdraw**: All historical generated video KV slots are evicted, eliminating historical visual inertia and redirecting full attention toward the incoming garment prompt.
- **Reference KV Disentangle**: Purging history abruptly fractures temporal motion continuity. To preserve ongoing motion, the framework extracts the last generated latent before switching and repurposes it as the new reference image $KV^{\text{src}}$. Because autoregressive chunks represent multiple decoded frames, directly reusing this representation causes severe latent distribution mismatch. The system performs a dedicated VAE decode-encode round to isolate a single-frame latent representation, projecting it into a clean, disentangled reference KV that preserves posture continuity while allowing instant garment swapping.

### Loss & Training
The framework is optimized in two sequential phases:
1. **Teacher Model Pre-training**: Built upon WAN2.2-5B-TI2V, the DiT backbone is fully fine-tuned with FSDP using bfloat16 precision (with VAE in float32) across 62K curated triplets. Training runs with AdamW at batch size 64 for 2,300 steps, decaying learning rate from $1\times 10^{-5}$ to $5\times 10^{-6}$. To enforce reliance on visual conditioning, dynamic-only motion captions are used in 70% of batches while full static-dynamic captions are fed in 30%.
2. **Streaming Distillation Post-training**: The teacher model is first fine-tuned for 4,000 steps with the In-Context Teacher Forcing mask ($lr=1\times 10^{-6}$). Next, the few-step generator and fake score network undergo Reweight-DMD optimization for 400 steps with a 1:5 update cadence and a 4-step timestep schedule $[1000, 750, 500, 250]$, achieving high-fidelity 720p synthesis in minimal inference steps.

## Key Experimental Results

### Main Results
Evaluation is conducted on **HGC-Bench**, an extensive benchmark of 240 diverse character-garment-prompt pairs. Baselines include leading multi-reference customization frameworks (VACE, Kaleido, MAGREF, SkyReels-A2, Phantom) and a composite pipeline of Qwen-Image-Edit followed by WAN-5B Image-to-Video (Edit+I2V). Metrics evaluate face ID consistency (Cur Score), text alignment (GME Score), optical flow motion amplitude (Amp.), temporal smoothness (Smoo.), visual quality (VQ Score), Gemini-3.0 evaluated garment consistency (High-level HGC, Low-level LGC, and Non-Target Preservation NTP), and frames per second (FPS) on a single NVIDIA H200 GPU.

| Method | Params | Cur. ↑ | GME ↑ | Amp. ↑ | Smoo. ↑ | VQ ↑ | HGC ↑ | LGC ↑ | NTP ↑ | FPS (H200) ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| Edit+I2V | 20B+5B | 0.4094 | 0.6741 | **0.8636** | 0.9898 | 0.7482 | 4.5417 | 3.9167 | 4.4583 | 0.76 |
| VACE | 14B | 0.2746 | 0.6962 | 0.4054 | 0.9764 | 0.7409 | 4.3708 | 3.5458 | 4.6417 | 0.23 |
| Kaleido | 14B | 0.3676 | 0.6882 | 0.2675 | 0.9935 | 0.7478 | 4.1708 | 3.5500 | 4.7167 | 0.13 |
| MAGREF | 14B | 0.0459 | **0.7138** | 0.2571 | 0.9436 | 0.7301 | 3.6000 | 2.2000 | 2.6875 | 0.27 |
| SkyReels-A2 | 14B | 0.3689 | 0.6550 | 0.5205 | 0.9424 | 0.7241 | 3.3625 | 2.6958 | 4.6458 | 0.54 |
| Phantom (1.3B) | 1.3B | **0.5507** | 0.6855 | 0.1144 | 0.9668 | 0.7338 | 4.3292 | 3.6417 | 4.6875 | 0.77 |
| Phantom (14B) | 14B | 0.4911 | 0.6972 | 0.2086 | 0.9932 | 0.7446 | 4.5375 | 3.8333 | 4.6417 | 0.15 |
| **FashionChameleon** | 5B | 0.4911 | 0.6839 | 0.7771 | **0.9969** | **0.7483** | **4.6833** | **3.9250** | **4.7625** | **23.8** |

### Ablation Study
The ablation investigations examine the architectural design choices for teacher pre-training (evaluated on 81-frame generation) and the impact of the gradient-reweighted distillation temperature $\tau$ on long-video extrapolation (165 frames).

**Teacher Model Conditioning Strategy Ablation**:

| Variant | Cur. ↑ | GME ↑ | Amp. ↑ | Smoo. ↑ | VQ ↑ | HGC ↑ | LGC ↑ | NTP ↑ |
|---|---|---|---|---|---|---|---|---|
| Channel-Concat + Full FT | 0.1811 | 0.6874 | 0.3748 | 0.9266 | 0.7404 | 4.4917 | 3.1667 | 4.4667 |
| **In-Context + Full FT (Ours)** | **0.4602** | **0.6972** | 0.5625 | **0.9936** | **0.7473** | **4.8583** | **4.1583** | **4.7792** |
| In-Context + Attn FT | 0.4348 | 0.6900 | 0.6350 | 0.9881 | 0.7471 | 4.8500 | 4.0625 | 4.7750 |
| In-Context + LoRA FT | 0.4046 | 0.6928 | **0.6448** | 0.9777 | 0.7437 | 4.7292 | 3.9458 | 4.7042 |

**Long-Video Extrapolation (165 Frames) GR-DMD Temperature Ablation**:

| Configuration | Cur. ↑ | GME ↑ | Amp. ↑ | Smoo. ↑ | VQ ↑ | HGC ↑ | LGC ↑ | NTP ↑ |
|---|---|---|---|---|---|---|---|---|
| Naive DMD | 0.4232 | 0.6700 | 0.8026 | 0.9932 | 0.7419 | 4.6958 | 3.8958 | 4.7125 |
| **GR-DMD ($\tau=0.2$)** | **0.4265** | 0.6732 | **0.8395** | **0.9975** | **0.7480** | 4.7000 | 3.9042 | **4.7333** |
| GR-DMD ($\tau=0.3$) | 0.4111 | **0.6786** | 0.5106 | 0.9933 | 0.7465 | **4.7583** | **3.9375** | 4.6958 |
| GR-DMD ($\tau=0.4$) | 0.4047 | 0.6696 | 0.7869 | 0.9872 | 0.7424 | 4.7125 | 3.9022 | 4.7208 |
| GR-DMD ($\tau=0.5$) | 0.4252 | 0.6774 | 0.7907 | 0.9953 | 0.7421 | 4.7083 | 3.8833 | 4.7058 |

### Key Findings
- **Order-of-Magnitude Throughput Acceleration**: While existing bidirectional baselines require minutes to synthesize short video clips (running at 0.13 ~ 0.77 FPS), FashionChameleon operates at **23.8 FPS** on a single H200 GPU, crossing the practical barrier into real-time 720p interactive video generation.
- **Superiority of In-Context Token Concatenation**: Naive channel-wise concatenation causes ID consistency to degrade sharply (Cur. score plunges to 0.1811 vs. 0.4602 for In-Context), proving that hard channel stacking disrupts pretrained spatial feature maps, whereas multi-modal token attention promotes cleaner semantic disentanglement.
- **Reweighted Gradients Rescue Long Horizons**: Vanilla DMD suffers from compounding artifacts, culminating in distorted limbs and structural melting during 165-frame extrapolation. By concentrating distillation loss gradients on low-aesthetic frames ($\tau=0.2$), motion smoothness reaches 0.9975 with robust motion amplitude (0.8395).
- **Disentangled KV Cache Solves Attention Inertia**: Removing historical video KV eliminates outdated garment persistence, while extracting and disentangling the last historical frame via VAE re-encoding bridges the gap between consecutive garments and guarantees posture continuity.

## Highlights & Insights
- **Unified In-Context Conditioning Without Auxiliary Encoders**: By encoding both reference subject and clothing directly through the backbone's native VAE and concatenating tokens, the model bypasses parameter-heavy adapters, unlocking native cross-modal attention with zero auxiliary parameters.
- **Implicit Transfer Dynamics via Mismatched Triplet Training**: Training on triplets where the reference portrait deliberately wears clothing different from the target input teaches the network to treat garment substitution as an implicit zero-shot transfer task, translating single-garment pairs into interactive multi-garment flexibility.
- **Inference-Time KV Cache Surgery**: By discovering that the root cause of failed garment switching is historical attention bias, the authors resolve the issue entirely during inference via a training-free KV reschedule (refresh + withdraw + decode-encode disentangle).

## Limitations & Future Work
- **Artifacts Under Extreme Motions and Fast Camera Pans**: When scenes feature intense, rapid full-body rotational movements or aggressive camera trajectories, synthesized clothing boundaries can occasionally exhibit flickering or boundary smearing, partly constrained by the underlying Wan2.2 video generation backbone.
- **Garment Category Distribution Coverage**: Although the curated dataset contains 62K high-aesthetic samples, it remains skewed toward standard daily attire (shirts, pants, simple dresses); extreme fashion items, intricate multi-layered costumes, and complex accessories remain challenging.
- **Future Directions**: Scaling up the curated data pipeline to encompass complex layered fashion, integrating more capable base video models, and extending KV cache rescheduling to multi-character and scene-element interactive editing.

## Related Work & Insights
- **vs. Subject-to-Video (Phantom, VACE, MAGREF)**: Prior S2V methods employ bidirectional diffusion that operates on all frames simultaneously, resulting in massive latencies (minutes per clip) and supporting only static, pre-configured conditions. FashionChameleon achieves a 30–180$\times$ speedup (23.8 FPS) via autoregressive distillation and enables dynamic multi-garment interactive switching during rollout.
- **vs. Streaming Video Generation (CausVid, Self-Forcing, LiveAvatar, MotionStream)**: Existing streaming autoregressive works focus exclusively on continuous control streams such as speech audio or mouse trajectory. FashionChameleon is the first to establish streaming autoregressive generation under discrete conditional modifications (clothing swaps), overcoming discrete semantic conflicts via KV cache rescheduling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework for real-time interactive garment-level video customization with elegant KV cache rescheduling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking on HGC-Bench across short, long, and interactive settings with extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous technical motivation, clear analysis of autoregressive attention bias, and lucid explanations.
- Value: ⭐⭐⭐⭐⭐ Tremendous engineering and commercial value for digital commerce, interactive entertainment, and virtual try-on.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Avatar Forcing: Real-Time Interactive Head Avatar Generation for Natural Conversation](../../CVPR2026/human_understanding/avatar_forcing_real-time_interactive_head_avatar_generation_for_natural_conversa.md)
- [\[CVPR 2026\] MimicTalker: A Multimodal Interactive and Memory-Enhanced Framework for Real-Time Dyadic 3D Head Generation](../../CVPR2026/human_understanding/mimictalker_a_multimodal_interactive_and_memory-enhanced_framework_for_real-time.md)
- [\[NeurIPS 2026\] AnyMo: Geometry-Aware Setup-Agnostic Modeling of Human Motion from Monocular RGB Video](https://en.papernotes.org/NeurIPS2026/human_understanding/anymo_geometry-aware_setup-agnostic_modeling_of_human_motion_from_monocular_rgb/)
- [\[CVPR 2026\] ReMoGen: Real-time Human Interaction-to-Reaction Generation via Modular Learning from Diverse Data](../../CVPR2026/human_understanding/remogen_real-time_human_interaction-to-reaction_generation_via_modular_learning_.md)
- [\[AAAI 2026\] RTGaze: Real-Time 3D-Aware Gaze Redirection from a Single Image](https://en.papernotes.org/AAAI2026/human_understanding/rtgaze_real-time_3d-aware_gaze_redirection_from_a_single_image/)

</div>

<!-- RELATED:END -->
