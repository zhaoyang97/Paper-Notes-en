---
title: >-
  [Paper Note] RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution
description: >-
  [ICLR 2027][Image Restoration][Video Super-Resolution] RelayVSR pairs sparse keyframe latent generation from a large diffusion model with a 31.9M Dual-Memory Video Transformer and reinforcement learning post-training (VARO), achieving 29.29 FPS and 13.82 GB peak memory at 1080p on a single A100.
tags:
  - ICLR 2027
  - Image Restoration
  - Video Super-Resolution
  - Large-Small Model Collaboration
  - Streaming Inference
date: 2026-12-19
content_hash: 4ef43cda5783619f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re/) for clean math rendering, diagrams, and cross-venue search.

# RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution

**Conference**: ICLR 2027  
**arXiv**: [2609.37850](https://arxiv.org/abs/2609.37850)  
**Code**: [https://github.com/kopperx/RelayVSR](https://github.com/kopperx/RelayVSR)  
**Area**: Image Restoration  
**Keywords**: video super-resolution, large-small model collaboration, streaming inference, dual-memory transformer, reinforcement learning post-training  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re/](https://en.papernotes.org/ICLR2027/image_restoration/relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re/)  

## TL;DR
RelayVSR delegates sparse keyframe reference latent generation to a one-step distilled large video model, super-resolves every frame with a 31.9M Dual-Memory Video Transformer that reuses persistent keyframe and rolling video memories, and bridges the collaboration gap via Video-Aware Reference Optimization (VARO), reaching 29.29 FPS and 13.82 GB peak GPU memory at 1080p on a single A100.

## Background & Motivation
Real-world video super-resolution (VSR) methods built on pretrained video diffusion models leverage strong generative priors to recover realistic textures and fine details, yet they incur prohibitive compute and memory costs at high output resolutions. Recent streaming approaches attack this bottleneck along two fronts: one-step distillation (such as DOVE and SeedVR2) removes iterative denoising, while local or sparse attention paired with lightweight decoders (such as FlashVSR and SwiftVR) trims per-step overhead. Even after these reductions, however, single-step inference still requires the large generative backbone to process spatiotemporal latents across the entire video sequence, leaving further backbone-level optimizations with diminishing returns.

This raises a fundamental question: does high-quality VSR actually need a large generative model to process every frame? Because consecutive video frames share heavy visual redundancy, invoking a large model only on sparse keyframes and letting a lightweight network propagate those details across intermediate frames amortizes large-model compute over the entire interval. Yet naively cascading the two models exposes a subtle "Collaboration Gap." The lightweight network is trained on reference latents encoded from ground-truth HR keyframes, whereas at inference it consumes references generated from degraded LR keyframes. Even minor texture or color artifacts in a generated keyframe propagate and accumulate across all non-keyframes that reuse it, and optimizing keyframe quality in isolation fails to reflect how those references affect the final super-resolved video.

RelayVSR reframes streaming VSR around system-level collaboration. **Core idea: combine a Sparse Generative Relay—where a one-step distilled large video model generates latent references only on sparse keyframes and a Dual-Memory Video Transformer super-resolves every frame from persistent keyframe and rolling video memories—with Video-Aware Reference Optimization (VARO), which updates the large model via reinforcement learning using full-video rewards from the frozen lightweight network.**

## Method

### Overall Architecture
RelayVSR splits 4x streaming video super-resolution into two asynchronous, collaborating pathways. Given a low-resolution (LR) input stream, a one-step large generative model adapted from Wan2.2-TI2V-5B runs only at sparse keyframes spaced every $\Delta$ frames, emitting reference latents directly without RGB decoding. A 31.9M-parameter Dual-Memory Video Transformer then processes every LR frame sequentially, combining cached keyframe references with recent frame history to predict 4x high-resolution (HR) RGB residuals. During offline post-training, VARO freezes the lightweight VSR network and updates only the large generator through reinforcement learning driven by both a system-level reward on the full super-resolved video and a reference-level reward on decoded keyframes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["LR Input Video<br/>Sample sparse keyframes every Δ frames"] --> S1["Sparse Generative Relay<br/>Wan2.2 flow matching + one-step GAN distillation<br/>Streaming KV-cached reference latents"]
    IN --> S2["Dual-Memory Video Transformer<br/>Persistent keyframe + rolling video memories<br/>Local joint attention for per-frame 4x HR"]
    S1 -->|Reference latents, no RGB decoding| S2
    S2 -->|First-keyframe / dual-endpoint stream| OUT["High-Quality 4x Super-Resolved Video"]
    S1 -.->|Sample candidate reference rollouts| S3["Video-Aware Reference Optimization (VARO)<br/>System-level video + reference-level keyframe rewards<br/>DiffusionNFT updates large model"]
    S2 -.->|Frozen lightweight VSR emits full video| S3
    S3 -.->|Policy update| S1
```

### Key Designs

**1. Sparse Generative Relay: amortizing large-model compute over sparse keyframes**

To avoid running a 5B-scale generative backbone on every frame, RelayVSR invokes the large generator only at sparse keyframe indices $1, 1+\Delta, 1+2\Delta, \dots$ and passes the resulting reference latents directly into the lightweight VSR network, skipping VAE RGB decoding at inference. The generator adapts a frozen Wan2.2-TI2V-5B backbone via a learned LR projection and rank-512 LoRA adapters (1.32B trainable parameters in total) in two stages. Stage 1 encodes each HR keyframe independently with the frozen VAE encoder and fine-tunes the model with a flow-matching objective under a block-causal temporal mask spanning the current and recent 4 keyframes. Stage 2 distills the adapted generator into a one-step model using a latent MSE reconstruction loss combined with a relativistic adversarial loss (RSGAN), supervised by a trainable pooling discriminator over frozen Wan intermediate features with feature-space R1 regularization.

At inference, the one-step generator maintains a rolling KV cache over recent keyframes for streaming generation and supports two operating modes. In first-keyframe mode, the lightweight network conditions only on the interval's left keyframe and causal LR context, incurring zero future-frame input wait. In dual-endpoint mode, it conditions on both left and right keyframe references, trading a bounded $\Delta$-frame input lookahead for stronger detail preservation across the interval. Amortizing large-model calls by a factor of $\Delta$ yields dramatic gains in both throughput and peak GPU memory.

**2. Dual-Memory Video Transformer: reusing sparse references alongside local temporal context**

The lightweight VSR network must simultaneously pull fine generative textures from keyframes up to $\Delta$ frames away and track fast frame-to-frame motion to avoid temporal flicker. RelayVSR implements this network as a 10-block, width-512 Dual-Memory Video Transformer with 31.9M trainable parameters. A convolutional LR encoder downsamples the LR frame by 4x to match the exact spatial grid of the 16x-downsampled 4x HR VAE reference latents, and the output head uses PixelShuffle $\times 16$ to predict an RGB residual added to the bicubic-upsampled LR frame.

Inside the Transformer, two separate layer-wise K/V caches serve distinct roles: a persistent keyframe memory and a rolling video memory. Each reference latent undergoes independent spatial self-attention with spatial-only RoPE and no left/right endpoint role encoding. Because its layer-wise K/V depend solely on reference content, each reference is encoded once and reused across every frame in the interval, and the cached right endpoint seamlessly becomes the next interval's left endpoint with zero recomputation. Meanwhile, the rolling video memory stores K/V of recent frames with negative relative temporal RoPE offsets and updates after each frame. At every layer, current-frame queries jointly attend to both memories and current-frame features in a single grouped-query attention (GQA) softmax:

$$a_t = \operatorname{Attn}\!\left(Q_t, [K_t^r; K_t^v], [V_t^r; V_t^v]\right)$$

Because sparse references sit farther away in time than neighboring frames, attention uses asymmetric local spatial neighborhoods: a wide $48\times 48$ token window when reading reference memory to accommodate larger displacements, and a compact $24\times 24$ window over the 2-frame video memory to keep compute low. The network is trained from scratch on ground-truth HR keyframe latents while randomly dropping the right reference with probability 0.25 so one set of weights supports both streaming modes.

**3. Video-Aware Reference Optimization (VARO): closing the collaboration gap with full-video feedback**

Training the lightweight network on ground-truth references and distilling the large model purely on keyframe objectives leaves a mismatch: subtle color shifts or texture hallucinations in generated references propagate across all intermediate frames. VARO closes this gap during post-training by freezing the lightweight network $\phi^\star$ and updating only the one-step large generator via online reinforcement learning. On each 46-frame training clip (with keyframes at frames 1, 16, 31, and 46 forming three dual-endpoint intervals), the sampling policy draws four candidate reference sequences, rolls each through the frozen lightweight network to produce a full super-resolved video, and scores it with a dual-level reward:

$$R_{\mathrm{total}} = \lambda_{\mathrm{sys}}\widetilde{R}_{\mathrm{sys}}(\hat{Y}, Y) + \lambda_{\mathrm{ref}}\widetilde{R}_{\mathrm{ref}}(\hat{Z}, Y_{\mathcal{K}})$$

The system-level reward $R_{\mathrm{sys}}$ evaluates the complete emitted video via negative all-frame RGB $L_1$ error, DOVER++ technical video quality, MUSIQ sampled every 4 frames, and negative optical-flow warping error between consecutive frames (weights 0.40, 0.25, 0.25, 0.10), directly penalizing non-keyframe degradation and seams across reference updates. The reference-level reward $R_{\mathrm{ref}}$ decodes the generated latents through the frozen VAE decoder and evaluates keyframe RGB $L_1$, keyframe MUSIQ, and inter-keyframe optical-flow warping error (weights 0.50, 0.40, 0.10), combined with level weights $(\lambda_{\mathrm{sys}}, \lambda_{\mathrm{ref}}) = (1.00, 0.25)$.

Policy updates follow DiffusionNFT without likelihood estimation: rewards are group-centered per clip, divided by batch standard deviation, and clipped into weights $r \in [0, 1]$. At the fixed noise endpoint $\tau = 1$ with velocity target $v = \epsilon - \hat{Z}$, VARO minimizes:

$$\mathcal{L}_{\mathrm{VARO}} = \mathbb{E}\!\left[r\|v_\theta^+ - v\|_2^2 + (1-r)\|v_\theta^- - v\|_2^2\right]$$

where $v_\theta^\pm = v_{\mathrm{samp}} \pm \beta(v_\theta - v_{\mathrm{samp}})$. Pairing downstream video feedback with direct decoded-keyframe supervision prevents reference drift without sacrificing per-keyframe sharpness, while keeping inference strictly one-step with zero extra latency.

### A Worked Example
Consider streaming a 1080p, 30 FPS video in dual-endpoint mode ($\Delta = 15$) across frames 1 to 16. When frame 1 arrives, the large generator produces reference latent $\hat{z}_1$ in one step and caches its 10-layer spatial self-attention K/V in the persistent keyframe memory. Once frame 16 arrives (at most 0.500 s of input wait at 30 FPS), the large generator uses its rolling KV cache to emit $\hat{z}_{16}$ and caches it as well. The 31.9M lightweight network then super-resolves frames 1 through 15 one by one: each frame queries $\hat{z}_1$ and $\hat{z}_{16}$ within a $48\times 48$ window for fine generative textures and queries the previous frame in the rolling video memory within a $24\times 24$ window for smooth motion, emitting 4x RGB residuals. Moving to frames 16 through 31, the cached K/V of $\hat{z}_{16}$ is immediately reused as the new left endpoint, so the large model only runs once more for frame 31—yielding 29.29 FPS model throughput and 0.327 s first-frame model latency over 201 frames at 1080p.

### Loss & Training
Training uses roughly 0.5M videos and 1M images degraded with the RealBasicVSR pipeline, run on 16 GPUs in BF16 precision. First, the Wan2.2-TI2V-5B LoRA ($r=512, \alpha=512$) and LR projection undergo 75K flow-matching steps (8-frame clips / single images at global batch sizes 32 / 96, $704\times 1280$ HR crops, AdamW at $2\times 10^{-5}$), followed by 5K steps of one-step RSGAN distillation (adversarial weight 0.1, feature-space R1 weight 1,000, LR $10^{-5}$, EMA 0.999). The lightweight VSR network trains from scratch for 60K steps with all-frame $L_1 + 0.1\,\mathrm{LPIPS}$ (16-frame clips, $1024\times 1536$ crops, batch size 64, LR $10^{-4}$, EMA 0.9995). Finally, VARO freezes the lightweight network and updates the one-step generator for 2,000 steps (2 clips of 46 frames = 8 rollouts per step, LR $5\times 10^{-6}$, $\beta = 1$, sampling-policy EMA $\eta_i = \min(0.001 i, 0.5)$).

## Key Experimental Results

### Main Results
Full-video 4x VSR evaluation on three synthetic benchmarks (REDS30, UDM10, YouHQ40) and real-world VideoLQ (RelayVSR uses dual-endpoint mode with $\Delta = 15$; FlashVSR denotes Tiny v1.1):

| Dataset | Metric | Ours (RelayVSR) | FlashVSR | SwiftVR | DOVE | SeedVR2 |
|---------|--------|-----------------|----------|---------|------|---------|
| REDS30 | PSNR ↑ / SSIM ↑ | 22.77 / 0.5874 | 21.41 / 0.5399 | 21.33 / 0.5234 | 23.28 / **0.6103** | 22.17 / 0.5860 |
| REDS30 | LPIPS ↓ / DOVER ↑ | 0.3051 / **0.4010** | 0.3311 / 0.3477 | 0.3564 / 0.3893 | 0.3773 / 0.3337 | 0.3158 / 0.3679 |
| UDM10 | PSNR ↑ / SSIM ↑ | 25.94 / **0.7545** | 24.41 / 0.7008 | 25.41 / 0.7213 | 26.39 / 0.7504 | 25.99 / 0.7313 |
| UDM10 | LPIPS ↓ / MUSIQ ↑ / DOVER ↑ | 0.2171 / **65.32** / 0.5448 | 0.2528 / 64.24 / **0.5507** | 0.2640 / 64.55 / 0.4744 | 0.2341 / 60.30 / 0.4996 | **0.2150** / 58.49 / 0.5013 |
| YouHQ40 | PSNR ↑ / LPIPS ↓ / DOVER ↑ | 23.19 / **0.2569** / **0.7313** | 22.68 / 0.2742 / 0.6916 | 23.08 / 0.2912 / 0.6877 | **24.29** / 0.2920 / 0.6649 | 23.66 / 0.2726 / 0.6709 |
| VideoLQ | NIQE ↓ / MUSIQ ↑ / DOVER ↑ | 4.4729 / **51.26** / **0.5488** | **3.9488** / 50.73 / 0.5339 | 4.4435 / 50.46 / 0.4957 | 5.0218 / 44.91 / 0.4972 | 4.7326 / 41.68 / 0.4455 |

Model-computation efficiency on 201-frame 4x VSR using a single NVIDIA A100-80GB (excluding input wait and external I/O):

| Method | 1080p FPS ↑ | Peak Mem. (GB) ↓ | First Output (s) ↓ | 2160p (4K) FPS ↑ / Mem. (GB) ↓ |
|--------|-------------|------------------|--------------------|--------------------------------|
| DOVE | 0.56 | 41.08 | 356.801 | 0.152 / 42.11 |
| SeedVR2-3B | 0.79 | 73.89 | 255.199 | 0.145 / 61.46 |
| Stream-DiffVSR | 0.85 | 25.92 | 0.705 | 0.169 / 44.39 |
| FlashVSR (Tiny v1.1) | 7.80 | 24.45 | 2.830 | 1.302 / 67.99 |
| SwiftVR | 23.48 | 31.36 | 1.107 | 5.773 / 65.26 |
| RelayVSR (dual-endpoint, $\Delta=15$) | 29.29 | 13.82 | 0.327 | 8.230 / 24.25 |
| RelayVSR (first-keyframe, $\Delta=15$) | **35.89** | **13.72** | **0.183** | **10.050** / **23.86** |

### Ablation Study
Memory ablation (pre-VARO) and VARO reward ablation on UDM10 ($\Delta = 15$, dual-endpoint; MS denotes VBench motion smoothness):

| Group | Config | All MUSIQ ↑ | Key MUSIQ ↑ | DOVER ↑ | MS ↑ | Note |
|-------|--------|-------------|-------------|---------|------|------|
| Memory | Video memory only | 56.80 | — | 0.4760 | **0.9911** | Lacks generative priors; sharp perceptual drop |
| Memory | Ref. memory only | 63.65 | — | 0.5110 | 0.9769 | Strong detail boost, but weaker temporal smoothness |
| Memory | Dual memory (full lightweight, pre-VARO) | 63.72 | 64.05 | 0.5290 | 0.9830 | Balances generative texture and temporal coherence |
| VARO | Reference-level reward only | 64.20 | 64.95 | 0.5355 | 0.9838 | Boosts keyframes more than full-video quality |
| VARO | System-level reward only | 64.86 | 64.42 | 0.5400 | 0.9851 | Stronger full-video quality, weaker keyframe MUSIQ |
| VARO | Full VARO (dual-level rewards) | **65.32** | **65.18** | **0.5448** | **0.9900** | Best across all four metrics |

### Key Findings
- **Clear division of labor between the two memories**: Removing reference memory drops MUSIQ by 6.92 points (63.72 to 56.80), confirming that sparse generative priors drive high-frequency detail; removing rolling video memory barely changes single-frame MUSIQ (63.65 vs. 63.72) but lowers DOVER by 0.0180 and motion smoothness from 0.9830 to 0.9769, showing its necessity for temporal continuity.
- **Dual-level rewards outperform either level alone**: Reference-level feedback yields higher keyframe MUSIQ than system-level feedback (64.95 vs. 64.42), whereas system-level feedback produces better all-frame MUSIQ (64.86), DOVER (0.5400), and MS (0.9851). Combining both improves every metric simultaneously, pushing all-frame MUSIQ to 65.32, keyframe MUSIQ to 65.18, and MS to 0.9900.
- **Diminishing returns beyond $\Delta = 15$**: In dual-endpoint mode, raising $\Delta$ from 5 to 15 lifts 1080p throughput from 18.10 to 29.29 FPS while UDM10 LPIPS rises only modestly (0.2115 to 0.2171) and DOVER dips slightly (0.5530 to 0.5448). Pushing $\Delta$ to 25 adds only 4.84 FPS while degrading LPIPS to 0.2370 and DOVER to 0.5140.
- **Long-video and blind user study validation**: On LongVSR60 (60 single-shot videos of ~1,000 frames), RelayVSR leads in DOVER (0.5911). In a blind pairwise GSB user study (12 participants, 36 videos), RelayVSR decisively beats DOVE (+53.6%), SeedVR2 (+46.8%), SparkVSR (+43.9%), and SwiftVR (+26.7%) on overall quality, matches FlashVSR (-3.3%) on overall preference while outperforming it in content fidelity (+9.0%) and temporal stability (+17.0%) at 3.76x throughput and 43.5% lower peak memory.

## Highlights & Insights
- **System-level workload partitioning over backbone squeezing**: Rather than pushing sparse attention further inside a per-frame diffusion model, RelayVSR exploits temporal redundancy to run the 5B model only at sparse keyframes, winning on both FPS and peak memory from 720p up to 4K.
- **Role-agnostic persistent reference reuse**: Omitting left/right endpoint role embeddings from reference tokens allows the right endpoint's cached layer-wise K/V to become the next interval's left endpoint with zero extra compute, naturally smoothing transitions across interval boundaries.
- **Treating the collaboration gap as black-box RL alignment**: Instead of backpropagating through an entire multi-frame video cascade, VARO freezes the lightweight executor and optimizes the large reference generator with DiffusionNFT using full-video rewards—a clean recipe transferable to other large-small streaming pipelines such as video editing, frame interpolation, and real-time neural rendering.

## Limitations & Future Work
- **Fixed keyframe interval and lookahead latency**: A static interval $\Delta$ cannot adapt to abrupt scene cuts or rapid motion, and dual-endpoint mode requires up to 0.500 s of input wait at 30 FPS for the right keyframe to arrive.
- **Large-model memory footprint**: Even with sparse invocation, keeping a 5B video generator resident consumes 13.82 GB at 1080p and 24.25 GB at 4K on an A100; quantization or smaller reference generators are needed for consumer or edge GPUs.
- **No inference-time reference reliability estimation**: The lightweight network trusts all generated references equally; pairing VARO with confidence-aware memory gating or dynamic keyframe refreshes could further suppress error propagation on severely degraded inputs.

## Related Work & Insights
- **vs FlashVSR / SwiftVR**: Both accelerate streaming one-step VSR via local sparse or shifted-window attention inside the large model, which still processes every frame's spatiotemporal latents. RelayVSR reduces large-model calls by $\Delta\times$, delivering 3.76x FlashVSR's and 1.25x SwiftVR's 1080p throughput with markedly lower memory, at the cost of bounded lookahead in dual-endpoint mode.
- **vs SparkVSR / DAM-VSR**: Both also condition on super-resolved keyframes as appearance references, but still rely on a heavy video diffusion model to synthesize the full sequence. RelayVSR hands per-frame reconstruction to a 31.9M dual-memory Transformer directly in latent space, unlocking real-time 1080p streaming.
- **vs PS-SR**: PS-SR splits computation along denoising steps (large model for initial denoising, small model for refinement) while still running the large model over the whole video; RelayVSR splits along the temporal axis and introduces VARO to curb cascade error accumulation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean sparse-relay and dual-memory architecture, elevated by framing the large-small collaboration gap as dual-level RL alignment (VARO).
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across synthetic, real-world, 1,000-frame streaming videos, multi-resolution efficiency, ablations, and a blind user study, with transparent reporting of lookahead wait.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, complete architectural and training specifications, and tightly aligned figures and tables.
- Value: ⭐⭐⭐⭐⭐ Near-30 FPS 1080p generative VSR within 13.8 GB VRAM has strong practical impact, and the VARO post-training paradigm generalizes broadly to streaming large-small vision systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] MambaVF: State Space Model for Efficient Video Fusion](mambavf_state_space_model_for_efficient_video_fusion.md)
- [\[CVPR 2026\] TextOVSR: Text-Guided Real-World Opera Video Super-Resolution](../../CVPR2026/image_restoration/textovsr_text-guided_real-world_opera_video_super-resolution.md)
- [\[ICLR 2026\] Improved Adversarial Diffusion Compression for Real-World Video Super-Resolution](../../ICLR2026/image_restoration/improved_adversarial_diffusion_compression_for_real-world_video_super-resolution.md)
- [\[ICLR 2027\] BAM! Bayesian Anything Model: a foundation model for generative computational imaging](bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag.md)
- [\[CVPR 2026\] Rethinking Diffusion Model-Based Video Super-Resolution: Leveraging Dense Guidance from Aligned Features](../../CVPR2026/image_restoration/rethinking_diffusion_model-based_video_super-resolution_leveraging_dense_guidanc.md)

</div>

<!-- RELATED:END -->
