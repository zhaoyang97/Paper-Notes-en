---
title: >-
  [Paper Note] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation
description: >-
  [ICLR 2027][Video Generation][Autoregressive Video Generation] Radian augments on-policy DMD with multi-level frozen VFM adversarial supervision on sparsely decoded RGB frames, improving 4-step, 1-step, and 60-second Wan2.1-1.3B generation with zero inference overhead.
tags:
  - ICLR 2027
  - Video Generation
  - Autoregressive Video Generation
  - Distribution Matching Distillation
  - Representation Adversarial Distillation
date: 2026-12-19
content_hash: e11844fa2aeb7a74
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/) for clean math rendering, diagrams, and cross-venue search.

# Enhancing Autoregressive Video Generation via Representation Adversarial Distillation

**Conference**: ICLR 2027  
**arXiv**: [2609.40037](https://arxiv.org/abs/2609.40037)  
**OpenReview**: [https://openreview.net/forum?id=usS4ezuqQp](https://openreview.net/forum?id=usS4ezuqQp)  
**Paper**: [Project Page](https://rslinfy.github.io/Radian-Project-Page)  
**Area**: Video Generation  
**Keywords**: Autoregressive Video Generation, Distribution Matching Distillation, Representation Adversarial Distillation, Visual Foundation Model, Few-Step Generation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/](https://en.papernotes.org/ICLR2027/video_generation/enhancing_autoregressive_video_generation_via_representation_adversarial_distill/)  

## TL;DR
Radian introduces a representation-space adversarial distillation framework that complements on-policy Distribution Matching Distillation (DMD) with real-data adversarial supervision over multi-level frozen DINOv2 features of sparsely decoded RGB frames, achieving state-of-the-art 4-step chunk-wise (0.8444 VBench Total, 0.8033 VideoAlign Total), 1-step frame-wise, and 60-second long-video (0.8041 VBench-Long Total) performance on Wan2.1-1.3B without adding inference cost.

## Background & Motivation
Streaming video applications such as interactive world models, real-time audio-visual avatars, and online video editing require causal generators that synthesize continuous frames at low latency. Recent few-step autoregressive distillation methods—including CausVid, Self Forcing, and Causal Forcing—combine KV-cached block-wise generation with on-policy Distribution Matching Distillation (DMD) on the student's own rollouts to bridge the training-inference gap. Even so, under tight denoising budgets, subtle artifacts introduced in early temporal blocks are fed back as conditioning context for later blocks, accumulating into blurred details, structural drift, and unstable motion over long horizons.

A deeper bottleneck lies in where supervision is applied. DMD aligns student and teacher distributions via score differences in diffusion latent space and never directly supervises the perceptual realism of decoded RGB videos. Meanwhile, adversarial video distillation methods such as APT, AAPT, and One Forcing (DiT-GAN) introduce real-data discriminators but operate on VAE latents or internal DiT denoising features. Because those internal spaces lie close to the diffusion space used by DMD, their adversarial gradients overlap or conflict with score distillation; moreover, bypassing RGB decoding blinds the discriminator to texture blur, flickering, and VAE decoding artifacts.

This paper brings frozen external visual foundation model (VFM) discrimination into causal video distillation, paired with sparse decoding and staged calibration to keep memory bounded and optimization stable. **Core idea: retain on-policy DMD to anchor the student to the teacher's generative prior, while adding real-data adversarial supervision over multi-level frozen DINOv2 features of sparsely decoded RGB rollout frames, injecting perceptual and semantic gradients largely orthogonal to DMD with zero inference overhead.**

## Method

### Overall Architecture
Radian improves the perceptual fidelity and long-horizon stability of a causal student generator (Wan2.1-T2V-1.3B) while leaving its inference architecture and denoising budget untouched. Training proceeds through three sequential stages: causal ODE initialization establishes a stable few-step solver, DMD stabilization with discriminator calibration adapts the student to its own rollout history while warming up the discriminator under a closed gradient gate, and joint representation adversarial distillation optimizes latent-space DMD together with decoded RGB representation-space adversarial loss. After training, the teacher, fake-score model, frozen VFM, and discriminator heads are all discarded.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Text prompt + Gaussian noise"] --> B["Three-Stage Training & Sanity Gate<br/>ODE init → DMD + D calibration → Joint distillation"]
    B --> C["Causal Student AR Rollout<br/>KV-cached block-wise latent sequence"]
    C --> D["On-Policy DMD Branch<br/>Frozen teacher vs. fake-score latent alignment"]
    subgraph E["Sparse Decoding & Multi-Level Dense Discrimination"]
        direction TB
        E1["Sample M frames without replacement<br/>Decode local latent neighborhoods via frozen VAE"]
        E2["Extract multi-level frozen VFM features<br/>Broadcast global readout onto spatial tokens"]
        E3["Lightweight Conv1d dense heads<br/>Hinge adversarial loss vs. real frames"]
        E1 --> E2 --> E3
    end
    C --> E1
    D --> F["Joint Objective Updates Student<br/>Drop auxiliary modules at inference"]
    E3 --> F
```

### Key Designs

**1. Three-Stage Training & Sanity Gate: stabilize causal rollouts and calibrate the discriminator before joint optimization**

Passing gradients from an uninitialized discriminator directly into an autoregressive video generator quickly destabilizes early causal modeling. Radian separates training into three stages: Stage I initializes the causal student by regressing intermediate states along precomputed ODE trajectories to their clean endpoints (compatible with both bidirectional-teacher Self Forcing initialization and autoregressive-teacher Causal Forcing initialization). Stage II runs 200 iterations of on-policy DMD so the student adapts to its own generated history, while warming up the discriminator on real videos and detached decoded student rollouts with a sanity gate ($g_t = 0$) blocking adversarial gradients to the generator. Once calibrated, Stage III sets $g_t = 1$ and lowers learning rates to jointly refine the student under both objectives.

During joint training, DMD and adversarial losses are evaluated on separate on-policy rollouts sampled from the same student. DMD anchors the generator to the frozen 14B teacher's prior and text conditioning, while the adversarial branch pulls decoded outputs away from low-quality, drifted, or distorted modes toward the real-data distribution.

**2. Sparse Decoding & Multi-Level Dense Discrimination: backpropagate pixel-space perceptual signals at low memory cost**

Decoding an entire 81-frame rollout through a frozen VAE and VFM with gradients enabled would incur prohibitive activation memory. Radian instead samples $M = 8$ latent positions uniformly without replacement out of 21 latent frames and maps each sampled index to its normalized temporal coordinate in an independently sampled real video (latent index $i$ maps to RGB frame $4i$ for 81-frame clips). For each sampled position, only a short local latent neighborhood is decoded through the frozen VAE to obtain its center RGB frame, followed by shared stochastic spatial augmentation (probability 0.5 square crop of side 64, 128, or 192 pixels) and resizing to $518 \times 518$. Aligning only relative temporal positions across independent real and generated videos forces the discriminator to capture distribution-level realism.

The default frozen DINOv2-S/14 encoder extracts multi-level spatial tokens from the patch-input branch and transformer blocks $\{6, 8, 10, 11\}$. At each level, the global CLS readout is broadcast-added to every spatial patch token so local features carry global semantic context. Each level feeds an independent lightweight unconditional head—built from spectrally normalized Conv1d layers, local virtual-group normalization, LeakyReLU, and a circularly padded kernel-9 residual block scaled by $1/\sqrt{2}$—producing dense spatial logits trained with hinge loss. Generator updates maximize the mean fake logit across sampled frames, levels, and tokens:

$$\mathcal{L}_{\mathrm{adv}}^{\Phi} = -\mathbb{E}_{\hat{\mathbf{z}}\sim p_{\theta}^{\mathrm{AR}}}\left[\left\langle H_{\psi}\left(\mathcal{R}_{\Phi}\left(\mathcal{D}_{\mathrm{VAE}}(\hat{\mathbf{z}})\right)\right)\right\rangle\right]$$

Student outputs are detached during discriminator updates, whereas generator updates freeze the discriminator heads while keeping gradients active through the VFM, preprocessing, and VAE decoder with activation checkpointing. Keeping the discriminator unconditional forces it to rely purely on visual evidence, leaving prompt adherence to the conditional generator and DMD.

**3. Cross-Backbone Representation Space Analysis: why compact external image VFMs best complement DMD**

Holding the causal student, on-policy DMD objective, and inference budget fixed, the authors systematically compare three families of frozen discriminator feature spaces: image VFMs (DINOv2, DINOv3, SigLIP2), video VFMs (V-JEPA 2.1, VideoMAE, and hybrid DINOv2+VideoMAE), and diffusion-internal features (DiT-GAN using noisy latents with shared timestep and noise passed through the frozen Wan-14B teacher). Gradient analysis reveals that DiT-GAN gradients are strongly coupled with DMD, largely reinforcing directions already present in latent distillation. In contrast, external VFM gradients are nearly orthogonal with comparable scale—for instance, in a diagnostic VideoMAE run over 127 updates, the GAN-DMD gradient cosine similarity is $-0.0234 \pm 0.0534$ with a median norm ratio of 0.8381.

Comparing external encoders further shows that video VFMs regularize temporal uncertainty primarily by suppressing motion amplitude, whereas compact image VFMs preserve dynamic motion while catching spatial rendering artifacts. Within DINOv2, scaling from ViT-S to ViT-L/G hurts overall balance because larger backbones learn increasingly invariant semantic representations that discard local appearance cues.

### Loss & Training
In Stage III, the generator minimizes $\mathcal{L}_{\mathrm{Radian}}(t) = \lambda_{\mathrm{DMD}}\mathcal{L}_{\mathrm{DMD}} + g_t\lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}^{\Phi}$ with $\lambda_{\mathrm{DMD}} = \lambda_{\mathrm{adv}} = 1$. The student is a causal Wan2.1-T2V-1.3B network, distilled from a frozen bidirectional Wan2.1-T2V-14B teacher (CFG scale 3.0 during distillation; CFG disabled at student inference) alongside a trainable 1.3B fake-score network.

All runs train on a 40K captioned-video dataset (81 frames at $832 \times 480$, 16 FPS) across 8 NVIDIA B300 GPUs using bfloat16, hybrid FSDP, and activation checkpointing. Every five outer iterations perform one generator update and four fake-score/discriminator updates. Default 4-step chunk-wise training runs 200 iterations in Stage II (generator LR $2\times 10^{-6}$, discriminator LR $3\times 10^{-5}$) and 600 iterations in Stage III (generator LR $5\times 10^{-7}$, discriminator LR $3\times 10^{-6}$, EMA 0.99), with fake-score LR fixed at $4\times 10^{-7}$. One-step frame-wise training ($1^\dagger$ NFE, using 4-step First-Frame Enhancement) runs 500 DMD-only iterations plus 100 calibration iterations before joint training; 60-second generation directly plugs the 4-step Radian checkpoint into Rolling Forcing inference with no additional long-video training.

## Key Experimental Results

### Main Results
All quantitative evaluations use 946 prompts at $832 \times 480$ resolution and 16 FPS, averaged over the same 15 random inference seeds. Below are the headline comparisons across 4-step chunk-wise (81 frames), 1-step frame-wise (81 frames, $1^\dagger$ with First-Frame Enhancement), and 60-second long-horizon (957 frames) generation:

| Setting / Benchmark | Method | NFE | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | Imaging ↑ | VideoAlign Total ↑ |
|---|---|---|---|---|---|---|---|---|
| 4-step Chunk-wise (5s) | Self Forcing | 4 | 0.8393 | 0.8471 | 0.8082 | 0.6972 | 0.6995 | 0.4995 |
| 4-step Chunk-wise (5s) | Causal Forcing | 4 | 0.8400 | 0.8495 | 0.8019 | **0.8694** | 0.6993 | 0.2663 |
| 4-step Chunk-wise (5s) | Salt | 4 | 0.8434 | 0.8548 | 0.7982 | 0.7926 | 0.7034 | 0.3936 |
| 4-step Chunk-wise (5s) | DiT-GAN | 4 | 0.8411 | 0.8483 | **0.8122** | 0.5954 | 0.6984 | 0.4327 |
| 4-step Chunk-wise (5s) | Radian (CD init) | 4 | 0.8439 | **0.8550** | 0.7993 | 0.7972 | 0.7037 | 0.3979 |
| 4-step Chunk-wise (5s) | **Radian (Ours)** | 4 | **0.8444** | 0.8541 | 0.8054 | 0.8056 | **0.7148** | **0.8033** |
| 1-step Frame-wise (5s) | Causal Forcing++ | $1^\dagger$ | 0.8383 | 0.8473 | 0.8025 | - | - | -0.1813 |
| 1-step Frame-wise (5s) | One Forcing | $1^\dagger$ | 0.8415 | **0.8533** | 0.7943 | - | - | 0.0448 |
| 1-step Frame-wise (5s) | **Radian (Ours)** | $1^\dagger$ | **0.8417** | 0.8511 | **0.8040** | - | - | **0.2563** |
| 60s Long-Horizon | Rolling Forcing | 5 | 0.7805 | 0.8191 | **0.6260** | 0.4532 | 0.7075 | - |
| 60s Long-Horizon | **Radian (Ours)** | 4 | **0.8041** | **0.8511** | 0.6160 | **0.6741** | **0.7194** | - |

Under 4-step chunk-wise generation, Radian reaches VideoAlign sub-scores of 0.2134 VQ, 0.2094 MQ, and 0.3805 TA, far ahead of Self Forcing (0.0695 / 0.0616 / 0.3683) and DiT-GAN (-0.0242 / 0.0855 / 0.3715). Under 1-step frame-wise generation, One Forcing attains a competitive VBench Quality score but suffers from rapid flickering, unintended zoom-ins, and structural deformations; Radian raises VideoAlign Total from 0.0448 to 0.2563 and Text Alignment from 0.3168 to 0.4105.

### Ablation Study
The table below consolidates the controlled ablations over representation space (Table 2), DINOv2 encoder size (Table 3), and feature-layer depth (Table 4):

| Ablation Axis | Config | VBench Total ↑ | Quality ↑ | Semantic ↑ | Dynamic ↑ | VideoAlign Total ↑ | Note |
|---|---|---|---|---|---|---|---|
| Representation | DINOv2-S/14 (default) | **0.8444** | **0.8541** | 0.8054 | **0.8056** | **0.8033** | Best overall balance, stable gradients |
| Representation | DINOv3-S/16 | 0.8401 | 0.8498 | 0.8012 | 0.7685 | 0.8006 | Highest MQ (0.2937), aggressive updates |
| Representation | SigLIP2-B/16 | 0.8391 | 0.8475 | 0.8052 | 0.6343 | 0.6226 | Semantics-heavy, less sensitive to artifacts |
| Representation | V-JEPA 2.1-B | 0.8360 | 0.8430 | 0.8078 | 0.5991 | 0.5892 | Highest TA (0.4119), dampens motion |
| Representation | VideoMAE | 0.8372 | 0.8436 | 0.8115 | 0.5213 | 0.5888 | Strong semantics/color, lowest dynamics |
| Representation | DINOv2 + VideoMAE | 0.8434 | 0.8525 | 0.8070 | 0.6593 | 0.4485 | Best Multi-Obj (0.8652), lower VideoAlign |
| Representation | DiT-GAN (Wan-14B) | 0.8411 | 0.8483 | **0.8122** | 0.5954 | 0.4327 | Coupled with DMD, negative VQ (-0.0242) |
| Encoder Size | DINOv2-S/14 | **0.8444** | **0.8541** | **0.8054** | - | 0.8033 | Best overall balance |
| Encoder Size | DINOv2-B/14 | 0.8322 | 0.8404 | 0.7993 | - | **0.8910** | Higher VideoAlign, clear VBench drop |
| Encoder Size | DINOv2-L/14 | 0.8301 | 0.8366 | 0.8042 | - | 0.3686 | Overly invariant semantics lose local detail |
| Encoder Size | DINOv2-G/14 | 0.8387 | 0.8475 | 0.8035 | - | 0.3257 | Noisier gradients, sharp VideoAlign drop |
| Feature Layers | 1 layer $\{11\}$ | 0.8182 | 0.8206 | **0.8085** | - | 0.6747 | Overemphasizes invariant high-level semantics |
| Feature Layers | 2 layers $\{6,11\}$ | 0.8283 | 0.8389 | 0.7859 | - | 0.6586 | Insufficient multi-level coverage |
| Feature Layers | 4 layers $\{6,8,10,11\}$ | **0.8444** | **0.8541** | 0.8054 | - | **0.8033** | Optimal structure, semantics, and detail |
| Feature Layers | 8 layers $\{2,4,6..11\}$ | 0.8381 | 0.8469 | 0.8026 | - | 0.7228 | Redundant early textures give diminishing returns |

### Key Findings
- **External VFMs clearly outperform diffusion-internal discrimination**: DiT-GAN yields the lowest VideoAlign Total (0.4327, with -0.0242 VQ), whereas DINOv2-S raises it to 0.8033, confirming that decoded RGB discrimination in an external feature space captures rendering artifacts missed by latent distillation.
- **Compact encoders and mid-to-deep multi-level features work best**: Scaling DINOv2 from S to L/G degrades VBench and VideoAlign (mirroring ADD's finding that ViT-S beats ViT-L), while 4 transformer layers ($\{6,8,10,11\}$ plus patch-input features) form an inverted-U optimum between semantic-only 1-layer and texture-heavy 8-layer supervision.
- **Short-horizon quality refinement transfers directly to 60-second rollouts**: Without any long-video fine-tuning, plugging 4-step Radian into Rolling Forcing raises VBench-Long Total from 0.7805 to 0.8041 with fewer steps (4 vs. 5 NFE) and boosts Dynamic Degree from 0.4532 to 0.6741, demonstrating that suppressing low-quality per-block modes curbs autoregressive error accumulation.

## Highlights & Insights
- **Complementary supervision with zero inference overhead**: The VAE decoding path, frozen VFM, and dense discriminator heads exist strictly during training, allowing the student to gain substantial perceptual and motion improvements without altering latency or deployment architecture.
- **Rigorous representation-space analysis grounded in gradient geometry**: Rather than treating DINOv2 as an ad hoc plug-in, the paper systematically benchmarks image VFMs, video VFMs, and diffusion-internal features under one protocol, connecting empirical trade-offs to GAN-DMD gradient orthogonality and multi-level Jacobian null-space shrinkage.
- **Reusable sparse-decoding and gated-calibration recipe**: Uniformly decoding 8 local neighborhoods per rollout together with Stage II discriminator calibration under a closed generator gate offers a practical template transferable to latent-space streaming distillation in audio, 3D, or multimodal generation.

## Limitations & Future Work
- **Missing sensitivity ablations on training mechanics**: While representation backbones, encoder sizes, and layer depths are thoroughly ablated, the paper omits quantitative ablations on sampled frame count $M$, Stage II calibration length, conditional vs. unconditional discriminators, and adversarial weight schedules.
- **Suboptimal fusion of image and video VFMs**: Combining DINOv2 and VideoMAE reaches the highest Multi-Object score (0.8652) but drops VideoAlign Total from 0.8033 to 0.4485, showing that balancing gradient scales across heterogeneous spatial and temporal discriminators remains open and requires per-encoder calibration.
- **Public benchmarks limited to one 1.3B open backbone**: All public quantitative tables evaluate Wan2.1-1.3B (with only a brief appendix note on consistent gains for an internal proprietary model); validating on larger causal generators and pairing with explicit long-term spatial memory are promising next steps.

## Related Work & Insights
- **vs Self Forcing / Causal Forcing / Salt**: These methods improve causal DMD through on-policy rollouts and cache alignment, but remain restricted to latent-space teacher score matching; Radian layers decoded-frame VFM adversarial supervision on top, boosting VideoAlign substantially across different ODE initializations.
- **vs APT / AAPT / One Forcing (DiT-GAN)**: While also using adversarial distillation for few-step video synthesis, they discriminate on latents or internal DiT features that couple strongly with DMD and miss pixel-space artifacts; Radian's sparse RGB decoding into an external VFM yields cleaner frames and less flickering at both 1-NFE and 4-NFE.
- **vs ADD (Images) / REPA (Feature Alignment)**: ADD pioneered frozen DINOv2 adversarial distillation for images, which Radian extends to causal video via sparse neighborhood decoding, gated calibration, and cross-backbone analysis; unlike REPA, which aligns internal DiT states to VFMs, Radian keeps the latent space untouched and supervises decoded outputs directly.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Systematically introduces external VFM representation adversarial distillation into causal video DMD with insightful gradient analysis, though the core frozen-DINOv2 discriminator paradigm builds on ADD.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 4-step chunk-wise, 1-step frame-wise, and 60-second generation across 15 shared seeds, plus thorough ablations across 7 feature spaces, 4 encoder sizes, and 4 layer depths.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, clean mathematical formulation, and unusually transparent implementation and evaluation appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers strong, zero-inference-cost improvements in perceptual quality and long-horizon stability that are directly applicable to streaming video distillation pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)
- [\[ICML 2026\] AAD-1: Asymmetric Adversarial Distillation for One-Step Autoregressive Video Generation](../../ICML2026/video_generation/aad-1_asymmetric_adversarial_distillation_for_one-step_autoregressive_video_gene.md)
- [\[ICLR 2027\] Parallel Decoding Distillation for Fast Image and Video Generation](parallel_decoding_distillation_for_fast_image_and_video_generation.md)
- [\[NeurIPS 2025\] Autoregressive Adversarial Post-Training for Real-Time Interactive Video Generation](../../NeurIPS2025/video_generation/autoregressive_adversarial_posttraining_for_realtime_interac.md)
- [\[ACL 2026\] Accelerating Training of Autoregressive Video Generation Models via Local Optimization with Representation Continuity](../../ACL2026/video_generation/accelerating_training_of_autoregressive_video_generation_models_via_local_optimi.md)

</div>

<!-- RELATED:END -->
