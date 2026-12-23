---
title: >-
  [Paper Note] PhiZero: A World Model Built Around Physical Language
description: >-
  [ICLR 2027][Video Generation][Physical World Model] PhiZero learns a compact discrete physical language from unlabeled videos and adopts a reason-then-render paradigm, outperforming Wan2.2-14B and Cosmos3-Super on physical video generation and understanding benchmarks.
tags:
  - ICLR 2027
  - Video Generation
  - Physical World Model
  - Physical Language
  - Reason-then-Render
date: 2026-12-19
content_hash: d7422666014f7602
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/) for clean math rendering, diagrams, and cross-venue search.

# PhiZero: A World Model Built Around Physical Language

**Conference**: ICLR 2027  
**arXiv**: [2607.28624](https://arxiv.org/abs/2607.28624)  
**OpenReview**: [https://openreview.net/forum?id=7kXAUvQqkf](https://openreview.net/forum?id=7kXAUvQqkf)  
**Paper**: [Project Page](https://Phi-Zero.github.io/)  
**Area**: Video Generation  
**Keywords**: physical world model, physical language, reason-then-render, discrete state transitions, video generation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/](https://en.papernotes.org/ICLR2027/video_generation/phizero_a_world_model_built_around_physical_language/)  

## TL;DR
PhiZero learns a compact discrete "physical language" of world-state transitions via self-supervised video reconstruction and adopts a reason-then-render paradigm (autoregressive VLM reasoning over physical language followed by diffusion decoding), surpassing strong baselines such as Wan2.2-14B and Cosmos3-Super on physical video generation and understanding benchmarks while enabling action-conditioned simulation and zero-shot cross-embodiment transfer.

## Background & Motivation
Video world models such as Sora 2, Veo 3.1, and Cosmos have reached impressive visual fidelity, yet supporting Physical AI requires modeling how the physical world actually evolves rather than merely synthesizing plausible pixels. Mainstream approaches still predict future frames directly in pixel space or high-dimensional continuous latent spaces, leaving underlying physical dynamics entangled with redundant visual appearance. As a result, generated videos often look sharp while violating basic collision, gravity, or causal constraints—for instance, a tennis ball striking a rubber duck that fails to move.

Humans avoid memorizing pixel-level outcomes by abstracting generalizable transition patterns from visual experience and reasoning over them symbolically in natural language. However, directly relying on natural language as the reasoning substrate for physical world modeling hits a granularity bottleneck: even with prompt enhancement, text is too coarse to specify fine-grained deformation, splashing, or continuous steering magnitudes. Meanwhile, existing latent-action world models typically target specific robotic embodiments or constrained control domains rather than open-domain physical dynamics.

This paper bridges the gap between redundant pixel prediction and coarse natural language by introducing an intermediate symbolic space dedicated to physical state changes. **Core idea: learn a compact discrete "physical language" from large-scale unlabeled in-the-wild videos through self-supervision to disentangle dynamics from appearance, and factorize world modeling into a reason-then-render paradigm where a pretrained VLM explicitly reasons future transitions in physical-language space before a pretrained diffusion decoder renders them into video conditioned on the first frame.**

## Method

### Overall Architecture
PhiZero factorizes conditional future video prediction $p_{\theta,\psi}(\mathbf{V},\mathbf{z}\mid I^0, c)$ into two explicit stages: a Physical Language Reasoner $p_\theta(\mathbf{z}\mid I^0, c)$ autoregressively infers a discrete physical-language sequence $\mathbf{z}$ from the initial frame $I^0$ and a textual or action intent $c$, and a diffusion decoder $p_\psi(\mathbf{V}\mid I^0, \mathbf{z})$ renders the future video $\mathbf{V}$ conditioned on both the static appearance in $I^0$ and the inferred transition sequence $\mathbf{z}$. Training proceeds in two sequential phases: a Physical Language Tokenizer (encoder + diffusion decoder) is first trained via self-supervised video reconstruction to establish an appearance-disentangled discrete transition vocabulary, and is then frozen to provide discrete target sequences for training the Physical Language Reasoner.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph S1["Physical Language Tokenizer (Self-Supervised Reconstruction)"]
        direction TB
        V["Training Video V<br/>(33 frames, 4s)"] --> TE["Transition-level Q-Former & FSQ<br/>adjacent latent pairs → 256 discrete tokens z"]
        TE --> DD["Diffusion-prior Decoder & Pure-noise Warm-up<br/>first frame I0 + z → reconstructed video"]
    end
    I0["First Frame I0 + Action/Text Intent c"] --> R["Pretrained VLM Physical Language Reasoner<br/>autoregressively predicts 256 tokens z"]
    TE -.->|frozen discrete supervision| R
    R --> Render["Diffusion Decoder Renders Future Video V<br/>(or scores pair log-likelihoods for understanding)"]
```

### Key Designs

**1. Transition-level Q-Former & FSQ: Compressing continuous state evolution into a compact discrete physical language**

Extracting a single global representation over an entire video clip forces the encoder to summarize multi-second dynamics all at once and weakens temporal ordering. PhiZero instead encodes a 33-frame (4-second, 8 FPS) video into 9 temporal latent states using a spatiotemporal encoder initialized from the Wan2.2 VAE, and applies a shared Q-Former with 32 learnable transition queries to every adjacent latent pair $(\mathbf{x}^i, \mathbf{x}^{i+1})$:

$$\mathbf{q}_i = \operatorname{QFormer}(\mathbf{Q}; \mathbf{x}^i, \mathbf{x}^{i+1}), \quad \mathbf{z} = \operatorname{FSQ}(\operatorname{Proj}_{\mathrm{down}}(\mathbf{q}))$$

Concatenating the 8 interval features in temporal order and quantizing them via Finite Scalar Quantization (FSQ) with levels $(8,5,5,5,5,5)$ yields a 25K-symbol vocabulary without a separately learned codebook. The entire 4-second future evolution is thus represented by only $(9-1)\times 32 = 256$ discrete physical-language tokens—a compression ratio of over $170\times$ relative to the 44,800 continuous tokens of the Wan2.2-5B VAE—while preserving a strong local temporal inductive bias.

**2. Diffusion-prior Decoder & Pure-noise Warm-up: Forcing the discrete bottleneck to encode dynamics rather than static appearance**

A 256-token bottleneck cannot afford to waste capacity on background textures or fine visual details. PhiZero adopts the pretrained Wan2.2-5B video diffusion model as its decoder, keeping the original architecture intact while replacing its text condition with the projected physical-language context and supplying the clean first frame $I^0$ as a visual anchor. Static scene appearance comes directly from $I^0$, and fine-grained visual details are recovered by the pretrained generative prior, encouraging the discrete symbols to capture only how the world changes over time.

Fine-tuning a pretrained diffusion decoder with standard flow matching, however, introduces a shortcut: at intermediate noise levels, the decoder can inspect partially corrupted target latents and rely on its existing denoising prior while ignoring the newly introduced physical-language context. To eliminate this shortcut, the authors apply a Pure-noise Warm-up at the start of the first three pretraining stages, initializing all future-frame latents from pure Gaussian noise so the decoder must depend on $I^0$ and the physical language to reconstruct the clip before reverting to the standard flow-matching noise schedule. In Stage 4 of pretraining, cross-resolution reconstruction (inputs at $256\times 448$, outputs at $512\times 896$) further prevents the bottleneck from memorizing high-frequency pixel details.

**3. Pretrained VLM Physical Language Reasoner: Turning world evolution into explicit autoregressive reasoning**

Inferring future state transitions from an initial frame and an action intent naturally benefits from the visual semantics and commonsense priors of a pretrained VLM. PhiZero initializes the Physical Language Reasoner from Qwen3-VL-4B and extends its vocabulary with 25K atomic symbols corresponding one-to-one with the FSQ indices. Conditioned on the first frame $I^0$ and prompt $c$, the reasoner autoregressively predicts the 256-token physical-language sequence under teacher-forced cross-entropy supervision from the frozen tokenizer:

$$\mathcal{L}_{\mathrm{VLM}} = -\sum_{j=1}^{N} \log p_\theta(z_j \mid I^0, c, z_{<j})$$

This design delivers three advantages in one unified interface. First, separating symbolic transition reasoning from pixel rendering lets a 4B VLM focus purely on physical outcomes while the diffusion decoder handles photorealism. Second, because any candidate video can be encoded into physical language and scored via its conditional log-likelihood under the reasoner, the same model performs both physical video generation and pairwise physical/causal understanding. Third, downstream controllable world models for robotics (AGI-Bot RealRobot) and autonomous driving (nuScenes) require no architectural changes: 8 FPS joint/gripper poses or ego-vehicle trajectories are simply serialized into numerical text prompts $c$, while sliding-window autoregressive rollouts enable interactive camera control via sequential natural-language instructions.

### Loss & Training
Both components are trained on 128 NVIDIA A100 GPUs with progressive data curation and curriculum schedules:
- **Physical Language Tokenizer**: From a 50K-hour real-world video pool, deduplication and quality filtering yield 10K hours of unlabeled footage for 4-stage curriculum pretraining. Stages 1–3 fix input/output resolution at $256\times 448$ while extending clip length from 1s (9 frames) to 2s (17 frames) and 4s (33 frames), with 50K / 20K / 20K initial pure-noise warm-up steps respectively; Stage 4 upgrades output resolution to $512\times 896$. A stricter second pass (aesthetics, motion magnitude, VLM transition observability) plus ~1K hours of simulation videos (Physics101, Phyco, ComPhy, Cosmos3, CLEVRER, Physion/++) creates 5M 4-second clips for full-model SFT, followed by a decoder-only refinement stage with the encoder and quantizer frozen. The diffusion decoder is fine-tuned with rank-32 LoRA under flow matching, augmented by an FSQ entropy regularization loss (weight 0.005) and a REPA semantic alignment loss (weight 0.1).
- **Physical Language Reasoner**: Stage 1 performs continued pretraining on the same 5M clips (50K steps, batch size 512, lr $5\times 10^{-5}$). To prevent captions from leaking physical outcomes, the captioning VLM is prompted to describe only the high-level initiating action or interaction intent without narrating intermediate motions or secondary effects. Stage 2 performs motion-focused SFT (10K steps, lr $1\times 10^{-5}$) on 1M clips (800K motion-rich, physically informative real clips filtered by a VLM plus 200K simulator-generated clips).

## Key Experimental Results

### Main Results
Evaluated across three physical video-generation benchmarks and three physical video-understanding benchmarks, PhiZero (4B VLM reasoner + 5B diffusion decoder) achieves top overall performance, outperforming larger open models such as Wan2.2-14B as well as frontier systems like Cosmos3-Super, Sora 2, and Veo 3.1 on physical fidelity metrics:

| Benchmark | Task Type | Key Metrics | PhiZero (Ours) | Strong Baselines | Gain |
|-----------|-----------|-------------|----------------|------------------|------|
| Physics-IQ Verified | Physical outcome fidelity (Gen) | IQ-Score ↑ / S-IoU ↑ / ST-IoU ↑ | **41.2** / **58.2** / **36.8** | Cosmos3-Super (39.5) / Wan2.2-14B (32.2) / Wan2.2-5B (21.2) | +1.7 over Cosmos3-Super; +20.0 over Wan2.2-5B |
| PhyGround | Physical-law adherence (Gen) | Physics Score ↑ / Overall ↑ | **3.01** / **2.97** | Wan2.2-14B (2.90 / 2.95) / Veo3.1 (2.85 / 2.93) | +0.11 Physics Score, +0.02 Overall |
| WorldModelBench | General world modeling (Gen) | Physics Adherence ↑ / Total ↑ | **4.88** / **8.19** | Runway (4.27 / 8.08) / Wan2.2-5B (4.51 / 7.98) | +0.37 to +0.61 Physics Adherence, +0.11 Total |
| IntPhys2 | Intuitive physics (Und) | Overall Acc ↑ (Easy / Med / Hard) | **56.34** (60.98 / **60.50** / 52.38) | Gemini-2.5 Flash (55.63) / V-JEPA (53.75) | +0.71 Overall |
| LikePhys | Plausibility discrimination (Und) | Avg. Error ↓ (Rigid ↓) | **41.7** (**29.14**) | Hunyuan-Video (43.6 / 36.34) / Wan2.1-14B (43.8) | -1.9 Avg. Error, -7.20 Rigid Error |
| YoCausal | Real-world causality (Und) | RSI ↑ / CCI ↑ / Agg. Rank ↓ | 55.54 / **6.20** / **2.0** | Wan2.1-14B (53.24 / 5.91 / 3.5) / Wan2.2-14B (3.5) | Best CCI and #1 Aggregate Rank (2.0 vs 3.5) |

On reconstruction over 500 four-second real-world videos (8 FPS, $512\times 896$), the Physical Language Tokenizer achieves PSNR **28.9**, SSIM **0.903**, and LPIPS **0.087** using only **256** discrete tokens, substantially outperforming compact video tokenizers such as Video-LaVIT (270 tokens, PSNR 23.6, LPIPS 0.175) and VideoFlexTok (576 tokens, PSNR 26.5, LPIPS 0.167).

### Ablation Study
Component ablations for the Physical Language Tokenizer (500-video reconstruction) and Physical Language Reasoner (Physics-IQ Verified):

| Component | Config | Metric | Note |
|-----------|--------|--------|------|
| Tokenizer | Full | PSNR **28.9** / SSIM **0.903** / LPIPS **0.087** | full model |
| Tokenizer | w/o Diffusion Dec | PSNR 26.6 / SSIM 0.875 / LPIPS 0.119 | largest drop (-2.3 PSNR, +0.032 LPIPS) with deterministic decoder |
| Tokenizer | w/o Pure-noise Warm-up | PSNR 27.9 / SSIM 0.894 / LPIPS 0.091 | -1.0 PSNR; decoder relies on denoising shortcut |
| Tokenizer | w/o Trans. Q-Former | PSNR 28.2 / SSIM 0.896 / LPIPS 0.089 | -0.7 PSNR when replaced by global Q-Former |
| Reasoner | Wan2.2-5B (Baseline) | IQ-Score 21.2 | direct pixel-space prediction baseline |
| Reasoner | + Prompt Enhancement | IQ-Score 26.6 | +5.4 gain, confirming natural language alone is too coarse |
| Reasoner | Ours w/o Simulation Data | IQ-Score 37.7 | -3.5 drop without simulator-generated interactions |
| Reasoner | Ours w/o Two-stage Training | IQ-Score 39.2 | -2.0 drop when replacing two-stage SFT with joint training |
| Reasoner | Ours (Full) | IQ-Score **41.2** | full model (+20.0 over Wan2.2-5B baseline) |

### Key Findings
- **The pretrained diffusion prior is the biggest enabler of compact disentanglement**: Replacing the diffusion decoder with a deterministic decoder causes the steepest reconstruction drop (-2.3 dB PSNR, +0.032 LPIPS), confirming that offloading fine appearance synthesis to a generative prior is what frees the 256-token bottleneck to focus on dynamics.
- **Natural-language reasoning alone falls short for fine-grained physics**: Adding prompt enhancement to Wan2.2-5B only raises Physics-IQ Verified from 21.2 to 26.6, whereas reasoning in physical-language space with a 4B VLM jumps to 41.2.
- **Physical language forms structured kinematic semantics and transfers across appearances**: PCA + UMAP projections on nuScenes driving clips and AGI-Bot RealRobot manipulation clips show clean clustering by motion semantics (stationary vs. continuous steering manifolds; distinct gripper actions). Editing the first frame via GPT-Image 2.0 (e.g., swapping a human for a Unitree G1 humanoid, a human hand for a Sharpa dexterous hand, or rendering a LIBERO simulation frame photorealistically) while decoding the unchanged physical-language sequence achieves zero-shot cross-embodiment and sim-to-real motion transfer.
- **Clear strength/weakness profile across physical domains**: PhiZero excels on rigid-body mechanics (29.14 PPE on LikePhys Rigid vs. 36.34 for Hunyuan-Video) and collision/gravity effects, but remains weaker on fluid dynamics (53.15 vs. 33.43 for LTX-Video-2B) and the IntPhys2 Hard subset (52.38 vs. 57.42 for V-JEPA).

## Highlights & Insights
- **Pure-noise warm-up cleanly fixes diffusion-decoder conditioning shortcuts**: When attaching a new compressed bottleneck to a pretrained diffusion model, intermediate-noise steps let the decoder ignore the new condition and coast on its denoising prior. Forcing pure-noise reconstruction during warm-up before restoring the standard flow-matching schedule is a simple, reusable recipe for any diffusion autoencoder or conditioned generator.
- **One compact interface unifies generation, understanding, and zero-shot transfer**: Compressing 4-second dynamics into 256 discrete tokens lets a VLM sample future trajectories, score video plausibility via conditional log-likelihood, and transfer motion by swapping only the first frame—a clean architectural unification rarely seen in pixel-space world models.
- **Outcome-free intent captioning for world-model training**: Prompting the captioning VLM to record only the high-level initiating action while forbidding descriptions of secondary physical effects prevents target leakage and forces the reasoner to learn genuine cause-and-effect dynamics.

## Limitations & Future Work
- **Empirical symbols rather than formal physical laws**: As the authors note, physical language is learned empirically from observational data and is not directly grounded in interpretable physical variables (such as mass, velocity, or friction) or symbolic physical laws.
- **Visual observability limits and fixed 4-second horizon**: Training purely on video restricts coverage to visually observable phenomena, making tactile interactions or microscopic dynamics hard to capture. Each rollout is also fixed to 4 seconds (33 frames), so long-horizon simulation relies on sliding-window autoregression that can accumulate drift; hierarchical or recurrent physical-language prediction is left for future work.
- **Qualitative-only downstream control and transfer evaluation**: Controllable robotics/driving simulation and zero-shot cross-embodiment or sim-to-real transfer are demonstrated only qualitatively without quantitative control accuracy or policy success metrics. Moreover, the transfer pipeline still relies on brief source-domain tokenizer fine-tuning and high-quality first-frame editing via GPT-Image 2.0, leaving closed-loop embodied policy gains unverified.

## Related Work & Insights
- **vs Direct Pixel-Space Video World Models (Sora 2, Cosmos 3, Wan 2.2)**: Pixel-space models keep world dynamics implicit inside high-dimensional visual predictors. PhiZero explicitly factors out dynamics into discrete physical language reasoned by a VLM, allowing a 4B+5B system to outperform 14B and much larger models on physical fidelity, though visual detail remains bounded by the underlying diffusion decoder.
- **vs Latent-Action World Models (Genie, LAPA, UniVLA, AdaWorld)**: Prior latent-action models also extract discrete transition tokens from unlabeled video, but typically target specific embodiments, games, or narrow control domains. PhiZero scales transition tokenization to open-domain real and simulated videos and couples it with a pretrained VLM and diffusion prior for both generation and understanding.
- **vs Physics-Engine or Trajectory-Guided Video Generation (PhysGen, VLIPP, WISA)**: These methods rely on external simulators, predefined rigid-body states, or explicit object trajectories, which struggle with fluids, flames, and non-rigid interactions. PhiZero learns transition patterns purely through self-supervised reconstruction for broader open-world coverage, at the cost of weaker formal physical guarantees and interpretability.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combining appearance-disentangled discrete transition tokenization with VLM autoregressive reasoning and diffusion rendering yields a clean reason-then-render world model unifying generation, understanding, and transfer.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Solid coverage across three physical generation benchmarks, three understanding benchmarks, tokenizer reconstruction, and ablations, though robotics/driving control and motion transfer lack quantitative metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, disciplined use of equations, and thorough appendices detailing data curation, curriculum schedules, and evaluation protocols.
- Value: ⭐⭐⭐⭐⭐ Demonstrates a practical path to major physical-consistency gains without scaling to massive video diffusion models, offering reusable recipes like pure-noise warm-up and discrete physical-language interfaces.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Physical Object Understanding with a Physically Controllable World Model](../../CVPR2026/video_generation/physical_object_understanding_with_a_physically_controllable_world_model.md)
- [\[ICLR 2027\] WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation](wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati.md)
- [\[ICML 2025\] How Far is Video Generation from World Model: A Physical Law Perspective](../../ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)
- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)

</div>

<!-- RELATED:END -->
