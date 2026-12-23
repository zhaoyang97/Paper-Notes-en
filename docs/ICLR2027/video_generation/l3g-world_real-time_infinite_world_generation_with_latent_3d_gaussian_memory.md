---
title: >-
  [Paper Note] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory
description: >-
  [ICLR 2027][Video Generation][Latent 3D Gaussian Memory] Real-time autoregressive world generation using a compact, residually refined latent 3D Gaussian memory rendered directly in VAE space at 9.02 FPS.
tags:
  - ICLR 2027
  - Video Generation
  - World Models
  - 3D Gaussian Splatting
  - Autoregressive Video Diffusion
date: 2026-12-19
content_hash: a4b423527b96b9e3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/) for clean math rendering, diagrams, and cross-venue search.

# L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory

**Conference**: ICLR 2027  
**arXiv**: [2610.40614](https://arxiv.org/abs/2610.40614)  
**OpenReview**: [https://openreview.net/forum?id=Rf3L7Jkvg7](https://openreview.net/forum?id=Rf3L7Jkvg7)  
**Paper**: [Project Page](https://cvlab-kaist.github.io/L3G-World/)  
**Area**: Video Generation  
**Keywords**: Interactive World Models, Latent 3D Gaussian Memory, Autoregressive Video Diffusion, Long-Horizon Spatial Consistency, Real-Time Generation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/](https://en.papernotes.org/ICLR2027/video_generation/l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/)  

## TL;DR
This paper introduces Latent 3D Gaussian Memory (L3G) and the L3G-World framework, where a feed-forward updater selectively spawns and residually refines Gaussians carrying VAE latent features so that memory scales with scene extent and renders directly into a distilled video DiT's latent space for real-time, spatially consistent world generation at 9.02 FPS on one H100 GPU.

## Background & Motivation
Interactive video world models synthesize explorable environments conditioned on user camera trajectories or actions, supporting real-world simulation, interactive games, and embodied AI. Maintaining spatial consistency across hundreds of frames and loop closures while running in real time remains difficult. Existing methods fall into two camps. Temporal-context approaches retrieve historical frames or cache self-attention KV states in video diffusion models (e.g., WorldKV, Yume 1.5, Matrix-Game 3.0), but their memory footprint and attention cost grow linearly with stream length $\mathcal{O}(TR)$, eventually causing severe slowdown or out-of-memory failures. Explicit 3D-memory approaches instead reconstruct generated frames into persistent point clouds or 3D Gaussians (e.g., GEN3C, Spatia, NeoVerse, ArtiFixer) and render target views as conditioning.

Although explicit 3D memory anchors geometry and improves camera control, prior designs suffer from a sharp efficiency trade-off. Feed-forward reconstructors (such as Spatia and NeoVerse) run quickly per step, yet they predict dense per-pixel primitives for every chunk and accumulate them indefinitely; revisiting the same area piles up redundant primitives, keeps memory scaling at $\mathcal{O}(TR)$, slows rendering, and leaves early reconstruction errors permanently frozen. Optimization-based methods (such as ArtiFixer) keep memory compact at scene-extent scaling $\mathcal{O}(S)$ and refine geometry, but per-scene iterative optimization incurs prohibitive latency for real-time interaction. Worse still, existing 3D memories store only RGB appearance, forcing latent video generators to render RGB frames and re-encode them through a 3D VAE at every step.

This paper bridges feed-forward speed with a compact, continually revisable scene representation while removing the RGB-to-VAE bottleneck altogether. **Core idea: maintain a persistent Latent 3D Gaussian Memory (L3G) that adaptively spawns primitives only in uncovered or high-error regions, residually refines visible Gaussians, and stores VAE latent features per Gaussian for direct latent-space conditioning of a few-step distilled video DiT.**

## Method

### Overall Architecture
Starting from a single input image and a target camera trajectory, L3G-World alternates autoregressively between two modules at the video-chunk level: a feed-forward memory updater (**L3G-Mem**) that maintains and revises the persistent latent 3D Gaussian memory $\mathcal{M}_k$, and a memory-conditioned video diffusion transformer (**L3G-Gen**) that synthesizes the next chunk. After L3G-Mem initializes $\mathcal{M}_0$ from the input view, step $k$ renders the stored VAE latents and opacity of $\mathcal{M}_{k-1}$ directly to the target cameras, channel-concatenates them with noisy target latents, and denoises the next video chunk in L3G-Gen. The newly generated VAE latents are passed directly back to L3G-Mem for latent lifting, while a single VAE decode yields RGB frames for geometric feature extraction and memory updating, closing the autoregressive loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input: Single Image +<br/>Target Camera Trajectory"] --> B["Persistent Latent 3D Gaussian Memory<br/>M_{k-1} = {G, T}"]
    B --> C["Direct Latent Rendering & Conditioning<br/>No VAE Re-Encoding → L3G-Gen"]
    C --> D["Generated Video Chunk k<br/>VAE Latents + Decoded RGB"]
    subgraph MEM["L3G-Mem Online Memory Update"]
        direction TB
        E["Adaptive Gaussian Spawning<br/>Low-Opacity / High-Error Mask → K-Means"]
        F["Residual Gaussian Refinement<br/>Visible Token Retrieval → Joint Transformer"]
        G["VAE Latent Lifting<br/>Aligned Cross-Attention & Concatenation"]
    end
    D --> E
    D --> F
    D --> G
    B -.->|render current views| E
    B -.->|depth & opacity filter| F
    E --> H["Updated Memory M_k<br/>Append New + In-Place Residual Update"]
    F --> H
    G --> H
    H -->|autoregressive loop| B
    D --> I["Output: Real-Time Consistent World Video"]
```

### Key Designs

**1. Adaptive Gaussian Spawning: allocating new primitives only to uncovered or high-error regions**

Dense feed-forward 3D memories predict primitives for every pixel of every frame, causing redundant buildup whenever the camera revisits explored areas. To avoid this, L3G-Mem first renders the previous memory $\mathcal{M}_{k-1}$ into the current window's camera views to obtain predicted RGB images and accumulated opacity maps. On the $14 \times 14$ patch grid of the geometry backbone, any patch whose accumulated opacity falls below $\tau_\alpha$ (uncovered) or whose RGB MSE against the current observation exceeds $\tau_E$ (poorly reproduced) is flagged in a binary spawn mask $\mathbf{S}_k$:

$$\mathbf{S}_k(p) = \mathbb{1}\!\left(E_k(p) > \tau_E \;\lor\; A_k(p) < \tau_\alpha\right)$$

L3G-Mem extracts multi-layer geometric features from the current frames using Depth Anything 3 (DA3), filters the first-layer features to retain only candidates inside $\mathbf{S}_k$, and applies K-means clustering (following ZipSplat) to form compact spawning query tokens $\mathbf{Q}_k$. The cluster count $N_q$ scales linearly with the fraction of masked patches between $N_{\min} = 1024$ and $N_{\max} = 10240$, with each query decoding 32 Gaussians. Spawning budget is thus spent strictly on missing or erroneous geometry, keeping memory size proportional to explored scene extent $\mathcal{O}(S)$ rather than stream length $\mathcal{O}(TR)$.

**2. Residual Gaussian Refinement: correcting historical geometry and appearance errors in place**

Selectively spawning new Gaussians does not fix inaccurate primitives created during earlier autoregressive steps, which would otherwise persist and degrade future renderings. L3G-Mem therefore pairs spawning with a refinement stream. By rasterizing $\mathcal{M}_{k-1}$ into the current cameras once, it probes the projected center and ellipse principal axes of each Gaussian; a Gaussian is marked visible if at least one in-bounds probe lies within $\tau_d = 0.05$ behind the rendered surface depth and contributes local opacity $\ge 1/255$. Memory tokens associated with visible Gaussians are retrieved as refinement tokens $\mathbf{T}_k^{\mathrm{rf}}$.

Spawning queries $\mathbf{Q}_k$ and refinement tokens $\mathbf{T}_k^{\mathrm{rf}}$ are concatenated along the token dimension and jointly processed by a 3-block transformer. In each block, both streams cross-attend to DA3 geometric features and perform stream-wise self-attention, followed by a global self-attention layer across all concatenated tokens so newly observed content and existing memory exchange context. A refinement head then predicts per-Gaussian residuals for position, scale, quaternion rotation, opacity, color, and VAE latent feature, modulated by two separate gates (one for geometry/RGB parameters and one for the VAE feature), updating the retrieved Gaussians and tokens in place while leaving unselected memory entries untouched.

**3. VAE Latent Lifting: embedding diffusion-ready latent features directly into 3D Gaussians**

Conditioning a latent video diffusion model from an RGB-only 3D memory requires rendering RGB views and running a 3D VAE encoder on every chunk, creating a major latency bottleneck and compounding compression artifacts. L3G-Mem bypasses re-encoding via a dedicated latent-lifting branch: a lightweight convolutional network embeds the current chunk's 16-channel VAE latents into 128-dimensional tokens spatially aligned with the geometry grid. Using the exact spatial indices chosen by K-means for the spawning queries, the branch initializes latent queries $\mathbf{Q}_k^{\mathbf{z}}$ and applies one cross-attention layer over all current VAE tokens.

The resulting latent tokens are channel-concatenated with the processed spawning tokens and decoded jointly so each spawned Gaussian stores a 16-dimensional VAE feature alongside its standard 3DGS attributes. At render time, VAE features use the same depth-ordered alpha compositing as RGB. During training, Gaussian geometry is detached in the VAE feature rasterizer so the latent supervision refines the lifted features and shared tokens without distorting 3D Gaussian positions.

**4. Direct Latent Rendering & Conditioning: memory-conditioned L3G-Gen with on-policy few-step distillation**

The video generator L3G-Gen is built on Cosmos-Predict2.5-2B. At step $k$, it directly renders the stored VAE latents and opacity mask from $\mathcal{M}_{k-1}$ under target cameras $\mathbf{C}_k$ and concatenates them along the channel dimension with the noisy target video latents, adding geometric conditioning without increasing sequence length. Up to three clean historical latents retrieved by camera-pose proximity are prepended as fixed reference tokens with negative temporal RoPE indices ($[-L_{\mathrm{ref}}, -1]$ vs. $[0, L-1]$ for target frames), while residual camera ray positional encodings (RayRoPE / UCPE) inject fine-grained camera control in every DiT layer.

To achieve real-time throughput, the bidirectional rectified-flow teacher (35 denoising steps with CFG) is distilled into a chunk-causal autoregressive student (**L3G-World Fast**) following AnyFlow. The student first undergoes flow-map distillation to learn transitions between arbitrary noise levels, and then on-policy distribution matching distillation (DMD-style) on its own autoregressive rollouts to bridge the train-test exposure gap. Combined with spatial compression of older history and separate KV caches for standard and UCPE attention, the student generates 3 latent frames per step in 4 denoising steps without CFG, reaching 9.02 FPS end-to-end on one H100 GPU.

### Loss & Training
L3G-Mem is initialized from ZipSplat (with the refinement stream, global self-attention, and VAE CNN trained from scratch, and new VAE head columns zero-initialized) and trained end-to-end on DL3DV over $K=5$ non-overlapping consecutive chunks (1–9 frames each). Previous memory states $\mathcal{M}_{k-1}$ are detached via stop-gradient for causality, while $\mathcal{M}_k$ is supervised by rendering target views across all chunks $1 \dots k$ with five losses:

$$\mathcal{L} = \frac{1}{K}\sum_{k=1}^{K}\left(\mathcal{L}_{\mathrm{rgb}}^{k} + \lambda_{\mathrm{lpips}}\mathcal{L}_{\mathrm{lpips}}^{k} + \lambda_{\mathrm{depth}}\mathcal{L}_{\mathrm{depth}}^{k} + \lambda_{\mathrm{vae}}\mathcal{L}_{\mathrm{vae}}^{k} + \lambda_{\mathrm{vis}}\mathcal{L}_{\mathrm{vis}}^{k}\right)$$

covering RGB $\ell_1$, LPIPS, DA3 depth $\ell_1$, VAE latent MSE, and a visibility loss encouraging Gaussians to stay inside observed frustums. For L3G-Gen, the pretrained DiT backbone stays frozen while rank-16 LoRA adapters, UCPE branches, and the widened input projection are trained on DL3DV and RealEstate10K (3.3K steps). The student raises LoRA rank to 128 and runs 1.0K steps of flow-map distillation followed by 4.6K steps of on-policy distillation. All models are trained with AdamW on 4 NVIDIA A100 GPUs.

## Key Experimental Results

### Main Results
Evaluated on 481-frame loop-closure trajectories (outbound exploration + reverse return) on DL3DV and RealEstate10K using a single A100 GPU for Table 2 metrics (and one H100 GPU in Table 1 for 400-frame end-to-end speed, where L3G-World Fast reaches 9.02 FPS at 7.4 GiB peak memory):

| Dataset | Method | # Primitives (K) ↓ | Memory (MiB) ↓ | Recon. FPS ↑ | Render FPS (VAE) ↑ | Loop PSNR ↑ | Loop LPIPS ↓ | Gen. FID ↓ | TransErr ↓ |
|---------|--------|-------------------|----------------|-------------|--------------------|------------|-------------|-----------|-----------|
| DL3DV | Yume 1.5 (Temporal) | – | – | – | – | 13.71 | 0.655 | 50.88 | 0.904 |
| DL3DV | GEN3C (Point Cloud) | 1,802 | 47.27 | 0.117 | 0.40 | 13.54 | 0.474 | 48.65 | 0.210 |
| DL3DV | Lyra 2.0 (Point Cloud) | 1,273 | 92.27 | 4.231 | 1.69 | 13.60 | 0.493 | 52.26 | 0.348 |
| DL3DV | NeoVerse (3DGS) | 8,766 | 501.57 | 12.519 | 3.11 | 13.53 | 0.652 | 152.25 | 0.508 |
| DL3DV | **L3G-World (Ours)** | **33** | **11.88** | **40.088** | **1,086.58** | **16.00** | **0.366** | **40.57** | **0.142** |
| DL3DV | **L3G-World Fast (Ours)** | 70 | 25.55 | 37.814 | 823.71 | 14.59 | 0.430 | 43.05 | 0.200 |
| RE10K | GEN3C (Point Cloud) | 1,802 | 42.27 | 0.101 | 0.44 | 16.62 | 0.358 | 43.76 | 0.112 |
| RE10K | Lyra 2.0 (Point Cloud) | 1,273 | 92.27 | 4.350 | 1.70 | 17.30 | 0.313 | 37.36 | **0.091** |
| RE10K | NeoVerse (3DGS) | 10,437 | 597.21 | 12.968 | 3.07 | 12.87 | 0.638 | 142.75 | 0.759 |
| RE10K | **L3G-World (Ours)** | **25** | **8.91** | 38.881 | 1,101.94 | **18.36** | **0.269** | **36.09** | 0.216 |
| RE10K | **L3G-World Fast (Ours)** | 42 | 15.15 | **42.823** | **1,209.89** | 16.19 | 0.442 | 49.94 | 0.474 |

### Ablation Study
Ablations on DL3DV for both the standalone memory updater L3G-Mem (Table 3, NVS) and the full end-to-end L3G-World pipeline (Table 4):

| Config | VAE MSE ↓ | VAE Cosine ↑ | # Gaussians (K) ↓ | Render FPS (VAE) ↑ | RGB PSNR ↑ | E2E Loop LPIPS ↓ | E2E FID ↓ | E2E TransErr ↓ |
|--------|----------|-------------|------------------|--------------------|-----------|-----------------|-----------|---------------|
| L3G-Mem (Full) | **0.177** | **0.782** | **41** | 943.6 | **16.52** | – | – | – |
| w/o Adaptive Spawning | 0.182 | 0.776 | 75 | 742.4 | 16.26 | – | – | – |
| w/o Refinement | 0.213 | 0.743 | 45 | 937.5 | 15.52 | – | – | – |
| w/o Global Self-Attn. | 0.184 | 0.775 | 41 | 938.5 | 16.36 | – | – | – |
| w/o RGB Loss | 0.251 | 0.696 | 74 | 1,199.0 | 10.26 | – | – | – |
| w/o VAE Lifting (re-encode) | 0.570 | 0.467 | – | 2.97 | – | – | – | – |
| L3G-World (Full) | – | – | – | – | – | **0.435** | **48.09** | **0.278** |
| L3G-World w/o Refinement | – | – | – | – | – | 0.464 | 50.63 | 0.314 |
| L3G-World w/o VAE Lifting | – | – | – | – | – | 0.461 | 51.84 | 0.407 |

### Key Findings
- **Order-of-magnitude memory and rendering gains**: Relative to the most efficient prior explicit 3D-memory baseline per metric, L3G-World uses 26.7–38.9× fewer primitives (and 266–417× fewer than Gaussian baseline NeoVerse), reconstructs 3.0–3.2× faster, and delivers 349–359× higher VAE-space rendering throughput. On one H100 over 400 frames, L3G-World Fast runs at 9.02 FPS with 7.4 GiB peak memory, whereas WorldKV runs OOM and ArtiFixer runs at 0.10 FPS.
- **Residual refinement and RGB supervision are both essential**: Disabling refinement drops L3G-Mem PSNR by 1.0 dB and degrades every end-to-end world generation metric (FID 48.09 → 50.63, RotErr 5.22° → 7.85°), confirming that correcting past errors is vital for autoregressive stability. Even though L3G-Gen consumes only VAE features, removing RGB losses degrades VAE MSE from 0.177 to 0.251 and inflates Gaussian count to 74K because RGB supervision anchors underlying 3D geometry.
- **Direct VAE lifting improves both speed and latent fidelity**: Replacing lifted VAE features with RGB rendering followed by VAE encoding collapses conditioning speed from 943.6 to 2.97 FPS and worsens VAE MSE to 0.570 (end-to-end FID 48.09 → 51.84), since RGB rendering artifacts are amplified by re-encoding.
- **Comparison against dedicated online 3DGS reconstructors**: In Appendix D, L3G-Mem uses 49–53× fewer primitives and renders VAE conditioning 245–430× faster than ReCoSplat while outperforming both ReCoSplat and OF3GS at the target $480 \times 832$ resolution. On RealEstate10K, L3G-World trails Lyra 2.0 and GEN3C slightly in camera pose error (TransErr 0.216 vs. 0.091 / 0.112), yet achieves the strongest loop-closure PSNR (18.36) and FID (36.09).

## Highlights & Insights
- **Turning 3D memory from an append-only buffer into a revisable scene representation**: Combining error/opacity-masked spawning with visible-token residual refinement breaks the long-standing trade-off between fast-but-redundant feed-forward reconstruction and compact-but-slow per-scene optimization, achieving $\mathcal{O}(S)$ scaling in a single forward pass.
- **Latent-native 3D Gaussian interface**: Binding 16-channel VAE features directly to each 3D Gaussian—with detached geometry during feature rasterization—eliminates both the latency and quality loss of RGB-to-VAE re-encoding, serving as the decisive enabler for real-time 3D-memory world models.
- **Transferable design pattern**: The recipe of visibility-based token retrieval, gated residual updates, and direct latent-space splatting transfers cleanly to long-horizon video editing, online semantic/feature mapping for embodied navigation, and any multi-view diffusion pipeline that repeatedly queries a 3D scene prior.

## Limitations & Future Work
- **Static-scene assumption**: Latent 3D Gaussian memory is designed for static environments and does not explicitly model independently moving objects; disentangling dynamic actors from static geometry is needed for general interactive worlds.
- **Ultra-large-scale exploration bounds**: Although memory scales with explored spatial extent $\mathcal{O}(S)$ rather than frame count, unbounded large-scale exploration will still grow memory over time, pointing toward adaptive pruning or hierarchical LoD memory structures.
- **Autoregressive error feedback and distillation gap**: Hallucinations from L3G-Gen during long-horizon rollouts can still propagate back into $\mathcal{M}_k$ despite refinement. Moreover, the 4-step distilled L3G-World Fast trades some generation fidelity for real-time speed on RealEstate10K (FID 36.09 → 49.94, loop LPIPS 0.269 → 0.442), leaving room to strengthen few-step distillation.

## Related Work & Insights
- **vs NeoVerse / Spatia / Lyra 2.0 (feed-forward explicit 3D memory)**: These methods accumulate dense per-frame point clouds or Gaussians with $\mathcal{O}(TR)$ memory scaling, lack online refinement, and rely on RGB rendering plus VAE re-encoding; L3G-World achieves one to two orders of magnitude better memory compactness and conditioning throughput.
- **vs ArtiFixer (optimization-based 3DGS memory)**: ArtiFixer also maintains compact $\mathcal{O}(S)$ scene-level Gaussians with geometric refinement, but iterative optimization limits it to 0.10 FPS; L3G-World attains comparable compactness and continual correction in a feed-forward manner at ~90× higher speed.
- **vs Yume 1.5 / Matrix-Game 3.0 / WorldKV (temporal-context memory)**: History-frame compression and KV-cache retrieval scale poorly with horizon length and drift in structure or viewpoint upon loop closure; L3G-World's persistent 3D Gaussians provide much stronger spatial anchoring, though implicit temporal memory remains more flexible for non-rigid dynamic events.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies selective feed-forward spawning, residual refinement, and native VAE-space 3DGS rendering to solve the real-time 3D memory bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong coverage across 8 baselines, 481-frame loop-closure benchmarks, H100/A100 efficiency profiling, and both module-level and end-to-end ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clear architectural exposition, and well-documented implementation details and limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly reusable latent-space 3D memory interface for scalable real-time interactive world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)
- [\[CVPR 2026\] Endless World: Real-Time 3D-Aware Long Video Generation](../../CVPR2026/video_generation/endless_world_real-time_3d-aware_long_video_generation.md)
- [\[ICLR 2027\] PhiZero: A World Model Built Around Physical Language](phizero_a_world_model_built_around_physical_language.md)
- [\[ICLR 2027\] Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)

</div>

<!-- RELATED:END -->
