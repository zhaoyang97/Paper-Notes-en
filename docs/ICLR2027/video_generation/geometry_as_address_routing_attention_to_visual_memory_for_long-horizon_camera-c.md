---
title: >-
  [Paper Note] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation
description: >-
  [ICLR 2027][Video Generation][Camera-Controlled Video Generation] GEAR treats per-frame 3D geometry purely as a token-level address for historical latent memory, pairing an Invisible Octree with sparse Geometric Correspondence Attention to cut camera ATE by 80.3% with only 1.9% extra parameters.
tags:
  - ICLR 2027
  - Video Generation
  - Camera-Controlled Video Generation
  - Visual Memory
  - Geometric Correspondence Attention
date: 2026-12-19
content_hash: dbbdfe5d5214a8db
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/) for clean math rendering, diagrams, and cross-venue search.

# Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation

**Conference**: ICLR 2027  
**arXiv**: [2609.34722](https://arxiv.org/abs/2609.34722)  
**Paper**: [Project Page](https://zju3dv.github.io/geometry-as-address/) / [OpenReview](https://openreview.net/forum?id=P2pKT1E7k5)  
**Area**: Video Generation  
**Keywords**: Long-Horizon Video Generation, Camera-Controlled Video Generation, Visual Memory Addressing, Geometric Correspondence Attention, Invisible Octree  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/](https://en.papernotes.org/ICLR2027/video_generation/geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/)  

## TL;DR
This paper introduces GEAR, a framework that treats per-frame 3D geometry solely as a token-level address for historical latent memory rather than a persistent 3D scene state, combining an Invisible Octree visibility filter with sparse Geometric Correspondence Attention (GCA) on a frozen Wan2.1-14B backbone (1.9% added parameters) to enable minute-long, revisit-consistent video generation with an 80.3% reduction in camera ATE over the strongest baseline.

## Background & Motivation
Interactive world models and long-horizon camera-controlled video generation require more than synthesizing visually plausible short clips along a prescribed trajectory: when the camera leaves a region and later revisits it beyond the model's temporal context window, the generator must faithfully recover the previously observed scene content. Long-horizon synthesis thus becomes a visual memory access problem, where each target region must locate and retrieve the exact historical evidence that corresponds to it from an ever-growing observation bank.

Existing methods split into two paradigms, each with a structural bottleneck. Implicit context-memory approaches (such as WorldMem, HY-WorldPlay, and Infinite-World) retain or compress past frame latents as attention context; while this preserves rich visual details, dense attention over an expanding token set becomes costly and easily distracted by irrelevant frames, causing camera drift and revisit degradation. Conversely, explicit 3D reconstruction methods (such as GEN3C, Spatia, and WorldStereo) fuse historical observations into a persistent global point cloud or mesh and reproject it into target views. Although this provides spatial grounding, local depth or pose errors become permanently baked into the global 3D representation and compound through noisy reprojections across autoregressive chunks. Even recent hybrid methods (such as AnchorWeave, UCM, and Lyra 2.0) that avoid a single fused 3D map still rely on geometry indirectly—by rendering anchor videos, warping positional encodings, or adding coordinate embeddings—rather than directly routing each target token to its matched historical visual features.

To break this trade-off between blind dense search and error-accumulating global 3D fusion, the authors decouple geometric addressing from visual content recovery: geometry need not explain or reconstruct the world, it only needs to tell the model *where* to read memory, while visual attention decides *what* to recover. **Core idea: GEAR (Geometry-Enabled Attention Routing) keeps historical observations as frame-aligned latent memory, uses independent per-frame local geometry to build token-level cross-view addresses filtered by an appearance-free Invisible Octree, and injects matched historical features into noisy target tokens via lightweight sparse Geometric Correspondence Attention (GCA).**

## Method

### Overall Architecture
GEAR builds on a frozen Wan2.1-I2V-14B video diffusion backbone and operates as a chunk-wise autoregressive streaming pipeline. Given an initial image, a text prompt, and a long camera trajectory, the system maintains a growing streaming history bank (storing images, frame-aligned VAE latents, camera parameters, and estimated depths) alongside a global Invisible Octree. For each upcoming target camera chunk, GEAR first greedily retrieves a compact set of historical keyframes maximizing target-view geometric coverage. It then independently constructs a full-resolution local triangular mesh per retrieved frame and rasterizes it under both source and target cameras at latent resolution to build a multi-source patch correspondence cache. Next, it projects the Invisible Octree into each target view to discard projectable yet occluded false matches. During denoising, lightweight GCA modules inserted after self-attention in even-indexed DiT blocks allow each noisy target token to attend strictly to its valid matched historical tokens and inject the result via a residual branch. After decoding the generated chunk, pose-conditioned Depth Anything 3 estimates depths for the new frames, which are appended to the history bank and used to incrementally update the Invisible Octree for subsequent rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Streaming History Bank + Target Camera Chunk + Prompt"] --> B["Coverage-Guided Keyframe Retrieval<br/>Retain first & last frames + greedy new coverage"]
    B --> C["Geometry-Addressed Patch Memory<br/>Per-frame local mesh + dual-view face-ID rasterization"]
    C --> D["Invisible Octree Visibility Filtering<br/>Project global visibility proxy to reject occluded matches"]
    D --> E["Geometric Correspondence Attention (GCA)<br/>Sparse cross-attention on matched tokens + zero-init residual"]
    E --> F["Output: Generated Chunk + DA3 Depth Update<br/>Append to history bank & update Invisible Octree"]
    F -->|Autoregressive rollout to next chunk| B
```

### Key Designs

**1. Coverage-Guided Keyframe Retrieval: maximize geometric coverage of upcoming views under a fixed history budget**

Conditioning on all historical frames becomes computationally prohibitive and highly redundant over hundreds of frames. To fit within a fixed conditioning budget (9 frames during both training and inference), GEAR always anchors the context with the very first frame (preserving scene identity) and the most recent frame (ensuring inter-chunk continuity), then greedily selects the remaining keyframes based on their marginal geometric coverage of the upcoming target chunk.

Specifically, each historical frame's local geometry is projected into all target viewpoints in the chunk and filtered by the target-view Invisible Octree mask to obtain its visible coverage set $\mathcal{V}_s$. To prevent repeatedly picking frames from densely observed regions, GEAR tracks how many already-selected frames cover each target location $q$, denoted $n_q(\mathcal{S})$, and caps the marginal gain once a location has been covered $N_{\mathrm{covered}}=3$ times:

$$\Delta(s \mid \mathcal{S}) = \sum_{q \in \mathcal{V}_s} \mathbb{1}\!\left[n_q(\mathcal{S}) < N_{\mathrm{covered}}\right]$$

Greedily adding the highest-gain frame until the budget is filled ensures broad spatial coverage of the upcoming trajectory while preserving 2–3 complementary viewpoints for revisited regions so attention can later aggregate the cleanest evidence.

**2. Geometry-Addressed Patch Memory: establish latent token addresses from independent per-frame meshes without global 3D fusion**

Directly addressing video diffusion latent tokens requires a one-to-one mapping between latent frames and camera poses. Because the default Wan VAE temporally compresses frames after the first by $4\times$, a single latent frame blends multiple camera poses and causes severe geometric ambiguity under rapid motion. GEAR bypasses temporal compression by applying the VAE's single-frame encoding path independently to every frame, aligning each latent frame with a unique image, depth map, and camera pose.

Instead of fusing depths across frames into a global 3D mesh, GEAR back-projects each retrieved historical frame's depth map at full image resolution into an independent local triangular mesh, filtering out triangles whose relative edge depth discontinuity exceeds a threshold so that foreground-background boundaries are not blurred across latent downsampling. Each source mesh is then rasterized with nvdiffrast under both the source camera and the target camera at the latent grid resolution $H_\ell \times W_\ell$, producing discrete face-ID maps $F_s$ and $F_{s\to t}$. Because both maps come from the same local mesh, shared positive face IDs directly yield exact token-level correspondences:

$$\mathcal{C}_{s\rightarrow t}=\bigl\{(i,j)\ \big|\ F_{s\rightarrow t}(i)=F_{s}(j)>0\bigr\}$$

Aggregating these correspondences across all retrieved history-target frame pairs produces a multi-source patch correspondence cache $\mathcal{C} \in \mathbb{Z}^{N_t \times N_c \times H_\ell \times W_\ell \times 2}$. Because every correspondence originates from an independent per-frame mesh, any depth estimation error remains strictly local to that single access rather than accumulating permanently into a global 3D representation.

**3. Invisible Octree Visibility Filtering: reject projectable yet occluded correspondences using an appearance-free visibility proxy**

Single-frame projection cannot detect occlusions caused by geometry that was unobserved in source frame $s$: a background surface visible in frame $s$ may legally project onto a target pixel in frame $t$ even though a closer foreground object observed in other frames now occludes it. Feeding such occluded matches to attention leaks erroneous background features into foreground regions.

GEAR resolves this by maintaining a sparse global Invisible Octree $\mathcal{O}$ paired with an auxiliary global visible mesh $\mathcal{G}^{\mathrm{vis}}$ purely as a visibility proxy. Each octree node takes one of three states: `free` (in front of observed surfaces), `invisible` (behind observed surfaces and unresolved), or `partially visible` (recursively subdivided up to a $2^{10}$ equivalent grid). Initialized from the first frame, the proxy is updated conservatively after every generated chunk: ray-casting the octree BVH and rasterizing $\mathcal{G}^{\mathrm{vis}}$ into the new view identifies pixels where previously invisible space lies in front of the known visible surface ($d_t^{\mathrm{inv}}(p)+\epsilon < d_t^{\mathrm{vis}}(p)$), and only those newly exposed regions refine the octree and append triangles to $\mathcal{G}^{\mathrm{vis}}$. This prevents noisy later depth estimates from overwriting established visibility evidence. Before denoising a target chunk, projecting the global proxies into each target view yields an occlusion mask that purges occluded candidates from the correspondence cache. Crucially, the octree stores no appearance features and never acts as a rendering condition, keeping GPU Warp updates down to 3.4 s per 23-frame chunk.

**4. Geometric Correspondence Attention (GCA): sparse token-level visual memory retrieval with lightweight residual injection**

With the filtered correspondence cache in hand, GEAR concatenates the retrieved history latents and noisy target latents along the temporal axis and inserts lightweight GCA modules (hidden dimension 640; 262M total parameters, only 1.9% of the 14B backbone) after self-attention in every even-indexed DiT block. For each noisy target token $i$, GCA gathers only its valid matched historical tokens $\mathcal{N}(i)$ as keys and values and computes sparse cross-attention strictly over that candidate set:

$$\alpha_{ij} = \frac{\exp\!\left(q_{i}^{\top}k_{j}/\sqrt{d}\right)}{\sum_{m\in\mathcal{N}(i)}\exp\!\left(q_{i}^{\top}k_{m}/\sqrt{d}\right)}, \qquad o_{i}^{\mathrm{GCA}} = \sum_{j\in\mathcal{N}(i)}\alpha_{ij}v_{j}$$

When a target region is newly explored ($\mathcal{N}(i)=\emptyset$), GCA outputs zero so the pretrained video generator synthesizes unseen content naturally from its generative prior. When multiple historical views observe the same region, attention adaptively weights complementary appearance cues and suppresses geometrically misaddressed outliers. The aggregated feature is projected back via a zero-initialized matrix $W_O$ and added residually ($\widetilde{h}_i^T = h_i^T + W_O o_i^{\mathrm{GCA}}$), preserving the pretrained spatiotemporal dynamics at initialization while adding just 2.1% per-step denoising overhead.

### A Worked Example
Consider generating a 23-frame target chunk in H2V streaming mode from a 32-frame history bank. GEAR first pins frame 1 and frame 32, then greedily selects 7 additional frames with the highest new target-view coverage to assemble a 9-frame conditioning context. Independent full-resolution meshes are built for each of the 9 frames and dual-rasterized at latent resolution, giving each target patch up to 9 historical coordinate candidates; projecting the Invisible Octree into the target views filters out occluded candidates, leaving roughly 2–3 valid historical token addresses per revisited patch (and none for newly revealed regions). Across 25 flow-matching denoising steps, GCA in every even-indexed DiT block attends only to those 2–3 historical tokens per target patch and injects the residual correction. After frame-wise VAE decoding, uniformly sampled anchor frames from the history bank and the 23 newly generated frames are passed jointly to pose-conditioned Depth Anything 3 to estimate scale-consistent depths for the new frames (leaving stored historical depths untouched), after which the Invisible Octree is updated in 3.4 s and the rollout advances to the next chunk.

### Loss & Training
Keeping the Wan2.1-I2V-14B backbone frozen, GEAR jointly optimizes rank-32 LoRA adapters (to adapt the backbone to frame-aligned VAE latents) and the GCA modules under the standard conditional flow-matching objective. Training uses roughly 30K curated 55-frame clips ($480\times 832$) from DL3DV-10K for 10K iterations on 32 GPUs (global batch size 32, AdamW, peak learning rate $1\times 10^{-4}$ with 1K-step linear warm-up, BF16 mixed precision), sampling I2V mode (first frame predicting 32 frames) at 30% and H2V mode (first 32 frames as history bank retrieving 9 keyframes to predict 23 frames) at 70%.

To bridge the train-inference discrepancy caused by conditioning on ground-truth history during training versus self-generated history during autoregressive rollout, GEAR applies **Degraded-History Augmentation** to H2V samples starting at iteration 8K with probability $p_{\mathrm{deg}}=40\%$: historical latents are perturbed with a low noise level $\tau_h \sim \mathcal{U}(0, 0.3)$ and denoised by one stop-gradient reverse-flow step of the current model, $\hat{\mathbf{z}}_{\mathcal{H}} = \mathrm{sg}[\mathbf{z}_{\mathcal{H}}^{\tau_h} - \tau_h v_\theta(\mathbf{z}_{\mathcal{H}}^{\tau_h}, \tau_h)]$, replacing the clean history context. This exposes the model to realistic mild rollout distortions and substantially suppresses long-horizon visual drift and floater artifacts.

## Key Experimental Results

### Main Results
Evaluated on DL3DV-Evaluation (autoregressive generation along ground-truth trajectories with poses recovered via ViPE and aligned via Umeyama) and WorldScore-Static (50 randomly sampled scenes with closed-loop revisitation trajectories), GEAR consistently outperforms both explicit 3D memory baselines (Lyra2, Spatia, WorldStereo, UCM) and implicit memory baselines (HY-WorldPlay, Lingbot-World, Infinite-World).

| Method | Memory Paradigm | DL3DV SSIM ↑ | DL3DV LPIPS ↓ | DL3DV FVD ↓ | DL3DV TransErr ↓ | DL3DV RotErr ↓ | DL3DV ATE ↓ | WorldScore Content Align. ↑ | WorldScore Photo. Cons. ↑ | WorldScore Revisit SSIM ↑ | WorldScore Revisit LPIPS ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lyra2 | Explicit Corr. Emb. | 0.3359 | 0.5097 | 975.89 | 0.0157 | 0.1721 | 0.2514 | 0.6319 | 0.9357 | 0.3941 | 0.3218 |
| Spatia | Global 3D Fusion | 0.3081 | 0.5422 | 1074.13 | 0.0617 | 0.6973 | 1.1204 | 0.6331 | 0.8588 | 0.4407 | 0.3541 |
| WorldStereo | Global 3D Fusion | 0.3061 | 0.5502 | 846.46 | 0.0239 | 0.1717 | 0.2212 | 0.7003 | 0.0837 | 0.6253 | 0.2193 |
| UCM | Warped Pos. Enc. | 0.3412 | 0.6007 | 1431.67 | 0.0377 | 0.5184 | 0.6410 | 0.6773 | 0.9692 | 0.3412 | 0.4890 |
| HY-WorldPlay | Implicit Context | 0.2452 | 0.6213 | 1385.23 | 0.0508 | 0.6854 | 0.9634 | 0.5104 | 0.7939 | 0.2433 | 0.7288 |
| Lingbot-World | Implicit Context | 0.2608 | 0.6168 | 1309.27 | 0.0417 | 0.5988 | 0.7449 | 0.5564 | 0.0889 | 0.2495 | 0.7677 |
| Infinite-World | Implicit Hierarchy | 0.2532 | 0.6399 | 1582.43 | 0.1072 | 0.8473 | 2.3744 | 0.6302 | 0.9728 | 0.2536 | 0.7098 |
| **GEAR (Ours)** | **Geometry Routing** | **0.3645** | **0.4459** | **837.59** | **0.0116** | **0.1228** | **0.0436** | **0.7423** | **0.9732** | **0.6489** | **0.2019** |

(Note: On WorldScore-Static, GEAR also ranks best or tied-best on Style Consistency at 0.8700 and Subjective Quality at 0.5018.)

### Ablation Study
Component ablations and correspondence-perturbation stress tests on DL3DV-Evaluation:

| Config | SSIM ↑ | LPIPS ↓ | FVD ↓ | TransErr ↓ | RotErr ↓ | ATE ↓ | Note |
|---|---|---|---|---|---|---|---|
| w/o GCA | 0.1324 | 0.6549 | 1201.32 | 0.0406 | 0.4732 | 0.3471 | Backbone dense attention only; severe quality & pose collapse |
| w/ Dense Attention | 0.2749 | 0.5995 | 913.64 | 0.0351 | 0.4347 | 0.2924 | Same GCA parameter budget with dense history attention; ATE worsens 6.7× |
| w/o Invisible Octree | 0.3350 | 0.4869 | 878.28 | 0.0153 | 0.1551 | 0.0729 | Occluded false matches degrade appearance and trajectory adherence |
| w/o Degraded History | 0.3459 | 0.4763 | 1165.99 | 0.0127 | 0.1492 | 0.0664 | Ground-truth history only; FVD spikes by +328.4 with floater artifacts |
| w/ Corres. Disturbance | 0.3597 | 0.4513 | 842.15 | 0.0121 | 0.1273 | 0.0464 | Only 2–3 valid matches out of 9 (rest perturbed 64–128 px); minimal drop |
| **GEAR (Full)** | **0.3645** | **0.4459** | **837.59** | **0.0116** | **0.1228** | **0.0436** | Full model, best across all metrics |

### Key Findings
- **Sparse geometric addressing—not added capacity—drives the gain**: Replacing GCA's correspondence-restricted attention with parameter-matched dense cross-attention over the full retrieved history (`w/ Dense Attention`) drops SSIM from 0.3645 to 0.2749 and inflates ATE from 0.0436 to 0.2924, while removing GCA altogether collapses SSIM to 0.1324. Pruning the attention search space via geometry is therefore the decisive factor.
- **Degraded-history augmentation is critical for temporal fidelity (FVD)**: Removing degraded-history training causes only a modest SSIM dip (-0.0186) yet spikes FVD from 837.59 to 1165.99, confirming that exposure bias during long-horizon autoregressive rollouts manifests primarily as temporal floaters and compounding visual degradation.
- **Strong resilience to noisy depth and correspondence errors**: Under severe correspondence disturbance—retaining only 2–3 valid matches out of 9 while shifting the remaining 6–7 by 64–128 pixels—GEAR's SSIM drops by just 0.0048 and ATE moves from 0.0436 to 0.0464. This confirms that GCA's learned attention reliably down-weights feature-inconsistent distractors when valid historical evidence exists.
- **Negligible denoising overhead**: On a single GPU, Wan2.1-14B takes 33.8 s / 39.9 GB per denoising step; adding GCA increases this only to 34.5 s (+2.1%) / 40.9 GB. Updating the Invisible Octree takes 3.4 s per 23-frame chunk, leaving external Depth Anything 3 inference (14 s per 48-frame call) as the main extra latency component.

## Highlights & Insights
- **Clean decoupling of "geometry as address" and "attention as content selector"**: Rather than forcing 3D geometry to act as a persistent appearance container where reconstruction flaws compound irreversibly, GEAR demotes per-frame geometry to a transient pointer into high-fidelity latent memory, structurally eliminating global 3D fusion error accumulation.
- **Full-resolution local meshing with latent-resolution face-ID rasterization**: Downsampling depth maps directly to latent resolution smears foreground-background discontinuities; building discontinuity-filtered meshes at pixel resolution and matching discrete face IDs after dual-view rasterization achieves sharp geometric addressing at latent token cost.
- **Appearance-free Invisible Octree with conservative streaming updates**: Storing only tri-state visibility (`free` / `invisible` / `partially visible`) and updating exclusively where newly exposed space precedes known surfaces yields a lightweight, unbounded visibility filter that transfers readily to multi-view generation and embodied navigation pipelines.
- **One-step reverse-flow degraded history**: Simulating autoregressive rollout drift via a single stop-gradient reverse-flow step on lightly noised ground-truth latents avoids costly multi-step rollout training and generalizes cleanly to other flow-matching autoregressive video and world models.

## Limitations & Future Work
- **External 3D depth estimator overhead and dependency**: As acknowledged by the authors, GEAR relies on a frozen external Depth Anything 3 model after every generated chunk (14 s per 48-frame call), adding streaming latency and creating a potential failure point in textureless or extreme out-of-distribution scenes.
- **Static-scene assumption**: Both the evaluation benchmarks (DL3DV-Evaluation, WorldScore-Static) and rigid per-frame mesh projection assume predominantly static geometry; moving non-rigid objects (e.g., pedestrians or vehicles) will break static cross-view correspondences and misaddress dynamic regions.
- **Loss of temporal VAE compression**: Bypassing Wan VAE's $4\times$ temporal compression to maintain 1:1 latent-pose alignment reduces the physical duration representable per forward pass under a fixed memory budget and requires LoRA adaptation of the frozen backbone.
- **Future directions**: Jointly learning depth/correspondence addressing inside the generative backbone would eliminate external 3D model latency, while integrating dynamic-region masks or motion-aware correspondence relaxation would extend GEAR to dynamic interactive worlds.

## Related Work & Insights
- **vs Spatia / WorldStereo / GEN3C (Global 3D Fusion)**: These methods fuse observations into a persistent global 3D scene and re-render pixel-aligned conditions, causing local reconstruction errors to accumulate and trigger visual collapse over long trajectories; GEAR keeps visual memory as frame latents and uses per-frame geometry purely for addressing, cutting DL3DV ATE by 80.3% relative to WorldStereo.
- **vs Lyra 2.0 / UCM (Fusion-Free Geometric Correspondence)**: While all three avoid global 3D fusion, UCM warps positional encodings with a single target view per historical frame and Lyra 2.0 injects forward-warped coordinate/depth embeddings into DiT tokens; GEAR instead gathers the actual matched historical visual features as sparse K/V tokens in GCA and filters occlusions via an Invisible Octree for direct, clean visual retrieval.
- **vs WorldMem / HY-WorldPlay / Infinite-World (Implicit Context Memory)**: Implicit approaches rely on dense attention over retrieved or compressed history frames, struggling with precise camera adherence over long horizons (ATE 0.74–2.37); GEAR uses geometry to prune each token's memory search to a handful of visible candidates, sharply improving both trajectory accuracy and revisit fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The "geometry as address, attention as content" decoupling paired with dual-view face-ID addressing and an appearance-free Invisible Octree is remarkably clean and original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive comparisons against 7 strong recent baselines on DL3DV-Eval and WorldScore-Static plus decisive ablations (parameter-matched dense attention and perturbation tests), though dynamic-scene evaluation is absent.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, intuitive exposition, and thorough appendix details covering algorithms, equations, and wall-clock inference costs.
- Value: ⭐⭐⭐⭐⭐ Endowing a frozen 14B video backbone with minute-long consistent memory and precise camera control using only 1.9% extra parameters offers high practical value for interactive world modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation](merope_metric_rotary_position_embedding_for_camera-controlled_video_generation.md)
- [\[ICLR 2027\] The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation](the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video.md)
- [\[ICML 2026\] MotiMotion: Motion-Controlled Video Generation with Visual Reasoning](../../ICML2026/video_generation/motimotion_motion-controlled_video_generation_with_visual_reasoning.md)
- [\[ICLR 2027\] Memento: Reconstruct to Remember for Consistent Long Video Generation](memento_reconstruct_to_remember_for_consistent_long_video_generation.md)
- [\[NeurIPS 2025\] VORTA: Efficient Video Diffusion via Routing Sparse Attention](../../NeurIPS2025/video_generation/vorta_efficient_video_diffusion_via_routing_sparse_attention.md)

</div>

<!-- RELATED:END -->
