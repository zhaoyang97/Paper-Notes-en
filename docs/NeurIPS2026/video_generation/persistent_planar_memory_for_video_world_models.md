---
title: >-
  [Paper Note] Persistent Planar Memory for Video World Models
description: >-
  [NeurIPS 2026][video_generation][video world models] PPMem integrates compact 7-DoF plane primitives into a video diffusion transformer as persistent 3D memory, enabling consistent long-horizon video generation and metric geometry under large viewpoint shifts.
tags:
  - NeurIPS 2026
  - video_generation
  - video world models
  - plane primitives
  - persistent 3D memory
date: 2026-10-31
content_hash: 76f92a4e8c1b3d5a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/persistent_planar_memory_for_video_world_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/persistent_planar_memory_for_video_world_models/) for clean math rendering, diagrams, and cross-venue search.

# Persistent Planar Memory for Video World Models

**Conference**: NeurIPS 2026  
**arXiv**: [2610.23795](https://arxiv.org/abs/2610.23795)  
**OpenReview**: [https://openreview.net/forum?id=gLnVSxwQF6](https://openreview.net/forum?id=gLnVSxwQF6)  
**Paper**: [https://arxiv.org/abs/2610.23795](https://arxiv.org/abs/2610.23795)  
**Area**: Video Generation  
**Keywords**: Video World Models, Planar Primitives, Persistent 3D Memory, Video Diffusion Transformers, Depth Token Fusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/persistent_planar_memory_for_video_world_models/](https://en.papernotes.org/NeurIPS2026/video_generation/persistent_planar_memory_for_video_world_models/)  

## TL;DR
PPMem adopts compact parametric plane primitives as persistent 3D spatial memory for video world models, jointly predicting video and metric planar geometry in an autoregressive chunked diffusion framework and conditioning future chunks via forward-rendered depth, maintaining cross-view visual and geometric coherence across hundreds of frames with under 5 MB of 3D memory.

## Background & Motivation
Video world models that generate, simulate, and explore physical environments require a persistent 3D representation of what they have previously produced across long sequences, rather than merely synthesizing isolated short clips. Existing approaches to video world modeling broadly bifurcate into two paradigms: pure-video diffusion models (such as Genie 3 and LingBot-world), which rely on massive implicit sequence capacity to preserve coherence but fail to expose any explicit, exportable 3D physical state; and 3D-grounded world models (such as Gen3C with a 2-frame point buffer, VMem with an external surfel bank, and SPMem with a growing TSDF volume), which explicitly maintain 3D geometric state but suffer from heavy point-cloud memory footprints, drift from external monocular depth estimators, and an inability to adaptively consolidate past geometric errors.

The core tension lies in the fact that long-horizon camera exploration requires spatial memory to be simultaneously compact, geometrically explicit, cross-view consistent, and dynamically adaptive. Dense per-pixel point representations explode into hundreds of millions of points over several hundred frames (occupying gigabytes of memory) while lacking structural regularity; in contrast, frame-retrieval mechanisms provide no surface constraints. Human perception builds structural abstractions of environments using geometric primitives, and human-made scenes—such as walls, floors, ceilings, facades, and tabletops—are predominantly piece-wise planar. A single planar primitive parameterized by only 7 numbers (center depth, 2D rectangular extents, and a rotation quaternion) explicitly encodes continuous surface geometry while being orders of magnitude more compact than dense point clouds.

This paper's angle of attack is to elevate planar primitives from reconstruction tools to the core spatial memory structure inside a generative world model. **Core idea: integrate compact 7-parameter planar primitives into a video diffusion transformer to jointly predict video frames and local geometry, maintain a persistent global plane pool via multi-view geometric merging and forward-looking pruning, and re-inject rasterized metric depth into future generation chunks via depth token fusion, achieving long-horizon metric-scale visual and geometric consistency with under 10 MB of memory.**

## Method

### Overall Architecture
PPMem is instantiated upon a 5B Wan 2.2 video diffusion transformer (DiT) and generates long sequences through autoregressive chunks of 25 frames, using the last frame of each chunk to seed the next. In each chunk, target camera trajectories condition the projection of historical source-view RGB frames, soft visibility masks, and partial depth maps rasterized from the persistent plane pool. These conditioning signals are fed into the DiT via latent channel concatenation and token-level depth fusion. The backbone decouples video generation from geometric prediction: 50 flow-matching denoising steps run on the frozen video backbone to preserve visual fidelity, followed by a single forward pass with geometry LoRA adapters and an upsampling feature decoder to regress 7-parameter plane primitives. The predicted primitives are merged into the persistent plane pool via an observation-quality-guided merging pipeline and rasterized into metric depth maps to condition the next chunk.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Frame & Camera Trajectory<br/>Target Poses & Source Frames"] --> Cnd["Conditioning Assembly & Look-Ahead Rendering<br/>Projected RGB, Masks & Rendered Depth"]
    Cnd --> DTF["Depth Token Fusion & Patch Masking<br/>ViT Depth Tokens + Three-Tier Masking"]
    DTF --> Dec["Two-Stage Decoupled Generation<br/>Frozen Stage-1 DiT + Geometry LoRA Pass"]
    Dec --> Pred["Planar Prediction Head<br/>7-DoF Primitives Regressed via MLPs"]
    Pred --> Pool["Persistent Plane Pool Maintenance & Merging<br/>Floater Removal, Dedup & Pruning"]
    Pool -->|Cross-Chunk Geometric Feedback & Depth Rasterization| Cnd
    Dec --> OutVid["Generated Video Sequence<br/>High-Fidelity RGB Video"]
    Pool --> OutGeo["Metric 3D Geometry Output<br/>Metric Depth, Normals & Exportable Planes"]
```

### Key Designs

**1. Persistent Plane Memory Pool and Merging Pipeline: Preventing Memory Explosion and Floaters**
Dense 3D point representations accumulate millions of points over extended generation rollouts, creating severe memory bloat and compounding visual floaters. PPMem represents scene geometry as a global set of parametric plane primitives $\mathcal{P} = \{\mathbf{p}_1, \mathbf{p}_2, \ldots\}$, where each primitive is defined by 7 parameters: center depth $z$ along the camera ray (yielding 3D center $\mathbf{x}$ via intrinsics), rectangular extents $(s_x, s_y)$, and a rotation quaternion $\mathbf{q} \in \mathbb{R}^4$ whose third column gives the surface normal $\mathbf{n}$. Each primitive is rendered via differentiable rectangular Gaussian rasterization. To maintain the pool across chunks without gradient optimization, new planes $\mathcal{P}_{\text{new}}$ are merged using an observation quality score:
$$
s = \frac{r}{|\cos\theta|}
$$
where $r$ is the Euclidean distance from the creating camera to the primitive center, and $\theta$ is the angle between the viewing ray and the normal vector. A smaller $s$ indicates a closer, more perpendicular viewpoint and thus higher geometric reliability. The merging pipeline applies three key operations:
- **Floater removal**: pool planes positioned in front of newly predicted surfaces by a relative margin $\delta_{\text{occ}} = 0.1$ are deleted when verified by multi-camera agreement ($\ge 20\%$ of current chunk cameras);
- **Bidirectional quality deduplication**: within an $\epsilon_{\text{same}} = 0.5\,\text{m}$ radius, intra-chunk deduplication eliminates redundant primitives by ~80%, and cross-chunk replacement retains only the primitive with the superior quality score $s$;
- **Forward-looking pruning**: utilizing the upcoming target camera trajectory, pool planes that will be observed much closer in the next chunk ($r_{\text{next}} / r_{\text{created}} < \tau = 0.3$) are proactively pruned, because the impending chunk will supply higher-resolution replacements.
Across a 400-frame exploration, this maintenance consolidates the full scene into ~100K primitives (~5 MB memory), three orders of magnitude more compact than dense point clouds.

**2. Depth Token Fusion (DTF) Module: Robust Conditioning under Sparse Rendered Geometry**
Depth rendered from an evolving plane pool inherently contains unobserved regions, holes, and partial boundaries. Merely concatenating VAE-encoded depth latents along the channel dimension causes the model to lose fine-grained metric scale information due to downsampling bottlenecks. PPMem introduces the Depth Token Fusion (DTF) module, which employs a lightweight ViT-Base encoder (~87M parameters, initialized from DINOv2-Base, ~1.7% of the 5B DiT) to process $16 \times 16$ patch-convolved depth features at pixel resolution. To make the architecture robust to irregular depth coverage, a three-tier masking strategy is enforced during training:
- Fully invalid patches (zero depth coverage) are strictly dropped;
- Mixed patches (partial boundary coverage) are dropped with probability $\rho_{\text{mix}} = 0.75$;
- Fully valid patches are randomly masked to reach an overall target mask ratio in $[0.6, 0.9]$.
In scale faithfulness stress tests, DTF tracks ground-truth metric scaling with a ratio of $1.00 \pm 0.01$, whereas channel concatenation alone suffers from compressed responses at extreme distance scales.

**3. Two-Stage Decoupled Backbone and Geometry Prediction Head: Resolving Multi-Task Interference**
Directly co-training video diffusion with discrete geometric parameter regression induces multi-task friction, which degrades textural video quality. PPMem enforces a two-stage training and inference decoupling strategy:
- **Stage 1 (Video backbone fine-tuning)**: fine-tunes the 5B Wan 2.2 DiT on camera-controlled video synthesis using standard flow-matching loss with projected source views and context frames;
- **Stage 2 (Geometry adaptation)**: freezes the video backbone entirely and introduces LoRA adapters (Rank=256, $\alpha=256$) across the self-attention layers of all 30 DiT blocks, alongside a feature decoder upsampling DiT spatial features by $2\times$ (initialized from Wan VAE upsampling blocks) and three MLPs regressing log-depth $z \in [0.2, 277]\,\text{m}$, extents $(s_x, s_y)$, and quaternion $\mathbf{q}$.
During inference, 50 denoising steps run on the frozen video backbone without LoRA to preserve pristine video fidelity. Only upon reaching the final step is a single forward pass executed with geometry LoRA enabled to extract plane primitives, completely decoupling compute overhead and model performance.

### Loss & Training
Stage 2 training optimizes geometry modules while keeping the Stage 1 video DiT weights frozen. The geometric objective balances per-patch accuracy, differentiable rasterization, and spatial smoothness:
$$
\mathcal{L} = \underbrace{\lambda_d \mathcal{L}_{\text{depth}} + \lambda_n \mathcal{L}_{\text{normal}}}_{\text{per-patch}} + \underbrace{\lambda_d^r \mathcal{L}_{\text{depth}}^{\text{rend}} + \lambda_n^r \mathcal{L}_{\text{normal}}^{\text{rend}}}_{\text{rasterization}} + \lambda_s \mathcal{L}_{\text{smooth}}
$$
where $\mathcal{L}_{\text{depth}}$ is the log-space L1 error on center depths, $\mathcal{L}_{\text{normal}}$ combines cosine similarity and L1 loss on normal vectors, $\mathcal{L}_{\text{depth}}^{\text{rend}}$ and $\mathcal{L}_{\text{normal}}^{\text{rend}}$ compare differentiable rectangular Gaussian rasterization against ground-truth metric maps (activated after 1,000 warmup iterations), and $\mathcal{L}_{\text{smooth}}$ enforces total variation regularization. Default loss weights are $\lambda_d = 0.2$, $\lambda_n = 0.05$, $\lambda_d^r = 0.02$, $\lambda_n^r = 0.01$, and $\lambda_s = 0.02$. Training uses AdamW with a learning rate of $1 \times 10^{-5}$ for 5,000 iterations in Stage 2 following 7,000 iterations in Stage 1.

## Key Experimental Results

### Main Results
On DL3DV and RealEstate10K (RE10K), PPMem is benchmarked against leading 3D-grounded video generation baselines (Gen3C, Voyager, VMem, and SPMem) across short-context ($N=49$) and mid-context ($N=121$) regimes under native resolutions.

| Dataset | Method | PSNR ↑ | LPIPS ↓ | CLIPsim ↑ | DINOv2sim ↑ | Frames ($N$) |
|---|---|---|---|---|---|---|
| DL3DV | Gen3C | 15.74 / 13.59 | 0.474 / 0.565 | 0.847 / 0.798 | 0.710 / 0.585 | 49 / 121 |
| DL3DV | Voyager | 12.84 / 11.35 | 0.568 / 0.649 | 0.796 / 0.760 | 0.615 / 0.516 | 49 / 121 |
| DL3DV | VMem | 11.88 / 10.87 | 0.636 / 0.722 | 0.781 / 0.696 | 0.477 / 0.274 | 49 / 121 |
| DL3DV | SPMem | 14.70 / 13.03 | 0.492 / 0.607 | 0.853 / 0.788 | 0.703 / 0.536 | 49 / 121 |
| DL3DV | **PPMem (Ours)** | **16.99 / 13.98** | **0.335 / 0.464** | **0.909 / 0.863** | **0.861 / 0.769** | **49 / 121** |
| RE10K | Gen3C | 21.93 / 19.22 | 0.238 / 0.303 | 0.925 / 0.912 | 0.949 / 0.906 | 49 / 121 |
| RE10K | Voyager | 17.43 / 15.88 | 0.315 / 0.389 | 0.900 / 0.881 | 0.877 / 0.827 | 49 / 121 |
| RE10K | VMem | 11.69 / 11.07 | 0.626 / 0.678 | 0.812 / 0.754 | 0.547 / 0.402 | 49 / 121 |
| RE10K | SPMem | 18.42 / 16.43 | 0.279 / 0.375 | 0.920 / 0.892 | 0.902 / 0.819 | 49 / 121 |
| RE10K | **PPMem (Ours)** | **22.46 / 19.34** | **0.168 / 0.254** | **0.965 / 0.952** | **0.949 / 0.910** | **49 / 121** |

### Ablation Study
On the DL3DV indoor subset (56 scenes over 3 autoregressive chunks at $288 \times 512$), architectural variants are evaluated under identical checkpoints without retraining.

| Variant | PSNR ↑ | LPIPS ↓ | CLIPsim ↑ | DINOv2sim ↑ | AbsRel ↓ | $\delta < 1.25$ ↑ (%) | Normal Error ↓ ($^\circ$) | Note |
|---|---|---|---|---|---|---|---|---|
| Without persistent memory | 14.58 | 0.407 | 0.835 | 0.733 | 0.272 | 64.0 | 25.2 | Same-model self-rollout |
| MoGe-2 point cloud | 14.37 | 0.423 | 0.832 | 0.716 | 0.339 | 55.0 | 25.8 | External monocular PC |
| Post-hoc Plana3R | 14.22 | 0.432 | 0.829 | 0.713 | 0.311 | 57.0 | 26.3 | Post-hoc planar reconstruction |
| **Joint plane pool (Ours)** | **14.91** | **0.387** | **0.835** | **0.741** | **0.210** | **70.3** | **24.1** | **Full joint model** |
| No depth conditioning | 14.19 | 0.430 | 0.826 | 0.709 | 0.436 | 30.7 | 25.8 | Depth collapses |
| Channel concat only | 14.88 | 0.388 | 0.838 | 0.743 | 0.212 | 72.3 | 23.8 | Scale fidelity degrades |
| Plana3R upsampling head | 14.68 | 0.395 | 0.832 | 0.737 | 0.256 | 59.2 | 26.2 | Lacks VAE spatial prior |
| w/o rasterization loss | 14.82 | 0.391 | 0.834 | 0.736 | 0.217 | 66.4 | 25.4 | Extent learning degrades |

### Key Findings
- **Long-Horizon Persistence under Large Viewpoint Shifts**: In 300–400 frame DL3DV rollouts, VMem collapses early and Gen3C/SPMem drift steadily, while PPMem leads the second-best baseline on DINOv2 similarity by ~0.27 at frame 300, maintaining structural integrity across extensive camera loops.
- **Internal Joint Prediction Beats External Estimators**: Jointly predicting plane primitives directly from DiT features surpasses post-hoc reconstruction and external monocular point clouds (MoGe-2) by +15.3 pp on depth accuracy ($\delta < 1.25$: 70.3% vs 55.0%), demonstrating that the generation backbone inherently aligns visual and geometric tokens.
- **Scene Planarity Correlation**: Across 100 DL3DV scenes divided into planarity tertiles, scenes with high planar coverage achieve higher PSNR (15.27 vs 12.98) and lower depth error (AbsRel 0.195 vs 0.289), confirming that planar priors effectively scaffold structured man-made environments.

## Highlights & Insights
- **Planar Primitives as 3D World Model State**: Replaces unmanageable point clouds with an ultra-compact (~5 MB), geometrically explicit set of 7-parameter oriented rectangles, reconciling persistent 3D memory with diffusion context limits.
- **Forward-Looking Geometric Pruning**: Exploits known future camera poses to proactively remove distant coarse primitives that will be superseded by incoming close-up views, maintaining a clean memory pool without test-time optimization.
- **Decoupled Training and Inference**: Retains 100% of the video generator's visual fidelity by freezing Stage 1 diffusion weights, isolating geometric parameter prediction into a single post-denoising LoRA forward pass.

## Limitations & Future Work
- **Representation Limits on Organic Geometry**: Highly non-planar structures (such as dense foliage, hair, or flowing water) are difficult to approximate with flat rectangular primitives, causing loss of fine high-frequency details.
- **Absence of Bidirectional Co-Adaptation**: Freezing the video backbone during Stage 2 avoids visual degradation but prevents geometry objectives from back-propagating into the core video diffusion representations.
- **Static Scene Assumption**: The current global planar memory pool assumes a static environment; integrating time-varying dynamic primitives is necessary for general interactive simulation.

## Related Work & Insights
- **vs Gen3C**: Gen3C only preserves a sliding 2-frame point buffer and discards all historical geometry beyond two frames, causing severe drift during long camera loops; PPMem retains a persistent global plane pool that supports loop closure and consistent re-observation.
- **vs VMem**: VMem relies on external models to store surfels and retrieve raw historical frames, causing memory to scale linearly; PPMem uses internally predicted planes with online deduplication, bounding total scene memory to ~5 MB.
- **vs Voyager**: Voyager jointly predicts RGB and relative disparity depth without constructing an explicit, metric 3D scene model; PPMem predicts metric-scale plane primitives and maintains a globally registered spatial memory.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering use of parametric planar primitives as persistent 3D memory in video world models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across short and 350+ frame regimes, extensive ablations on merging stages, and depth scale fidelity tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, structured method descriptions, and complete mathematical formulation.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly practical and scalable foundation for long-horizon 3D-consistent world simulation and robotic planning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Addressable Memory for Video World Models](addressable_memory_for_video_world_models.md)
- [\[NeurIPS 2026\] PermaVid: Consistent Video Generation Across Edits via Disentangled Context Memory](https://en.papernotes.org/NeurIPS2026/video_generation/permavid_consistent_video_generation_across_edits_via_disentangled_context_memor/)
- [\[NeurIPS 2026\] LongScape: Advancing Long-Horizon Embodied World Models with Context-Aware MoE](longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe.md)
- [\[ECCV 2026\] MemLearner: Learning to Query Context Memory for Video World Models](https://en.papernotes.org/ECCV2026/video_generation/memlearner_learning_to_query_context_memory_for_video_world_models/)
- [\[NeurIPS 2026\] RoboAlign-R1: Distilled Multimodal Reward Alignment for Robot Video World Models](roboalign-r1_distilled_multimodal_reward_alignment_for_robot_video_world_models.md)

</div>

<!-- RELATED:END -->
