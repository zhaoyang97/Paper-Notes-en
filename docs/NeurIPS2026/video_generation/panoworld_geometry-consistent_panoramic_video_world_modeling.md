---
title: >-
  [Paper Note] PanoWorld: Geometry-Consistent Panoramic Video World Modeling
description: >-
  [NeurIPS 2026][video_generation][Panoramic Video] Frames panoramic video generation as geometry-consistent world modeling using depth and 3D trajectory regularizers from a single perspective image.
tags:
  - NeurIPS 2026
  - Video Generation
  - Panoramic Video
  - World Model
  - Geometric Consistency
date: 2026-10-31
content_hash: 7fa6b8241d91ac38
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/panoworld_geometry-consistent_panoramic_video_world_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/panoworld_geometry-consistent_panoramic_video_world_modeling/) for clean math rendering, diagrams, and cross-venue search.

# PanoWorld: Geometry-Consistent Panoramic Video World Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15391](https://arxiv.org/abs/2605.15391)  
**OpenReview**: [https://openreview.net/forum?id=vq6RcMt70J](https://openreview.net/forum?id=vq6RcMt70J)  
**Code**: [https://github.com/ostadabbas/PanoWorld](https://github.com/ostadabbas/PanoWorld)  
**Area**: Video Generation  
**Keywords**: Panoramic Video Generation, Video World Model, Geometric Consistency, Diffusion Transformer, 3D Trajectory Supervision  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/panoworld_geometry-consistent_panoramic_video_world_modeling/](https://en.papernotes.org/NeurIPS2026/video_generation/panoworld_geometry-consistent_panoramic_video_world_modeling/)  

## TL;DR
PanoWorld reformulates panoramic video generation as geometry- and dynamics-consistent latent world-state modeling, incorporating spherical adaptation (latitude-aware RoPE, area weighting, circular shift) and offline pseudo-labeled depth and 3D trajectory consistency losses onto a pretrained perspective DiT to synthesize coherent 360° video from a single image and prompt.

## Background & Motivation
Video world models have emerged as a foundational paradigm for learning structured internal representations of physical environments, aiming beyond pixel-level appearance generation toward latent dynamical systems capable of physical prediction, simulation, and planning. However, existing video world models operate almost exclusively within the confined field of view (FOV) of standard perspective cameras, where the latent state only reflects a partial observation of the surrounding environment. This partial observability severely impedes tasks that demand holistic spatial awareness—such as immersive telepresence, robotic manipulation, and embodied navigation—as moving objects or key landmarks frequently move out of frame, making cross-view correspondence and persistent coordinate alignment fragile.

Panoramic equirectangular projection (ERP) video provides a compelling alternative by capturing the full spherical observation domain ($\Omega_t = \mathbb{S}^2$) within a single unified coordinate frame. Despite its natural advantages for spatial reasoning, existing panoramic video generators (e.g., 360DVD, ARGUS, Imagine360) remain fundamentally visual synthesis engines. Their objectives minimize appearance-level reconstruction errors between generated and ground-truth pixel sequences, leaving the underlying 3D geometry and multi-frame physical dynamics unconstrained in the latent space. Consequently, while generated panoramas display plausible per-frame textures, they frequently suffer from severe depth jitter, broken correspondences across adjacent spherical patches, and physically implausible object motion trajectories across the spherical surface.

To build an authentic panoramic world model for embodied AI, panoramic video synthesis must transition from cosmetic frame filling to rigorous latent state completion and geometric evolution. **Core idea: formulate panoramic video generation as a geometry- and dynamics-consistent state modeling problem, adapting a pretrained perspective video world model to spherical geometry and imposing multi-frame depth and unprojected 3D point trajectory consistency losses that ground latent state transitions into physically coherent physical dynamics.**

## Method

### Overall Architecture
PanoWorld builds upon Cosmos Predict 2.5, a rectified-flow DiT video world model paired with a WAN 2.1 3D VAE ($8\times$ spatial and $4\times$ temporal downsampling) and a frozen Qwen2.5-VL-7B text encoder. Given a single perspective image crop and a scene caption, PanoWorld generates a geometry-consistent 93-frame 360° ERP video. During training on PanoGeo, random perspective frustums (FOV $30^\circ \sim 120^\circ$, randomized yaw and pitch) are cropped to simulate partial observations, casting generation as a state-completion task in rectified flow.

The pipeline incorporates three key mechanisms: spherical geometry adaptation to eliminate equirectangular distortion artifacts, dual-branch conditioning that injects semantic and geometric spatial cues into the DiT, and joint geometric regularization supervising clean latent predictions $\hat{\mathbf{z}}_0$ through a lightweight depth estimation head and unprojected 3D trajectory dynamics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input: Single Perspective Image + Scene Caption"] --> M1["Spherical Geometry Adaptation<br/>Latitude-aware RoPE and circular shift"]
    In --> M2["Multi-path Conditioning<br/>SigLIP2 semantic features & ERP reference latent"]
    M1 --> DiT["Pano Diffusion Transformer (DiT)<br/>Rectified-flow velocity prediction & clean latent estimation"]
    M2 --> DiT
    DiT --> M3["Geometry-Aware Auxiliary Regularization<br/>Lightweight depth head & 3D world trajectory alignment"]
    M3 --> Out["Panoramic World Video Output<br/>Geometry-consistent 360° video & 4D point cloud"]
```

### Key Designs

**1. Spherical Geometry Adaptation: Mitigating Polar Distortions and Boundary Seams**
Equirectangular projection maps spherical longitude $\lambda \in [-\pi, \pi]$ and latitude $\phi \in [-\pi/2, \pi/2]$ to a 2D planar canvas, introducing horizontal pixel stretching proportional to $1/\cos\phi$ near the poles. Conventional linear Rotary Position Embeddings (RoPE) and unweighted pixel losses over-emphasize polar regions, distorting attention maps and gradient updates. PanoWorld replaces standard vertical linear RoPE indices with a latitude-aware non-linear formulation matching spherical angular intervals:
$$\text{pos}_h = \frac{H-1}{2} \left( \sin\left( \frac{\pi h}{H-1} - \frac{\pi}{2} \right) + 1 \right), \quad \text{pos}_w = w$$
This formulation naturally compresses grid indices near the poles in accordance with spherical geometry. Furthermore, all pixel-space geometric losses are weighted by the spherical differential surface area factor $w_h = \cos\phi(h)$, compensating for solid-angle variations $\mathrm{d}\Omega = \cos\phi\,\mathrm{d}\phi\,\mathrm{d}\lambda$. To eliminate boundary discontinuities where the left ($\lambda = -\pi$) and right ($\lambda = \pi$) edges represent the identical 3D meridian, random horizontal circular shifts are applied during training, ensuring seamless 360° wrap-around generation during inference.

**2. Multi-path Conditioning: Decoupling Dense Semantics and Projected Reference Latents**
Rather than conditioning on a static anchor image or global CLIP embeddings, PanoWorld establishes complementary semantic and geometric input pathways. For semantic guidance, observed perspective frames are encoded by a frozen SigLIP2 vision encoder to obtain dense spatial tokens, which are projected into the DiT feature space and injected via cross-attention layers to reinforce fine-grained object grounding. For geometric guidance, perspective frames are unprojected and mapped onto an equirectangular canvas using camera parameters (FOV, yaw, pitch), unobserved areas are padded with Gaussian noise, and the result is encoded by WAN 2.1 into reference latents $\mathbf{z}_{\text{ref}}$. These reference latents are channel-concatenated with noisy latents $\mathbf{z}_{\text{noise}}$ and a binary visibility mask $\mathbf{m}_{\text{spatial}}$. During denoising, blended diffusion reinserts the observed region latents at every step, prompting the model to focus generation capacity on hallucinating unseen spherical regions.

**3. Geometry-Aware Auxiliary Regularization: Joint Depth and 3D Trajectory Supervision**
Because roughly 75% of the panoramic sphere lies outside the initial perspective frustum, unregularized generation suffers from spatial distortion and temporal identity drift. PanoWorld introduces two complementary regularizers on the estimated clean latent $\hat{\mathbf{z}}_0$. First, a lightweight 3D convolutional depth head (~138K parameters) maps $\hat{\mathbf{z}}_0$ to a normalized depth map $\hat{D} \in [0, 1]^{1 \times T' \times H' \times W'}$, supervised against offline Depth Any Panoramas (DAP) pseudo-ground-truth using a masked L1 loss and edge-preserving spatial gradients. Second, to guarantee temporal trajectory plausibility, 2D feature tracks $\mathbf{u}_{p,t}$ from CoTracker3 are lifted into 3D camera rays via predicted depth $\hat{D}$ and rotated into the world coordinate frame:
$$\mathbf{X}_{p,t}^{\text{pred}} = \mathbf{R}_t^\top \bigl( \pi_{\mathbb{S}^2}(\mathbf{u}_{p,t}, \hat{D}(\mathbf{u}_{p,t})) - \mathbf{t}_t \bigr)$$
To supervise dynamics beyond static positioning, position, velocity, and acceleration are assembled into an augmented state $\boldsymbol{\xi}_{p,t} = [\mathbf{X}_{p,t}; \alpha \Delta\mathbf{X}_{p,t}; \beta \Delta^2\mathbf{X}_{p,t}] \in \mathbb{R}^9$ (with $\alpha=0.5, \beta=0.25$), supervised against offline GT tracks. This unprojection mechanism couples depth estimation with motion coherence: depth errors directly disrupt 3D trajectory smoothness, forcing the DiT denoiser and depth head to co-evolve physically valid spatio-temporal representations.

### Loss & Training
The overall training objective combines rectified-flow velocity matching with the geometric regularizers:
$$\mathcal{L} = \mathcal{L}_{\text{visual}} + \lambda_d \mathcal{L}_{\text{depth}} + \lambda_\tau \mathcal{L}_{\text{track}}$$
with fixed weights $\lambda_d = 0.3$ and $\lambda_\tau = 0.06$. To prevent noisy intermediate latents at early diffusion steps from destabilizing training, both geometric losses are modulated by a quadratic noise-adaptive factor $c(\sigma) = \mathbf{1}[\sigma < \sigma_{\max}] \cdot (1 - \sigma / \sigma_{\max})_+^2$ with $\sigma_{\max} = 3.0$.

Training is organized in two progressive stages: Stage 1 operates at $256 \times 512$ resolution across 93 frames ($T'=24$ latent frames) for 6,000 steps to establish global spherical layout and wrap-around continuity; Stage 2 refines high-frequency details at $512 \times 1024$ resolution for 2,000 steps. The model optimizes via AdamW with a learning rate of $2 \times 10^{-5}$ and a 1,000-step linear warmup for auxiliary weights. At inference, a two-round cascaded rollout produces the final 93-frame panoramic video, which can be lifted via spherical unprojection and 3D Gaussian Splatting into fully navigable novel-view trajectories.

## Key Experimental Results

### Main Results
Evaluation is conducted on the balanced 150-clip PanoGeo evaluation benchmark (50 held-out self-captured clips, 50 real-world Argus YouTube clips, 50 synthetic Habitat-Sim clips) under an input-parity protocol. Metrics evaluate visual realism (FVD, FAED, FID), caption fidelity (CLIP-T), and correspondence-free geometric self-consistency derived from predicted videos using DAP depth and CoTracker3 tracks (3D-Smooth, Depth-$\sigma$, Tr-Life).

| Method | FVD ↓ | FAED ↓ | FID ↓ | CLIP-T ↑ | 3D-Smooth (m) ↓ | Depth-$\sigma$ ↓ | Tr-Life ↑ |
|---|---|---|---|---|---|---|---|
| **Stage 1: Single Perspective Image + Caption** | | | | | | | |
| 360DVD (Wang et al., 2024) | 100.7 | 94.6 | 191.8 | 0.262 | 0.204 | 0.038 | 0.922 |
| Imagine360 (Tan et al., 2025) | 67.7 | 96.6 | 142.9 | 0.253 | 0.115 | 0.045 | 0.915 |
| ARGUS (Luo et al., 2025) | 65.0 | **82.7** | 152.5 | 0.212 | 0.032 | 0.021 | 0.993 |
| Follow-Your-Canvas (Chen et al., 2025a) | 82.2 | 108.8 | 182.3 | **0.279** | 0.113 | 0.048 | 0.935 |
| OmniRoam (Liu et al., 2026) | 98.8 | 131.2 | 178.4 | 0.132 | 4.079 | 0.299 | 0.231 |
| **PanoWorld (Ours)** | **56.1** | 83.4 | **136.4** | 0.264 | **0.025** | **0.013** | **0.994** |
| **Stage 2: Single ERP First Frame + Caption** | | | | | | | |
| OmniRoam (Liu et al., 2026) | 39.7 | 53.6 | 69.7 | 0.233 | **0.774** | 0.147 | 0.628 |
| **PanoWorld (Ours)** | **28.5** | **41.5** | **55.4** | **0.253** | 0.981 | **0.032** | **0.896** |

### Ablation Study
Ablations isolate the impact of auxiliary geometric regularizers $\lambda_d$ and $\lambda_\tau$ under identical model backbones, spherical adaptations, and two-stage training schedules on PanoGeo.

| Config | $\mathcal{L}_{\text{depth}}$ | $\mathcal{L}_{\text{track}}$ | FVD ↓ | CLIP-T ↑ | 3D-Smooth (m) ↓ | Depth-$\sigma$ ↓ | Tr-Life ↑ | Note |
|---|---|---|---|---|---|---|---|---|
| Baseline (no geom loss) | ✗ | ✗ | 56.72 | 0.263 | 0.051 | 0.028 | 0.958 | Inherits Cosmos prior & panoramic conditioning |
| With Depth loss only | ✓ | ✗ | 57.47 | **0.267** | 0.041 | 0.016 | 0.981 | Cuts Depth-$\sigma$ by 43%, stabilizes geometry |
| With Track loss only | ✗ | ✓ | 57.05 | 0.263 | 0.031 | 0.014 | 0.992 | Drives trajectory smoothness, retroactively guides depth |
| **Full Model** | ✓ | ✓ | **56.12** | 0.264 | **0.025** | **0.013** | **0.994** | Halves 3D error & depth variance while improving FVD |

### Key Findings
- **Geometric Regularization Enhances Perceptual Quality**: Adding geometric losses does not impair visual fidelity; in fact, FVD improves from 56.72 to 56.12 while cutting Depth-$\sigma$ by over 53% ($0.028 \to 0.013$) and reducing 3D-Smooth by 50% ($0.051 \to 0.025$), demonstrating that 3D structural consistency reinforces video quality.
- **Critical Role of 3D Trajectory Losses**: While depth supervision primarily constrains spatial layout, supervising 3D velocity and acceleration is essential to prevent dynamic object warping, raising track lifetime to 0.994.
- **Failure Modes of Appearance-Only Baselines**: Unconstrained models like OmniRoam exhibit dramatic geometric drift (3D-Smooth of 4.079 and track survival of only 0.231), highlighting that high per-frame realism does not translate to underlying 3D temporal stability.

## Highlights & Insights
- **Zero-Inference-Cost Offline Geometric Supervision**: By precomputing DAP panoramic depth and CoTracker3 tracks offline, PanoWorld supervises 3D geometry and motion with a lightweight 138K depth head, circumventing the need for computationally heavy 3D reconstructors during training.
- **Noise-Adaptive Confidence Annealing**: Introducing $c(\sigma)$ prevents noisy early-diffusion latents from destabilizing geometric gradient updates, balancing generative freedom and physical rigor.
- **End-to-End Perspective-to-4D World Generation**: Extends beyond 2D video outpainting to enable direct lifting of generated panoramas into 4D point clouds and 3D Gaussian Splatting for arbitrary free-view synthesis.

## Limitations & Future Work
- **Finite Temporal Horizon**: The current implementation outputs fixed 93-frame (~5.8s) sequences; extended rollouts accumulate drift without explicit recurrent memory or long-horizon state caching.
- **Pseudo-Ground-Truth Bias**: Reliance on monocular DAP depth and perspective model priors can introduce systematic biases in textureless areas or reflective surfaces.
- **Interactive Action Conditioning**: The current model conditions on static images and text; incorporating discrete/continuous robot action tokens for real-time interactive navigation remains open for future research.

## Related Work & Insights
- **vs 360DVD / Imagine360 / ARGUS**: Earlier panoramic generators use AnimateDiff or SVD-based architectures without explicit 3D physical constraints, frequently resulting in duplicate objects across antipodal regions and motion jitter; PanoWorld enforces geometric consistency to achieve multi-fold improvements in 3D smoothness.
- **vs OmniRoam**: OmniRoam relies on forward trajectory conditioning without a perspective-to-ERP projection pipeline, preventing accurate alignment from single perspective images and yielding high 3D drift; PanoWorld guarantees spatial anchoring and 3D consistency.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reformulates panoramic video generation as geometry-consistent state modeling with novel 3D trajectory and depth latent regularizers.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across the unified PanoGeo benchmark spanning real-world, out-of-domain, and synthetic environments with correspondence-free 3D metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant mathematical formulation, and thorough ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Provides an effective foundation for panoramic world modeling, spatial computing, and embodied simulation from single perspective images.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Geometry Forcing: Marrying Video Diffusion and 3D Representation for Consistent World Modeling](../../ICLR2026/video_generation/geometry_forcing_marrying_video_diffusion_and_3d_representation_for_consistent_w.md)
- [\[ICLR 2026\] FantasyWorld: Geometry-Consistent World Modeling via Unified Video and 3D Prediction](https://en.papernotes.org/ICLR2026/video_generation/fantasyworld_geometry-consistent_world_modeling_via_unified_video_and_3d_predict/)
- [\[ECCV 2026\] DreamWorld: Geometry-Grounded Video Diffusion for 3D-Consistent World Modeling](https://en.papernotes.org/ECCV2026/video_generation/dreamworld_geometry-grounded_video_diffusion_for_3d-consistent_world_modeling/)
- [\[CVPR 2026\] WorldReel: 4D Video Generation with Consistent Geometry and Motion Modeling](../../CVPR2026/video_generation/worldreel_4d_video_generation_with_consistent_geometry_and_motion_modeling.md)
- [\[NeurIPS 2026\] GameVerse: A Minute-Scale Gameplay Dataset for Long-Horizon Interactive World Modeling](https://en.papernotes.org/NeurIPS2026/video_generation/gameverse_a_minute_scale_gameplay_dataset_for_long_horizon_interactive_worl/)

</div>

<!-- RELATED:END -->
