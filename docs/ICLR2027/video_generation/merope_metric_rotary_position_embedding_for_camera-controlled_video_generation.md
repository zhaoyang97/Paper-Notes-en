---
title: >-
  [Paper Note] MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation
description: >-
  [ICLR 2027][Video Generation][Camera-Controlled Video Generation] Norm-preserving relative camera positional encoding via query-camera grouping, orthogonal metric translation RoPE, and spherical epipolar disparity anchors, achieving state-of-the-art CamMC on nuScenes and PanShot.
tags:
  - ICLR 2027
  - Video Generation
  - Camera-Controlled Video Generation
  - Rotary Position Embedding
  - Metric Pose
date: 2026-12-19
content_hash: 7fab7cb50eb711d9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation

**Conference**: ICLR 2027  
**arXiv**: [2609.01252](https://arxiv.org/abs/2609.01252)  
**OpenReview**: [https://openreview.net/forum?id=RAEvAORlmQ](https://openreview.net/forum?id=RAEvAORlmQ)  
**Paper**: [Project Page](https://qiaozhijian.github.io/merope)  
**Area**: Video Generation  
**Keywords**: camera-controlled video generation, rotary position embedding, metric pose, epipolar disparity, video diffusion models  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/](https://en.papernotes.org/ICLR2027/video_generation/merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/)  

## TL;DR
This paper introduces MeRoPE, a strictly norm-preserving relative camera positional encoding that uses query-camera grouping to combine orthogonal ray-local rotations, multi-frequency metric translation RoPE, and spherical epipolar disparity anchors, eliminating baseline-dependent logit explosion and achieving the best joint rotation-translation consistency on nuScenes and PanShot.

## Background & Motivation
In camera-controlled video generation for autonomous driving and robotic simulation, geometry-aware positional encodings inject camera extrinsics and token-level viewing rays directly into attention without relying on brittle external 3D point-cloud renderings or depth proxies at inference time. However, encoding real-world **metric** trajectories remains fundamentally unstable. Homogeneous projective encodings such as CaPE, GTA, PRoPE, and UCPE pack rotation and translation into non-orthogonal matrices, causing physical displacement to enter attention as an unnormalized inner product. As translation baselines grow, both pre-softmax attention logits and transformed value norms expand unboundedly with baseline length, drowning out rotational geometry and visual semantics and even pulling late-frame attention mass toward distant early frames. Conversely, normalizing translation or reprojecting onto the query pixel plane (as in URoPE and RayRoPE) introduces monocular scale ambiguity, discards true physical scale, or depends on dataset-specific depth intervals and learned depth estimators.

This failure exposes a structural conflict among three natural desiderata for camera positional encodings: (A) depth-independent dependence on the full metric relative pose $T_i^{-1}T_j$, (B) strict per-token factorization compatible with standard attention, and (C) norm-preserving (unitary/orthogonal) actions that keep logits and features bounded across arbitrary baselines. In Appendix Theorem 1, the authors prove that these three properties form an **impossibility trilemma**: no continuous finite-dimensional mapping can satisfy (A), (B), and (C) simultaneously without collapsing to the identity on all pure translations. Because the $SE(3)$ semi-direct product conjugation forces any finite translation frequency spectrum to be invariant under all continuous $SO(3)$ rotations, every active frequency vector is forced to zero.

Since real-world camera control requires both metric fidelity (A) and cross-baseline stability (C), the principled way forward is to relax strict per-token factorization (B) via query-camera grouping. **Core idea: break the trilemma by grouping keys and values per query camera, encoding relative ray orientation, raw query-frame metric displacement, and spherical epipolar disparity anchors as block-diagonal orthogonal rotation operators (MeRoPE) injected through a lightweight parallel attention branch in pretrained video DiTs.**

## Method

### Overall Architecture
MeRoPE integrates into pretrained video Diffusion Transformers (DiTs) through a lightweight parallel camera self-attention branch (CamSA) whose output is merged back into the backbone via a zero-initialized linear projection, preserving pretrained representations at initialization. Given query patch $a=(i,p)$ from camera $i$ and key patch $b=(j,q)$ from camera $j$, each patch is first mapped to a calibrated unit viewing ray and grouped by query camera $i$. Inside each attention head, MeRoPE assembles four orthogonal sub-blocks into a block-diagonal relative transformation $\mathcal{U}_{ab}$—ray-local minimum rotation, query-frame metric translation RoPE, spherical disparity anchors, and the backbone's native spatio-temporal RoPE—ensuring strict norm preservation and exact invariance to global rigid coordinate changes at any physical baseline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input: video latents +<br/>calibrated poses & pixel rays"] --> B["Query-Camera Grouping<br/>express geometry in query frame i"]
    subgraph S1["Orthogonal Block-Diagonal Pose & Disparity Encoding"]
        direction TB
        C1["Ray-Local MinRot Block<br/>Rodrigues minimum-rotation local frames"]
        C2["Query-Frame Metric Translation RoPE<br/>log-spaced multi-frequency rotary phases"]
        C3["Disparity-Anchored Spherical Encoding<br/>angular disparity knots on epipolar arc"]
        C4["Native Spatio-Temporal RoPE<br/>preserve temporal & image-plane bands"]
    end
    B --> S1
    S1 --> D["Block-Diagonal Orthogonal Assembly<br/>U_ab = disp ⊕ rot ⊕ trans ⊕ native"]
    D --> E["Parallel Camera Attention Branch<br/>zero-init residual injection into DiT"]
    E --> F["Output: camera-controlled video"]
```

### Key Designs

**1. Ray-Local MinRot Block: Singularity-Free Relative Ray Orientation Across Heterogeneous Optics**

To remain agnostic to pinhole intrinsics and support wide-angle and fisheye lenses without suffering from UCPE's cross-product degeneracy at $\pm 90^\circ$ vertical ray angles (approaching $180^\circ$ vertical FoV), MeRoPE equips each calibrated unit viewing ray $\mathbf{d}_{i,p}^c$ with a Rodrigues minimum-rotation (MinRot) local frame that maps the optical axis $\mathbf{e}_z$ directly onto $\mathbf{d}_{i,p}^c$:

$$A_{i,p} = I + [\mathbf{v}_{i,p}]_\times + \frac{[\mathbf{v}_{i,p}]_\times^2}{1 + c_{i,p}}, \quad \mathbf{v}_{i,p} = \mathbf{e}_z \times \mathbf{d}_{i,p}^c,\; c_{i,p} = \mathbf{e}_z^\top \mathbf{d}_{i,p}^c$$

This construction is singular only at the backward direction $\mathbf{d}_{i,p}^c = -\mathbf{e}_z$ ($-180^\circ$), safely covering forward-facing wide-angle and fisheye optics. Lifting these local frames into world coordinates yields the pairwise relative rotation $A_{i,p}^\top R_i^\top R_j A_{j,q}$, repeated $m$ times as a direct sum $\mathcal{U}_{ab}^{\mathrm{rot}}$ to capture fine-grained ray orientation while strictly preserving feature norms.

**2. Query-Frame Metric Translation RoPE: Retaining Raw Physical Scale Without Logit Explosion**

Non-orthogonal homogeneous blocks fail under large baselines because their translation term scales linearly with $\|\mathbf{o}_j - \mathbf{o}_i\|_2$. MeRoPE instead expresses the metric displacement in the query camera frame, $\Delta\mathbf{o}_{j|i} = R_i^\top(\mathbf{o}_j - \mathbf{o}_i)$, which is strictly invariant to global rigid coordinate changes, and maps each Cartesian axis into $K$ logarithmically spaced rotary frequencies $\omega_k = 2\pi/\lambda_k$ over $[\lambda_{\min}, \lambda_{\max}]$ ($[0.5, 200]\,\text{m}$ in the main setup):

$$\mathcal{U}_{ij}^{\mathrm{trans}} = \bigoplus_{c \in \{x,y,z\}} \bigoplus_{k=0}^{K-1} \operatorname{Rot}\!\big(\omega_k [\Delta\mathbf{o}_{j|i}]_c\big)$$

Because every 2D block is an orthogonal planar rotation, pre-softmax attention logits and value norms stay bounded regardless of whether the physical baseline is a few meters or hundreds of meters, while multi-scale wavelengths jointly capture fine local motion and long-range trajectories.

**3. Disparity-Anchored Spherical Encoding: Cross-View Correspondence Prior Without Depth Estimation**

The pose operator alone is scene-independent and does not indicate potential static-scene correspondences across views. Rather than restricting attention strictly to 2D epipolar lines (CamCo) or reprojecting heuristic/predicted depth intervals onto the query pixel plane (URoPE, RayRoPE), MeRoPE operates directly on the unit sphere. As 3D depth varies from $\infty$ to $0$, points along key ray $(j,q)$ trace a bounded great-circle arc in the query frame from the transformed key-ray direction $\mathbf{u}_\infty = R_i^\top R_j \mathbf{d}_{j,q}^c$ to the epipole unit vector $\mathbf{e} = \Delta\mathbf{o}_{j|i}/\|\Delta\mathbf{o}_{j|i}\|_2$.

MeRoPE samples $L$ fixed angular disparity anchors along this epipolar arc at fractions $\rho_\ell \in [0, 1]$ ($L=6$ non-uniform knots $\{0, 0.05, 0.15, 0.4, 0.7, 1\}$ in the main model) and encodes the relative MinRot rotation from the query ray to each candidate direction:

$$\mathbf{u}_{i,\beta_\ell} = \cos(\rho_\ell \beta_{\max})\,\mathbf{u}_\infty + \sin(\rho_\ell \beta_{\max})\,\hat{\mathbf{t}}, \qquad \mathcal{U}_{(i,p),(j,q)}^{\mathrm{disp}} = \bigoplus_{\ell=1}^{L} \bigoplus_{k=1}^{n} \big(A_{i,p}^\top A_{i,\beta_\ell}\big)$$

Here $\beta_{\max} = \arccos(\mathbf{e}^\top \mathbf{u}_\infty)$ and $\hat{\mathbf{t}}$ is the unit tangent vector orthogonal to $\mathbf{u}_\infty$ toward $\mathbf{e}$; in degenerate cases (coincident camera centers or collinear $\mathbf{e}$ and $\mathbf{u}_\infty$), all anchors collapse smoothly to $\mathbf{u}_\infty$. Acting as fixed geometric knots rather than hard masks, these blocks let the network infer true correspondences from visual content while remaining camera-model-agnostic.

**4. Block-Diagonal Orthogonal Assembly & Parallel Camera Attention Branch: Preserving Norms and Backbone Quality**

The complete pairwise operator $\mathcal{U}_{ab} = \mathcal{U}^{\mathrm{disp}} \oplus \mathcal{U}^{\mathrm{rot}} \oplus \mathcal{U}^{\mathrm{trans}} \oplus \mathcal{U}^{\mathrm{native}}$ satisfies $\mathcal{U}_{ab}^\top \mathcal{U}_{ab} = I$. On Wan2.2 TI2V-5B ($d=128$ per head), the channel budget is partitioned as $36 + 36 + 24 + 32$ (6 disparity anchors × 2 triplets, 12 ray-rotation triplets, 3 axes × 4 translation frequencies, and 16D temporal + 8D $x$ + 8D $y$ native RoPE). This operator runs inside a parallel camera self-attention branch (CamSA, compression ratio $C=4$) injected into 15 alternating DiT blocks with zero-initialized residual projections, preserving visual quality while amortizing query-grouping overhead across the full backbone.

### Loss & Training
For driving video generation on Wan2.2 TI2V-5B, training combines real nuScenes clips (103.6k) with synthetic wide-lateral and turning trajectories rendered in 3D Gaussian environments by World Engine (244.1k), totaling 347.7k unique sequences. Candidate trajectories are clustered via $k$-means and filtered with NMS using a $1\,\text{m}$ Fréchet distance threshold, followed by class-balanced sampling across motion clusters. Models train at $288\times 512$ resolution over 49 frames (conditioned on the first 9 RGB frames, camera trajectory, and text prompt) using AdamW (constant learning rate $1\times 10^{-5}$, no warmup, weight decay 0.01, bfloat16) for 20k iterations with global batch size 64 on 64×NVIDIA H20 GPUs. PanShot experiments use the Wan2.1-T2V-1.3B backbone trained for 10k steps on 8×H20 GPUs under a matched protocol.

## Key Experimental Results

### Main Results
Driving controllability is evaluated on 384 nuScenes test trajectories (128 base sequences plus left/right-turn augmentations) using VGGT-$\Omega$ for pose recovery, with FID and FVD computed over 512 clips; all methods share the same Wan2.2 TI2V-5B backbone and 15-block alternating injection schedule:

| Method | $\text{rot}^\circ \downarrow$ | $\text{tr}\% \downarrow$ | $\text{AUC}@3 \uparrow$ | $\text{AUC}@10 \uparrow$ | $\text{CamMC} \downarrow$ | $\text{FID} \downarrow$ | $\text{FVD} \downarrow$ |
|--------|------|------|------|------|------|------|------|
| No camera PE | 5.57 | 5.94 | 17.21 | 52.05 | 7.96 | 21.06 | 153.31 |
| RayRoPE | 1.83 | 2.97 | 36.56 | 76.62 | 2.78 | 21.21 | 150.26 |
| PRoPE | 1.53 | 3.10 | 42.11 | 78.58 | 2.67 | 20.40 | 142.16 |
| RayNova | 1.56 | 3.02 | 41.19 | 78.42 | 2.66 | 20.15 | 144.91 |
| CameraCtrl-style | 1.54 | 3.07 | 42.57 | 78.90 | 2.63 | 20.13 | 142.23 |
| URoPE | 1.66 | **2.67** | **44.41** | **79.92** | 2.53 | 19.98 | 135.63 |
| GTA | 1.44 | 3.03 | 40.53 | 77.72 | 2.49 | 20.00 | 141.84 |
| UCPE | 1.39 | 2.95 | 41.21 | 78.38 | 2.45 | 20.20 | 136.40 |
| **MeRoPE (Ours)** | **1.37** | 2.84 | 42.11 | 79.47 | **2.32** | **19.82** | **134.15** |

On the multi-lens PanShot benchmark (272 jitter-filtered test clips spanning pinhole to $173^\circ$ fisheye lenses on Wan2.1-T2V-1.3B), evaluated with conditioning-pose near-depth normalization enabled (Norm On) and disabled (Norm Off):

| Method | Norm On: $\text{RotErr} \downarrow$ | Norm On: $\text{TransErr} \downarrow$ | Norm On: $\text{CamMC} \downarrow$ | Norm Off: $\text{RotErr} \downarrow$ | Norm Off: $\text{TransErr} \downarrow$ | Norm Off: $\text{CamMC} \downarrow$ |
|--------|------|------|------|------|------|------|
| GTA | 5.14 | 19.85 | 22.59 | 5.30 | 22.70 | 25.34 |
| PRoPE | 5.10 | 20.38 | 23.02 | 5.11 | 23.04 | 25.58 |
| UCPE | **4.22** | 15.15 | 17.50 | **4.40** | 17.91 | 20.13 |
| **MeRoPE (Ours)** | 4.57 | **10.99** | **13.88** | 4.82 | **12.66** | **15.56** |

### Ablation Study
Component ablation on nuScenes with fixed head dimension $d=128$ (ablated blocks padded with identities):

| Config | $\text{rot}^\circ \downarrow$ | $\text{tr}\% \downarrow$ | $\text{AUC}@3 \uparrow$ | $\text{AUC}@10 \uparrow$ | $\text{CamMC} \downarrow$ | Note |
|--------|------|------|------|------|------|------|
| Full MeRoPE (rot + trans + disp) | 1.37 | **2.84** | 42.11 | 79.47 | **2.32** | full model, best tr% and CamMC |
| Rot. + trans. | **1.36** | 3.09 | 38.82 | 77.50 | 2.40 | removing disparity lowers AUC and tr% |
| Disparity + trans. | 1.66 | 2.88 | 40.60 | 78.82 | 2.56 | removing ray rotation hurts orientation |
| Disparity + rot. | 1.48 | 4.31 | **44.42** | **79.78** | 3.66 | removing metric trans. severely hurts tr% & CamMC |
| Disparity only | 1.59 | 4.01 | 43.19 | 79.53 | 3.56 | no metric scale or ray-rotation anchor |
| Rotation only | 1.41 | 4.01 | 42.52 | 78.33 | 3.35 | strong orientation, weak translation |
| Translation only | 2.59 | 3.09 | 30.64 | 73.50 | 3.50 | worst rotation control |

### Key Findings
- **Complementary roles of the three sub-blocks**: Removing metric translation degrades $\text{tr}\%$ from 2.84 to 4.31 and $\text{CamMC}$ from 2.32 to 3.66 (even though directional AUC rises slightly because AUC ignores translation magnitude); ray-local rotation governs orientation accuracy (cutting $\text{rot}^\circ$ from 1.66 to 1.37 when added to Disparity + trans.); disparity anchors sharpen cross-view tracking (lifting $\text{AUC}@3$ from 38.82 to 42.11 over Rot. + trans.).
- **Multi-frequency necessity and middle-layer concentration**: Appendix C.1 shows that single-frequency translation worsens $\text{CamMC}$ from 2.32 to 3.01. Camera residual norms peak heavily in middle DiT blocks—injecting only Blocks 11 and 13 cuts camera-branch executions by 87% while raising $\text{CamMC}$ only slightly to 2.43. Parallel CamSA also achieves a better rotation–translation trade-off than carving ReRoPE channels into native self-attention.
- **Amortized system cost of query-camera grouping**: Appendix C.2 reports that an isolated CamSA block takes 2.5× the latency (12.47 ms vs. 5.03 ms) and 3× the peak memory (1.21 GiB vs. 0.40 GiB) of UCPE, but at the full 5.14B model level (4×H20), training throughput drops by only 3.3% (4.70 vs. 4.86 clips/s) and denoising throughput by 5.9%, with peak memory rising by at most 2.7%.
- **Robustness to raw displacements and history grounding**: Disabling conditioning normalization on PanShot degrades every method, yet MeRoPE incurs the smallest increase and preserves the lowest $\text{TransErr}$ (12.66 vs. 17.91 for UCPE). Appendix C.3 further shows that pairing MeRoPE with retrieved same-location history via self-attention (History SA) plus current-image dropout and lateral-conflict training reduces nuScenes FVD from 134.15 to 104.41.

## Highlights & Insights
- **Formalizing the camera-PE impossibility trilemma**: Rather than relying solely on empirical heuristics, Theorem 1 uses $SE(3)$ representation theory to prove that full metric relative pose, strict per-token factorization, and unitary norm preservation cannot coexist, clarifying the entire design space of geometric positional encodings.
- **Bounded spherical angular disparity knots**: Replacing unbounded, dataset-specific metric depth intervals with $[0, 1]$ angular fractions along the spherical epipolar arc preserves a unified ray interface across pinhole, wide-angle, and fisheye cameras while avoiding learned depth predictors.
- **Transferable query-grouped and middle-layer injection patterns**: Any multi-view generative model or world model needing norm-preserving $SE(3)$ relative conditioning can adopt query-camera grouping with multi-frequency orthogonal phases; meanwhile, the finding that Blocks 11 and 13 carry over half of the camera modulation amplitude offers an immediate blueprint for lightweight controller deployment.

## Limitations & Future Work
- **Local memory and latency overhead of query-camera grouping**: Constructing separate transformed K/V tensors per query camera raises isolated CamSA latency by 2.5× and peak memory by 3× over per-token methods, which may become more restrictive on much longer video horizons or larger view counts.
- **Long-horizon phase aliasing and PanShot rotation trade-off**: Fixed maximum wavelength ($\lambda_{\max}=200\,\text{m}$) may eventually alias on extreme kilometer-scale trajectories, and on PanShot MeRoPE's $\text{RotErr}$ (4.57 / 4.82) trails UCPE slightly (4.22 / 4.40) despite its large translation advantage, pointing to room for better head-channel allocation.
- **System and algorithmic optimizations**: Writing a fused grouped-attention kernel or chunking query-camera groups would avoid materializing expanded K/V tensors, while combining MeRoPE with sparse middle-layer injection could further reduce inference cost without sacrificing metric control.

## Related Work & Insights
- **vs GTA / PRoPE / UCPE**: These homogeneous projective encodings satisfy (A) and (B) but violate (C), causing attention logits and value norms to grow with physical baseline length; MeRoPE relaxes (B) to guarantee strict orthogonality, outperforming UCPE in $\text{CamMC}$ on nuScenes (2.32 vs. 2.45) and cutting PanShot $\text{TransErr}$ from 15.15 to 10.99.
- **vs URoPE / RayRoPE / CRePE**: These pixel-plane reprojection methods rely on fixed depth intervals or predicted depths and suffer from monocular scale ambiguity (violating A) or non-unitary expected phasors; MeRoPE encodes spherical epipolar anchors alongside raw metric translation and achieves better $\text{CamMC}$, FID, and FVD than URoPE and RayRoPE.
- **vs RayNova / ViewRope**: Both preserve (B) and (C) but sacrifice (A)—RayNova depends on a fixed world frame and ViewRope omits metric translation—whereas MeRoPE retains global rigid invariance and full metric displacement control.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Proves an impossibility trilemma for relative camera encodings via $SE(3)$ representation theory and resolves it cleanly with orthogonal metric RoPE and spherical epipolar disparity anchors.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates both large-baseline driving (nuScenes) and multi-lens optics (PanShot) against 8 matched-backbone baselines, backed by thorough component, architecture, system-cost, and history-grounding studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, clear geometric illustrations, and well-structured ablations that directly substantiate each design choice.
- Value: ⭐⭐⭐⭐⭐ Directly addresses a foundational stability failure of metric camera control in video diffusion models, with high practical value for autonomous driving world models and general camera-controllable synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)
- [\[CVPR 2026\] ReDirector: Creating Any-Length Video Retakes with Rotary Camera Encoding](../../CVPR2026/video_generation/redirector_creating_any-length_video_retakes_with_rotary_camera_encoding.md)
- [\[CVPR 2026\] Rethinking Position Embedding as a Context Controller for Multi-Reference and Multi-Shot Video Generation](../../CVPR2026/video_generation/rethinking_position_embedding_as_a_context_controller_for_multi-reference_and_mu.md)
- [\[CVPR 2026\] Unified Camera Positional Encoding for Controlled Video Generation](../../CVPR2026/video_generation/unified_camera_positional_encoding_for_controlled_video_generation.md)
- [\[ICCV 2025\] ReCamMaster: Camera-Controlled Generative Rendering from A Single Video](../../ICCV2025/video_generation/recammaster_camera-controlled_generative_rendering_from_a_single_video.md)

</div>

<!-- RELATED:END -->
