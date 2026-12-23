---
title: >-
  [Paper Note] SyncLight: Single-Edit Multi-View Relighting
description: >-
  [NeurIPS 2026][multi-view relighting] SyncLight introduces a pose-free generative framework for consistent multi-view indoor relighting conditioned on a single reference-view edit, leveraging a multi-view diffusion transformer and latent bridge matching to propagate parametric lighting changes across uncalibrated views in a single feedforward pass.
tags:
  - "NeurIPS 2026"
  - "multi-view relighting"
  - "latent bridge matching"
  - "cross-view attention"
  - "one-step inference"
  - "parametric light control"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/synclight_single-edit_multi-view_relighting/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/synclight_single-edit_multi-view_relighting/) for clean math rendering, diagrams, and cross-venue search.

# SyncLight: Single-Edit Multi-View Relighting

**Conference**: NeurIPS 2026  
**arXiv**: [2601.16981](https://arxiv.org/abs/2601.16981)  
**Paper**: [https://arxiv.org/abs/2601.16981](https://arxiv.org/abs/2601.16981) [https://openreview.net/forum?id=zkf4gdBviG](https://openreview.net/forum?id=zkf4gdBviG)  
**Code**: [https://color.cvc.uab.cat/synclight/](https://color.cvc.uab.cat/synclight/)  
**Area**: Image Generation  
**Keywords**: multi-view relighting, latent bridge matching, cross-view attention, one-step inference, parametric light control  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/synclight_single-edit_multi-view_relighting/](https://en.papernotes.org/NeurIPS2026/image_generation/synclight_single-edit_multi-view_relighting/)  

## TL;DR
SyncLight introduces a pose-free generative framework for consistent multi-view indoor relighting conditioned on a single reference-view edit, leveraging a multi-view diffusion transformer and latent bridge matching to propagate parametric lighting changes across uncalibrated views in a single feedforward pass.

## Background & Motivation
Controlling illumination post-capture across multiple synchronized views is a foundational capability required in professional pipelines such as stereoscopic filmmaking, virtual production, and multi-camera studio broadcasting. In complex indoor environments, lighting is defined by intricate direct emissions, multi-bounce indirect interreflections, and viewpoint-dependent specular highlights. Recovering and manipulating these lighting components from captured images is fundamentally an ill-posed inverse problem, as surface geometry, material reflectance, and illumination are inextricably intertwined into the observed radiance.

Existing approaches to multi-view relighting face an acute dichotomy. Physically grounded inverse rendering and neural radiance field approaches (such as TensoIR and IllumiNeRF) enforce geometric consistency through explicit 3D reconstruction, but they strictly require calibrated camera poses, suffer from costly per-scene optimization that takes tens of minutes to hours, and break down severely where geometry estimation fails. Conversely, modern generative 2D models such as LightLab and ScribbleLight deliver photorealistic single-image editing, but process camera views independently; this lack of spatial constraints yields glaring cross-view contradictions—shadows point in incompatible directions and specular highlights drift incoherently across perspectives. Meanwhile, concurrent hybrid attempts like GR3EN and LuxRemix still demand explicit 3D scene representation and tedious per-view mask annotations.

To bridge this divide, SyncLight explores a purely 2D, pose-free generative paradigm. The core insight is that large-scale multi-view diffusion models can discover cross-view geometric correspondences and photometric transport implicitly via cross-view attention, avoiding the brittle dependency on calibrated poses and explicit 3D meshes. **Core idea: formulate multi-view relighting as conditional latent bridge matching over a multi-view transformer, enabling a single reference-view parametric light edit to propagate consistently across an arbitrary number of uncalibrated views in a single deterministic inference step.**

## Method

### Overall Architecture
SyncLight takes as input a set of synchronized, uncalibrated source images depicting a static scene, alongside user-specified lighting adjustments provided exclusively on a single chosen reference view. The system outputs the complete set of synchronized images relit according to the desired illumination. All operations are conducted in the latent space of a pretrained VAE in a single feedforward pass without camera parameters or 3D proxies.

The source images are first mapped to latent representations via the pretrained VAE encoder. On the reference view, the user marks the spatial location of the light source to modify with a circular prompt and assigns its activation status along with target intensity and chromaticity in CIE Lab space. This specification is encoded into a 4-channel lightmap and concatenated along the channel dimension with each view's latent representation, yielding 8-channel inputs. A modified SDXL backbone then processes the multi-view latents: inside each transformer block, features across all views are concatenated along the sequence token dimension to perform joint cross-view self-attention. Finally, a latent bridge matching velocity field estimator predicts the target latent representations, which are decoded back into pixel space by the VAE decoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Synchronized Uncalibrated Multi-View Images<br/>Reference view & additional views"] --> B["VAE Encoding & Latent Construction"]
    C["Single Reference-View Interaction<br/>Click light source & assign CIE Lab values"] --> D["4-Channel Lightmap Encoding & Concatenation"]
    B --> E["Multi-View Transformer Backbone<br/>Token-level cross-view joint self-attention"]
    D --> E
    E --> F["Latent Bridge Matching Velocity Prediction<br/>LBM-based single-step deterministic transport"]
    F --> G["VAE Decoding & Output<br/>Strictly consistent relit multi-view set"]
```

### Key Designs

**1. Multi-View Transformer Block: Pose-Free Cross-View Interaction via Token Concatenation**
Standard diffusion architectures process images independently along the batch dimension, precluding any feature exchange between cameras and preventing the propagation of lighting edits. SyncLight overcomes this by reorganizing the self-attention layers within each SDXL transformer block. Spatial feature maps from each view first pass through initial independent convolutions, but before entering the transformer layers, features from all $N$ views are flattened and concatenated along the sequence (token) dimension into a unified tensor of shape $[B, N \cdot T, F]$. Global self-attention computed over this combined sequence allows the model to dynamically discover cross-view correspondences and reason about spatial occlusions and cast shadows without any camera pose or depth supervision. Crucially, because token-level self-attention is agnostic to the sequence length, SyncLight generalizes zero-shot from its training setting of image pairs ($N=2$) to dense camera arrays ($N > 2$) at inference time. Combined with FlashAttention, peak memory scales strictly linearly $\mathcal{O}(N \cdot T)$, allowing seamless scaling up to 32 or even 142 views.

**2. Latent Bridge Matching: Multi-Step Stochastic Training with One-Step Deterministic Inference**
Standard latent diffusion models initiate denoising from isotropic Gaussian noise, requiring dozens of sampling iterations and discarding the rich spatial structure already present in the input images. SyncLight adopts the Latent Bridge Matching (LBM) formulation, constructing a continuous vector field that transports source latents $\mathbf{z}_{\text{src}}$ directly to target latents $\mathbf{z}_{\text{tar}}$ along a stochastic interpolant:
$$\mathbf{z}_{t}=(1-t)\mathbf{z}_{\text{src}} + t\mathbf{z}_{\text{tar}} + \sigma\sqrt{t(1-t)}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon}\sim\mathcal{N}(0, \mathbf{I})$$
with noise scale $\sigma=0.005$. The velocity field $\mathbf{v}_{\theta}(\mathbf{z}_t, t, c)$ is supervised across 4 uniformly spaced timesteps $t \in [0, 1]$ during training. This multi-timestep supervision prevents the network from collapsing into a fragile point-to-point regression mapping and ensures a well-conditioned transport trajectory. At inference time, because $\mathbf{z}_{\text{src}}$ already provides an accurate geometric and structural initialization, the target latent is predicted in a single deterministic step: $\hat{\mathbf{z}}_{\text{tar}} = \mathbf{z}_{\text{src}} + \mathbf{v}_{\theta}(\mathbf{z}_{\text{src}}, 0, c)$. This avoids the numerical discretization error that accumulates across iterative steps, achieving a 10–50$\times$ speedup over diffusion baselines (1.58 seconds for stereo pairs) while preserving crisp, high-fidelity lighting boundaries.

**3. Reference-View Parametric Lightmap: Decoupled Chromaticity and Intuitive Editing**
Unlike prior methods that mandate per-view segmentation masks (LightLab, GR3EN) or ray embeddings (LuxRemix), SyncLight conditions the entire multi-view generation on a single 4-channel spatial lightmap $L \in [-1, 1]^{H \times W \times 4}$ drawn on the reference view. The user simply places a circular marker over the light fixture to modify: channel 1 specifies activation state (+1 for on, -1 for off), while channels 2–4 encode target color in CIE Lab space. Operating in Lab space decorrelates perceptual luminance ($L$) from chromaticity ($a, b$), providing intuitive, orthogonal control over brightness and color tint. This reference lightmap is replicated across all views at the input stage. Even when the target light source is occluded or outside the field of view in non-reference cameras, the cross-view transformer associates the marked fixture across perspectives and synthesizes physically consistent indirect bounces, wall color bleeding, and directional shadows.

### Loss & Training
The framework is optimized end-to-end using a hybrid objective that combines latent velocity matching with perceptual pixel-level reconstruction:
$$\mathcal{L} = \mathcal{L}_{\text{lbm}} + \lambda \mathcal{L}_{\text{pix}}^{0} + \lambda \mathcal{L}_{\text{pix}}^{1}$$
where the flow matching loss is defined as:
$$\mathcal{L}_{\text{lbm}} = \mathbb{E}_{t, \mathbf{z}_{\text{src}}, \mathbf{z}_{\text{tar}}} \left[ \left|\left| \frac{\mathbf{v}_{\theta}(\mathbf{z}_t, t, c)}{1-t} - (\mathbf{z}_{\text{tar}} - \mathbf{z}_{\text{src}}) \right|\right|_2^2 \right]$$
$\mathcal{L}_{\text{pix}}^i$ denotes the LPIPS perceptual loss on view $i$ with balancing hyperparameter $\lambda=10$. LPIPS prevents the network from converging to blurry spatial averages, ensuring sharp shadow terminations and crisp specular highlights.

Training Setup & Dataset Curation:
- The modified SDXL model is fine-tuned for 100,000 steps on 6 NVIDIA A40 GPUs with batch size 6 at $1280 \times 720$ resolution, using AdamW with a learning rate of $1 \times 10^{-5}$ over 8 days.
- The authors introduce the SyncLight Dataset, comprising nearly one million multi-view pairs curated under a One Light At a Time (OLAT) capture protocol: 365 procedurally generated Infinigen scenes (920k pairs for geometric priors), 40 artist-designed BlenderKit scenes (47k pairs for realistic furniture and fixtures), and 40 real-world indoor scenes captured in RAW via DSLR and mobile cameras (18k pairs to bridge the sim-to-real gap). Training uniformly samples across the three splits to ensure balanced domain adaptation.

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted on the held-out SyncLight test set across all three splits. Cross-view 3D consistency is quantified using **VGGTm (%)**, which measures the ratio of high-confidence geometric correspondences extracted via the VGGT model between generated view pairs relative to ground-truth view pairs.

**Table 1: Quantitative Multi-View Relighting Comparisons (from Table 1 of the paper)**

| Evaluation View | Method | Infinigen (PSNR / SSIM / $\Delta E_{00}$) | BlenderKit (PSNR / SSIM / $\Delta E_{00}$) | Real captures (PSNR / SSIM / $\Delta E_{00}$ / LPIPS) | VGGTm (%) | Inference Time (s) |
|---|---|---|---|---|---|---|
| **Reference View (Ref.)** | ScribbleLight | 10.89 / 0.518 / 30.67 | 11.02 / 0.528 / 29.26 | 11.78 / 0.483 / 28.36 / 0.375 | — | 58.2 |
| | Flux.2-dev | 14.23 / 0.672 / 20.31 | 16.71 / 0.704 / 17.22 | 18.32 / 0.757 / 14.28 / 0.264 | — | 55.6 |
| | LightLab* | 29.86 / 0.941 / 3.08 | 26.38 / 0.907 / 4.92 | 28.42 / 0.880 / 4.61 / 0.199 | — | 1.17 |
| | GR3EN | 25.92 / 0.893 / 4.38 | 21.74 / 0.803 / 8.93 | 22.31 / 0.782 / 9.31 / 0.238 | — | 72.3 |
| | **SyncLight (Ours)** | **31.32 / 0.950 / 2.47** | **27.16 / 0.915 / 4.02** | **30.34 / 0.895 / 3.73 / 0.196** | — | — |
| **Second View (Sec.)** | Scribble+LNet | 13.41 / 0.498 / 19.67 | 12.72 / 0.507 / 23.91 | 14.48 / 0.518 / 23.77 / 0.318 | 50.1% | 69.6 |
| | Flux.2-dev | 12.75 / 0.617 / 25.82 | 14.92 / 0.604 / 20.40 | 16.35 / 0.685 / 19.13 / 0.305 | 52.7% | 111.0 |
| | LightLab*+LNet | 17.36 / 0.817 / 7.89 | 15.92 / 0.863 / 9.82 | 20.46 / 0.815 / 8.46 / 0.279 | 68.3% | 13.1 |
| | GR3EN | 25.88 / 0.891 / 4.47 | 21.43 / 0.800 / 9.08 | 22.03 / 0.772 / 9.52 / 0.244 | 82.7% | 76.4 |
| | **SyncLight (Ours)** | **31.45 / 0.949 / 2.45** | **28.19 / 0.925 / 3.72** | **30.23 / 0.897 / 3.56 / 0.197** | **95.8%** | **1.58** |
| **Additional Views (Add.)**| Scribble+LNet | 13.36 / 0.494 / 19.65 | 12.88 / 0.509 / 23.47 | 14.29 / 0.525 / 23.92 / 0.320 | 49.8% | 89.7 |
| | Flux.2-dev | 12.55 / 0.616 / 26.03 | 14.90 / 0.606 / 20.03 | 16.21 / 0.678 / 20.42 / 0.328 | 54.1% | 273.0 |
| | LightLab*+LNet | 17.22 / 0.808 / 8.35 | 16.07 / 0.871 / 10.43 | 20.40 / 0.809 / 8.93 / 0.287 | 66.8% | 38.5 |
| | GR3EN | 25.94 / 0.894 / 4.32 | 21.55 / 0.804 / 8.94 | 21.87 / 0.769 / 9.72 / 0.246 | 82.1% | 91.9 |
| | **SyncLight (Ours)** | **31.42 / 0.941 / 2.57** | **28.01 / 0.929 / 3.78** | **30.44 / 0.905 / 3.57 / 0.194** | **94.9%** | **2.38** |

On the external LuxRemix benchmark (500 unseen view pairs), SyncLight achieves 25.97 dB PSNR, 0.808 SSIM, and 90.6% VGGTm on the second view, outperforming GR3EN by +5.11 dB and LightLab*+LNet by +11.09 dB.

### Ablation Study
Ablation experiments conducted on the second view of the Real split isolate the impact of architecture, dataset composition, and bridge matching parameters.

**Table 2: Method and Dataset Ablations on Real Split - Second View (from Tables 4, 5, 6, 7)**

| Dimension | Configuration | PSNR (dB) | SSIM | $\Delta E_{00}$ | LPIPS | Key Finding |
|---|---|---|---|---|---|---|
| **Architecture** | w/o Cross-View Attention (w/o MV-SD) | 22.47 | 0.833 | 5.03 | 0.236 | Severe 7.76 dB drop; proves cross-view tokens are essential for edit propagation |
| **Dataset Splits** | w/o Real Captures | 25.61 | 0.860 | 4.92 | 0.238 | 4.62 dB drop; demonstrates the vital role of real photos in closing the domain gap |
| | w/o Procedural (Infinigen) | 26.91 | 0.863 | 4.59 | 0.281 | 3.32 dB drop; loss of geometric variation |
| | w/o Curated (BlenderKit) | 27.29 | 0.872 | 4.42 | 0.247 | 2.94 dB drop; reduction in fixture diversity |
| **Training Steps $T_{\text{train}}$** | Single-step $T_{\text{train}}=1$ (pure L2 loss) | 25.47 | 0.858 | 5.02 | 0.243 | 4.82 dB drop; confirms multi-timestep supervision regularizes the velocity field |
| | **Four-step $T_{\text{train}}=4$ (Default)** | **30.29** | **0.896** | **3.65** | **0.196** | Optimal vector field generalization |
| **Inference Steps $T_{\text{infer}}$**| **One-step (Default)** | **30.29** | **0.896** | **3.65** | **0.196** | Fastest and most accurate; avoids cumulative discretization error |
| | Two-step | 30.04 | 0.893 | 3.71 | 0.197 | Minor degradation from discrete stepping |
| | Four-step | 29.98 | 0.893 | 3.74 | 0.200 | Further slight drop as integration steps increase |
| **Noise Scale $\sigma$** | Deterministic Flow Matching ($\sigma=0$) | 29.71 | 0.883 | 3.91 | 0.203 | Inferior to stochastic trajectory formulation |
| | **Optimal Stochasticity ($\sigma=0.005$)** | **30.29** | **0.896** | **3.65** | **0.196** | Balances trajectory exploration and transport precision |
| | Excessive Noise ($\sigma=0.01$) | 26.48 | 0.863 | 4.76 | 0.228 | Destroys structural prior of source latents |
| **Full Model** | **SyncLight (Full Model)** | **30.23** | **0.897** | **3.56** | **0.197** | Best overall performance on real captures |

### Key Findings
1. **Multi-View Attention Boosts Single-View Fidelity**: Conditioning on a second view enables SyncLight to achieve 31.32 dB PSNR on the reference view alone, surpassing the dedicated single-view baseline LightLab* (29.86 dB). Cross-view geometric cues backpropagate mutual constraints that refine single-image lighting estimation.
2. **Robustness to Extreme Inter-View Angles**: Performance remains virtually flat across angular displacements spanning from $0^{\circ}$ to $180^{\circ}$ (averaging ~30 dB PSNR), verifying that the model reasons about 3D light transport and rotating shadow geometries rather than relying on trivial 2D correspondence matching.
3. **Graceful Zero-Shot Scaling**: Scaling camera count from $N=2$ to $N=32$ on BlenderKit scenes preserves high visual metrics (27.8–28.1 dB PSNR) with memory growing only linearly from 15.4 GB to 20.9 GB, enabling single-pass processing of up to 96 views at 2K resolution on consumer hardware.

## Highlights & Insights
- **Pose-Free Spatial Coherence via Sequence Concatenation**: Circumvents both the ill-posed decomposition of inverse rendering and the brittle camera pose dependencies of NeRFs, allowing 2D diffusion priors to naturally enforce 3D photometric consistency.
- **Latent Bridge Matching with Asymmetric Sampling**: Leverages multi-timestep supervision during training to learn a smooth vector field, while executing single-step inference at test time to completely eliminate discretization drift and deliver a 10–50$\times$ runtime speedup.
- **Single-Click Parametric Interface**: Eliminates tedious manual mask annotations across frames; specifying a single circular marker on the reference view reliably relights all synchronized views, even handling lights that are occluded elsewhere.

## Limitations & Future Work
- **Constrained Emitter Geometry**: Relies on circular bounding markers tailored to localized artificial fixtures (e.g., table lamps, ceiling spots), making it less suitable for complex geometric light sources such as panoramic windows or outdoor natural sunlight.
- **Static Scene Assumption**: The current framework assumes static scene geometry during capture; adapting it to dynamic multi-camera arrays will require incorporating temporal video modeling.
- **Failure in Ambiguous Architectural Layouts**: May occasionally synthesize imperfect shadow trajectories when confronted with highly repetitive geometry or extreme underexposure lacking visual localization cues.

## Related Work & Insights
- **vs LightLab / ScribbleLight**: These SOTA 2D relighting models process viewpoints independently, leading to catastrophic cross-view hallucinations and flickering; SyncLight achieves 95.8% geometric correspondence consistency via global cross-view attention.
- **vs GR3EN / LuxRemix**: While GR3EN and LuxRemix optimize explicit 3DGS or radiance field representations requiring known poses and per-view masks (taking 70–140 seconds), SyncLight is entirely pose-free, needs no per-scene 3D optimization, and executes in 1.58 seconds.
- **vs Flux.2-dev**: Prompt-based image editing models alter scene-wide color temperature plausibly but fail at localized emitter control and cause severe structural warping across multiple viewpoints.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering pose-free, single-reference-edit, single-step multi-view parametric indoor relighting]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive hybrid OLAT benchmark with ~1M pairs, thorough ablations, VGGTm consistency metric, and human user study]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, elegant formulation, and exhaustive architectural analysis]
- Value: ⭐⭐⭐⭐⭐ [Provides an interactive, production-ready relighting tool for visual effects, virtual production, and novel-view neural rendering]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Robust Multi-view Clustering against Imperfect Information](https://en.papernotes.org/NeurIPS2026/others/robust_multi-view_clustering_against_imperfect_information/)
- [\[CVPR 2026\] DF²-VB: Dual-level Fuzzy Fusion with View-specific Boosting for Multi-view Multi-label Classification](../../CVPR2026/others/df2-vb_dual-level_fuzzy_fusion_with_view-specific_boosting_for_multi-view_multi-.md)
- [\[ECCV 2024\] Mahalanobis Distance-Based Multi-View Optimal Transport for Multi-View Crowd Localization](../../ECCV2024/others/mahalanobis_distance-based_multi-view_optimal_transport_for_multi-view_crowd_loc.md)
- [\[NeurIPS 2026\] Neural networks are more modular than single neurons suggest](https://en.papernotes.org/NeurIPS2026/interpretability/neural_networks_are_more_modular_than_single_neurons_suggest/)
- [\[ICLR 2026\] Permutation-Consistent Variational Encoding for Incomplete Multi-View Multi-Label Classification](../../ICLR2026/others/permutation-consistent_variational_encoding_for_incomplete_multi-view_multi-labe.md)

</div>

<!-- RELATED:END -->
