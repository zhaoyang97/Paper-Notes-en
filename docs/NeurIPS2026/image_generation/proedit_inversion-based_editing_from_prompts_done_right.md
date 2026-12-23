---
title: >-
  [Paper Note] ProEdit: Inversion-based Editing From Prompts Done Right
description: >-
  [NeurIPS 2026][Image Generation][Image Editing] To tackle editing failures in training-free inversion-based visual editing caused by excessive source prior injection, ProEdit introduces Latents-Shift to eliminate source bias in inverted latents and region-adaptive KV-mix to decouple edited areas from backgrounds without manual selection of layers or heads.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Image Editing"
  - "Video Editing"
  - "Diffusion Inversion"
  - "Flow Matching"
  - "Attention Control"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/proedit_inversion-based_editing_from_prompts_done_right/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/proedit_inversion-based_editing_from_prompts_done_right/) for clean math rendering, diagrams, and cross-venue search.

# ProEdit: Inversion-based Editing From Prompts Done Right

**Conference**: NeurIPS 2026  
**arXiv**: [2512.22118](https://arxiv.org/abs/2512.22118)  
**Code**: [https://isee-laboratory.github.io/ProEdit/](https://isee-laboratory.github.io/ProEdit/)  
**Area**: Image Generation  
**Keywords**: Image Editing, Video Editing, Diffusion Inversion, Flow Matching, Attention Control  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/proedit_inversion-based_editing_from_prompts_done_right/](https://en.papernotes.org/NeurIPS2026/image_generation/proedit_inversion-based_editing_from_prompts_done_right/)  

## TL;DR
To tackle editing failures in training-free inversion-based visual editing caused by excessive source prior injection, ProEdit introduces Latents-Shift to eliminate source bias in inverted latents and region-adaptive KV-mix to decouple edited areas from backgrounds without manual selection of layers or heads.

## Background & Motivation
Inversion-based visual editing with diffusion and flow-matching models offers a powerful, training-free paradigm that synthesizes edited images or videos by inverting source inputs into noise latents and reconstructing target outputs guided by text prompts. With the emergence of Rectified Flow and Multimodal Diffusion Transformer (MM-DiT) architectures such as FLUX and HunyuanVideo, advanced solvers like RF-Solver, FireFlow, and UniEdit achieve high-fidelity generation with remarkably few sampling steps. To preserve context fidelity in unedited regions, conventional methods routinely employ source injection strategies—reusing the inverted noise directly as the initial latent and globally injecting source key/value attention features into the sampling trajectory.

However, this global injection paradigm exhibits a fundamental flaw: the sampling process becomes overly reliant on source image information in both the attention space and the latent distribution. In the attention aspect, global feature injection forces source attribute information into all visual tokens, causing the attention weights to remain locked onto source prompt tokens rather than target editing instructions (for instance, when modifying an orange cat to black, attention to "orange" remains much higher than to "black" in the edited zone). In the latent aspect, latents obtained from ODE inversion inherently retain strong non-isotropic low-order statistics (mean, variance, and structural frequencies) of the source data, pulling the generative trajectory back toward the source distribution manifold. Consequently, edits involving subject attributes such as color, pose, and count fail persistently. Conversely, completely stripping these injection mechanisms enables prompt adherence but causes catastrophic collapse or drift in background context and unedited subject identity.

The core tension lies in how to eliminate excessive source attribute injection in the target editing area while strictly preserving background consistency and structural integrity in unedited regions. Previous attempts relied on empirical, brittle heuristics to manually hand-pick specific attention heads, layers, or block types, which fail to generalize across models and cannot thoroughly eliminate latent prior leakage. This paper tackles the challenge from both latent distribution and attention guidance dimensions by isolating the editing region via cross-attention, perturbing the latent noise distribution via AdaIN-inspired normalization, and applying region-adaptive key-value feature mixing. **Core idea: ProEdit introduces a training-free editing framework that applies Latents-Shift to perturb source noise distributions in the edited area using pure Gaussian noise and employs KV-mix to adaptively blend key-value features, eliminating source attribute interference while flawlessly maintaining background consistency.**

## Method

### Overall Architecture
The overall pipeline of ProEdit spans feature and mask preparation during inversion and distribution adjustment with feature mixing during sampling. In the inversion stage, the model takes the source image and source prompt along the reverse ODE trajectory to obtain inverted latents $z_T$, extracts an editing region mask $\bm{M}$ from the cross-attention map at the first inversion step, and caches source key-value features $\bm{K}_s^l$ and $\bm{V}_s^l$ across layers. In the sampling stage, the inverted latents first pass through Latents-Shift to perturb the initial distribution within mask $\bm{M}$ using random Gaussian noise, neutralizing source attribute bias. Subsequently, during denoising sampling guided by the target prompt, KV-mix blends target and source visual key-value features in the edited region while fully injecting source features into the background, yielding high-fidelity edits in a seamless plug-and-play manner.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Source Image/Video + Source/Target Prompts"] --> B["Stage 1: Attention Mask Extraction<br/>Extract editing mask M from first-step Double Block attention & dilate"]
    B --> C["Stage 2: Latents-Shift Module<br/>Perturb edited area latents via AdaIN with random white noise"]
    C --> D["Stage 3: KV-mix Attention Mixing<br/>Blend KV features in edited area; fully inject source KV in background"]
    D --> E["Output: Attribute-Correct & Background-Consistent Target Visual"]
```

### Key Designs

**1. Attention Mask Extraction: Feature-Space Editing Region Localization and Boundary Dilation**

To accurately segment the edited region without introducing cumbersome external segmentation networks, the method harnesses the intrinsic spatial alignment of cross/joint attention maps in MM-DiT. While prior techniques (e.g., DiTCtrl) average attention maps across all layers or frames incurring heavy computational overhead, the authors observe that the attention map from the final Double Block exhibits the sharpest semantic correlation between text and image tokens. ProEdit extracts this attention map at the very first inversion step (where latent representations are least corrupted by noise and text-image correlation is highest) and applies thresholding to produce the binary editing mask $\bm{M}$. Because downsampling in latent feature space yields coarser spatial resolution compared to pixel space, a direct binary mask could cause boundary artifacts. ProEdit applies a one-step dilation operation to expand the mask outward, creating a smooth transition zone across the boundary that avoids clipping seams while retaining structural stability.

**2. Latents-Shift: Eliminating Inverted Latent Priors via Distribution Shifting**

To address the issue where inverted noise $z_T$ carries strong source image attribute priors (such as dominant colors and textures) that bias sampling toward reconstructing the source image, the authors introduce Latents-Shift. Drawing inspiration from Adaptive Instance Normalization (AdaIN) in style transfer—which alters feature statistics while preserving spatial structure—pure isotropic Gaussian noise $z_T^r \sim \mathcal{N}(0, \bm{I})$ is treated as the reference "style" to standardize the inverted latent:
$$\tilde{z}_T = \sigma(z_T^r) \left(\frac{z_T - \mu(z_T)}{\sigma(z_T)}\right) + \mu(z_T^r)$$
Then, using the extracted mask $\bm{M}$, this distribution shift is restricted strictly to the editing region:
$$\hat{z}_T = \bm{M} \odot \left(\beta \tilde{z}_T + (1 - \beta) z_T\right) + (1 - \bm{M}) \odot z_T$$
where $\beta \in [0, 1]$ (set to an optimal value of $0.25$) denotes the noise fusion ratio. This transformation strips the inverted latents in the editing region of strong source attribute constraints, breaking the attractor basin of the source image while keeping structural outline information in the normalized residual. Meanwhile, in unedited background regions ($1 - \bm{M}$), the exact inverted noise $z_T$ is preserved, anchoring background geometry from step zero.

**3. KV-mix: Region-Adaptive Key-Value Attention Blending**

Previous attention control methods face a dilemma: global injection of source Value/Key features suppresses target text guidance, whereas omitting injection destroys background continuity; furthermore, existing approaches typically require tedious manual searching for specific attention heads or layers. KV-mix establishes a unified, layer-agnostic spatial injection mechanism applicable across all Double and Single attention blocks. At selected denoising sampling timesteps, the visual token keys $\bm{K}_{tg}^l$ and values $\bm{V}_{tg}^l$ are blended with cached source counterparts $\bm{K}_s^l$ and $\bm{V}_s^l$:
$$\hat{\bm{K}}_{tg}^l = \delta \bm{K}_{tg}^l + (1 - \delta) \bm{K}_s^l, \quad \hat{\bm{V}}_{tg}^l = \delta \bm{V}_{tg}^l + (1 - \delta) \bm{V}_s^l$$
The final keys and values are routed spatially via the mask $\bm{M}$:
$$\tilde{\bm{K}}_{tg}^l = \bm{M} \odot \hat{\bm{K}}_{tg}^l + (1 - \bm{M}) \odot \bm{K}_s^l, \quad \tilde{\bm{V}}_{tg}^l = \bm{M} \odot \hat{\bm{V}}_{tg}^l + (1 - \bm{M}) \odot \bm{V}_s^l$$
The resulting attention output is computed as:
$$z^t(l+1) = \text{Attn}\left(\bm{Q}_{tg}^l, \tilde{\bm{K}}_{tg}^l, \tilde{\bm{V}}_{tg}^l\right)$$
where $\delta$ (default $0.9$) dictates the strength of target prompt guidance in the edited region. Non-edited regions receive $100\%$ source key-value features for exact background preservation, whereas the edited region is dominated by target guidance ($90\%$) while retaining a $10\%$ anchor of source features for contextual smoothness. Crucially, because KV-mix operates directly on spatial visual tokens, it eliminates any need for manual head/layer selection.

### Loss & Training
ProEdit is entirely training-free and plug-and-play, requiring no parameter optimization or backpropagation. Experiments deploy FLUX.1-[dev] for text-driven image editing and HunyuanVideo-720p for text-driven video editing. The sampling step count is set to 15 for image editing and 25 for video editing. The core hyper-parameters are fixed at mixing strength $\delta = 0.9$ and latent fusion ratio $\beta = 0.25$. For video editing, Latents-Shift and KV-mix operate across temporal frames consistently, preserving motion smoothness and temporal coherence inherited from the underlying flow-matching ODE. In addition, an instruction-based editing extension utilizes Qwen3-8B to convert conversational user instructions into source-target prompt pairs automatically.

## Key Experimental Results

### Main Results
On PIE-Bench, comprising 700 images across 10 editing categories, ProEdit is evaluated across leading flow-based inversion methods (RF-Solver, FireFlow, UniEdit) and compared against classic diffusion baselines (P2P, PnP, InfEdit, etc.). Metrics evaluate unedited background preservation (Structure Distance, PSNR, SSIM) and text-image alignment (whole-image and edited-region CLIP similarity).

| Method | Base Model | Structure Dist. ($\times 10^3$) $\downarrow$ | BG PSNR $\uparrow$ | BG SSIM ($\times 10^2$) $\uparrow$ | Whole CLIP $\uparrow$ | Edited CLIP $\uparrow$ | NFE $\downarrow$ |
|---|---|---|---|---|---|---|---|
| P2P (Hertz et al.) | Diffusion | 69.43 | 17.87 | 71.14 | 25.01 | 22.44 | 100 |
| PnP (Tumanyan et al.) | Diffusion | 28.22 | 22.28 | 79.05 | 25.41 | 22.55 | 100 |
| PnP-Inversion (Ju et al.) | Diffusion | 24.29 | 22.46 | 79.68 | 25.41 | 22.62 | 100 |
| EditFriendly | Diffusion | -- | 24.55 | 81.57 | 23.97 | 21.03 | 90 |
| MasaCtrl (Cao et al.) | Diffusion | 28.38 | 22.17 | 79.67 | 23.96 | 21.16 | 100 |
| InfEdit (Xu et al.) | Diffusion | 13.78 | 28.51 | 85.66 | 25.03 | 22.22 | 72 |
| RF-Inversion | Flow | 40.60 | 20.82 | 71.92 | 25.20 | 22.11 | 56 |
| RF-Solver | Flow | 31.10 | 22.90 | 81.90 | 26.00 | 22.88 | 60 |
| **RF-Solver + Ours** | Flow | 27.82 | 24.77 | 84.78 | 26.28 | 23.25 | 60 |
| FireFlow | Flow | 28.30 | 23.28 | 82.82 | 25.98 | 22.94 | 32 |
| **FireFlow + Ours** | Flow | 27.51 | 24.78 | 85.19 | 26.28 | 23.24 | 32 |
| UniEdit ($\alpha=0.6$) | Flow | 10.14 | 29.54 | 90.42 | 25.80 | 22.33 | 28 |
| **UniEdit ($\alpha=0.6$) + Ours** | Flow | **9.22** | **30.08** | **90.87** | 25.78 | 22.30 | **28** |
| UniEdit ($\alpha=0.8$) | Flow | 26.85 | 24.10 | 84.86 | 26.97 | 23.51 | 37 |
| **UniEdit ($\alpha=0.8$) + Ours** | Flow | 24.27 | 24.82 | 85.87 | **27.08** | **23.64** | 37 |

On the specialized "Color Editing" task on PIE-Bench, where latent distribution bias is most severe, equipping RF-Solver with ProEdit raises background SSIM from 80.21 to 86.63, and whole/edited CLIP similarities from 25.61/20.86 to 27.30/22.88. FireFlow+Ours similarly increases edited CLIP from 21.02 to 22.55, verifying the potency of clearing latent distribution priors.

On text-driven video editing evaluated via VBench protocols, ProEdit integrated with RF-Solver outperforms FateZero, Flatten, and TokenFlow across all dimensions: Subject Consistency (SC: 0.9712 vs 0.9708), Motion Smoothness (MS: 0.9920 vs 0.9906), Aesthetic Quality (AQ: 0.6518 vs 0.6497), and Imaging Quality (IQ: 0.6936 vs 0.6866).

### Ablation Study
The synergistic interaction between KV-mix (KV-m) and Latents-Shift (LS) was assessed on PIE-Bench across the three flow-based inversion methods:

| Method Baseline | KV-mix | Latents-Shift | Whole CLIP $\uparrow$ | Edited CLIP $\uparrow$ | Note |
|---|---|---|---|---|---|
| RF-Solver | | | 26.00 | 22.88 | vanilla baseline constrained by source priors |
| RF-Solver | ✓ | | 26.21 | 23.21 | attention mixing significantly improves prompt alignment |
| **RF-Solver** | **✓** | **✓** | **26.28** | **23.25** | **full model with dual latent and attention debiasing** |
| FireFlow | | | 25.98 | 22.94 | vanilla fast-inversion baseline |
| FireFlow | ✓ | | 26.22 | 23.18 | attention mixing removes source visual dominance |
| **FireFlow** | **✓** | **✓** | **26.28** | **23.24** | **joint modules achieve top text fidelity** |
| UniEdit ($\alpha=0.8$) | | | 26.97 | 23.51 | strong baseline with delayed injection |
| UniEdit ($\alpha=0.8$) | ✓ | | 27.02 | 23.54 | reduced source interference in edited area |
| **UniEdit ($\alpha=0.8$)** | **✓** | **✓** | **27.08** | **23.64** | **highest edited-region CLIP score on the benchmark** |

In the analysis of attention feature combinations (comparing Q&V, Q&K&V, V, and K&V), the K&V configuration attained the best trade-off in background preservation (PSNR 24.77, SSIM 84.78) and editing alignment (Whole CLIP 26.28, Edited CLIP 23.25), outperforming V-only injection and proving the necessity of joint key-value routing.

### Key Findings
- **Dual-Level Synergistic Effect**: KV-mix resolves cross-attention locking by granting prompt guidance dominance in the editing mask (+0.2-0.3 CLIP gain), while Latents-Shift breaks the initial latent attractor basin, together unlocking seamless attribute modifications.
- **Universal Applicability without Layer Tuning**: Unlike prior methods requiring fine-grained selection of sensitive layers or attention heads, ProEdit applies uniformly across all MM-DiT blocks via spatial gating, demonstrating robust plug-and-play capability.
- **Breakthrough in Hard Attribute Edits**: In challenging tasks such as pose alteration, entity count changes, and drastic color inversion, ProEdit avoids both under-editing (failing to modify) and over-editing (corrupting backgrounds).

## Highlights & Insights
- **Dual-Perspective Root-Cause Analysis**: Pinpointing that inversion editing failures stem not merely from attention feature injection but fundamentally from non-isotropic priors in the inverted latent itself provides critical insight for the flow-matching community.
- **AdaIN-Inspired Latent Normalization**: Reinterpreting style transfer normalization to treat white Gaussian noise as a target distribution for inverted latents constitutes an elegant, training-free mechanism to strip source attributes without destroying structural outlines.
- **Layer-Agnostic Spatial Gating**: Replacing heuristic head/layer selection with mask-guided spatial blending makes the framework universally compatible with diverse flow-matching solvers.

## Limitations & Future Work
- **Reliance on First-Step Mask Quality**: Editing mask generation relies on cross-attention in the initial inversion step; prompts with highly complex compound entities or cluttered visual scenes may suffer from minor over- or under-segmentation.
- **Extreme Topological Transformation Limits**: Although pose and count adjustments succeed, extreme topological transformations requiring radical structural reconfiguration (e.g., transforming a small cat into a galloping horse) remain constrained by the continuity of ODE flow trajectories.
- **Future Directions**: Exploring iterative multi-step dynamic mask refinement and extending latent distribution shift techniques to 3D scene editing and multi-view consistent generation.

## Related Work & Insights
- **vs RF-Solver / FireFlow / UniEdit**: While modern flow-based inversion methods improve sampling speed and trajectory inversion accuracy, their reliance on global source injection hampers attribute editing; ProEdit serves as a modular add-on that unlocks their editing potential without altering solver dynamics.
- **vs MasaCtrl / PnP / InfEdit**: Prior diffusion-based attention manipulation methods require model-specific head/layer pruning and overlook latent distribution bias; ProEdit operates across all layers and addresses both latent and attention levels concurrently.

## Rating
- Novelty: ⭐⭐⭐⭐ [Innovative dual-perspective diagnosis with AdaIN-inspired noise regularization in diffusion/flow latent space]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across image and video benchmarks, multiple flow inversion baselines, and comprehensive component ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, well-structured mathematical formulations, and rigorous visual-textual consistency]
- Value: ⭐⭐⭐⭐⭐ [Highly practical, training-free, plug-and-play solution directly applicable to FLUX, HunyuanVideo, and future flow models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Panorama Generation From NFoV Image Done Right](../../CVPR2025/image_generation/panorama_generation_from_nfov_image_done_right.md)
- [\[NeurIPS 2026\] Inline Critic Steers Image Editing](https://en.papernotes.org/NeurIPS2026/image_generation/inline_critic_steers_image_editing/)
- [\[ICLR 2026\] UniEdit-Flow: Unleashing Inversion and Editing in the Era of Flow Models](../../ICLR2026/image_generation/uniedit-flow_unleashing_inversion_and_editing_in_the_era_of_flow_models.md)
- [\[CVPR 2026\] VAR RL Done Right: Tackling Asynchronous Policy Conflicts in Visual Autoregressive Generation](../../CVPR2026/image_generation/var_rl_done_right_tackling_asynchronous_policy_conflicts_in_visual_autoregressiv.md)
- [\[ICLR 2026\] FlowAlign: Trajectory-Regularized, Inversion-Free Flow-based Image Editing](../../ICLR2026/image_generation/flowalign_trajectory-regularized_inversion-free_flow-based_image_editing.md)

</div>

<!-- RELATED:END -->
