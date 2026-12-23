---
title: >-
  [Paper Note] Distilling Drifting Transformers with Representation Autoencoders
description: >-
  [ICLR 2027][Image Generation][One-Step Distillation] Drift-RAE distills pretrained RAE flow transformers into one-step generators via MAE-free token-wise drifting fields, Diffusion-GAN-aligned refinements, and zero-overhead Internal Drifting Guidance, achieving 1.48 FID on ImageNet 256x256 in 16 epochs.
tags:
  - ICLR 2027
  - Image Generation
  - Representation Autoencoders
  - Drifting Models
  - One-Step Distillation
date: 2026-12-19
content_hash: d358662488e931db
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/) for clean math rendering, diagrams, and cross-venue search.

# Distilling Drifting Transformers with Representation Autoencoders

**Conference**: ICLR 2027  
**arXiv**: [2606.15553](https://arxiv.org/abs/2606.15553)  
**OpenReview**: [https://openreview.net/forum?id=OVMrRLGiPf](https://openreview.net/forum?id=OVMrRLGiPf)  
**Area**: Image Generation  
**Keywords**: representation autoencoders, drifting models, one-step distillation, flow matching, internal drifting guidance  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/](https://en.papernotes.org/ICLR2027/image_generation/distilling_drifting_transformers_with_representation_autoencoders/)  

## TL;DR
Drift-RAE distills pretrained Representation Autoencoder (RAE) flow transformers into one-step image generators using trajectory-free token-wise drifting fields, Diffusion-GAN-aligned refinements, and zero-overhead Internal Drifting Guidance (IDG), reaching 1.48 FID on ImageNet 256×256 in just 16 epochs.

## Background & Motivation
Representation Autoencoders (RAEs) replace conventional VAEs with pretrained visual representation encoders (such as DINO) paired with decoders, yielding latent spaces with richer semantics and tighter class-wise clustering that substantially accelerate flow and diffusion training. Like other flow-based models, however, RAE generators still rely on iterative probability-flow ODE sampling at inference time, and prior attempts to distill them (such as MF-RAE) have proven unstable and ineffective, casting doubt on whether RAEs can support practical fast generation.

The authors trace this failure to a geometric mismatch between RAE latents and the assumptions of trajectory-based distillation. Quantifying per-class, per-token latent geometry, they show that RAE latents are far more anisotropic than SD-VAE latents—exhibiting much lower participation ratio (PR: 0.0630 vs. 0.2068) and spectral entropy (SE: 0.2110 vs. 0.3781)—which forces flow ODE trajectories transporting isotropic Gaussian noise into RAE space to have curvature roughly two orders of magnitude larger than in SD-VAE. Trajectory-based distillation methods implicitly depend on smooth, nearly linear teacher trajectories and therefore break down. Conversely, recently proposed Drifting Models match generated and real distributions directly via an instance-wise drifting field without relying on teacher trajectories, yet in dispersed latent spaces like SD-VAE they require an auxiliary fine-tuned MAE feature extractor because high-dimensional sample dispersion causes the positive attraction term to vanish (Theorem 1).

This reveals a natural synergy: RAE latents are already semantically concentrated (nearest-neighbor distance NN-d of 1.0664 vs. 4.3083 for SD-VAE; spherical MMD of 0.07913 vs. 0.00576), and initializing from a pretrained RAE flow model resolves the poor-initialization issue of from-scratch drifting, making the auxiliary MAE unnecessary. **Core idea: distill pretrained RAE flow transformers directly in RAE latent space with MAE-free token-wise drifting fields, sharpen the drifting estimate via Diffusion-GAN-inspired refinements, and introduce Internal Drifting Guidance (IDG) for nearly cost-free extrapolation-based guided sampling in one-step generation.**

## Method

### Overall Architecture
Drift-RAE converts a pretrained multi-step RAE flow model ($\text{DiT}^{\text{DH}}$) into a one-step generator while enabling extrapolation-based guidance at inference time with negligible overhead. Given Gaussian noise and a class condition, the one-step generator directly predicts RAE patch tokens (augmented with a CLS token and four register tokens). During training, a refined token-wise drifting field supervises the generator directly against real RAE latents without any auxiliary MAE or ODE trajectory integration, while detached intermediate Transformer features feed a lightweight projection head trained in parallel to provide a strictly weaker internal prediction for inference-time extrapolation before RAE decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian noise z + class condition"] --> B["MAE-Free Token-Wise Drifting Distillation in RAE Space<br/>One-step generator outputs patch, CLS, and register tokens"]
    B -->|Train: compare with real RAE latents| C["Diffusion-GAN-Aligned Drifting Field Refinements<br/>Single-axis softmax + Laplace noise + detached negatives"]
    C -->|Backprop to update generator| B
    B -->|Detached features from layers 8 & 14| D["Zero-Overhead Internal Drifting Guidance (IDG)<br/>Drifting-trained projection head + inference extrapolation"]
    D --> E["RAE decoder → one-step generated image"]
```

### Key Designs

**1. MAE-Free Token-Wise Drifting Distillation in RAE Space: bypassing curved ODE trajectories and auxiliary feature extractors**

Conventional distillation struggles in RAE space due to extreme ODE curvature, whereas original Drifting Models avoid trajectories but suffer from vanishing positive attraction in dispersed high-dimensional spaces—proved in Theorem 1, where positive samples uniformly spread on $\mathbb{S}^{d-1}$ yield $\|\mathbf{V}_j^+\|^2 \approx 1/d$ as $d \to \infty$—forcing them to attach a classification-fine-tuned MAE. Drift-RAE initializes a one-step generator directly from the pretrained flow model $\mathbf{v}_\theta(\mathbf{y}, t)$ via $\mathbf{G}_\theta(\mathbf{z}) = \mathbf{z} - \mathbf{v}_\theta(\mathbf{z}, 1)$ with $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, which simultaneously provides strong semantic initialization and eliminates multi-step ODE simulation.

Because RAE patch tokens produced by a frozen encoder (DINO) are already tightly clustered and semantically structured, Drift-RAE applies the normalized drifting field $\tilde{\mathbf{V}}_j^c = \mathbf{V}_j^c / \|\mathbf{V}_j^c\|$ directly to every patch token without any auxiliary MAE:

$$L(\theta) = \sum_{j=1}^{N_{\mathrm{neg}}}\sum_{c=1}^{C}\left\|\mathbf{G}_\theta^c(\mathbf{z}_j) - \operatorname{sg}\!\left[\mathbf{G}_\theta^c(\mathbf{z}_j) + \tilde{\mathbf{V}}_j^c\right]\right\|^2$$

Following DINO, the sequence is augmented with one CLS token and four register tokens. The generated CLS token is supervised by its own drifting loss against real frozen-DINO CLS tokens to strengthen global semantics, while the four register tokens have no explicit target and serve as extra representational redundancy.

**2. Diffusion-GAN-Aligned Drifting Field Refinements: restoring theoretical gradient fidelity and stable large-batch estimation**

In Proposition 1 (Appendix A.2), the authors prove that after smoothing empirical real and generated distributions with an exponential kernel $k_l(\mathbf{x};\tau)=\exp(-\|\mathbf{x}\|_2^l/\tau)$, the drifting field is directly proportional to the logit gradient of the optimal GAN discriminator: $\nabla_{\mathbf{x}}\operatorname{logit} D^*_{\hat{q}_l,\hat{p}_l}(\mathbf{x}) = \frac{l}{\tau}\mathbf{V}_l(\mathbf{x})$. Viewing Drifting through the lens of Diffusion-GAN exposes three concrete flaws in the vanilla drifting implementation and motivates targeted fixes.

First, the original Drifting Model applies a bi-directional softmax (including an extra $y$-softmax) for empirical stability, which breaks exact alignment with the log-density gradient of the kernel mixture; Drift-RAE retains only a single softmax over sample indices. Second, computing the drifting field on raw generated samples risks gradient vanishing when real and generated manifolds are disjoint; mirroring Diffusion-GAN, Drift-RAE perturbs generated tokens before evaluating the field via $\bar{\mathbf{G}}_\theta^c(\mathbf{z}_j) = \mathbf{G}_\theta^c(\mathbf{z}_j) + \tau \mathbf{n}_j^c$, where $\mathbf{n}_j^c$ has a random direction and a standard Laplace-distributed norm scaled by the same temperature $\tau$. Third, accurate Monte Carlo distribution estimation requires large and balanced positive/negative sample sets, yet per-GPU memory caps gradient-carrying negatives at $N_{\mathrm{neg}} = 64$. Drift-RAE fixes $N_{\mathrm{pos}} = 256$ and $N_{\mathrm{neg}} = 64$, then appends $N_{\mathrm{extra\_neg}} = 192$ gradient-detached generated samples so $N_{\mathrm{total\_neg}} = 256$ matches $N_{\mathrm{pos}}$ with zero extra backward memory.

**3. Zero-Overhead Internal Drifting Guidance (IDG): enabling extrapolation-based guided sampling for one-step generation**

Guided sampling methods like CFG and AutoGuidance rely on intermediate score predictions along a multi-step trajectory, leaving one-step generators without an extrapolation mechanism. Inspired by Internal Guidance (IG), IDG concatenates intermediate representations $\phi(\mathbf{z})$ from Transformer layers 8 and 14 and maps them to the latent output dimension through a three-layer SiLU MLP projection head $\mathbf{P}_\psi$, extrapolating at inference time with guidance weight $\omega$:

$$\mathbf{G}_\theta^{\text{IDG}}(\mathbf{z}, \omega) = \omega \mathbf{G}_\theta(\mathbf{z}) - (\omega - 1)\mathbf{P}_\psi(\phi(\mathbf{z}))$$

Unlike IG—which trains $\mathbf{P}_\psi$ jointly with MSE and cannot strictly guarantee that the intermediate prediction is weaker than the backbone—IDG optimizes $\mathbf{P}_\psi$ with a drifting loss using the backbone output $\mathbf{G}_\theta(\mathbf{z})$ as positive targets. This enforces an explicit quality ordering so that inference extrapolation acts as a one-negative drifting step pushing $\mathbf{G}_\theta(\mathbf{z})$ away from the weaker internal estimate. Detaching $\phi(\mathbf{z})$ from the backbone allows single-stage joint training without degrading backbone distillation and adds virtually zero inference cost.

### Loss & Training
Experiments use ImageNet 256×256 with the released pretrained $\text{DiT}^{\text{DH}}\text{-XL}$ checkpoint and an officially reproduced $\text{DiT}^{\text{DH}}\text{-L}$ checkpoint. The drifting field is evaluated across three temperatures $\tau \in \{0.02, 0.05, 0.2\}$ and averaged, with all tokens normalized by the average real-sample norm in each minibatch. Training runs for 10,000 steps (~16 epochs) with $N_{\mathrm{class}} = 32$, $N_{\mathrm{pos}} = 256$, $N_{\mathrm{neg}} = 64$, and $N_{\mathrm{extra\_neg}} = 192$, using AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.95$, zero weight decay), linear learning-rate decay from $3 \times 10^{-5}$ to $3 \times 10^{-7}$, gradient clipping at 1.0, and no EMA (which did not yield consistent gains). The IDG head is trained jointly in one stage with default guidance weight $\omega = 1.4$.

## Key Experimental Results

### Main Results
All metrics are evaluated on ImageNet 256×256 using 50,000 class-balanced samples (50 images per class across 1,000 classes). Below is a summary comparison against multi-step, few-step, and one-step baselines († denotes distillation methods):

| Method | Space | NFE | Epochs | FID ($\downarrow$) | Precision ($\uparrow$) | Recall ($\uparrow$) |
|--------|-------|-----|--------|---------------------|------------------------|---------------------|
| $\text{DiT}^{\text{DH}}\text{-XL}$ (Teacher) | RAE | 50 | 800 | 1.13 | 0.78 | 0.67 |
| MF-RAE† | RAE | 2 | 41 | 1.89 | – | – |
| FACM† | VAE | 2 | 60 | 1.32 | – | – |
| iMF-XL/2 | VAE | 2 | 800 | 1.61 | 0.79 | 0.63 |
| Drifting Model, L/16 (w/ aux. MAE) | Pixel | 1 | 640 | 1.61 | 0.81 | 0.60 |
| Drifting Model, L/2 (w/ aux. MAE) | VAE | 1 | 1280 | 1.54 | 0.79 | 0.63 |
| PaGoDa† | Pixel | 1 | – | 1.56 | – | 0.59 |
| iMF-XL/2 | VAE | 1 | 800 | 1.82 | 0.78 | 0.63 |
| $\pi$-Flow† | VAE | 1 | 448 | 2.85 | – | – |
| FreeFlow-XL/2† | VAE | 1 | 300 | 1.45 | – | – |
| MF-RAE† | RAE | 1 | 41 | 2.03 | – | – |
| **Drift-RAE ($\text{DiT}^{\text{DH}}\text{-L}$)†** | **RAE** | **1** | **16** | **1.82** | **0.77** | **0.64** |
| **Drift-RAE ($\text{DiT}^{\text{DH}}\text{-XL}$)†** | **RAE** | **1** | **16** | **1.48** | **0.77** | **0.66** |

### Ablation Study
Component-wise ablations on ImageNet 256×256 with $\text{DiT}^{\text{DH}}\text{-XL}$ (compiled from Tables 3, 5, 7, 10, and 12):

| Config | FID ($\downarrow$) | Note |
|--------|--------------------|------|
| Baseline (w/ $y$-softmax, $N_{\mathrm{pos}}=N_{\mathrm{neg}}=64$) | 2.00 | vanilla drifting applied to RAE distillation |
| Remove $y$-softmax only | 1.90 | aligns with optimal discriminator gradient (-0.10) |
| Add Laplace input perturbation only | 1.88 | mitigates disjoint-manifold gradient vanishing (-0.12) |
| Both refinements (no extra samples, no IDG) | 1.86 | best unguided 64-sample FID and stabler training |
| + 192 pos. & + 192 detached neg. ($N_{\mathrm{pos}}=N_{\mathrm{total\_neg}}=256$) | 1.74 | balanced large-batch estimation (-0.12) |
| Imbalanced samples: $N_{\mathrm{pos}}=256, N_{\mathrm{total\_neg}}=64$ | 4.49 | severe degradation when unbalanced (64/256 gives 4.66) |
| Full model: + IDG (layers $\{8,14\}$, $\omega=1.4$, w/ CLS + 4 registers) | **1.48** | -0.26 at negligible inference cost (1.56 w/o CLS/registers) |

### Key Findings
- **Positive-negative balance is critical, whereas gradients are unnecessary on extra negatives**: Unbalanced counts (e.g., 256 positive vs. 64 negative, or 64 vs. 256) collapse FID to 4.49–4.66 by biasing the attraction-repulsion direction. Once balanced at $N_{\mathrm{pos}}=N_{\mathrm{total\_neg}}=256$, varying detached negatives $N_{\mathrm{extra\_neg}} \in \{192, 128, 64, 0\}$ keeps FID virtually flat at 1.74–1.77, proving that extra negatives help by tightening distribution estimation rather than supplying additional backward gradients.
- **IDG delivers the largest single gain (1.74 → 1.48) with clear sensitivity patterns**: Across all subsets of layers $\{8, 10, 12, 14\}$, two-layer combinations consistently beat single layers, peaking at $\{8, 14\}$ with 1.48 FID, and one-stage joint training (1.48) edges out a separate two-stage schedule (1.50). For the projection head loss, drifting (1.48), norm-aware cosine similarity (1.49), and MSE (1.51) perform closely, whereas plain cosine similarity collapses (267.65 FID) because it discards magnitude information.
- **From-scratch MAE-free drifting in RAE space remains difficult**: Training from scratch without an auxiliary MAE fails in both SD-VAE (220.55 FID) and RAE (100.31 FID). Applying a decode-encode step to project off-manifold samples back toward the data manifold drops RAE from-scratch FID to 7.04, corroborating Theorem 1's diagnosis that poor initialization severely impairs drifting dynamics.

## Highlights & Insights
- **Geometric diagnosis reveals a two-way synergy between RAE and Drifting**: Rather than treating RAE distillation failure as a tuning issue, the authors combine five quantitative statistics (curvature, PR, SE, NN-d, S-MMD) with Theorem 1 to explain both why RAE breaks trajectory distillation and why its concentrated semantics eliminate Drifting's auxiliary MAE.
- **Unifying Drifting with Diffusion-GAN via Proposition 1**: Interpreting the drifting field as the logit gradient of an optimal kernel-smoothed GAN discriminator provides a clean theoretical foundation for removing $y$-softmax, injecting Laplace-norm noise, and scaling balanced sample counts.
- **Memory-free batch scaling via detached negatives**: Keeping only 64 gradient-carrying negatives while detaching 192 additional negatives reproduces the exact 1.74 FID of full 256-sample backpropagation, a directly reusable trick for any batch-level distributional objective (e.g., MMD or kernel-based generative losses).
- **IDG opens extrapolation-based guidance for one-step generators**: Supervising a detached intermediate projection head with a drifting loss against the backbone output establishes a strict quality ordering and yields a 0.26 FID improvement with almost no inference overhead, a design readily transferable to other one-step flow or consistency transformers.

## Limitations & Future Work
- **Dependence on large same-class positive batches hinders text-to-image (T2I) scaling**: As the authors acknowledge in Section 4.4, requiring 256 positive samples from the same class per update fits class-conditional ImageNet well but does not translate directly to open-vocabulary T2I generation where prompts are unique.
- **MAE-free from-scratch drifting is still unsolved**: Pretrained initialization resolves the issue for distillation, yet training from scratch in RAE space without an MAE reaches only 7.04 FID even with decode-encode projection, trailing both distilled models and MAE-assisted drifting.
- **Narrow evaluation scope**: Experiments are restricted to class-conditional ImageNet 256×256 using $\text{DiT}^{\text{DH}}\text{-L/XL}$, leaving higher resolutions (512×512), alternative RAE encoders (e.g., SigLIP or CLIP), and few-step (2–4 NFE) regimes untested.
- **Concrete next steps**: Extending Drift-RAE to T2I could leverage retrieval-augmented semantic neighborhoods or patch-level clustering to form pseudo-positive sets, while from-scratch training may benefit from short decode-encode or representation-alignment warmups before native drifting.

## Related Work & Insights
- **vs MF-RAE (Hu et al., 2025)**: MF-RAE applies MeanFlow trajectory distillation in RAE space and reaches 2.03 FID (1-NFE) and 1.89 FID (2-NFE) after 41 epochs; Drift-RAE replaces trajectory matching with drifting fields and achieves 1.48 FID (1-NFE) in just 16 epochs, demonstrating that trajectory-free objectives are far better suited to high-curvature RAE spaces.
- **vs Drifting Models (Deng et al., 2026)**: Original Drifting Models train one-step generators from scratch in pixel/VAE spaces but require a fine-tuned auxiliary MAE and 640–1280 epochs (1.54–1.61 FID); Drift-RAE leverages RAE's concentrated semantics and pretrained initialization to drop the MAE entirely and reach 1.48 FID in 16 epochs.
- **vs Internal Guidance (Zhou et al., 2026) and AutoGuidance (Karras et al., 2024)**: Prior guidance methods extrapolate multi-step score functions, and IG trains intermediate heads with MSE without guaranteeing a strict quality gap or protecting the backbone; IDG brings extrapolation guidance to one-step generation using detached features and a drifting-supervised head that preserves backbone quality.
- **vs FreeFlow (Tong et al., 2025)**: FreeFlow performs data-free flow-map distillation in VAE space to reach 1.45 FID (1-NFE) in 300 epochs; Drift-RAE matches that quality closely (1.48 FID) in the more challenging RAE space using nearly 20× fewer training epochs (16 vs. 300).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the exact geometric complementarity between RAE and Drifting Models and introduces the first zero-overhead extrapolation guidance (IDG) for one-step generation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough comparisons and fine-grained ablations on ImageNet 256×256 (geometry, balance, detaching, layer selection, head loss, from-scratch), though limited to one resolution and class-conditional setting.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression where Theorem 1 and Proposition 1 directly motivate every architectural and algorithmic choice.
- Value: ⭐⭐⭐⭐⭐ Overturns the assumption that RAEs resist distillation, delivering 1.48 one-step FID in 16 epochs along with broadly reusable IDG and detached-negative techniques.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Diffusion Transformers with Representation Autoencoders](../../ICLR2026/image_generation/diffusion_transformers_with_representation_autoencoders.md)
- [\[CVPR 2026\] MeanFlow Transformers with Representation Autoencoders](../../CVPR2026/image_generation/meanflow_transformers_with_representation_autoencoders.md)
- [\[NeurIPS 2026\] Generative Modeling via Drifting](../../NeurIPS2026/image_generation/generative_modeling_via_drifting.md)
- [\[ICLR 2027\] Rethinking Generative Image Compression at Extremely Low Bitrates](rethinking_generative_image_compression_at_extremely_low_bitrates.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)

</div>

<!-- RELATED:END -->
