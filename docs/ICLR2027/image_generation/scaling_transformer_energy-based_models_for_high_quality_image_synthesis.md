---
title: >-
  [Paper Note] Scaling Transformer Energy-Based Models for High Quality Image Synthesis
description: >-
  [ICLR 2027][Image Generation][Energy-Based Models] TEM scales a contrastively trained latent-space Vision Transformer EBM with multi-layer energy heads and Positive Representation Alignment, achieving guidance-free FID-50K of 3.82 on ImageNet 256x256 and 8.24 on 512x512.
tags:
  - ICLR 2027
  - Image Generation
  - Energy-Based Models
  - Vision Transformer
  - Representation Alignment
  - Test-Time Scaling
date: 2026-12-19
content_hash: a4e37df23de19494
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Transformer Energy-Based Models for High Quality Image Synthesis

**Conference**: ICLR 2027  
**arXiv**: [2610.31889](https://arxiv.org/abs/2610.31889)  
**OpenReview**: [https://openreview.net/forum?id=ujTYHWhC7t](https://openreview.net/forum?id=ujTYHWhC7t)  
**Area**: Image Generation  
**Keywords**: Energy-Based Models, Vision Transformer, Image Synthesis, Representation Alignment, Test-Time Scaling  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/](https://en.papernotes.org/ICLR2027/image_generation/scaling_transformer_energy-based_models_for_high_quality_image_synthesis/)  

## TL;DR
This paper introduces the Transformer Energy-Based Model (TEM), a contrastively trained latent-space Vision Transformer EBM equipped with multi-layer energy heads and Positive Representation Alignment (PRA), scaling explicit scalar-energy modeling to ImageNet $256\times 256$ (guidance-free FID-50K of 3.82) and $512\times 512$ (FID 8.24) while preserving compositional generation, zero-shot inpainting, and single-pass OOD detection.

## Background & Motivation
Energy-Based Models (EBMs) define a data distribution implicitly through a scalar energy function, cleanly decoupling probabilistic modeling from the sampling procedure. Unlike diffusion and flow-matching models that are tied to predefined timestep schedules and fixed denoising trajectories, EBMs allow flexible test-time compute scaling by simply extending MCMC chains, and they support zero-shot compositional generation by summing energy functions. Despite these conceptual advantages, contrastively trained EBMs have long been confined to low-resolution benchmarks such as CIFAR-10: high-dimensional pixel-space Langevin MCMC suffers from slow mixing and mode collapse, while deeper convolutional backbones exhibit severe training instability even with EBM-specific constraints like spectral normalization.

Recent attempts to scale energy models—such as EGC hybridizing with diffusion trajectories, adversarial EBMs initialized from external image datasets, or Energy Matching adding optimal-transport objectives—rely on auxiliary mechanisms that depart from a pure, noise-seeded contrastive EBM formulation. The underlying tension is twofold: contrastive training supplies only a single scalar energy signal per image, making high-resolution representation learning extremely difficult, while short-run MCMC samplers inevitably deviate from the true model distribution and distort the learned energy landscape.

To break this bottleneck, the authors bring a modern scalable Vision Transformer backbone into the latent space of a pretrained autoencoder and pair it with hierarchical energy supervision and dense semantic guidance tailored to contrastive learning. **Core idea: build a modern ViT energy backbone in a frozen VAE latent space, sum scalar energies extracted from multiple intermediate depths to compose local-to-global constraints, and supervise only positive data representations with a frozen vision foundation model (PRA) alongside sampler-matching regularization, enabling pure contrastive EBMs to scale to high-resolution image synthesis with flexible inference-time control.**

## Method

### Overall Architecture
TEM parameterizes a single scalar energy function $E_\theta(z, c)$ directly in the frozen Stable Diffusion VAE latent space, assigning low energy to real image latents and high energy to negatives produced by its own MCMC sampler. During training, real images are encoded into positive latents while negative chains are initialized from a persistent replay buffer or Gaussian noise and refined via short-run Langevin updates; energy heads attached at multiple depths produce scalar terms whose sum forms the total energy, jointly optimized with a contrastive loss, a sampler-matching regularizer, and positive-only feature alignment. At inference time, adjusting the Langevin step count and step size trades off fidelity against diversity without retraining or classifier-free guidance (CFG), while the learned scalar energy natively supports compositional synthesis, zero-shot inpainting, and single-pass OOD detection.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real image x+ / noise or buffer init z0"] --> B["Latent-Space Modern Transformer Energy Backbone<br/>SD-VAE latent + RoPE/QK-Norm/SwiGLU/AdaLN"]
    B --> C["Multi-Layer Energy Extraction & Composition<br/>Sum early/mid/final energy heads into scalar E(z, c)"]
    B -->|positive intermediate features| D["Positive Representation Alignment (PRA)<br/>Light CNN projector aligned to frozen DINOv2-L"]
    C --> E["Sampler Matching & Inference-Time Scaling<br/>Contrastive + KL matching / tune T and η at inference"]
    D --> E
    E --> F["High-Fidelity Synthesis / Composition / Inpainting / OOD"]
```

### Key Designs

**1. Latent-Space Modern Transformer Energy Backbone: stabilizing high-resolution sampling and deep optimization**

Running Langevin MCMC directly in $256\times 256\times 3$ pixel space is both prohibitively expensive and prone to poor mixing. TEM operates entirely in the $32\times 32\times 4$ latent space of a pretrained Stable Diffusion VAE, sampling positive latents from the encoder posterior and clipping latent norms (100 for $256\times 256$, 200 for $512\times 512$, encompassing over 99.99% of training latents) to keep MCMC trajectories bounded.

The energy network adapts a patch-size $2\times 2$ ViT backbone, aggregating patch tokens via global average pooling followed by a two-layer SiLU MLP to output a scalar energy. Rather than relying on spectral normalization as in prior EBMs, TEM adopts RoPE for spatial structure, QK-Norm to stabilize attention logits at scale, SwiGLU feed-forward blocks, and RMSNorm-based AdaLN for class conditioning. This modern architecture scales smoothly from 33M (TEM-S) to 609M (TEM-XL) parameters without EBM-specific architectural hacks.

**2. Multi-Layer Energy Extraction & Composition: decomposing multi-scale constraints inside a single Transformer**

Previous EBM composition required training multiple separate models and summing their energies. Because Vision Transformer layers naturally progress from low-level spatial structure to high-level semantics, TEM attaches $k$ energy heads (default $k=3$) at the blocks nearest to depths $L/k, 2L/k, \dots, L$ and defines the total energy as the sum of their scalar outputs.

Training on this summed energy not only yields a better overall energy landscape and lower FID than one- or two-head variants, but also reveals clear functional specialization across depths. Sampling from individual heads shows that the early head captures local texture without global coherence, the middle head establishes object layout, and the final head encodes coarse semantics; their gradient cosine similarity starts high early in Langevin sampling and diverges in later steps as each head refines its own level of abstraction.

**3. Positive Representation Alignment (PRA): supplying dense semantic supervision exclusively to on-manifold data**

Contrastive EBM training supervises each sample with only a single scalar energy, starving intermediate layers of semantic structure at high resolution. Inspired by representation alignment in diffusion transformers (REPA), TEM attaches a lightweight CNN projection network $P_\phi$ with spatial normalization at roughly one-third of the network depth and maximizes patch-wise cosine similarity against a frozen DINOv2-large vision foundation model (VFM):

$$\mathcal{L}_{\mathrm{PRA}}(\theta, P_\phi) = -\frac{1}{N}\sum_{n=1}^{N}\mathrm{sim}\!\left(\bar{h}_{\mathrm{VFM}}(x^+)_{[n]},\, P_\phi\big(h_\theta(z^+)\big)_{[n]}\right)$$

Crucially, PRA is applied **only to positive data samples and never to MCMC negatives**. Two principles explain why: from a contrastive viewpoint, aligning negatives would pull them back toward the data manifold in feature space, directly opposing the contrastive push toward higher energy; from a manifold viewpoint, MCMC negatives—especially early in training or mid-chain—lie off the natural image manifold where VFM features are unreliable semantic targets. Unlike diffusion REPA, which aligns noisy inputs to clean targets to steer denoising trajectories, PRA feeds the exact same clean positive image to both networks, directly shaping the semantic geometry of the low-energy data region.

**4. Sampler Matching & Inference-Time Scaling: aligning short-run chains and trading fidelity for diversity without CFG**

Because short-run Langevin sampling produces a distribution $q_\theta$ that lags behind the true model distribution $p_\theta$, the energy function can easily carve out regions its own sampler cannot reach. TEM incorporates a regularizer motivated by $\mathrm{KL}(q_\theta \| p_{\mathrm{sg}(\theta)})$: stopping gradients on the energy parameters and differentiating only through the final sampling step lowers the sampler's energy ($\mathcal{L}_{\mathrm{opt}}$), while a non-parametric nearest-neighbor entropy estimator over the replay buffer ($\mathcal{L}_{\mathrm{ent}}$) repels samples from past states to maintain diversity.

At inference time, TEM decouples the Langevin step size $\eta$ from the fixed noise scale $\sigma$. Increasing $\eta$ or extending the sampling horizon $T$ beyond the 40-step training budget amplifies the deterministic energy-gradient pull relative to stochastic noise, sharpening samples and raising class typicality at the expense of mode coverage. This yields an FID–IS and Precision–Recall trade-off closely mirroring classifier-free guidance, using a single model with no unconditional forward pass or retraining. Under persistent evaluation, chains can run past 40 steps, yet only the step-40 state is written back to the replay buffer so buffer dynamics remain matched to training.

### Loss & Training
The full training objective combines the contrastive energy loss, sampler-matching regularizer, and PRA:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{contrast}} + \lambda_1 \mathcal{L}_{\mathrm{sampler\text{-}match}} + \lambda_2 \mathcal{L}_{\mathrm{PRA}}$$

Here $\mathcal{L}_{\mathrm{contrast}} = E(z^+) - E(q_\theta(z_0)) + \lambda\{E(z^+)^2 + E(q_\theta(z_0))^2\}$, where the $L_2$ energy magnitude penalty ($\lambda=1$) prevents unbounded energy drift, and $\lambda_1=1, \lambda_2=0.6$. Models are trained in bfloat16 with Adam ($\text{lr}=2\times 10^{-4}$, $(\beta_1, \beta_2)=(0, 0.999)$, zero weight decay), batch size 256, and EMA decay 0.9999 for 50K iterations (about 6 days on 4 H200 GPUs for TEM-XL). Training uses 40-step Langevin sampling with $\eta=500$, $\sigma=0.05$, a replay buffer of capacity 16,000 ($p_{\mathrm{replay}}=0.99$), and 0.15 class-label dropout to enable unconditional energy evaluation for OOD detection.

## Key Experimental Results

### Main Results
On class-conditional ImageNet $256\times 256$ and $512\times 512$ (FID-50K, all TEM numbers are guidance-free using 60 sampling steps), TEM-XL outperforms unguided diffusion transformers of comparable size while requiring substantially less total training compute:

| Model | Params | 256 NFE/Steps | 256 FID↓ (no CFG) | 256 FID↓ (CFG) | 512 FID↓ (no CFG) | 256 Train FLOPs |
|-------|--------|---------------|-------------------|----------------|-------------------|-----------------|
| BigGAN-deep | 112M | 1 | 6.95 | – | 8.43 | – |
| GigaGAN | 569M | 1 | 3.45 | – | – | – |
| MaskGIT | 227M | 8 / 12 | 6.18 | – | 7.32 | – |
| DiT-XL/2 | 675M | 250 | 9.62 | 2.27 | 12.03 | 638 E |
| SiT-XL/2 | 675M | 250 | 8.30 | 2.06 | – | 638 E |
| SiT-XL/2+REPA | 675M | 250 | 5.90 | 1.42 | – | 393 E |
| **TEM-L (Ours)** | 415M | 60 | **4.74** | – | – | – |
| **TEM-XL (Ours)** | 609M | 60 | **3.82** | – | **8.24** | **146 E** |

Beyond image synthesis, TEM validates core EBM capabilities at high resolution. On location-conditioned CLEVR $256\times 256$ compositional generation (downsampled to $128\times 128$ for unified classifier evaluation), TEM-B achieves **0.956 / 0.766 / 0.274** object detection accuracy for 1-, 2-, and 3-object compositions, outperforming Composable Diffusion (0.863 / 0.598 / 0.262) at every count. On four ImageNet-1k OOD detection benchmarks, TEM-XL's single-pass unconditional scalar energy reaches an average AUROC of **0.717** (iNaturalist 0.904, Textures 0.687, Places365 0.636, SUN 0.640), substantially ahead of DiT-XL/2 (0.598), SiT-XL/2 (0.573), and DINOv2-aligned SiT-XL/2+REPA (0.549).

### Ablation Study
Ablations on TEM-B at 50K steps (ImageNet $256\times 256$) isolate each loss term, alignment strategy, and energy-head count, alongside TEM-XL's inference-step trade-off:

| Config | Model | FID-50K ↓ | IS ↑ | Precision / Recall | Note |
|--------|-------|-----------|------|--------------------|------|
| $\mathcal{L}_{\mathrm{contrast}}$ only (3 heads) | TEM-B | 121.11 | – | – | Severe sampler-model mismatch |
| $+\mathcal{L}_{\mathrm{opt}}$ | TEM-B | 46.30 | – | – | Driving sampler to low energy gives largest jump |
| $+\mathcal{L}_{\mathrm{ent}}$ (no alignment) | TEM-B | 42.76 | – | – | Entropy term improves diversity |
| $+\mathcal{L}_{\mathrm{PRA}}$ (Pos+Neg RA) | TEM-B | 36.60 | – | – | Aligning negatives erases most of the gain |
| $+\mathcal{L}_{\mathrm{PRA}}$ (Full, 3 heads) | TEM-B | **19.86** | – | – | Positive-only alignment more than halves FID |
| Full loss (1 head / 2 heads) | TEM-B | 20.95 / 20.50 | – | – | Both trail the 3-head hierarchical composition |
| Inference 40 steps (train horizon) | TEM-XL | 7.63 | 106.0 | 0.65 / 0.65 | Residual noise remains, highest recall |
| Inference 60 steps (main result) | TEM-XL | **3.82** | 176.2 | 0.76 / 0.57 | Best FID with strong IS jump |
| Inference 80 steps | TEM-XL | 4.72 | 221.1 | 0.81 / 0.51 | Higher precision, lower recall (CFG-like curve) |

### Key Findings
- **Sampler matching and positive-only representation alignment are the two decisive levers**: omitting $\mathcal{L}_{\mathrm{opt}}$ degrades TEM-B FID from 46.30 to 121.11, and omitting PRA degrades it from 19.86 to 42.76. Aligning negatives as well (Pos+Neg RA) stalls at 36.6, empirically confirming that off-manifold negatives corrupt VFM alignment.
- **Total compute is competitive despite iterative MCMC**: although each training step runs 40 Langevin updates and a second-order sampler-matching gradient, TEM-XL converges in 50K steps for 146 EFLOPs—less than half of SiT-XL/2+REPA (393 EFLOPs) and under a quarter of DiT-XL/2 (638 EFLOPs). At inference, 60 steps cost 14.48 TFLOPs/sample versus 29.66 TFLOPs for 250-step unguided DiT/SiT.
- **OOD detection gains stem from the scalar energy itself, not VFM supervision**: SiT-XL/2+REPA receives the same DINOv2-L alignment yet averages only 0.549 AUROC (slightly below unaligned SiT's 0.573), showing that a direct unnormalized density score is far better suited for OOD ranking than denoising residuals.
- **Clean scaling law across model sizes**: scaling from TEM-S (33M) to TEM-XL (609M) yields monotonic FID improvements across both training steps and cumulative GFLOPs, with a steeper compute-efficiency slope than unguided diffusion baselines.

## Highlights & Insights
- **Principled adaptation of representation alignment to contrastive learning**: rather than blindly porting REPA from diffusion models, the authors identify why negative samples conflict with VFM supervision both contrastively and geometrically, backing the positive-only PRA design with a decisive 19.9 vs. 36.6 ablation.
- **Internalizing energy composition inside one Transformer**: attaching energy heads across depths turns a single ViT into an implicit multi-scale product of experts, simultaneously improving FID and exposing interpretable texture, layout, and semantic energy components.
- **CFG-like controllability without guidance overhead**: decoupling step size and step count from fixed Langevin noise reproduces the fidelity–diversity Pareto frontier of CFG with a single conditional network and zero retraining.
- **Transferable takeaway**: the principle of restricting foundation-model feature alignment to verified on-manifold positives transfers directly to contrastive representation learning, anomaly detection, and energy- or reward-based verifiers where negatives are off-manifold.

## Limitations & Future Work
- **Iterative sampling overhead remains the main bottleneck**: computing input gradients at every MCMC step costs roughly $2F$ per step, and $512\times 512$ training/inference takes 3–4$\times$ longer than $256\times 256$; pairing TEM with a feed-forward proposal network to initialize chains near low-energy modes is a natural next step.
- **Diversity drop under extended sampling and persistent-buffer reliance**: pushing inference beyond 60 steps steadily lowers recall and raises FID, and evaluation relies on persistent chains seeded from 5,000 initial noise trajectories; adaptive noise schedules or cross-mode proposals could better preserve mode coverage.
- **Gap to guided diffusion/AR models and higher-resolution fidelity**: while TEM-XL strongly beats unguided DiT/SiT, it still trails CFG-enabled SiT-XL/2+REPA (FID 1.42) and VAR-d30 (1.92), and its $512\times 512$ FID (8.24) leaves room for further scaling.

## Related Work & Insights
- **vs DiT / SiT / REPA**: diffusion and flow transformers achieve lower absolute FID when paired with CFG, but are bound to fixed denoising trajectories and lack a single global scalar energy; TEM achieves better guidance-free FID with less training compute while retaining native composition, zero-shot inpainting, and single-pass OOD detection.
- **vs Earlier Short-Run MCMC EBMs (Du & Mordatch 2019 / IGEBM 2020)**: prior contrastive EBMs relied on CNNs with spectral normalization in pixel space and struggled past $32\times 32$; TEM retains short-run Langevin, persistent replay buffers, and sampler matching, but breaks the resolution barrier via latent-space modeling, a modern ViT backbone, multi-layer heads, and PRA.
- **vs Hybrid Scalable Energy Models (EGC / Adversarial EBMs / Energy Matching / EqM)**: those approaches either lean on diffusion trajectories, auxiliary image initialization, optimal-transport losses, or implicit gradient fields (explicit scalar EqM-E degrades to FID 73+); TEM demonstrates that an explicit, purely contrastively trained scalar EBM can scale to high-resolution ImageNet on its own.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First compelling demonstration of scaling a purely contrastively trained explicit scalar EBM to ImageNet 256/512, with crisp architectural and alignment insights.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers main ImageNet benchmarks, transparent FLOP accounting, scaling curves, targeted ablations, and three native EBM applications.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, tightly coupled theory and ablations, and unusually thorough appendix details on hyperparameters and compute.
- Value: ⭐⭐⭐⭐⭐ Reopens pure contrastive EBMs as a practical contender for high-resolution synthesis, test-time compute scaling, and unified generative-discriminative modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Scaling Group Inference for Diverse and High-Quality Generation](../../ICLR2026/image_generation/scaling_group_inference_for_diverse_and_high-quality_generation.md)
- [\[ICLR 2026\] PQGAN: Product-Quantised Image Representation for High-Quality Image Synthesis](../../ICLR2026/image_generation/pqgan_product-quantised_image_representation_for_high-quality_image_synthesis.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[CVPR 2025\] 3DTopia-XL: Scaling High-Quality 3D Asset Generation via Primitive Diffusion](../../CVPR2025/image_generation/3dtopia-xl_scaling_high-quality_3d_asset_generation_via_primitive_diffusion.md)
- [\[NeurIPS 2025\] UltraHR-100K: Enhancing UHR Image Synthesis with A Large-Scale High-Quality Dataset](../../NeurIPS2025/image_generation/ultrahr-100k_enhancing_uhr_image_synthesis_with_a_large-scale_high-quality_datas.md)

</div>

<!-- RELATED:END -->
