---
title: >-
  [Paper Note] FeaTok: Feature-Loss Tokenization for Image Generation
description: >-
  [ICLR 2027][Image Generation][Discrete Tokenization] FeaTok shapes discrete image tokens solely via multi-layer pretrained visual feature reconstruction with a gradient-detached pixel decoder and a global token, cutting ImageNet 256x256 unguided gFDr6 by up to 29% over discrete baselines.
tags:
  - ICLR 2027
  - Image Generation
  - Discrete Tokenization
  - Feature Reconstruction
  - Autoregressive Image Generation
date: 2026-12-19
content_hash: ad3a4d969f64a8a8
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/) for clean math rendering, diagrams, and cross-venue search.

# FeaTok: Feature-Loss Tokenization for Image Generation

**Conference**: ICLR 2027  
**arXiv**: [2610.22060](https://arxiv.org/abs/2610.22060)  
**OpenReview**: [https://openreview.net/forum?id=lDmTLLH3lz](https://openreview.net/forum?id=lDmTLLH3lz)  
**Paper**: [Project Page](https://featok.github.io/)  
**Area**: Image Generation  
**Keywords**: image generation, discrete tokenization, feature reconstruction loss, global-augmented autoregressive generation, pretrained visual features  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/](https://en.papernotes.org/ICLR2027/image_generation/featok_feature-loss_tokenization_for_image_generation/)  

## TL;DR
FeaTok trains discrete image tokens exclusively by reconstructing multi-layer pretrained visual features while detaching the pixel decoder and prepending a quantized global token, reducing unguided ImageNet 256×256 gFDr6 by up to 29% over prior discrete baselines and outperforming the strongest unguided continuous baseline (RAEv2) with 38× less sampling compute.

## Background & Motivation
Autoregressive discrete image generators share the same token interface as large language models, making them natural building blocks for unified multimodal systems while requiring roughly an order of magnitude less sampling compute than continuous diffusion models. Yet generation quality relies on two distinct properties of discrete tokens: expressivity (faithfully representing visual content) and generative learnability (how easily a generator models the token distribution under a fixed budget). Existing discrete tokenizers—such as VQGAN, Open-MAGVIT2, BAR, and VFMTok2—keep pixel reconstruction as their central training objective; even recent hybrid methods that add pretrained feature alignment or distillation still backpropagate pixel losses directly into the discrete tokens.

The underlying tension is that pixel reconstruction emphasizes high-variance, low-level details at the expense of structured semantic and spatial representations. In self-supervised learning (SSL), feature-predictive objectives such as contrastive learning (SigLIP) and self-distillation (DINO) yield far stronger perceptual structure than pixel-reconstructive objectives (MAE), and continuous representation autoencoders (RAE, RAEv2) have shown that these benefits transfer directly to image generation. This raises a fundamental question: if pixel reconstruction gradients distort token structure, is pixel loss necessary at all when learning discrete tokens for generation?

This paper resolves the tension by cleanly separating discrete representation learning from pixel rendering, while also exploiting the global representation that pretrained vision encoders naturally provide. **Core idea: shape discrete tokens exclusively through a multi-layer pretrained visual feature reconstruction loss, isolate the pixel decoder behind a stop-gradient so pixel losses only train rendering, and discretize the encoder's global token to condition patch-level autoregressive generation.**

## Method

### Overall Architecture
FeaTok splits the discrete tokenizer into a feature-learning branch and a detached pixel-rendering branch, paired with a global-augmented autoregressive generator. During tokenizer training, an input image passes through both a trainable encoder $E$ and a frozen reference encoder $\hat{E}$ initialized from the same pretrained checkpoint. Separate quantizers discretize the global representation and the $N$ patch features; a feature decoder $D_{\mathrm{feat}}$ reconstructs multi-layer normalized target features from both token types and propagates gradients back to shape the encoder and quantizers. Meanwhile, a pixel decoder $D_{\mathrm{pix}}$ renders RGB images from stop-gradient patch tokens only, ensuring pixel losses never alter the token distribution. At inference time, the generator conditions on a class label or text prompt, samples the global token first, generates the patch tokens autoregressively, and decodes the image via $D_{\mathrm{pix}}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input image x"] --> B["Trainable encoder E +<br/>FSQ Q_global / Q_patch"]
    A --> C["Multi-Layer Normalized Feature Target<br/>Frozen encoder 4-layer mean y"]
    B --> D["Feature-Loss Tokenization<br/>D_feat reconstructs y + L2 reg"]
    C --> D
    B -->|"stop-gradient (sg)"| E["Pixel decoder D_pix<br/>Trains rendering only"]
    B -->|"Frozen tokenizer"| F["Global-Augmented Generative Modeling<br/>Sample z_global then z_1:N"]
    F --> E
    E --> G["Generated image"]
```

### Key Designs

**1. Multi-Layer Normalized Feature Target: balancing fine visual detail with high-level semantics**

The authors first define pretrained visual features strictly as representations learned via feature-space self-supervision (SigLIP, SigLIP2, DINOv2, DINOv3), explicitly excluding pixel-reconstructive encoders such as MAE—controlled ablations confirm that MAE-based tokenizers generate poorly under every supervision regime. Using only the final encoder layer as the reconstruction target preserves high-level semantics but loses fine visual detail, whereas using only the first layer lacks global structure needed for generation.

Following insights from RAEv2, FeaTok constructs the patch feature target by selecting four evenly spaced layers $\mathcal{K}$ from the frozen encoder $\hat{E}$, normalizing each layer's patch features independently with LayerNorm, and averaging them:

$$y_{1:N}(x) = \frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \operatorname{LN}_{k}\!\left(\hat{E}^{(k)}(x)_{1:N}\right)$$

The global target $y_{\mathrm{global}}$ uses the frozen encoder's final-layer global representation (the CLS token for DINOv2/DINOv3 or the global pooling token for SigLIP/SigLIP2). Across all four encoders, this four-layer average consistently outperforms single first-layer or last-layer targets in downstream generation.

**2. Feature-Loss Tokenization: preventing pixel losses from distorting the discrete token space**

Hybrid tokenizers (such as BAR, VFMTok2, and Gigatok) add semantic regularization on top of pixel reconstruction, but allowing pixel gradients to update the encoder and quantizer still weakens spatial dependence between adjacent discrete tokens and degrades generative learnability.

FeaTok retains the autoencoder structure of BAR with Finite Scalar Quantization (FSQ)—16 bits per token ($2^{16}=65{,}536$ vocabulary) at 256×256 and 10 bits ($1{,}024$ vocabulary) at 512×512—and uses a straight-through estimator so gradients from the feature decoder $D_{\mathrm{feat}}$ flow into the input projector and encoder. The feature objective $\mathcal{L}_{\mathrm{feat}}$ sums $\ell_1$, $\ell_2$, and cosine distances over both patch and global predictions, accompanied by an $\ell_2$ semantic-preservation regularizer $\mathcal{L}_{\mathrm{reg}}$ between the last-layer features of $E$ and $\hat{E}$. The pixel decoder $D_{\mathrm{pix}}$ and its dedicated output projector receive detached patch tokens $\mathrm{sg}(z_{1:N})$ and are trained jointly with standard pixel, perceptual (LPIPS + ConvNeXt), Gram, adversarial, and decoder feature-alignment losses. Decoupling via stop-gradient keeps rendering quality high without letting pixel objectives perturb the learned discrete representation.

**3. Global-Augmented Generative Modeling: discretizing image-level context before patch prediction**

Pixel-supervised discrete tokenizers typically discard the encoder's global feature because pixel reconstruction over spatial patches supplies no direct supervision for a global code. Because FeaTok reconstructs pretrained features, it naturally adds a dedicated quantizer $Q_{\mathrm{global}}$ for the global feature and passes both $z_{\mathrm{global}}$ and $z_{1:N}$ into $D_{\mathrm{feat}}$ for direct supervision (while $D_{\mathrm{pix}}$ still consumes only $z_{1:N}$ for fair comparison).

During generation, the autoregressive model prepends the discrete global token to the patch sequence and factorizes the joint distribution conditioned on class label or text prompt $c$ as:

$$p_{\phi}(z_{\mathrm{global}}, z_{1:N} \mid c) = p_{\phi}(z_{\mathrm{global}} \mid c) \prod_{i=1}^{N} p_{\phi}(z_{i} \mid z_{\mathrm{global}}, z_{<i}, c)$$

Built on BAR's autoregressive backbone and lightweight masked bit modeling head, the generator progressively unmasks bits within each token instead of computing a massive categorical softmax. During training, 10% of samples undergo condition dropout (60% dropping both class and global tokens, 20% class only, 20% global only), enabling independent global-token sampling and flexible classifier-free guidance (CFG) at inference time.

### Loss & Training
The tokenizer and pixel decoder are trained jointly under:

$$\mathcal{L}_{\mathrm{FeaTok}} = \mathbb{E}_{x}\!\left[\mathcal{L}_{\mathrm{feat}}\!\left(D_{\mathrm{feat}}(z), y\right) + \lambda_{\mathrm{reg}}\mathcal{L}_{\mathrm{reg}}(h, \hat{h}) + \lambda_{\mathrm{pix}}\mathcal{L}_{\mathrm{pix}}\!\left(D_{\mathrm{pix}}(\mathrm{sg}(z_{1:N})), x\right)\right]$$

where $z=(z_{\mathrm{global}}, z_{1:N})$. The first two terms update the encoder, quantizers, and $D_{\mathrm{feat}}$ (unit weights on $\ell_1$, $\ell_2$, and cosine in $\mathcal{L}_{\mathrm{feat}}$; $\lambda_{\mathrm{reg}}=0.5$ for DINOv2 and $0.25$ for the other encoders), while the pixel term ($\lambda_{\mathrm{pix}}=1.0$, with a frozen DINO ViT-S/8 discriminator enabled from epoch 20) updates only $D_{\mathrm{pix}}$ and its output projector. Tokenizers train on ImageNet-1k for 40 epochs (200K steps, batch size 256, AdamW with $10^{-4}\to 10^{-5}$ cosine decay, $0.1\times$ encoder learning rate, EMA decay 0.999).

With the tokenizer frozen, the generator is trained with BAR's masked-bit cross-entropy loss combining global and patch terms via $\lambda_{\mathrm{global}}$ and $\lambda_{\mathrm{patch}}=1-\lambda_{\mathrm{global}}$ (visible-bit weight $\eta=0.1$). At 256×256, BAR-B (0.4B) and BAR-L (1.1B) train for 400 epochs (batch size 2048) with random-to-raster order annealing; at 512×512, BAR-L trains for 200 epochs on 1,024 10-bit patch tokens. For text-to-image (T2I) generation, the ImageNet-trained FeaTok-SigLIP2 tokenizer is reused directly with Qwen3-0.6B text embeddings, pretrained for 75K updates (batch size 2048) on BLIP-3o datasets and fine-tuned for only 500 updates on BLIP-3o-60K.

## Key Experimental Results

### Main Results
The paper evaluates generation primarily with **gFDr6** (mean normalized Fréchet distance across Inception-v3, ConvNeXt V2, DINOv2, MAE, SigLIP2, and CLIP), which correlates better with human judgment than Inception-only gFID. On ImageNet-1k 256×256, FeaTok sets a new state of the art among discrete models and beats RAEv2 without guidance at 38× lower sampling cost:

| Model (ImageNet 256×256) | Category | Size | Unguided TFLOPs | Unguided gFDr6 ↓ | Guided gFDr6 ↓ |
|---|---|---|---|---|---|
| VAR-d30 | Pixel-based discrete | 2.0B | 2.29 | 12.14 | 6.75 |
| LlamaGen-3B | Pixel-based discrete | 3.1B | 4.18 | 13.70 | 5.97 |
| VFMTok2-XXL | Mixed discrete | 1.4B | 1.09 | 4.38 | 4.37 |
| BAR-L | Mixed discrete | 1.1B | 1.14 | 4.57 | 4.11 |
| RAE-XL | Feature continuous | 839M | 15.59 | 4.32 | 3.26 |
| RAEv2-XL (100 steps) | Feature continuous | 875M | 47.72 | 3.95 | **2.17** |
| RAEv2-XL (6 steps, matched cost) | Feature continuous | 875M | 3.07 | 8.49 | 3.43 |
| **FeaTok-B-DINOv3** | Feature discrete | 0.4B | **0.71** | 3.58 | 3.39 |
| **FeaTok-L-SigLIP2** | Feature discrete | 1.1B | 1.27 | 3.45 | 3.27 |
| **FeaTok-L-DINOv2** | Feature discrete | 1.1B | 1.27 | 3.47 | 3.20 |
| **FeaTok-L-DINOv3** | Feature discrete | 1.1B | 1.27 | **3.13** | 3.08 |

Gains widen at **512×512** resolution and transfer cleanly to **text-to-image (T2I)** generation:

| Benchmark & Model | Metric 1 | Metric 2 | Metric 3 | Note |
|---|---|---|---|---|
| ImageNet 512: BAR-L | Unguided gFDr6: 3.82 | Guided gFDr6: 2.94 | — | Mixed discrete baseline |
| ImageNet 512: RAE-XL | Unguided gFDr6: 3.03 | Guided gFDr6: 2.13 | — | Continuous feature baseline |
| **ImageNet 512: FeaTok-L-DINOv3** | Unguided gFDr6: **2.17** | Guided gFDr6: **1.80** | — | -43% / -39% vs BAR-L |
| T2I fine-tuned: RAEv2 (~3K steps) | GenEval: 0.827 | GenAI: 0.680 | DPG: 82.3 | Continuous baseline |
| T2I fine-tuned: BAR (~3K steps) | GenEval: 0.817 | GenAI: 0.688 | DPG: 81.7 | Mixed discrete baseline |
| **T2I fine-tuned: FeaTok (500 steps)** | GenEval: **0.837** | GenAI: **0.698** | DPG: **83.4** | Reuses ImageNet tokenizer |

### Ablation Study
Controlled ablations on ImageNet 256×256 with a fixed BAR-B generator and unguided sampling (temperature 2.0, bit allocation `[4,4,4,4]`, 50K samples; cells report `rFID / gFID`, lower is better):

| Tokenizer Target | Generator Type | SigLIP | SigLIP2 | DINOv2 | DINOv3 |
|---|---|---|---|---|---|
| pixel | patch-only | 1.40 / 1.88 | 1.16 / 1.68 | 0.85 / 1.76 | 0.72 / 2.92 |
| pixel + feature | patch-only | 1.26 / 1.74 | 1.08 / 1.74 | 0.83 / 1.72 | 0.73 / 1.98 |
| feature (4-layer avg) | patch-only | 1.01 / 1.70 | 0.92 / 1.80 | 0.93 / 1.63 | 0.99 / 1.48 |
| pixel + feature | global-augmented | 1.26 / 1.77 | 1.08 / 1.65 | 0.83 / 1.60 | 0.73 / 1.67 |
| first layer | global-augmented | 0.93 / 2.50 | 1.03 / 1.85 | 1.26 / 1.69 | 1.03 / 1.42 |
| last layer | global-augmented | 1.56 / 1.81 | 1.57 / 1.75 | 1.65 / 1.65 | 1.26 / 1.43 |
| **feature (FeaTok)** | **global-augmented** | **1.01 / 1.61** | **0.92 / 1.62** | **0.93 / 1.51** | **0.99 / 1.39** |

### Key Findings
- **Removing pixel gradients improves both generation and spatial structure**: Feature-only supervision outperforms pixel and mixed losses under patch-only generation for SigLIP, DINOv2, and DINOv3 (dropping DINOv3 unguided gFID from 2.92 to 1.48) while increasing adjacent-patch bit-level mutual information. SigLIP2—whose pretraining includes a captioning text decoder—initially trails slightly in patch-only mode but overtakes the pixel baseline once global augmentation is added.
- **Explicit trade-off between pixel fidelity and perceptual generation**: Feature supervision lowers paired PSNR and SSIM across all four encoders (e.g., DINOv3 PSNR drops from 20.61 to 17.45), yet improves distribution-level rFDr6 on 3 of 4 encoders and yields superior gFDr6 and human-preference reward scores (PickScore, HPSv2, HPSv3).
- **Spatial dependence tracks generation better than linear separability**: Appendix diagnostics show that linear-probe accuracy on discrete tokens does not consistently predict gFID (decreasing on SigLIP and DINOv2 even as gFID improves), whereas spatial dependence between neighboring patch tokens aligns closely with generative performance.
- **Strong wall-clock throughput**: On a single NVIDIA L40S (bf16), FeaTok-L reaches 15.35 img/s unguided and 7.75 img/s guided—8.1× and 4.2× faster than 100-step RAEv2 (1.89 / 1.85 img/s)—and outperforms both 6-step RAEv2 and one-step flow models (Drift, iMF, pMF) at matched FLOPs.

## Highlights & Insights
- **Decoupling representation and rendering with a single stop-gradient**: Isolating the pixel decoder cleanly resolves the conflict between low-level pixel fidelity and generative learnability, proving that pixel reconstruction gradients are unnecessary for top-tier discrete image tokenizers.
- **Empirical insight into what makes discrete tokens learnable**: By pairing adjacent-patch bit mutual information with linear probes, the paper shows that generative learnability is driven more by local spatial statistical structure than by linear semantic separability or paired PSNR.
- **Higher human-preference rewards without reward training**: Without any RLHF or preference optimization, FeaTok achieves the highest PickScore, HPSv2, and HPSv3 scores among all discrete and continuous baselines and sits closest to real ImageNet training images.
- **Directly transferable to unified multimodal and video models**: Because the recipe is quantizer-agnostic and decouples rendering from token learning, multi-layer feature targets plus discrete global tokens can extend naturally to video tokenization and unified vision-language models.

## Limitations & Future Work
- **Lower paired pixel-level fidelity**: Dropping pixel gradients reduces PSNR and SSIM, which may limit applications requiring exact pixel-level preservation such as fine-grained image editing, inpainting, or lossless-like compression.
- **Guided ceiling still trails high-compute continuous diffusion**: When sampling compute is unconstrained at 256×256, guided FeaTok-L-DINOv3 (gFDr6 3.08) still trails 100-step RAEv2-XL (2.17), and CFG yields much smaller gains for FeaTok (3.13 → 3.08) than for continuous diffusion models.
- **Dependence on feature-predictive encoders and per-encoder tuning**: The approach fails on pixel-reconstructive encoders like MAE, and requires encoder-specific tuning of $\lambda_{\mathrm{global}}$ (from $1/257$ to $0.5$) as well as dual-branch sampling hyperparameters; adaptive layer weighting and joint multimodal understanding-generation benchmarks are promising next steps.

## Related Work & Insights
- **vs BAR / VFMTok2 / Gigatok**: These methods combine pixel reconstruction with feature alignment or semantic regularization; FeaTok keeps BAR's exact quantizer and generator backbone yet substantially outperforms them across 256×256, 512×512, and T2I simply by removing pixel gradients from the tokens and adding a global token.
- **vs RAE / RAEv2**: Both leverage feature-predictive SSL representations for generation, but RAE/RAEv2 run multi-step continuous diffusion at high inference cost; FeaTok brings the same representation principle to discrete autoregressive generation, advancing the quality–compute Pareto frontier.
- **vs Wang et al. (2024) / TA-Tok**: Earlier feature-reconstructing discrete tokenizers either used single-layer targets or relied on pixel-trained VQ/latent decoders for rendering; FeaTok unifies four-layer normalized targets, a quantized global token, and a jointly trained gradient-detached pixel decoder into a single end-to-end framework.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean, sharp insight—decoupling pixel rendering via stop-gradient and adding a quantized global token pushes feature-only discrete tokenization to SOTA.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 SSL encoders + MAE negative control, 256/512 resolutions, T2I, human-preference rewards, throughput, and token-structure diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, rigorous definitions (Def. 1, gFDr6 analysis), and well-documented implementation details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, low-cost discrete tokenization paradigm for high-quality image generation and unified multimodal modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Language-Guided Image Tokenization for Generation](../../CVPR2025/image_generation/language-guided_image_tokenization_for_generation.md)
- [\[CVPR 2026\] MacTok: Robust Continuous Tokenization for Image Generation](../../CVPR2026/image_generation/mactok_robust_continuous_tokenization_for_image_generation.md)
- [\[ICLR 2026\] GarmentGPT: Compositional Garment Pattern Generation via Discrete Latent Tokenization](../../ICLR2026/image_generation/garmentgpt_compositional_garment_pattern_generation_via_discrete_latent_tokeniza.md)
- [\[ICLR 2027\] Getting Space Right: Agentic Rewards for Image Generation](getting_space_right_agentic_rewards_for_image_generation.md)
- [\[ICLR 2026\] Condition Errors Refinement in Autoregressive Image Generation with Diffusion Loss](../../ICLR2026/image_generation/condition_errors_refinement_in_autoregressive_image_generation_with_diffusion_lo.md)

</div>

<!-- RELATED:END -->
