---
title: >-
  [Paper Note] Improving Flexible Image Tokenizers for Autoregressive Image Generation
description: >-
  [NeurIPS 2026][Image Generation][Flexible Image Tokenizer] ReTok addresses the generation bottleneck of naive nested dropout in flexible 1D image tokenizers through redundant token padding and hierarchical semantic regularization.
tags:
  - Image Generation
  - Image Generation
  - Flexible Image Tokenizer
  - Autoregressive Image Generation
  - Nested Dropout
date: 2026-10-28
content_hash: 04692366e15cf81d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/improving_flexible_image_tokenizers_for_autoregressive_image_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/improving_flexible_image_tokenizers_for_autoregressive_image_generation/) for clean math rendering, diagrams, and cross-venue search.

# Improving Flexible Image Tokenizers for Autoregressive Image Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2601.01535](https://arxiv.org/abs/2601.01535)  
**OpenReview**: [https://openreview.net/forum?id=neJJASNqpr](https://openreview.net/forum?id=neJJASNqpr)  
**Code**: [https://github.com/zfu006/ReTok](https://github.com/zfu006/ReTok)  
**Area**: Image Generation  
**Keywords**: image generation, autoregressive models, visual tokenizer, nested dropout, semantic regularization  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/improving_flexible_image_tokenizers_for_autoregressive_image_generation/](https://en.papernotes.org/NeurIPS2026/image_generation/improving_flexible_image_tokenizers_for_autoregressive_image_generation/)  

## TL;DR
To eliminate the downstream autoregressive generation bottleneck caused by information over-concentration in early tokens under naive nested dropout, ReTok introduces redundant token padding and hierarchical semantic regularization to activate tail tokens and deliver high-fidelity progressive generation.

## Background & Motivation
Autoregressive (AR) models have emerged as a dominant paradigm in discrete image generation owing to their favorable scalability and natural compatibility with unified multimodal architectures. Typically, AR image generators depend on a discrete visual tokenizer to compress pixel-space inputs into a compact 1D or 2D discrete latent space, where image distributions are subsequently modeled via next-token prediction. However, standard tokenizers encode images into fixed-grid structures, which fail to accommodate the heterogeneous visual complexity of natural scenes and constrain downstream inference flexibility.

To break free from fixed-grid constraints, recent works explore flexible tokenizers capable of representing images with 1D variable-length token sequences. These models are predominantly trained with nested dropout, where trailing tokens are randomly dropped and the decoder reconstructs the image from the remaining prefix tokens. However, this naive truncation strategy produces a severe structural tension: to minimize reconstruction error across arbitrary truncated sequence lengths, the tokenizer inevitably compresses the overwhelming majority of visual information into the earliest few tokens. Consequently, tail tokens are severely under-utilized. When downstream autoregressive models are trained on such tokenizers, they suffer from a noticeable generation bottleneck—generating longer token sequences fails to improve sample quality and can even worsen generation FID (gFID), performing significantly worse than fixed-length tokenizers under the same token budget.

This paper tackles this issue by fundamentally rethinking token activation frequencies and semantic requirements across sequence positions. Since naive truncation leaves the original trailing tokens perpetually near the drop boundary, the training sequence should be conceptually shifted so that the entire target sequence falls into the "frequently activated" early-to-mid range, while explicitly assigning coarse-to-fine responsibilities across sequence depths. **Core idea: by appending redundant padding tokens during training to systematically activate tail tokens, combined with hierarchical semantic regularization that decays from head to tail alongside decoder fine-tuning, ReTok constructs a high-utility 1D flexible tokenizer that achieves monotonic generative quality improvements as the token sequence extends.**

## Method

### Overall Architecture
The overall architecture of ReTok adopts a hybrid 1D discrete tokenizer pipeline based on GigaTok, encompassing image feature extraction, variable-length discrete latent modeling, and multi-stage image decoding.

An input image $\mathbf{X} \in \mathbb{R}^{256 \times 256 \times 3}$ is first processed by a lightweight convolutional encoder with a $16\times$ downsampling stride to produce compact 2D patch embeddings $\mathbf{P} \in \mathbb{R}^{\frac{H}{16} \times \frac{W}{16} \times D}$ ($L=256$). A Vision Transformer (ViT) Q-Former encoder then alternates self-attention among learnable 1D query tokens and cross-attention taking $\mathbf{P}$ as Keys/Values, compressing image features into 1D query representations. The continuous query vectors are subsequently mapped to discrete codebook indices by a vector quantizer (VQ). During decoding, the truncated prefix token sequence is projected via an MLP, concatenated with learnable 2D mask tokens, and processed sequentially through a ViT decoder and a lightweight CNN decoder to reconstruct the original image.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image X (256x256x3)"] --> B["CNN Encoder (16x Downsampling)<br/>Extract Patch Embeddings P"]
    B --> C["Redundant Token Padding & Encoding<br/>Concatenate Base Queries Q and Pad Queries Q_pad"]
    C --> D["Vector Quantization & Nested Dropout<br/>Retain Truncated Prefix of k Tokens"]
    D --> E["Hierarchical Semantic Regularization<br/>Align with DINOv2 Features (Decaying Weight)"]
    E --> F["ViT & CNN Hybrid Decoder<br/>Combine with Mask Tokens for Reconstruction"]
    F --> G["Decoder Fine-tuning<br/>Freeze Encoder & Codebook, Relax Semantic Constraint"]
    G --> H["High-Fidelity Reconstruction & AR Output"]
```

### Key Designs

**1. Redundant Token Padding: eliminating early information concentration by activating tail tokens**

Naive nested dropout samples a retained length $k \le N$ over a base sequence of length $N$, which leaves trailing tokens truncated and discarded in most training iterations. As a result, the tokenizer concentrates nearly all visual semantics into the initial tokens. To enforce high activation across the entire target length $N$, ReTok appends $M$ learnable padding queries $\mathbf{Q}_{pad} \in \mathbb{R}^{M \times D}$ to the tail of the base query sequence $\mathbf{Q} \in \mathbb{R}^{N \times D}$, yielding an extended sequence:

$$[\mathbf{Z}; \mathbf{Z}_{pad}] = \mathcal{Q}\left(\mathcal{E}\left([\mathbf{P}; \mathbf{Q}; \mathbf{Q}_{pad}]\right)\right) = [\mathbf{z}_1, \dots, \mathbf{z}_N, \mathbf{z}_{N+1}, \dots, \mathbf{z}_{N+M}]$$

During training, nested dropout is executed over the full concatenated sequence of length $N+M$, where the retained length satisfies $k \le N+M$. Under this expanded horizon, the original trailing tokens (e.g., tokens near index 256) are shifted into the "early portion" of the training sequence, drastically increasing their participation frequency in image reconstruction. Because the model must learn to reconstruct using any prefix subset, all original $N$ tokens are compelled to encode substantive visual content. For downstream autoregressive generation and inference, the auxiliary padding tokens $\mathbf{Z}_{pad}$ are discarded, leaving only the balanced, fully activated $N$ tokens.

**2. Hierarchical Semantic Regularization: balancing global semantic alignment with fine-grained detail reconstruction**

While highly compressed 1D tokenizers naturally learn strong high-level semantic representations, enforcing a uniform foundation model alignment constraint across the entire sequence hinders tail tokens from capturing low-level pixel textures. To resolve this trade-off, ReTok incorporates a length-dependent semantic regularization loss:

$$\mathcal{L}_{total} = \mathcal{L}_{rec} + \lambda(k) \mathcal{L}_{reg}, \quad \text{where} \quad \mathcal{L}_{reg} = -\cos\left(\text{MLP}(f_l^{dec}), f^{DINO}\right)$$

Here, $f_l^{dec}$ denotes intermediate features from the $l$-th layer of the ViT decoder, and $f^{DINO}$ represents frozen features extracted by a pre-trained DINOv2-B encoder from the same image. Crucially, the regularization weight $\lambda(k)$ is formulated as a linearly decaying function of sequence length $k$: it begins with a strong semantic constraint at short sequences ($\lambda=2.0$ for ReTok-S-S and $2.5$ for ReTok-S-B at $k=32$) to force early tokens to capture global object shape and category semantics, and decreases to a baseline weight of $0.5$ as $k$ approaches 256. This progressive relaxation frees tail tokens from semantic over-regularization, allowing them to specialize in reconstructing fine textures and high-frequency structural details.

**3. Decoder Fine-tuning: relaxing early semantic over-constraints for short-sequence fidelity**

Although hierarchical semantic regularization substantially bolsters semantic discrimination, the stringent semantic constraint at small $k$ can slightly compromise low-level pixel fidelity when decoding solely from short sequences (e.g., 32 or 64 tokens). To address this, ReTok introduces a second-stage decoder fine-tuning protocol after the primary joint training phase. The well-trained CNN encoder, Q-Former encoder, and discrete codebook are frozen to preserve the learned discrete representation space, while only the decoder parameters are updated. During fine-tuning, the semantic regularization weight is clamped to a small constant ($\lambda(k)=0.5$) across all sequence lengths. This allows the decoder to better map compact prefix representations to realistic pixels, notably improving reconstruction fidelity at short token lengths.

### Loss & Training
The primary training objective couples the standard VQGAN reconstruction loss $\mathcal{L}_{rec}$ (comprising pixel $\ell_1$ loss, LPIPS perceptual loss, PatchGAN adversarial loss, and VQ commitment loss) with the dynamic semantic regularization loss $\lambda(k)\mathcal{L}_{reg}$. Optimization uses AdamW ($\beta_1=0.9, \beta_2=0.95$) with a cosine decay learning rate schedule from $1\times 10^{-4}$ down to $1\times 10^{-5}$. ReTok-S-S (136M) and ReTok-S-B (232M) are trained for 200 and 250 epochs, respectively, followed by 50 epochs of decoder fine-tuning. Downstream autoregressive models adopt LlamaGen (covering B, L, and XL scales) trained for 300 epochs. Inference employs a step Classifier-Free Guidance (CFG) schedule: CFG is disabled (CFG=1.0) for the initial 18% of generated tokens to encourage semantic diversity, and enabled for remaining tokens using the model's searched optimal scale.

## Key Experimental Results

### Main Results
On class-conditional ImageNet $256 \times 256$ image generation, ReTok is benchmarked against leading continuous/discrete, fixed/flexible tokenizers:

| Modeling Paradigm | Tokenizer Type | Tokenizer (Param.) | rFID $\downarrow$ | Generator (Param.) | # Tokens | gFID $\downarrow$ | gIS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ |
|---|---|---|---|---|---|---|---|---|---|
| Discrete Fixed | 1D Fixed Grid | TiTok-S (72M) | 1.71 | MaskGIT-UViT-L (287M) | 128 | 1.87 | 281.8 | – | – |
| Discrete Fixed | 1D Fixed Grid | GigaTok-S-S (136M) | 1.01 | LlamaGen-L (343M) | 256 | 2.86 | 261.2 | 0.81 | 0.57 |
| Discrete Fixed | 1D Fixed Grid | GigaTok-S-B (232M) | 0.89 | LlamaGen-L (343M) | 256 | 2.71 | 246.3 | 0.81 | 0.58 |
| Flexible Length | 1D Flexible (Nested) | FlexTok (~2.5B) | 1.08 | LlamaGen (1.33B) | 256 | ~2.50 | – | – | – |
| Flexible Length | 1D Flexible (Nested) | One-D-Piece (641M) | 1.08 | LlamaGen-L (318M) | 256 | 3.86 | 231.7 | 0.81 | 0.51 |
| Flexible Length | 1D Flexible (Hierarchical) | DetailFlow-32 (270M) | 0.80 | LlamaGen-L (326M) | 256 | 2.75 | 250.8 | 0.81 | 0.58 |
| Flexible Length | 1D Flexible (Frequency) | SpectralAR (–) | 4.03 | SpectralAR-d20 (600M) | 64 | 2.49 | 305.4 | – | – |
| Flexible Length | 1D Flexible (Ours) | **ReTok-S-S (136M)** | 1.09 | LlamaGen-L (343M) | 256 | 2.92 | 243.5 | 0.81 | 0.57 |
| Flexible Length | 1D Flexible (Ours) | **ReTok-S-B (232M)** | 1.01 | LlamaGen-L (343M) | 256 | **2.66** | 231.7 | 0.82 | 0.57 |
| Flexible Length | 1D Flexible (Ours) | **ReTok-S-B (232M)** | 1.01 | LlamaGen-XL (775M) | 256 | **2.27** | 245.9 | 0.82 | 0.60 |

### Ablation Study
Ablation studies conducted on the ReTok-S-S tokenizer evaluate the impact of padding token count, semantic regularization schedules, and nested dropout step sizes:

| Experiment / Component | Setting / Variable | Evaluated Tokens | rFID $\downarrow$ | LPIPS $\downarrow$ | gFID $\downarrow$ | Core Finding & Mechanism |
|---|---|---|---|---|---|---|
| Padding Tokens ($M$) | Pad 64 tokens | 256 | 1.21 | 0.238 | 4.74 | Insufficient padding fails to eliminate tail under-activation |
| Padding Tokens ($M$) | **Pad 224 tokens (Default)** | 256 | **1.18** | **0.234** | **4.68** | Achieves balanced sampling frequency across all 256 tokens |
| Padding Tokens ($M$) | Pad 384 tokens | 256 | 1.34 | 0.245 | 5.03 | Excessive padding overly dilutes capacity allocated to base tokens |
| Semantic Regularization $\lambda(k)$ | Fixed Low ($\lambda=0.5$) | 32 / 256 | 9.92 / 1.15 | 0.411 / 0.232 | 16.40 / 4.92 | Lack of early semantic guidance severely degrades short sequences |
| Semantic Regularization $\lambda(k)$ | Fixed High ($\lambda=2.0$) | 256 | 1.24 | 0.241 | 4.72 | Persistent semantic over-constraint hurts high-frequency texture reconstruction |
| Semantic Regularization $\lambda(k)$ | **Hierarchical ($\lambda: 2.0 \to 0.5$)** | 32 / 256 | **9.02** / **1.18** | **0.415** / **0.234** | **14.79** / **4.68** | Successfully assigns global layout to head and local details to tail |
| Nested Dropout Step Size | Step 16 | 32 / 256 | 9.56 / 1.22 | 0.422 / 0.234 | 15.79 / 4.71 | Finer sampling intervals hinder early-stage semantic convergence |
| Nested Dropout Step Size | **Step 32 (Default)** | 32 / 256 | **9.02** / **1.18** | **0.415** / **0.234** | **14.79** / **4.68** | Optimal balance between multi-length representation quality and efficiency |

### Key Findings
- **Tail token activation is decisive for unlocking longer sequences**: Perturbation analysis measuring normalized $L_1$ reconstruction shifts reveals that tokenizers with naive nested dropout exhibit non-negligible contributions only across the first 32 tokens, whereas trailing tokens flatline near zero. Padding 224 redundant tokens distributes reconstructive contribution evenly across all 256 tokens, matching the profile of fixed-length models and reversing gFID degradation.
- **Progressive token generation matches image complexity**: Qualitative progressive decoding demonstrates that simple object scenes achieve clean, artifact-free syntheses with only 32 to 64 tokens, whereas complex scenes with intricate backgrounds and rich textures progressively sharpen up to 256 tokens, verifying the adaptive computational utility of flexible tokenization.

## Highlights & Insights
- **Probabilistic horizon shifting via redundant padding**: Rather than inventing intricate architectural modifications, ReTok simply appends dummy queries during training so that the entire target sequence falls into the frequently retained prefix, elegantly solving the tail starvation dilemma while keeping inference untouched.
- **Granularity-matched hierarchical regularization decay**: Adapting foundation model alignment strength according to sequence position resolves the fundamental tension between high-level semantic representation and low-level pixel reconstruction in discrete autoencoding.
- **Step-CFG schedule in autoregressive decoding**: Disabling CFG for the initial 18% of tokens allows diverse semantic composition, while turning on CFG for later tokens sharpens structural and textural accuracy, stabilizing long-sequence autoregressive generation.

## Limitations & Future Work
- **Image resolution capped at $256 \times 256$**: Current evaluations focus on fixed square resolution; extending the flexible tokenization mechanism to arbitrary aspect ratios and higher resolutions ($512 \times 512+$) remains to be investigated.
- **Exploration in temporal video tokenization**: Video domains feature immense frame-to-frame temporal redundancy; expanding ReTok's variable-length modeling principles into 3D spatiotemporal video tokenizers represents an impactful future avenue.

## Related Work & Insights
- **vs GigaTok**: GigaTok is a leading fixed-length 1D tokenizer; ReTok adopts its Q-Former backbone and DINOv2 alignment concept, but pioneers redundant padding and dynamic decay to match and exceed fixed-grid generation quality under flexible token lengths.
- **vs FlexTok & One-D-Piece**: Prior flexible tokenizers apply naive nested dropout directly on target lengths, concentrating information into early tokens and plateauing or degrading as length grows; ReTok achieves monotonic generation improvements across extended sequences.
- **vs DetailFlow**: DetailFlow alters image resolution across token stages, forcing early tokens to generate low-resolution, blurry outputs; ReTok preserves full $256 \times 256$ resolution decoding across all sequence truncation lengths.

## Rating
- Novelty: ⭐⭐⭐⭐ [Redundant query padding and length-dependent semantic decay offer an elegant, practical cure for nested dropout degradation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Rigorous benchmarking, progressive multi-length evaluations, token perturbation heatmaps, and systematic ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, compelling empirical motivation, and structured methodological presentation]
- Value: ⭐⭐⭐⭐⭐ [Closes the performance gap between flexible and fixed-length discrete image tokenizers with wide practical relevance]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] On the Robustness of Watermarking for Autoregressive Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/on_the_robustness_of_watermarking_for_autoregressive_image_generation/)
- [\[CVPR 2026\] VibeToken: Scaling 1D Image Tokenizers and Autoregressive Models for Dynamic Resolution Generations](../../CVPR2026/image_generation/vibetoken_scaling_1d_image_tokenizers_and_autoregressive_models_for_dynamic_reso.md)
- [\[ICLR 2026\] Autoregressive Image Generation with Randomized Parallel Decoding](../../ICLR2026/image_generation/autoregressive_image_generation_with_randomized_parallel_decoding.md)
- [\[ICLR 2026\] From Prediction to Perfection: Introducing Refinement to Autoregressive Image Generation](../../ICLR2026/image_generation/from_prediction_to_perfection_introducing_refinement_to_autoregressive_image_gen.md)
- [\[ICLR 2026\] NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale](../../ICLR2026/image_generation/nextstep-1_toward_autoregressive_image_generation_with_continuous_tokens_at_scal.md)

</div>

<!-- RELATED:END -->
