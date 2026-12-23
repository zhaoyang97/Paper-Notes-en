---
title: >-
  [Paper Note] BitDance: Scaling Autoregressive Generative Models with Binary Tokens
description: >-
  [NeurIPS 2026][Image Generation][Autoregressive Image Generation] BitDance introduces a scalable autoregressive (AR) image generation framework built on high-entropy binary visual tokens (with a vocabulary size up to $2^{256}$), combining a continuous-space Binary Diffusion Head with Next-Patch Diffusion parallel prediction to achieve a state-of-the-art 1.24 FID among AR models on ImageNet 256×256 and over 30× inference speedup in 1024×1024 text-to-image generation.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Autoregressive Image Generation"
  - "Binary Visual Tokenizer"
  - "Binary Diffusion Head"
  - "Next-Patch Diffusion"
  - "Text-to-Image Generation"
date: 2026-10-28
content_hash: 40be631615c8b28a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/bitdance_scaling_autoregressive_generative_models_with_binary_tokens/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/bitdance_scaling_autoregressive_generative_models_with_binary_tokens/) for clean math rendering, diagrams, and cross-venue search.

# BitDance: Scaling Autoregressive Generative Models with Binary Tokens

**Conference**: NeurIPS 2026  
**arXiv**: [2602.14041](https://arxiv.org/abs/2602.14041)  
**Code**: [https://github.com/shallowdream204/BitDance](https://github.com/shallowdream204/BitDance)  
**Area**: Image Generation  
**Keywords**: Autoregressive Image Generation, Binary Visual Tokenizer, Binary Diffusion Head, Next-Patch Diffusion, Text-to-Image Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/bitdance_scaling_autoregressive_generative_models_with_binary_tokens/](https://en.papernotes.org/NeurIPS2026/image_generation/bitdance_scaling_autoregressive_generative_models_with_binary_tokens/)  

## TL;DR
BitDance introduces a scalable autoregressive (AR) image generation framework built on high-entropy binary visual tokens (with a vocabulary size up to $2^{256}$), combining a continuous-space Binary Diffusion Head with Next-Patch Diffusion parallel prediction to achieve a state-of-the-art 1.24 FID among AR models on ImageNet 256×256 and over 30× inference speedup in 1024×1024 text-to-image generation.

## Background & Motivation
Large language models (LLMs) have demonstrated remarkable scalability and generalization through next-token prediction, motivating the extension of autoregressive (AR) modeling to visual synthesis. However, adapting the AR paradigm to vision has long faced a fundamental representation dilemma: traditional discrete AR models (such as LlamaGen, VAR, and Emu3) rely on Vector Quantization (VQ) to map images into codebook indices, but difficulties in scaling discrete vocabularies lead to lossy quantization and degraded high-frequency reconstruction; conversely, continuous AR models (such as MAR, NextStep-1, and xAR) leverage continuous VAEs for high-fidelity reconstruction, yet their unconstrained latent spaces lack structural regularization, resulting in severe error accumulation and representation drift over long sequences. Meanwhile, sequential token-by-token decoding imposes a prohibitive latency bottleneck when generating high-resolution images.

At the core of this dilemma lies a dual tension: the conflict between "high representation entropy" and "tractable sampling spaces" in discrete visual tokenizers, and the mismatch between "independent token sampling assumptions" and "strong local spatial correlations" in parallel AR decoding. On the one hand, scaling $d$-channel binary latents via Lookup-Free Quantization (LFQ) to a vocabulary size of $2^{256}$ allows discrete tokenizers to match or surpass continuous VAEs in reconstruction fidelity, but a standard softmax classification head requires an intractable $h \times 2^d$ parameter footprint (reaching trillions of parameters at $d=32$), while bit-wise independent binary classification (as in Infinity) ignores inter-channel correlations and severely degrades sampling quality. On the other hand, existing parallel AR methods (such as PAR and RandAR) still sample each simultaneously predicted token independently via factorized classification heads, violating the joint distribution of spatially adjacent tokens.

To break free from the assumption that discrete tokens must be sampled via categorical classification heads, this paper approaches binary representations from a geometric perspective: since $d$-dimensional binary tokens naturally form the finite set of vertices $\{-1, 1\}^d$ of a hypercube in continuous space, their joint distribution can be modeled directly in continuous space via diffusion flow matching and projected back onto the binary hypercube vertices at the end of sampling using the sign function. **Core Idea: scale discrete visual representations to a $2^{256}$ binary vocabulary via group-wise LFQ, model all binary channels jointly through a Rectified Flow-based Binary Diffusion Head in continuous space, and extend this formulation to a block-causal Next-Patch Diffusion paradigm for accurate multi-token parallel autoregressive generation.**

## Method

### Overall Architecture
BitDance is a scalable autoregressive generation framework supporting both class-conditional synthesis and large-scale multimodal text-to-image generation. During encoding and training, an input image is first mapped by a large-vocabulary binary visual tokenizer into compact binary latents, which are flattened into a 1D sequence following a patch-wise raster scan order of spatial patch size $p \times p$; for text-to-image synthesis, text tokens, an image start token `[boi]`, and explicit resolution tokens `[res_i]` and `[res_j]` for variable aspect ratios are prepended to the visual sequence. Next, the autoregressive Transformer backbone processes the multimodal sequence under a block-wise causal attention mask to output the conditioning hidden states for all $p^2$ positions within the next target patch simultaneously. Finally, a lightweight DiT-based Binary Diffusion Head performs joint continuous-space denoising and hard `sign` binarization over the $p^2$ binary tokens of dimension $d$, enabling high-speed, high-fidelity next-patch parallel autoregressive decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image & Text Prompt<br/>with Resolution Tokens [res_i, res_j]"] --> B["Large-Vocabulary Binary Visual Tokenizer<br/>Group-wise LFQ Encoding to {-1,1}^d"]
    B --> C["Next-Patch Diffusion Parallel Prediction<br/>Patch Raster Order & Block Causal Mask"]
    C --> D["Binary Diffusion Head<br/>Lightweight DiT Flow Matching & sign Projection"]
    D --> E["Decoded High-Resolution Image<br/>with Optional 16→64 Token Step Distillation"]
```

### Key Designs

**1. Large-Vocabulary Binary Visual Tokenizer: Scaling Discrete Token Entropy up to $2^{256}$ via Group-wise LFQ**

To overcome codebook collapse and inferior reconstruction fidelity in traditional VQ tokenizers when scaling vocabulary sizes, BitDance adopts Lookup-Free Quantization (LFQ) to construct a high-entropy binary latent space. Given an encoded $d$-dimensional feature vector $x \in \mathbb{R}^d$, the tokenizer uses an implicit, learning-free binary codebook $\mathcal{C}_{\text{LFQ}} = \{-1, 1\}^d$ and quantizes each channel independently via $x_q = \text{sign}(x)$. To prevent codebook collapse and maximize information capacity, an entropy regularization loss is applied during training:

$$\mathcal{L}_{\text{entropy}} = \mathbb{E}[H(q(x))] - H[\mathbb{E}(q(x))]$$

In standard LFQ, however, evaluating the categorical distribution $q(x)$ requires computing similarities against all $2^d$ codebook states, causing memory consumption to explode exponentially with $d$ and limiting prior models like MAGVIT-v2 to $2^{18}$. BitDance resolves this bottleneck by adopting a group-wise LFQ strategy that partitions the $d$ binary channels into $g$ disjoint groups for independent entropy calculation, balancing optimization accuracy with memory efficiency. This design enables BitDance to scale discrete visual vocabularies up to $2^{32}$ (at 16× downsampling) and $2^{256}$ (at 32× downsampling) for the first time, achieving superior reconstruction PSNR and SSIM compared to continuous tokenizers such as SD-VAE and DC-AE even at higher compression ratios, while preserving the discrete structure needed to suppress long-sequence error accumulation.

**2. Binary Diffusion Head: Embedding Binary Tokens as Hypercube Vertices for Joint Continuous Flow-Matching Sampling**

When a binary token spans $2^d$ states (such as $2^{32}$ or $2^{256}$), a conventional index-based softmax classifier incurs an intractable parameter cost of $h \times 2^d$, whereas factorizing the head into $d$ independent binary classifiers ($\prod_{i=1}^d p(b_i)$) discards complex inter-bit correlations and severely degrades generation fidelity. To resolve sampling in massive discrete spaces, BitDance introduces the Binary Diffusion Head, which treats each ground-truth binary token not as a discrete index, but as a $d$-dimensional vertex vector $x \in \{-1, 1\}^d$ on a hypercube in continuous space $\mathbb{R}^d$. Conditioned on the hidden state $z \in \mathbb{R}^h$ produced by the AR Transformer, the head models $p(x|z)$ using Rectified Flow with an $x$-prediction velocity-matching objective:

$$\mathcal{L}(z, x) = \mathbb{E}_{t, x, \epsilon} \left\| v_\theta(x_t, t, z) - v_t \right\|^2, \quad v_\theta(x_t, t, z) = \frac{f_\theta(x_t, t, z) - x_t}{1 - t}$$

where $x_t = t x + (1 - t)\epsilon$ is the noisy token interpolated with Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, $v_t = x - \epsilon$ is the target velocity, and $f_\theta$ directly predicts the clean binary latent. At inference time, sampling starts from $x_0 \sim \mathcal{N}(0, I)$, integrates the velocity field via an Euler solver over $N$ steps (requiring only 10–20 steps), and applies a hard binarization constraint $x_1 = \text{sign}(x_1)$ at the final step. Geometrically, unlike unconstrained continuous VAE latents, binary tokens form a finite set of hypercube vertices with uniform magnitude and discrete orientations; this strong structural prior simplifies the optimization landscape for the diffusion head and projects continuous predictions back onto exact binary vertices at every AR step, eliminating cumulative representation drift.

**3. Next-Patch Diffusion Parallel Prediction: Combining Block-wise Causal Masks with Joint Multi-Token Denoising**

To eliminate the sequential latency bottleneck of token-by-token decoding and resolve the training-inference mismatch in prior parallel AR models—where multiple tokens in a step are sampled independently without joint constraints—BitDance proposes Next-Patch Diffusion. Exploiting strong local spatial correlations in images, the visual sequence of length $N$ is partitioned into $M$ disjoint patches of size $p \times p$, $X_m \in \{-1, 1\}^{p^2 \times d}$, ordered along a patch-wise raster scan trajectory. Inside the AR Transformer, a block-wise causal attention mask allows the $p^2$ tokens within the same patch to attend to one another bidirectionally while enforcing strict causal dependencies across different patches; to predict all $p^2$ tokens of the first visual patch simultaneously, $p^2 - 1$ learnable prefix tokens are inserted before the visual sequence. The $p^2$ hidden states $Z \in \mathbb{R}^{p^2 \times h}$ emitted by the AR backbone at each step are then fed jointly into a lightweight DiT-based Binary Diffusion Head, extending the velocity-matching objective to model the joint distribution of the entire patch:

$$\mathcal{L}_{\text{parallel}} = \mathbb{E}_{t, X, \epsilon} \left\| v_\theta(X_t, t, Z) - v_t \right\|^2$$

Because the lightweight DiT allows full self-attention interaction across all $p^2$ noisy binary tokens throughout the denoising trajectory, BitDance explicitly captures intra-patch spatial coherence during parallel sampling, scaling seamlessly from 4 tokens ($p=2$) and 16 tokens ($p=4$) to 64 tokens ($p=8$) per decoding step.

### Loss & Training
For class-conditional generation on ImageNet, BitDance is trained solely with the parallel binary diffusion loss $\mathcal{L}_{\text{parallel}}$ for 800 epochs. For text-to-image synthesis, the 14B BitDance model initializes its AR backbone from pretrained Qwen3-14B (serving as both text encoder and image generator), using the 16× downsampling $2^{32}$-vocabulary binary tokenizer with $p=4$ (16 tokens predicted in parallel per step), combining 1D RoPE with 2D sinusoidal positional embeddings, and inserting resolution tokens `[res_i]` and `[res_j]` to support variable resolutions and aspect ratios. The total training objective combines the visual binary diffusion loss and the text cross-entropy loss with a relative weighting of $1 : 0.01$, applying a 0.1 text token dropout probability to enable Classifier-Free Guidance (CFG). The training recipe comprises four stages: Pre-training (PT, 100K steps, 256M samples, using a mixed-resolution ratio of 256px:512px:1024px = 2:7:1 for training stability), Continued Training (CT, 40K steps, 99.2M samples, increasing 1024px proportion to 0:1:1), Supervised Fine-Tuning (SFT, 40K steps, 92.8M samples combining open-source data, high-quality synthetic images from models like Seedream and Z-Image-Turbo, and image-to-text data), and an optional Distillation stage (Distill, 20K steps, 30.7M pure 1024px samples) that transitions the SFT model from 16-token ($p=4$) to 64-token ($p=8$) parallel prediction per step.

## Key Experimental Results

### Main Results
**Table 1: Class-Conditional Generation and Parallel Inference Comparison on ImageNet 256×256 (Compiled from Tables 2 & 3)**

| Model | Type / Tokenizer | #Params | Steps | Throughput (img/s)↑ | FID↓ | IS↑ | Precision↑ | Recall↑ |
|-------|------------------|---------|-------|---------------------|------|-----|------------|---------|
| LlamaGen-XXL | Discrete AR (VQ) | 1.4B | 256 | - | 2.34 | 253.9 | 0.80 | 0.59 |
| VAR-d30 | Discrete Next-Scale AR (VQ) | 2.0B | 10 | - | 1.92 | 323.1 | 0.82 | 0.59 |
| RAR-XXL | Discrete Random-Order AR (VQ) | 1.5B | 256 | - | 1.48 | 326.0 | 0.80 | 0.63 |
| MAR-H | Continuous Masked AR (VAE) | 943M | 256 | - | 1.55 | 303.7 | 0.81 | 0.62 |
| SphereAR-H | Continuous Hyperspherical AR (VAE) | 943M | 256 | - | 1.34 | 300.0 | 0.80 | 0.64 |
| xAR-H | Continuous Next-X AR+Diff (VAE) | 1.1B | - | - | 1.24 | 301.6 | 0.83 | 0.64 |
| PAR-XXL | Discrete Parallel AR (VQ) | 1.4B | 147 | 5.17 | 2.35 | 263.2 | 0.80 | 0.62 |
| RandAR-XXL | Discrete Parallel AR (VQ) | 1.4B | 88 | 10.39 | 2.15 | 322.0 | 0.79 | 0.62 |
| **BitDance-B-1x (Ours)** | Binary Discrete AR (LFQ, $p=1$) | 242M | 256 | - | 1.68 | 297.1 | 0.80 | 0.62 |
| **BitDance-L-1x (Ours)** | Binary Discrete AR (LFQ, $p=1$) | 527M | 256 | - | 1.31 | 300.2 | 0.80 | 0.64 |
| **BitDance-H-1x (Ours)** | Binary Discrete AR (LFQ, $p=1$) | 1.0B | 256 | - | **1.24** | 304.4 | 0.81 | **0.64** |
| **BitDance-B-4x (Ours)** | Binary Parallel AR (LFQ, $p=2$) | **260M** | 64 | 24.18 | **1.69** | 291.2 | 0.79 | 0.63 |
| **BitDance-B-16x (Ours)** | Binary Parallel AR (LFQ, $p=4$) | **260M** | **16** | **90.26** | **1.91** | 283.8 | 0.78 | 0.62 |

**Table 2: Multi-Benchmark Text-to-Image Generation and 1024×1024 Inference Latency Comparison (Compiled from Tables 5–8, 10, 11)**

| Model | Architecture Type | #Params | DPG-Bench↑ | GenEval↑ | OneIG-EN↑ | OneIG-ZH↑ | Latency-1024 (s)↓ |
|-------|-------------------|---------|------------|----------|-----------|-----------|-------------------|
| GPT Image 1 | Proprietary | - | 85.15 | 0.84 | 0.533 | 0.474 | - |
| Seedream 3.0 | Proprietary | - | 88.27 | 0.84 | 0.530 | 0.528 | - |
| FLUX.1-Dev | Diffusion | 12B | 83.84 | 0.66 | 0.434 | - | - |
| BAGEL | Unified Diffusion | 7B | 85.07 | 0.88 | 0.361 | 0.370 | 23.1 |
| Qwen-Image | Diffusion | 20B | 88.32 | 0.87 | 0.539 | 0.548 | 20.3 |
| Emu3-Gen | Discrete AR | 8B | 80.60 | 0.54 | - | - | - |
| Janus-Pro | Discrete AR | 7B | 84.19 | 0.80 | 0.267 | 0.240 | - |
| NextStep-1 | Continuous AR | 14B | 85.28 | 0.73 | 0.418 | - | 402.0 |
| GLM-Image | Autoregressive | 16B | 84.78 | - | 0.528 | 0.511 | 53.2 |
| **BitDance-SFT (Ours, 16-tok)** | Binary AR | 14B | **88.28** | **0.86** | **0.532** | **0.512** | - |
| **BitDance-Distill (Ours, 64-tok)** | Binary AR | 14B | **88.30** | 0.85 | - | - | **12.4** |

### Ablation Study
**Table 3: Visual Tokenizer Reconstruction and ImageNet 256×256 Component Ablations (Compiled from Tables 1, 12, 13, 14)**

| Ablation Dimension | Config | Key Setting / Vocab Size | Recon. PSNR↑ / SSIM↑ | Gen. FID↓ | Gen. IS↑ | Note |
|--------------------|--------|--------------------------|----------------------|-----------|----------|------|
| **Tokenizer Recon (16×)** | SD-VAE (8× Cont.) | Compression ratio 24 | 23.54 / 0.68 | - | - | Standard continuous VAE baseline |
| **Tokenizer Recon (16×)** | BitDance-Tok (16×) | Vocab $2^{32}$, Comp. ratio 192 | **24.90 / 0.72** | - | - | Surpasses SD-VAE at 8× higher compression |
| **Tokenizer Recon (32×)** | DC-AE (32× Cont.) | Compression ratio 48 | 24.81 / 0.69 | - | - | High-compression continuous autoencoder |
| **Tokenizer Recon (32×)** | BitDance-Tok (32×) | Vocab $2^{256}$, Comp. ratio 96 | **25.29 / 0.74** | - | - | High-entropy binary tokens beat DC-AE |
| **Gen. Tokenizer** | MAR's VAE | Continuous tokens ($p=1$) | - | 3.16 | 289.9 | Unconstrained continuous latents accumulate error |
| **Gen. Tokenizer** | VA-VAE | Continuous tokens ($p=1$) | - | 4.84 | 273.7 | Severe drift in raster-order AR generation |
| **Gen. Tokenizer** | **BitDance-Tok** | Binary tokens ($p=1$) | - | **1.79** | **290.5** | Binary hypercube constraint stabilizes AR |
| **Sampling Head** | Token Cls Head | Index classifier ($h \times 2^d$) | - | OOM | OOM | Exponential parameter explosion causes OOM |
| **Sampling Head** | Bit-wise Cls Head | Independent bit classification | - | 8.37 | 174.5 | Ignoring inter-bit correlations hurts fidelity |
| **Sampling Head** | **Binary Diff Head** | Binary diffusion head ($p=1$) | - | **1.79** | **290.5** | Jointly models all bits via continuous flow |
| **Next-Patch Design** | Patch→Token Raster | Row raster scan + block mask ($p=4$) | - | 2.15 | 270.0 | Loses spatial locality within predicted groups |
| **Next-Patch Design** | Block-wise→Full | Patch scan + full causal mask ($p=4$) | - | 2.07 | 271.8 | Lacks bidirectional intra-patch token visibility |
| **Next-Patch Design** | **Next-Patch Diffusion** | Patch scan + block causal mask ($p=4$) | - | **1.98** | **276.7** | Full next-patch parallel diffusion design |

### Key Findings
- **Both the Binary Diffusion Head and high-entropy binary tokens are indispensable**: In the ImageNet 256×256 ablations (400 epochs, BitDance-B), replacing the Binary Diffusion Head with a bit-wise independent classification head degrades FID drastically from 1.79 to 8.37 (+6.58 worse), while a standard token classification head runs out of memory (OOM). Conversely, keeping the same AR architecture but replacing `BitDance-Tok` with continuous tokenizers (`MAR's VAE` or `VA-VAE`) degrades FID to 3.16 and 4.84, confirming that unconstrained continuous latents suffer from severe error accumulation under causal AR decoding whereas binary hypercube vertices with `sign` projection effectively halt drift.
- **Scaling token entropy requires commensurate Transformer capacity**: As shown in Figure 6 of the paper, expanding the binary vocabulary from $2^{32}$ to $2^{128}$ and $2^{256}$ makes convergence harder for small Transformers (242M), where larger vocabularies initially underperform; however, as the AR Transformer scales to 1.0B and 2.0B parameters, higher-entropy vocabularies unlock steeper scaling curves and achieve superior FID and Inception Scores.
- **Exceptional parallel inference efficiency and training data efficiency**: On ImageNet, the 260M-parameter `BitDance-B-16x` (16 tokens per step, 16 steps total) achieves 1.91 FID at 90.26 img/s, outperforming the 1.4B parallel AR SOTA `RandAR-XXL` (2.15 FID, 10.39 img/s) with 5.4× fewer parameters and an 8.7× speedup. For 1024×1024 text-to-image synthesis, BitDance is trained on fewer than 450M image-text pairs—orders of magnitude smaller than multi-billion-sample commercial datasets—yet achieves state-of-the-art AR scores on DPG-Bench (88.28) and GenEval (0.86). After distilling into 64-token parallel prediction, it maintains 88.30 on DPG-Bench while generating a 1024×1024 image in 12.4 seconds on a single H100 GPU, over 32× faster than `NextStep-1` (402s) and faster than leading diffusion models like `Qwen-Image` (20.3s).

## Highlights & Insights
- **Cross-paradigm synergy of "Discrete Representation + Continuous Diffusion Sampling + Hard Binary Projection"**: Prior visual AR works tightly coupled discrete tokens with cross-entropy classification heads and continuous tokens with diffusion heads. BitDance's core "aha" moment is decoupling representation discreteness from sampling discreteness: by viewing $d$-bit binary tokens as vertices $\{-1, 1\}^d$ of a continuous hypercube, it leverages Rectified Flow in continuous space to bypass the $2^{256}$ combinatorial explosion and capture inter-bit correlations, then applies a simple `sign(x)` projection at the end of ODE integration to snap predictions back onto exact discrete vertices—combining the expressiveness of continuous diffusion with the drift-resistance of discrete tokens.
- **Eliminating the joint-distribution mismatch in parallel AR decoding**: Previous parallel AR models predicted multiple hidden states in parallel but sampled each token independently through separate softmax heads, akin to assembling a puzzle where each piece is drawn blindfolded. By employing a lightweight DiT diffusion head to jointly denoise all $p^2$ binary tokens within a local patch, BitDance allows simultaneously generated tokens to attend to each other throughout the denoising steps, which also explains why it can be distilled from 16-token to 64-token parallel prediction in just 20K steps with virtually no quality drop.
- **Transferable design paradigm across modalities**: The hypercube binary diffusion head and next-patch joint denoising paradigm can be readily transferred to long-horizon autoregressive video generation (encoding 3D spatiotemporal tubelets into high-entropy binary tokens to prevent color and motion drift over long rollouts), unified multimodal foundation models, and high-dimensional discrete action or multi-stream neural audio generation.

## Limitations & Future Work
- **High convergence threshold for ultra-large vocabularies on small models**: As demonstrated in the scaling analysis, when the binary codebook expands to $2^{128}$ or $2^{256}$, compact AR backbones (e.g., 242M parameters) struggle to converge and require 1B+ parameter backbones to fully exploit the high-entropy representation, limiting direct deployment of $2^{256}$ vocabularies on lightweight edge AR models.
- **Text-to-image model uses the $2^{32}$ tokenizer rather than $2^{256}$ and trades off some sample diversity**: Although the 32× downsampling $2^{256}$ tokenizer achieves the best reconstruction PSNR (25.29 dB), the 14B text-to-image model uses the 16× downsampling tokenizer ($2^{32}$ vocabulary) to balance reconstruction quality and generative convergence speed; additionally, on OneIG-EN/ZH, BitDance's Diversity sub-score (0.177 / 0.159) is lower than several baselines, partly due to fine-tuning on synthetic images from teacher T2I models during SFT and step distillation.
- **Future directions**: Promising extensions include applying consistency distillation or adaptive step solvers to compress the Binary Diffusion Head's 10–20 Euler steps down to 1–2 steps, and scaling the 32× downsampling $2^{256}$ binary tokenizer to 2K/4K ultra-high-resolution synthesis and long-video autoregressive generation.

## Related Work & Insights
- **vs MAR / NextStep-1 (Continuous Tokens + Diffusion Head AR)**: Both MAR and NextStep-1 attach a diffusion head to an AR backbone, but they operate on unconstrained continuous VAE latents, suffering from cumulative drift in raster-scan long-sequence generation (MAR's VAE achieves only 3.16 FID in raster AR, and NextStep-1 takes 402s per 1024×1024 image); BitDance predicts hypercube-constrained binary tokens with hard `sign` projection, achieving 1.24 FID on ImageNet and 12.4s latency at 1024×1024 resolution.
- **vs Infinity (Bitwise Visual Autoregressive Modeling)**: Infinity also scales binary token vocabularies, but avoids exponential classifier parameters by assuming bit-wise independence during classification, sacrificing inter-channel correlations; BitDance models all bits and local patches jointly via a continuous Binary Diffusion Head, improving FID from 8.37 (bit-wise classifier) to 1.79 in controlled ablations.
- **vs PAR / RandAR (Parallel Visual Autoregressive Models)**: PAR and RandAR predict multiple tokens per step using grouping or random orders but sample each token independently with a classification head; BitDance introduces Next-Patch Diffusion with block-wise causal masks and a lightweight DiT head to capture the joint intra-patch distribution, beating the 1.4B `RandAR-XXL` with only 260M parameters and 8.7× higher throughput.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly bridges $2^{256}$ high-entropy binary discrete representations with continuous flow-matching diffusion heads and next-patch joint parallel denoising, resolving both exponential classifier scaling and continuous AR drift.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across tokenizer reconstruction, ImageNet class-conditional generation (single-token and parallel), 14B text-to-image synthesis across four major benchmarks, latency profiling, and controlled component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear problem formulation, intuitive visual comparisons of sampling heads (Figures 3 and 5), and tight alignment between mathematical motivation and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Provides a highly scalable, drift-resistant, and over 30× faster blueprint for next-generation visual autoregressive foundation models, complete with open-source code and weights.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Bernoulli Flow Models: Self-Consistent Generative Modeling for Binary Data](https://en.papernotes.org/NeurIPS2026/image_generation/bernoulli_flow_models_self-consistent_generative_modeling_for_binary_data/)
- [\[ICLR 2026\] NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale](../../ICLR2026/image_generation/nextstep-1_toward_autoregressive_image_generation_with_continuous_tokens_at_scal.md)
- [\[NeurIPS 2025\] EditInfinity: Image Editing with Binary-Quantized Generative Models](../../NeurIPS2025/image_generation/editinfinity_image_editing_with_binary-quantized_generative_models.md)
- [\[NeurIPS 2026\] On the Robustness of Watermarking for Autoregressive Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/on_the_robustness_of_watermarking_for_autoregressive_image_generation/)
- [\[ECCV 2026\] Revisiting Autoregressive Models for Generative Image Classification](https://en.papernotes.org/ECCV2026/image_generation/revisiting_autoregressive_models_for_generative_image_classification/)

</div>

<!-- RELATED:END -->
