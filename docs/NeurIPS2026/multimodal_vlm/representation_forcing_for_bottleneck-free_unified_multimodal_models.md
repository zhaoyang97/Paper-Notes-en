---
title: >-
  [Paper Note] Representation Forcing for Bottleneck-Free Unified Multimodal Models
description: >-
  [NeurIPS 2026][Multimodal VLM][unified multimodal models] To eliminate the structural bottleneck and quality upper bound imposed by frozen VAEs in unified multimodal models, this paper proposes Representation Forcing (RF), which trains the decoder to autoregressively predict understanding-derived discrete representation tokens as in-context scaffolding before pixel-space flow matching, matching state-of-the-art VAE-based generation while boosting visual understanding.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "unified multimodal models"
  - "pixel-space diffusion"
  - "representation forcing"
  - "structural bottleneck"
  - "online vector quantization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/representation_forcing_for_bottleneck-free_unified_multimodal_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/representation_forcing_for_bottleneck-free_unified_multimodal_models/) for clean math rendering, diagrams, and cross-venue search.

# Representation Forcing for Bottleneck-Free Unified Multimodal Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.31604](https://arxiv.org/abs/2605.31604)  
**OpenReview**: [https://openreview.net/forum?id=QlWRlAlLYa](https://openreview.net/forum?id=QlWRlAlLYa)  
**Code**: [https://github.com/yuqingwang1029/RepresentationForcing](https://yuqingwang1029.github.io/RepresentationForcing)  
**Area**: Multimodal VLM  
**Keywords**: unified multimodal models, pixel-space diffusion, representation forcing, structural bottleneck, online vector quantization  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/representation_forcing_for_bottleneck-free_unified_multimodal_models/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/representation_forcing_for_bottleneck-free_unified_multimodal_models/)  

## TL;DR
To eliminate the structural bottleneck and quality upper bound imposed by frozen VAEs in unified multimodal models, this paper proposes Representation Forcing (RF), which trains the decoder to autoregressively predict understanding-derived discrete representation tokens as in-context scaffolding before pixel-space flow matching, matching state-of-the-art VAE-based generation while boosting visual understanding.

## Background & Motivation
Unified multimodal models (UMMs) aim to integrate visual comprehension and image generation into a unified model architecture, representing a fundamental pursuit toward general-purpose multimodal intelligence. Prevailing unified systems build upon a shared Transformer backbone, using next-token autoregression for text generation and diffusion processes for visual generation. However, despite this architectural convergence, the generation pathway in existing models remains heavily dependent on a separately pretrained, frozen Variational Autoencoder (VAE). Images must first be compressed into low-dimensional latent vectors before diffusion is applied, with high-resolution pixels recovered via a fixed decoder. This reliance imposes a severe structural bottleneck: the VAE latent space is optimized solely for visual reconstruction rather than the holistic goals of the unified model, and its lossy compression establishes an insurmountable upper bound on synthesis fidelity that further scaling of the UMM cannot resolve.

Directly discarding the VAE in favor of raw pixel-space diffusion has emerged as a promising alternative in standalone generation models on bounded datasets like ImageNet. Yet, when applied directly within UMMs that handle heterogeneous image distributions and complex textual conditioning, naive pixel-space diffusion suffers from a drastic collapse in visual quality. The root cause of this failure is factor entanglement: the model is forced to simultaneously learn global semantic structure and intricate low-level textures from raw pixel patches without intermediate structural guidance.

Overcoming this dependency requires an intermediate representation capable of grounding high-level visual structure end-to-end. Crucially, UMMs already possess such representations internally: their understanding pathway is explicitly optimized to extract semantic structure, object identity, and spatial layout from images. In understanding tasks, these representations are directly computed by the vision encoder from input images; in generation tasks, where no image is present, the model must synthesize them from text alone. **Core idea: train the decoder via Representation Forcing to autoregressively predict online-quantized visual representation tokens derived from its own understanding encoder as intermediate targets, keeping them in context to guide pixel-space flow-matching diffusion within the shared backbone, thereby eliminating external VAE bottlenecks.**

## Method

### Overall Architecture
Representation Forcing operates within a unified Mixture-of-Transformers (MoT) backbone where all modalities share multi-head self-attention layers while being routed to modality-specific feed-forward network (FFN) experts. In visual understanding, input images are encoded into continuous representations by an understanding encoder and concatenated with text tokens. In visual generation, the decoder processes a unified sequence comprising text tokens, representation tokens, and pixel patches. The model first autoregressively generates discrete visual representation tokens from text alone. These predicted tokens remain in the sequence as in-context structural guidance, allowing noisy pixel patches to attend bidirectionally to one another and causally to all preceding representation tokens via shared self-attention, generating raw pixels directly via flow matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Text Prompt"] --> B["Autoregressive Prediction of Representation Tokens<br/>Unified causal sequence modeling"]
    B --> C["Shared Self-Attention In-Context Conditioning<br/>Maintains high-level structural scaffold"]
    C --> D["Bidirectional Pixel-Space Flow Matching<br/>Direct denoising of raw image patches"]
    E["High-Fidelity Synthesized Image<br/>Free of VAE structural bottleneck"]
    D --> E
```

### Key Designs

**1. Online Vector Quantization of Understanding Features: End-to-End Discretization Without External Spaces**
To allow the decoder to predict visual representations under the same autoregressive next-token prediction objective as text, and to facilitate sampling at inference time, continuous visual features must be discretized into discrete tokens. Unlike prior works that rely on frozen external tokenizers (such as CLIP or DINOv2), the understanding encoder (DINOv3) is jointly optimized with the backbone. To prevent codebook collapse caused by representation drift during continuous training, features are drawn from an exponential moving average (EMA) copy of the encoder. Given a codebook of $K=16{,}384$ prototype embeddings, cosine similarities between patch features and all prototypes across the batch are computed. To prevent codebook collapse, a Sinkhorn-Knopp normalization softly enforces equiprobable prototype assignment across the batch, assigning each feature to its highest-scoring balanced prototype. Prototypes are updated online via EMA. This design removes any external generative tokenizer and naturally filters high-frequency noise, retaining only macro-structural geometry to effectively factorize structure planning from texture rendering.

**2. Representation Forcing Autoregression and In-Context Pixel Denoising: Unified Dual-Branch Attention**
The sequence is structured as `[text tokens, representation tokens, pixel patches]`. Text tokens and representation tokens strictly follow standard causal attention, enabling representation tokens to be predicted autoregressively. At inference, the visual encoder is entirely bypassed; the decoder generates the spatial grid of representation tokens from the text prompt alone (using $2\times 2$ spatial pooling, yielding $N$ representation tokens for every $4N$ pixel patches). During pixel rendering, noisy pixel patches attend bidirectionally to each other to capture full spatial context, while attending causally to all preceding text and predicted representation tokens. High-level semantics flow into the pixel denoising flow-matching trajectory through standard self-attention without specialized cross-attention or injection layers, establishing seamless, native conditioning within a single Transformer.

**3. Modality-Specific MoT Routing and Flow-Matching Pixel Synthesis: Stable High-Dimensional Rendering**
Directly synthesizing high-dimensional pixel patches introduces significant optimization difficulty and inter-task interference. To mitigate this, the MoT architecture allocates tokens to three dedicated expert pools: multimodal understanding, representation token prediction, and pixel generation. At the generation stage, rather than performing diffusion in latent space, the model executes continuous flow matching directly on raw pixel patches under an $x$-prediction velocity formulation. Given clean image patches $\mathbf{x}$ and Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, the noisy state at time $t \in [0, 1]$ is:
$$\mathbf{z}_t = t \mathbf{x} + (1 - t) \boldsymbol{\epsilon}$$
The decoder predicts the clean target $\mathbf{x}_\theta$, and the velocity loss minimizes the discrepancy between ground-truth velocity $\mathbf{v} = \mathbf{x} - \boldsymbol{\epsilon}$ and predicted velocity $\mathbf{v}_\theta = (\mathbf{x}_\theta - \mathbf{z}_t) / (1 - t)$.

### Loss & Training
The overall architecture is trained end-to-end using a joint composite objective:
$$\mathcal{L} = \mathcal{L}_{\text{LM}} + \mathcal{L}_{\text{FM}} + \mathcal{L}_{\text{Rep}}$$
where $\mathcal{L}_{\text{LM}}$ is the language modeling cross-entropy loss, $\mathcal{L}_{\text{Rep}}$ is the cross-entropy loss for autoregressive representation token prediction supervised by the online quantized EMA targets, and $\mathcal{L}_{\text{FM}} = \mathbb{E} \|\mathbf{v}_\theta - \mathbf{v}\|^2$ is the flow-matching mean squared error loss on velocity. To enable classifier-free guidance (CFG) at inference, text conditions and representation token sequences are dropped independently with a probability of 0.1 during training. Optimization proceeds across three stages: (1) Alignment stage: training the MLP connector with backbone and encoder frozen; (2) Joint pretraining: unfreezing all parameters across text and multimodal pairs up to 256 resolution; (3) Continued training: scaling dynamic image resolutions up to 1024.

## Key Experimental Results

### Main Results
On standard text-to-image synthesis benchmarks GenEval and DPG-Bench, the proposed pixel-space model with Representation Forcing (RF-Pixel, initialized from Qwen3-A3B with 3B active parameters and a DINOv3 ViT-H+/16 encoder) is benchmarked against generation-only models and unified multimodal models.

| Model Category | Model | GenEval Overall↑ | DPG-Bench Overall↑ |
|----------------|-------|------------------|-------------------|
| Generation-Only | SDXL | 0.55 | 74.65 |
| Generation-Only | DALL-E 3 | 0.67 | 83.50 |
| Generation-Only | FLUX.1-dev† | 0.82 | 84.00 |
| Unified Model | Chameleon | 0.39 | – |
| Unified Model | Transfusion | 0.63 | – |
| Unified Model | Emu3† | 0.66 | 81.60 |
| Unified Model | Show-o2 | 0.76 | 86.14 |
| Unified Model | Janus-Pro-7B | 0.80 | 84.19 |
| Unified Model | BAGEL | 0.82 | 85.07 |
| Unified Model | BLIP3-o | 0.84 | 81.60 |
| **Ours** | **RF-Pixel (Ours)** | **0.84** | **84.15** |
| **Ours** | **RF-Pixel (Ours)†** | **0.88** | – |

(Note: † denotes the use of an LLM prompt rewriter)

For multimodal understanding, performance was benchmarked across 8 evaluation suites comparing VAE-based and pixel-space generation pathways with and without RF (starting from the identical stage-1 VLM baseline):

| Config | MMMU | HalluBench | MME* | BLINK | RealWorldQA | AI2D | DocVQA | ChartQA |
|--------|------|------------|------|-------|-------------|------|--------|---------|
| VLM-only | 56.2 | 65.0 | 79.7 | 56.2 | 65.8 | 90.3 | 89.3 | 86.0 |
| VAE Baseline | 51.0 | 55.7 | 71.3 | 52.2 | 65.2 | 90.7 | 90.0 | 78.8 |
| VAE + RF | 49.6 (-1.4) | 61.3 (+5.6) | 79.3 (+8.0) | 52.9 (+0.7) | 66.6 (+1.4) | 87.8 (-2.9) | 88.3 (-1.7) | 80.5 (+1.7) |
| Pixel Baseline | 49.9 | 63.7 | 76.6 | 49.4 | 63.1 | 85.8 | 90.0 | 81.7 |
| **Pixel + RF** | **54.2 (+4.3)** | **64.8 (+1.1)** | **80.2 (+3.6)** | **53.0 (+3.6)** | **65.8 (+2.7)** | **90.3 (+4.5)** | **88.0 (-2.0)** | **81.3 (-0.4)** |

### Ablation Study
Controlled ablation experiments evaluated on pixel-space generation at 256 resolution:

| Ablation Dimension | Config | GenEval Score↑ | Note |
|--------------------|--------|----------------|------|
| **Generation Pathway** | Pixel (w/o RF) | 0.25 | Naive pixel diffusion collapses structurally |
| | VAE (w/o RF) | 0.52 | Baseline VAE latent diffusion |
| | VAE + RF | 0.77 | RF also boosts VAE generation (+0.25) |
| | **Pixel + RF (Ours)** | **0.76** | **RF drives a massive +0.51 gain, matching VAE** |
| **Guidance Strategy** | w/o Guidance | 0.25 | Unconditioned baseline |
| | REPA (Feature alignment loss) | 0.43 | Side alignment lacks explicit conditioning at test time |
| | **RF (Autoregressive in-context)** | **0.76** | **Explicit sequential tokens outperform implicit loss (+0.33)** |
| **Representation Type** | Continuous (Regression) | 0.26 | Continuous autoregression accumulates severe errors |
| | **Discrete (Quantized Tokens)** | **0.76** | **Quantization isolates structural factors robustly** |
| **Codebook Size** | $K = 16{,}384$ | 0.76 | Default configuration balancing granularity and compute |
| | $K = 32{,}768$ | 0.77 | Doubling size yields marginal gain with higher overhead |

### Key Findings
- Unconditioned pixel diffusion performs poorly in UMMs (GenEval score of 0.25), proving that learning semantics and raw pixel rendering jointly from scratch is intractable; incorporating RF elevates the score to 0.76, closing the gap with VAE baselines.
- Autoregressive in-context conditioning (RF 0.76) substantially outperforms auxiliary diffusion feature alignment (REPA 0.43), indicating that explicit tokens inside shared self-attention provide superior structural control in high-dimensional pixel generation.
- Continuous vector regression completely fails (0.26), confirming that vector quantization is essential both to curb sequential error accumulation and to discard high-frequency textural details in favor of pure macro-structural layout.
- In multimodal understanding, Pixel+RF outperforms VAE+RF on 6 of 8 benchmarks, demonstrating that removing external VAE latents allows understanding and generation to share a single, native representation space more harmoniously.

## Highlights & Insights
- **Turning Perception Outputs into Generation Targets**: Rather than treating visual understanding representations as unidirectional read-only outputs, RF innovatively treats them as intermediate autoregressive generation targets, creating a closed-loop representation space.
- **Hybrid Synergy of Discrete Tokens and Continuous Flow**: High-level semantic layout is handled via discrete autoregression with causal attention, while low-level textures are synthesized via continuous flow matching in pixel space, leveraging the distinct strengths of both paradigms.
- **A Foundational Step Toward Bottleneck-Free Architecture**: The approach eliminates the persistent reliance on fixed external VAEs, resolving reconstruction artifacts and providing a truly end-to-end framework for native multimodal modeling.

## Limitations & Future Work
- **Reliance on Language Pretraining**: The model is initialized from a pretrained language backbone (Qwen3-A3B); investigating the emergent properties of fully from-scratch multimodal pretraining under the RF framework remains open.
- **Static Modalities Only**: The method has currently been demonstrated on static image synthesis and comprehension, without evaluation on temporal video generation or long-video reasoning.
- **Slight Regressions on Fine-Grained Document Tasks**: Performance drops marginally on DocVQA and ChartQA, suggesting that high-level abstract representation tokens may slightly smooth out micro-textual OCR sensitivity.

## Related Work & Insights
- **vs BAGEL / Show-o / Janus-Pro**: These models integrate understanding and generation within a single backbone but retain a pretrained VAE / VQ-VAE latent space; RF removes the external VAE entirely and matches generation quality in raw pixel space while improving understanding.
- **vs REPA / Latent Forcing**: REPA uses auxiliary feature similarity losses with frozen encoders, and Latent Forcing diffuses frozen DINOv2 latents; RF trains the understanding encoder jointly and predicts discrete representation tokens as explicit in-context conditions.
- **vs SenseNova-U1 / Tuna-2**: Concurrent works discard visual encoders for pure pixel generation; RF preserves a jointly trained understanding encoder and leverages its representations to scaffold generation, providing stronger structural coherence.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant paradigm that bridges perception and generation by using understanding features as generation scaffolding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-modality benchmarks spanning generation and understanding, with well-isolated ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear motivation, rigorous methodology, and crisp architectural flow.
- Value: ⭐⭐⭐⭐⭐ A pivotal milestone for end-to-end, bottleneck-free pixel-space unified multimodal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] DIVA: Harnessing the Representation Divergence in Unified Multimodal Models for Mutual Reinforcement](../../ICML2026/multimodal_vlm/diva_harnessing_the_representation_divergence_in_unified_multimodal_models_for_m.md)
- [\[NeurIPS 2026\] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision](steering_visual_generation_in_unified_multimodal_models_with_understanding_super.md)
- [\[NeurIPS 2026\] SynIB: Informational Bottleneck for Maximizing Synergy in Multimodal Learning](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/synib_informational_bottleneck_for_maximizing_synergy_in_multimodal_learning/)
- [\[CVPR 2026\] Unified Multimodal Models as Auto-Encoders](../../CVPR2026/multimodal_vlm/unified_multimodal_models_as_auto-encoders.md)
- [\[CVPR 2026\] TUNA: Taming Unified Visual Representations for Native Unified Multimodal Models](../../CVPR2026/multimodal_vlm/tuna_taming_unified_visual_representations_for_native_unified_multimodal_models.md)

</div>

<!-- RELATED:END -->
