---
title: >-
  [Paper Note] SteerVTE: Seamless Video Text Editing with Style and Glyph Control
description: >-
  [NeurIPS 2026][Image Generation][Video Text Editing] SteerVTE steers a frozen video DiT with a lightweight adapter decoupling native VLM style and dual-granularity glyph priors, achieving state-of-the-art text accuracy and temporal consistency.
tags:
  - Image Generation
  - Image Generation
  - Video Text Editing
  - Diffusion Transformer
  - Glyph Control
date: 2026-10-28
content_hash: dfba6f96906f6bf1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/steervte_seamless_video_text_editing_with_style_and_glyph_control/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/steervte_seamless_video_text_editing_with_style_and_glyph_control/) for clean math rendering, diagrams, and cross-venue search.

# SteerVTE: Seamless Video Text Editing with Style and Glyph Control

**Conference**: NeurIPS 2026  
**arXiv**: [2606.23254](https://arxiv.org/abs/2606.23254)  
**OpenReview**: [https://openreview.net/forum?id=vMuUnsiZxf](https://openreview.net/forum?id=vMuUnsiZxf)  
**Area**: Image Generation  
**Keywords**: Video Text Editing, Diffusion Transformers, Style Transfer, Dual-Granularity Glyph Control, Spatial-Focal Loss  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/steervte_seamless_video_text_editing_with_style_and_glyph_control/](https://en.papernotes.org/NeurIPS2026/image_generation/steervte_seamless_video_text_editing_with_style_and_glyph_control/)  

## TL;DR
SteerVTE steers a frozen pre-trained video diffusion transformer via a lightweight Text Context Adapter combining native-resolution VLM style encoding and dual-granularity glyph priors, optimized via a glyph-aware spatial-focal loss and a progressive three-stage curriculum to achieve seamless, temporally coherent video text editing.

## Background & Motivation
Visual text editing aims to modify text content within images and videos while preserving original stylistic attributes such as font, stroke thickness, texture, and background realism. While recent advances in diffusion transformers have catalyzed breakthroughs in image-level text editing, extending this capability to video footage remains substantially challenging. Video text editing constitutes an inherently localized task where textual content typically occupies only 8% to 15% of the frame area. It imposes stringent requirements for stroke-level accuracy within small bounding boxes while simultaneously demanding temporal stability across dynamic scenes and faithful adherence to complex visual styles.

Existing video editing paradigms exhibit severe trade-offs when applied to visual text. Independent frame-by-frame image editing destroys inter-frame temporal dependencies, leading to unbearable high-frequency flickering and font style drift. Propagating edited first frames through image-to-video (I2V) models improves temporal coherence, but the lack of conditioning on subsequent source frames causes catastrophic motion hallucinations and background distortions. Direct video-to-video (V2V) generation with foundation models fails because mainstream backbones are trained for macro-level scene synthesis rather than fine-grained character rendering; furthermore, generic controllable video editing frameworks lack specialized typographical priors, yielding severely blurred or illegible artifacts.

The core tension stems from the fact that retraining a video foundation model risks catastrophic collapse of its motion and scene priors, whereas standard latent diffusion objectives provide no explicit inductive bias toward sparse, character-level stroke topology. To break this impasse, SteerVTE preserves the frozen generative backbone and injects decoupled positional, stylistic, and structural glyph cues through a lightweight adapter alongside a dedicated dual-space loss. **Core idea: steer a frozen video DiT by injecting native-resolution VLM typographic style features and dual-granularity neutral glyph priors via a lightweight adapter, supervised by a glyph-aware spatial-focal loss that bridges latent focus with pixel-level OCR guidance.**

## Method

### Overall Architecture
SteerVTE builds upon a flow-matching-based latent video diffusion transformer (DiT) as its foundational backbone. Rather than updating the heavy generative weights, the entire video DiT backbone is kept frozen, while a lightweight Text Context Adapter is attached using parameter-efficient Low-Rank Adaptation (LoRA). The framework decomposes the text editing input into three dedicated signals: a spatiotemporal mask condition separating foreground and background, a fine-grained style representation extracted from the original text region using a native-resolution Vision-Language Model (VLM), and a dual-granularity glyph representation consisting of line-level layout and character-level stroke topology. In the training phase, a synergistic Glyph-Aware Spatial-focal (GLAS) Loss combines latent mask reweighting with pixel-space OCR feature matching and CTC recognition to supervise fine stroke generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Input: Source Video V_src + Mask M + Target Text T_tgt"] --> PosNode["Spatiotemporal Positional Conditioning<br/>VAE-encoded foreground/background and downsampled mask"]
    
    subgraph Adapter["Text Context Adapter"]
        direction TB
        StyleNode["Native-Resolution VLM Style Encoding<br/>Qwen2.5-VL extracts aspect-ratio-preserved typographic features"]
        GlyphNode["Dual-Granularity Glyph Control<br/>Line-level VAE layout prior + character-level OCR stroke prior"]
    end
    
    PosNode --> DiTBlock["Frozen Video Diffusion Transformer<br/>Equipped with LoRA modules"]
    StyleNode -->|Cross-Attention| DiTBlock
    GlyphNode -->|Concatenation & Cross-Attention| DiTBlock
    
    DiTBlock --> LossNode["GLAS Loss & 3-Stage Progressive Curriculum<br/>Latent focal reweighting + pixel-space OCR feature & CTC loss"]
    LossNode --> Out["Output: Style-Preserving, Temporally Coherent Edited Video"]
```

### Key Designs

**1. Mask-Guided Positional Conditioning and Native-Resolution VLM Style Encoding: Decoupling Geometry from Texture**
To prevent unwanted modifications to non-text background regions while precisely guiding the generation in editable trajectories, the source video is decomposed via a spatiotemporal binary mask into a foreground text component and a background context component. Both are encoded by the frozen VAE encoder and channel-wise concatenated with the down-sampled binary mask, forming the spatial-temporal base condition that strictly restricts inpainting to the designated text track. To transfer typographic style faithfully, conventional encoders (e.g., CLIP or DINO) warp images into fixed square resolutions, corrupting the elongated aspect ratios, stroke weights, and kerning of textual strings. SteerVTE leverages a native-resolution Vision-Language Model (Qwen2.5-VL) to directly process cropped text patches from a source frame at their native aspect ratios under a tailored text prompt directing the model to analyze font material, color, and outline effects. The resulting deep hidden states are projected via a style connector and injected into DiT attention layers via cross-attention, achieving high-fidelity style cloning independent of text content.

**2. Dual-Granularity Glyph Control: Disentangling Spatial Layout from Stroke Topology**
Rendering text within video latent spaces requires answering where characters reside, what structural strokes comprise each glyph, and how they should be stylized. Because VAE downsampling aggressively attenuates high-frequency stroke details, conditioning solely on a latent text image causes blurred or missing strokes. SteerVTE introduces a dual-granularity glyph conditioning module, rendered strictly in a single neutral sans-serif font to completely strip away stylistic bias:
- **Line-level layout prior**: The complete target text string is rendered as a clean horizontal line image, encoded into latent space by the VAE, and concatenated along the channel dimension with the positional condition. This establishes global spatial alignment and text bounding contours.
- **Character-level stroke prior**: Each character in the target text is rendered individually into a normalized $80 \times 80$ patch and fed into a pre-trained OCR backbone to extract canonical stroke topology features. These character features are concatenated and projected via a glyph connector into cross-attention layers. This explicit stroke guidance prevents character-level hallucinations, omitted strokes, and mirrored glyphs.

**3. Glyph-Aware Spatial-Focal Loss (GLAS Loss): Dual-Space Collaborative Supervision**
Standard flow matching computes an isotropic regression loss across all latent positions, where sparse text regions are overwhelmed by the dominant background gradients, while global latent distribution matching provides no direct topological constraints for character strokes. The proposed GLAS Loss establishes a dual-space optimization framework. In the latent space, a normalized spatial-focal weight map $W \in [0, 1]$ derived from the spatial mask reweights the velocity field regression:
$$\mathcal{L}_{\text{SF}} = \left\| \mathbf{W} \odot \left(v_\theta(\cdot) - (\mathbf{z}_1 - \mathbf{z}_0)\right) \right\|_2^2$$
In the pixel space, decoded video frames sampled at low-noise timesteps ($t < 0.3$) are processed by an off-the-shelf OCR network to supervise stroke-level perceptual matching and CTC character recognizability:
$$\mathcal{L}_{\text{OCR}} = \sum_{l=1}^L \frac{1}{H_l W_l C_l} \left\| \mathbf{F}_{\text{pred}}^{(l)} - \mathbf{F}_{\text{gt}}^{(l)} \right\|_2^2 + \mathrm{CTC}\left(\mathcal{O}_{\text{logits}}(\tilde{\mathbf{P}}_{\text{pred}}), y\right)$$
Combining both with empirical weights ($\gamma = 3.0, \lambda = 0.1$) yields the overall GLAS objective $\mathcal{L}_{\text{GLAS}} = \gamma \mathcal{L}_{\text{SF}} + \lambda \mathcal{L}_{\text{OCR}}$. Restricting OCR supervision to low-noise intervals ($t < 0.3$) ensures that the decoded latents are sufficiently clear, preventing blurry intermediate states from destabilizing gradients.

**4. Progressive Three-Stage Curriculum Learning: From Glyph Alignment to Temporal Dynamics**
Directly training a video text editor from scratch causes optimization failure due to the weak text rendering priors of pre-trained video foundation models. SteerVTE introduces a curriculum learning strategy paired with the SteerVTE-1M dataset (comprising 500k SynthTE-Easy image pairs, 300k RealTE in-the-wild image pairs, and 200k SynthTE-Hard video clips):
- **Stage 1 (Feature Alignment)**: All encoders and the DiT backbone remain frozen; only the linear style and glyph connectors are trained on SynthTE-Easy images using conditional flow matching to establish initial visual-glyph projections.
- **Stage 2 (In-the-Wild Image Fine-Tuning)**: LoRA modules (rank 64) in the adapter are unfrozen and jointly trained with the connectors on 300k RealTE real-world design images, enabling adaptation to complex artistic typography and varied color palettes.
- **Stage 3 (Temporal Video Fine-Tuning)**: Training extends to 49-frame video clips from SynthTE-Hard, introducing the full GLAS Loss alongside flow matching to enforce kinematic smoothness, eliminate flickering, and guarantee stroke stability under motion.

### Loss & Training
The overall training loss in the final video stage is the sum of conditional flow matching and the GLAS loss:
$$\mathcal{L} = \mathcal{L}_{\text{CFM}} + \mathcal{L}_{\text{GLAS}}$$
Training is conducted across 16 NVIDIA H100 GPUs using the AdamW optimizer with a base learning rate of $1 \times 10^{-5}$ and batch size 1. Stage 1 operates on $832 \times 480$ images for 40k steps; Stage 2 trains on $512 \times 512$ images for 20k steps; Stage 3 fine-tunes 49-frame clips at $832 \times 480$ for 23k steps. Inference requires only 20 flow-matching Euler steps, taking 108 seconds per 49-frame video on an H100 GPU.

## Key Experimental Results

### Main Results
Evaluation is performed on the newly established VTE-Bench benchmark, which includes VTE-Bench-Synth (100 synthetic videos with ground truth) and VTE-Bench-Real (100 real-world videos evaluated without ground truth). Text accuracy is evaluated via an independent PP-OCRv4 model, while visual fidelity is assessed via SSIM, PSNR, Style-Sim, FVD, and background preservation metrics ($\text{SSIM}_{\text{bg}}$, $\text{PSNR}_{\text{bg}}$).

**Table 1: Quantitative comparison on VTE-Bench-Synth**

| Method | Precision ↑ | Recall ↑ | F-Score ↑ | NED ↑ | Accuracy ↑ | Style-Sim ↑ | FVD ↓ | SSIM_bg ↑ | PSNR_bg ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX-Text (Frame-wise) | 0.5601 | 0.5303 | 0.5447 | 0.2790 | - | 0.4273 | 314.9 | 0.9589 | 36.14 |
| VACE (Video Inpainting) | 0.6168 | 0.6082 | 0.6124 | 0.1533 | - | 0.4827 | 14.80 | 0.9579 | 35.79 |
| VideoPainter | 0.1653 | 0.1111 | 0.1328 | 0.0367 | - | 0.2446 | 62.24 | 0.3070 | 8.031 |
| VIVA | 0.3446 | 0.2933 | 0.3168 | 0.1126 | - | 0.3570 | 30.88 | 0.9007 | 28.04 |
| UniVideo | 0.5480 | 0.5496 | 0.5487 | 0.1523 | - | 0.4476 | 15.54 | 0.6446 | 21.19 |
| Kiwi-Edit | 0.5417 | 0.4839 | 0.5111 | 0.1280 | - | 0.4268 | 18.81 | 0.7265 | 21.85 |
| Seedance 2.0 (Closed-source) | 0.9416 | 0.9144 | 0.9278 | 0.8628 | 0.3300 | 0.3442 | 54.71 | 0.7015 | 22.30 |
| **SteerVTE (Ours)** | **0.9908** | **0.9825** | **0.9866** | **0.9624** | **0.6100** | **0.5936** | **14.55** | **0.9606** | **37.09** |

**Table 2: Quantitative comparison on VTE-Bench-Real**

| Method | Precision ↑ | Recall ↑ | F-Score ↑ | NED ↑ | Accuracy ↑ | SSIM_bg ↑ | PSNR_bg ↑ | Quality Rate ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX-Text | 0.6221 | 0.6058 | 0.6138 | 0.3808 | - | 0.9609 | 33.40 | - |
| VACE | 0.4224 | 0.4185 | 0.4204 | 0.1082 | - | 0.9626 | 34.33 | - |
| VideoPainter | 0.0667 | 0.0385 | 0.0488 | 0.0113 | - | 0.3044 | 7.965 | - |
| VIVA | 0.4030 | 0.3704 | 0.3860 | 0.1680 | - | 0.8688 | 22.26 | - |
| UniVideo | 0.3783 | 0.3910 | 0.3845 | 0.1197 | - | 0.7399 | 20.66 | - |
| Kiwi-Edit | 0.3892 | 0.3651 | 0.3767 | 0.0978 | - | 0.7277 | 20.24 | - |
| Seedance 2.0 | 0.7577 | 0.7400 | 0.7487 | 0.6106 | 0.3200 | 0.7779 | 22.37 | 0.2300 |
| **SteerVTE (Ours)** | **0.9785** | **0.9769** | **0.9776** | **0.9579** | **0.7700** | **0.9648** | **35.55** | **0.7100** |

### Ablation Study
Ablations trained on SynthTE-Hard and evaluated on VTE-Bench-Synth rigorously demonstrate the impact of architectural modules, data curriculum, and loss components.

**Table 3: Ablation study on model architecture**

| Configuration Category | Variant Setting | Accuracy ↑ | NED ↑ | Style-Sim ↑ | FVD ↓ | SSIM_bg ↑ |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| Input Conditioning | V2V Baseline | 0.1300 | 0.7541 | 0.4847 | 20.56 | 0.9537 |
| Input Conditioning | MV2V (Mask-conditioned) | 0.2400 | 0.8557 | 0.5029 | 18.98 | 0.9617 |
| Glyph Prior Granularity | MV2V + Line-Level Only | 0.3900 | 0.9380 | 0.5041 | 17.28 | 0.9620 |
| Glyph Prior Granularity | MV2V + Char-Level Only | 0.2700 | 0.8704 | 0.5050 | 18.62 | 0.9582 |
| Glyph Prior Granularity | MV2V + Dual-Level Glyph | 0.5000 | 0.9561 | 0.5163 | 17.64 | 0.9586 |
| Style Encoder Backbone | Dual-Glyph + ViT (Square-crop) | 0.4000 | 0.9111 | 0.4387 | 20.85 | 0.9618 |
| Style Encoder Backbone | Dual-Glyph + VLEmbedding | 0.5100 | 0.9523 | 0.5256 | 16.31 | 0.9622 |
| Style Encoder Backbone | Dual-Glyph + VLM (Qwen2.5-VL) | **0.5300** | **0.9466** | **0.5417** | **16.90** | **0.9625** |

**Table 4: Ablation study on training data curriculum and loss objectives**

| Experiment Group | Specific Setup | Accuracy ↑ | NED ↑ | Style-Sim ↑ | FVD ↓ |
|:---|:---|:---:|:---:|:---:|:---:|
| Data Pipeline | Video-Only Training | 0.3700 | 0.7563 | 0.5363 | 17.88 |
| Data Pipeline | Hybrid Single-Stage Training | 0.5300 | 0.9530 | 0.5324 | 15.49 |
| Data Pipeline | **Progressive Curriculum Learning** | **0.6100** | **0.9624** | **0.5936** | **14.55** |
| Training Loss (Stage 3) | Flow Matching Baseline (No OCR, No SF) | 0.5100 | 0.9474 | 0.5268 | 16.44 |
| Training Loss (Stage 3) | + Glyph-Aware OCR Loss Only | 0.6500 | 0.9751 | 0.4794 | 18.03 |
| Training Loss (Stage 3) | + Spatial-Focal Loss Only | 0.5600 | 0.9613 | 0.5691 | 13.99 |
| Training Loss (Stage 3) | **Full GLAS Loss (OCR + SF Combined)** | **0.6100** | **0.9624** | **0.5936** | **14.55** |

### Key Findings
- **Dual-granularity glyph priors are critical for character correctness**: While line-level layout anchors sentence coordinates (39% accuracy) and character-level embeddings impart stroke structure (27% accuracy), combining both granularities yields a dramatic leap to 50% sentence accuracy, proving that macro-layout and micro-stroke topology must be jointly provided.
- **Native-resolution VLM preserves text aspect ratios**: Standard ViT image encoders destroy the geometric elongation of text boxes, dropping Style-Sim to 0.4387; dynamic aspect ratio tokenization in Qwen2.5-VL boosts Style-Sim to 0.5417.
- **GLAS Loss balances recognizability and stylistic texture**: Solely optimizing OCR loss maximizes text accuracy (65%) but degrades style similarity (0.4794) due to strong bias toward plain black-and-white fonts. Combining spatial-focal reweighting with OCR recognition achieves the best overall balance (61% sentence accuracy, 0.5936 Style-Sim).

## Highlights & Insights
- **Native-resolution VLM solves typographical distortion**: Instead of forcing square-cropped text patches into generic vision backbones, SteerVTE exploits the dynamic aspect ratio tokenization of native-resolution VLMs to preserve stroke weight, kerning, and decorative borders without spatial deformation.
- **Neutral font rendering isolates structure from style**: By generating both line-level and character-level glyph inputs in a strictly neutral, unadorned sans-serif font, the model cleanly decouples "what text to render" from "how it should look", delegating all style rendering to the cross-attention style branch.
- **Timestep-selective OCR backpropagation**: Decoding diffusion latents into pixel space at high-noise timesteps produces meaningless noise and chaotic gradients. Restricting pixel-level OCR supervision to low-noise steps ($t < 0.3$) stabilizes gradient dynamics while reducing training computation.

## Limitations & Future Work
- **Single-line and language scope**: The framework is currently optimized for single-line English text editing; multi-line paragraph layouts, curved text on complex geometric surfaces, and large-character-set languages (e.g., CJK) remain unaddressed.
- **Non-rigid dynamic deformation**: For text mapped onto non-rigid surfaces (such as waving flags or folding clothing) with rapid 3D perspective shifts, static single-frame style references may struggle to track non-linear temporal lighting variations.
- **Reinforcement learning for zero-error editing**: While normalized edit distance surpasses 95%, real-world video post-production demands 100% exact character matching. Future work could integrate OCR-based reward optimization (such as GRPO) to bridge the final gap toward zero-error video text generation.

## Related Work & Insights
- **vs FLUX-Text [31]**: FLUX-Text is a leading image text editing model; when applied sequentially across video frames, its lack of cross-frame attention results in severe flickering (FVD of 314.9 on VTE-Bench-Synth). SteerVTE leverages a temporal video DiT and achieves an FVD of 14.55.
- **vs VACE [26]**: VACE offers versatile video inpainting and editing but lacks dedicated typographic priors, failing to generate legible characters (sentence accuracy near zero). SteerVTE extends masked conditioning with dual-granularity glyph priors and GLAS loss to attain 61%–77% exact sentence accuracy.
- **vs Seedance 2.0 [49]**: As a state-of-the-art proprietary model, Seedance 2.0 demonstrates impressive general video generation but lacks precise mask-bounded editing, frequently corrupting background elements (background PSNR of 22.37 dB vs. 35.55 dB for SteerVTE) and achieving only 32% sentence accuracy on real-world text editing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Pioneering end-to-end framework for video text editing; elegant decoupling of native-resolution VLM style and dual-granularity glyphs)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Introduces SteerVTE-1M dataset and VTE-Bench benchmark; comprehensive ablations across inputs, architectures, data, and loss terms)
- Writing Quality: ⭐⭐⭐⭐⭐ (Rigorous mathematical formulation, clear problem motivation, and comprehensive empirical analyses)
- Value: ⭐⭐⭐⭐⭐ (Opens a vital new frontier in fine-grained controllable video editing with immediate industrial relevance for video localization and advertising)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] DiffInk: Glyph- and Style-Aware Latent Diffusion Transformer for Text to Online Handwriting Generation](../../ICLR2026/image_generation/diffink_glyph-_and_style-aware_latent_diffusion_transformer_for_text_to_online_h.md)
- [\[ECCV 2026\] WeEdit: A Dataset, Benchmark and Glyph-Guided Framework for Text-centric Image Editing](https://en.papernotes.org/ECCV2026/image_generation/weedit_a_dataset_benchmark_and_glyph-guided_framework_for_text-centric_image_edi/)
- [\[CVPR 2025\] StyleStudio: Text-Driven Style Transfer with Selective Control of Style Elements](../../CVPR2025/image_generation/stylestudio_text-driven_style_transfer_with_selective_control_of_style_elements.md)
- [\[CVPR 2026\] NOVA: Sparse Control, Dense Synthesis for Pair-Free Video Editing](../../CVPR2026/image_generation/nova_sparse_control_dense_synthesis_for_pair-free_video_editing.md)
- [\[CVPR 2025\] GlyphMastero: A Glyph Encoder for High-Fidelity Scene Text Editing](../../CVPR2025/image_generation/glyphmastero_a_glyph_encoder_for_high-fidelity_scene_text_editing.md)

</div>

<!-- RELATED:END -->
