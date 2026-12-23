---
title: >-
  [Paper Note] Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate
description: >-
  [ICLR 2027][Image Restoration][Real-World Super-Resolution] RAESR replaces pixel and VAE latent spaces with 23 fused layers of a frozen DINOv3-L encoder, training a 415M one-pass ViT decoder with a multi-layer DINOv3-B relativistic critic to achieve the best fidelity-perception and efficiency-perception trade-offs at 37.2 ms per 512x512 image on one H20 GPU.
tags:
  - ICLR 2027
  - Image Restoration
  - Real-World Super-Resolution
  - Representation Autoencoder
  - Frozen Vision Foundation Model
date: 2026-12-19
content_hash: ccab570614c272ca
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate/) for clean math rendering, diagrams, and cross-venue search.

# Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate

**Conference**: ICLR 2027  
**arXiv**: [2610.04781](https://arxiv.org/abs/2610.04781)  
**OpenReview**: [https://openreview.net/forum?id=TWHGQoKsP3](https://openreview.net/forum?id=TWHGQoKsP3)  
**Area**: Image Restoration  
**Keywords**: real-world super-resolution, representation autoencoder, frozen vision foundation model, multi-layer feature fusion, adversarial training  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate/](https://en.papernotes.org/ICLR2027/image_restoration/super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate/)  

## TL;DR
RAESR replaces pixel and VAE latent spaces with 23 fused layers of a frozen DINOv3-L encoder and trains a single 415M one-pass ViT decoder supervised by a multi-layer frozen DINOv3-B relativistic critic, achieving state-of-the-art fidelity-perception and efficiency-perception trade-offs across RealSR, DRealSR, LSDIR, and DIV2K-Val at 37.2 ms per $512\times 512$ image on a single H20 GPU.

## Background & Motivation
In an image latent space, clean, sharp, natural high-resolution images form a manifold, and image degradation pushes low-resolution observations off that manifold. Real-world super-resolution (SR) is therefore the task of mapping a degraded embedding back onto the manifold at the faithful point that preserves both the surviving pixel details and the scene semantics of the input. From this geometric perspective, a suitable latent substrate should provide two properties: degraded inputs should already be embedded close to the clean-image manifold so that the return mapping is short and inexpensive, and the substrate should preserve a full hierarchy of information from low-level pixel records to degradation-robust high-level semantics so that the mapping is directly guided to the faithful point.

Existing real-world SR methods operate exclusively in reconstruction-oriented spaces that lack both properties: either pixel space itself (such as Real-ESRGAN, BSRGAN, and Real-HAT-GAN) or the latent space of a variational autoencoder (VAE, such as StableSR, DiffBIR, SeeSR, SUPIR, OSEDiff, TSD-SR, and DiT4SR). Because reconstruction-oriented spaces faithfully preserve degradation, degraded inputs lie far from the manifold and carry little semantic guidance. Lightweight one-pass GAN restorers therefore fall short of the manifold and produce blurry outputs, while diffusion restorers rely on massive text-to-image priors and tens of sampling steps to traverse the long path, yet still drift to unfaithful points and hallucinate under severe degradation. Workarounds such as fine-tuning the VAE encoder (FaithDiff) or injecting external text tags and DINOv2 conditions (SeeSR, SUPIR, VOSR, F2IDiff) mitigate symptoms without fixing the underlying substrate.

This paper instead changes the substrate itself by adopting the self-supervised vision foundation model DINOv3-L. Trained via multi-view self-distillation on 1.7 billion images to match representations across augmented views rather than reconstruct pixels, DINOv3 naturally embeds degraded images near the clean manifold while organizing its 24 Transformer layers into a continuous hierarchy from pixel detail to abstract semantics. **Core idea: use 23 fused layers of a frozen DINOv3-L encoder plus the final layer's global spatial mean as the SR latent substrate, train a single 415M one-pass ViT decoder on top of it, and supervise manifold recovery with a dense, position-paired relativistic critic built on a frozen DINOv3-B encoder.**

## Method

### Overall Architecture
RAESR executes restoration in a single deterministic forward pass without iterative diffusion sampling. A degraded low-resolution image $x_{\mathrm{LR}}$ is bicubically upsampled to the target high-resolution size and passed through a frozen DINOv3-L/16 encoder, whose layers 2 through 24 are fused into a multi-level latent representation $z$; a trainable 415M ViT decoder then maps $z$ directly to high-resolution pixels in one pass, followed by a parameter-free channel-mean alignment step that removes global color shift. During training, the encoder stays frozen across a three-stage progressive degradation curriculum, while a multi-layer relativistic critic built on frozen DINOv3-B provides dense adversarial supervision from texture to semantics; after training, the frozen encoder can also be distilled offline into a lightweight frontend while reusing the decoder unchanged (RAESR-Distilled).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Degraded LR Image x_LR<br/>Bicubic upsample to target size"] --> B["Fused DINOv3-L Latent Substrate<br/>Frozen layers 2-24 mean + layer-24 spatial mean"]
    B --> C["One-Pass ViT Decoder & Channel-Mean Alignment<br/>415M 28-layer 2D-RoPE ViT single-pass decode"]
    C --> D["Restored HR Image x_hat_HR"]
    subgraph E["Frozen DINOv3-B Multi-Layer Relativistic Critic (Training Only)"]
        direction TB
        E1["Pass x_hat_HR and GT x_HR through frozen DINOv3-B<br/>496x496 center crop in Stage 3 to offset patch grids"]
        E2["12 per-layer conv heads emit dense per-token logits<br/>+ finite-diff R1/R2 and centering penalty"]
        E1 --> E2
    end
    D -.->|adversarial supervision| E1
    E2 -.->|dense multi-level gradients| C
```

### Key Designs

**1. Fused DINOv3-L Latent Substrate: Embedding degraded inputs near the manifold with full-hierarchy guidance**

Pixel and VAE spaces hinder one-pass restoration because they preserve degradation far from the clean manifold while omitting high-level semantics. Probing each of the 24 layers of frozen DINOv3-L reveals a smooth information hierarchy: an overfit small decoder reconstructs clean images at 40.95 dB PSNR from layer 1 down to 28.09 dB at layer 24, whereas held-out ImageNet linear-probe top-1 accuracy climbs from 6.5% at layer 1 to 83.6% at layer 24.

Following RAEv2, RAESR drops only the shallowest layer and constructs the latent $z$ by averaging the normalized patch tokens of layers 2 through 24 and adding the broadcast spatial mean of layer 24:

$$z = \frac{1}{23}\sum_{\ell=2}^{24} h_{\ell} + \mathrm{broadcast}\!\left(\frac{1}{N}\sum_{p} h_{24}(p)\right), \qquad h_{\ell} \in \mathbb{R}^{N\times d}$$

Simple averaging loses little per-layer information because of two geometric properties measured on degraded inputs: distant layers occupy disentangled principal subspaces (chance-corrected subspace containment drops below zero beyond 11 layers apart, reaching $-0.60$ between layers 1 and 24, with linear CKA flattening at 0.14-0.16), while adjacent layers are strongly redundant (adjacent containment 0.64 and CKA 0.95). Consequently, averaging superposes distinct abstraction levels along nearly non-interfering directions while neighboring layers back up each level. Linear ridge regression from $z$ back to individual layers confirms this lower bound on decodability, achieving held-out $R^2$ around 0.8 or higher for most layers and nearly 0.9 for shallow layers.

**2. One-Pass ViT Decoder & Channel-Mean Alignment: Single-pass manifold return and pixel decoding**

Because degraded inputs are already embedded near the clean manifold and carry multi-level guidance in $z$, the return mapping is short enough for a single medium-sized decoder without diffusion sampling loops or external text conditioning. RAESR delegates the entire restoration and pixel decoding burden to a trainable 415M ViT decoder $G_\theta$: it linearly projects the fused tokens to width 1152, processes the $32\times 32$ token grid through 28 Transformer blocks (16 attention heads, MLP width 4096, 2D RoPE), and predicts $16^2 \times 3$ pixels per token before unpatchifying into the output image.

At inference, a near-zero-cost channel-mean alignment step shifts each output RGB channel mean to match that of the bicubically upsampled input. This eliminates global color drift and yields a free +0.36 dB PSNR gain for RAESR (+0.99 dB for the distilled student) across the four benchmarks without harming perceptual quality (MUSIQ improves by 0.06 and all other metrics move by less than 0.001). Because the encoder and decoder are decoupled and frozen at test time, RAESR-Distilled replaces the 303M DINOv3-L encoder with a frozen DINOv3-S/16+ (28.7M) plus a learned 57.8M 8-layer ViT projector trained to match $z$, reusing the released 415M decoder unchanged and cutting inference cost to 502M parameters and 30.0 ms.

**3. Frozen DINOv3-B Multi-Layer Relativistic Critic: Dense, position-paired realism supervision across levels**

Regression losses ($\mathcal{L}_1$ and LPIPS) enforce faithfulness to surviving pixels, but in heavily degraded regions where multiple sharp completions are valid, regression converges to their blurred posterior mean. To push restorations onto the sharp natural-image manifold with the same multi-level awareness as the substrate, RAESR builds its discriminator on a frozen DINOv3-B encoder: both the restored image $f$ and ground-truth reference $r$ pass through DINOv3-B, and each of its 12 layers is read by a dedicated trainable convolutional head (191M parameters in total, discarded after training) that outputs one realism logit per token.

This critic design enforces fine-grained, scene-adaptive realism through two mechanisms: it is **dense** (no global pooling, so local artifacts cannot be averaged away by clean regions) and **position-paired** (the restoration logit at position $p$ is compared directly against the ground-truth logit at the exact same position of the same image, keeping the realism bar low on smooth skies and strict on intricate textures). Three Stage-3 scheduling choices further stabilize and sharpen the output: feeding the critic a $496\times 496$ center crop offsets DINOv3-B's 16px patch grid by half a patch from the decoder's 16px output grid so that potential patch-border seams fall in the middle of critic patches and get penalized away; a two-time-scale update rule gives the critic a $6\times$ higher learning rate and two updates per generator step; and the adversarial weight $\lambda_{\mathrm{adv}}$ is warmed up from zero and ramped linearly after reconstruction settles.

### Loss & Training
The DINOv3-L encoder remains frozen throughout all training stages, optimizing only the decoder $G_\theta$ and the training-time critic heads. The decoder minimizes:

$$\mathcal{L} = \mathcal{L}_{1} + \lambda_{\mathrm{p}}\mathcal{L}_{\mathrm{LPIPS}} + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}$$

with $\lambda_{\mathrm{p}} = 1.0$ (VGG16 LPIPS) and $\lambda_{\mathrm{adv}} = 0.5$ when active. Following Adversarial Flow Models, let $D_\ell(\cdot)_p$ denote the logit of layer-$\ell$ critic head at token position $p$; the critic and decoder adversarial losses are:

$$\mathcal{L}_{D} = \mathbb{E}_{\ell,p}\big[\mathrm{softplus}(-(D_{\ell}(r)_{p} - D_{\ell}(f)_{p}))\big] + \lambda_{\mathrm{gp}}(R_{1}+R_{2}) + \lambda_{\mathrm{cp}}\mathrm{CP}$$

$$\mathcal{L}_{\mathrm{adv}} = \mathbb{E}_{\ell,p}\big[\mathrm{softplus}(-(D_{\ell}(f)_{p} - \mathrm{sg}[D_{\ell}(r)_{p}]))\big]$$

Here $R_1$ and $R_2$ are two-sided zero-centered gradient penalties ($\lambda_{\mathrm{gp}}=0.25$) approximated via finite differences ($\epsilon=0.01$) to avoid a second backward pass, and $\mathrm{CP}=\mathbb{E}_{\ell,p}(D_\ell(r)_p + D_\ell(f)_p)^2$ ($\lambda_{\mathrm{cp}}=0.01$) pins the logit sum near zero to prevent drift in the relativistic difference loss. Crucially, **no no-reference IQA model is used in training**, leaving all NR-IQA evaluation metrics completely held out.

Training follows a three-stage schedule using AdamW ($\beta=(0.9,0.95)$, zero weight decay, bf16, decoder EMA 0.9978):
- **Stage 1 (bicubic initialization)**: Warm-started from the official RAEv2 ViT-XL reconstruction decoder with positional embeddings replaced by 2D RoPE; trained for 30k steps on $512^2$ LSDIR (84,991 images) with $4\times$ bicubic down-and-upsampling using reconstruction losses only (lr $2\times 10^{-5}$, cosine decay).
- **Stage 2 (strong degradation)**: Trained for 50k steps on LSDIR $512^2$ under VOSR-strong second-order Real-ESRGAN degradation (global batch 16); reconstruction-only for 2k steps, then $\lambda_{\mathrm{adv}}=0.5$ with full $512^2$ critic input and 1:1 updates (decoder lr $2\times 10^{-5}$, critic lr $1\times 10^{-4}$).
- **Stage 3 (mixed-severity finish)**: Fine-tuned for 600 steps (global batch 64) on a weighted mixture of LSDIR ($\times 10$), FFHQ-1024 ($\times 8$), and Aesthetic-4K ($\times 1$) with 30% strong, 50% medium, and 20% mild degradation; 200 reconstruction-only warmup steps followed by linear ramp of $\lambda_{\mathrm{adv}}$ to $\approx 0.5$, with $496^2$ center-cropped critic input, $6\times$ critic learning rate ($6\times 10^{-4}$ vs. $1\times 10^{-4}$), and two critic updates per decoder step.

## Key Experimental Results

### Main Results
Evaluations cover $4\times$ real-world SR across four held-out benchmarks: RealSR (100 images), DRealSR (93), LSDIR-Val (250), and DIV2K-Val (3,000), with latency and peak memory measured on a single NVIDIA H20 at batch 1 for $128^2 \to 512^2$. The table below reports macro-averaged results over the four benchmarks for representative baselines:

| Method | NFE | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | NIQE↓ | MUSIQ↑ | MANIQA↑ | TOPIQ↑ | CLIP-IQA↑ | Params (M) | Lat. (ms) | Mem (GiB) |
|--------|-----|-------|-------|--------|--------|-------|--------|---------|--------|-----------|------------|-----------|-----------|
| Real-ESRGAN | 1 | 24.46 | 0.6648 | 0.3205 | 0.2208 | 5.282 | 60.50 | 0.5388 | 0.5270 | 0.5068 | 17 | 20.0 | 0.17 |
| Real-HAT-GAN | 1 | **25.56** | **0.6829** | 0.3110 | 0.2270 | 5.837 | 55.56 | 0.5310 | 0.4433 | 0.4087 | 21 | 156.7 | 0.73 |
| VOSR-1.4B-os | 1 | 23.76 | 0.6152 | 0.3215 | 0.2057 | 5.159 | 70.21 | 0.6399 | 0.6310 | 0.5805 | 1,746 | 281.4 | 7.24 |
| AdcSR | 1 | 24.14 | 0.6309 | 0.3120 | 0.2087 | 4.918 | 68.60 | 0.6112 | 0.6651 | 0.6809 | 456 | 59.5 | 2.24 |
| OSEDiff | 1 | 24.07 | 0.6417 | 0.3146 | 0.2127 | 5.186 | 67.91 | 0.6135 | 0.6206 | 0.6714 | 1,761 | 108.6 | 4.02 |
| TSD-SR | 1 | 23.51 | 0.6141 | **0.2936** | 0.2026 | 4.733 | **70.95** | 0.6190 | 0.6613 | **0.7309** | 2,207 | 103.5 | 4.95 |
| DiffBIR | 50 | 23.14 | 0.5534 | 0.4051 | 0.2412 | 5.356 | 69.53 | 0.6448 | **0.6961** | 0.7193 | 1,683 | 7,593 | 4.97 |
| DiT4SR | 40 | 22.08 | 0.5636 | 0.3679 | 0.2256 | 5.584 | 68.61 | 0.6573 | 0.6298 | 0.6667 | 8,381 | 6,152 | 17.12 |
| SUPIR | 50 | 23.40 | 0.5623 | 0.4093 | 0.2531 | 7.166 | 60.36 | 0.5770 | 0.5792 | 0.6716 | 18,152 | 19,112 | 46.79 |
| **RAESR (Ours)** | 1 | 24.08 | 0.6269 | 0.3007 | **0.1970** | **4.319** | 70.51 | **0.6713** | 0.6815 | 0.7049 | 719 | 37.2 | 1.57 |
| **RAESR-Distilled** | 1 | 23.39 | 0.6245 | 0.3127 | 0.2097 | 4.485 | 70.44 | 0.6652 | 0.6755 | 0.7033 | 502 | 30.0 | 1.18 |

In a two-alternative forced-choice human preference study showing both the degraded input and ground truth (100 images, 25 sampled uniformly per benchmark; ties excluded from win rate), observers preferred RAESR over all four strong baselines: **86.2%** vs. Real-HAT-GAN (163:26, 26 ties), **70.7%** vs. DiffBIR (133:55, 30 ties), **57.7%** vs. SUPIR (109:80, 22 ties), and **52.6%** vs. TSD-SR (101:91, 27 ties).

### Ablation Study
To attribute performance to the latent substrate rather than the 415M decoder, the authors run a controlled **substrate swap** (replacing frozen DINOv3-L with frozen SD3 VAE under the same decoder architecture, initialization, and three-stage recipe) and an **inference-only band ablation** (replacing 8-layer bands of the frozen model with training-set mean tokens; all rows scored prior to channel-mean alignment):

| Config | PSNR↑ | SSIM↑ | LPIPS↓ | DISTS↓ | NIQE↓ | MUSIQ↑ | MANIQA↑ | TOPIQ↑ | CLIP-IQA↑ | Note |
|--------|-------|-------|--------|--------|-------|--------|---------|--------|-----------|------|
| **DINOv3-L substrate (full model, pre-align)** | 23.72 | 0.6265 | **0.3012** | **0.1971** | **4.320** | **70.45** | **0.6717** | **0.6820** | **0.7059** | Beats SD3-VAE on all 9 metrics |
| SD3-VAE substrate (identical recipe) | 23.61 | 0.6033 | 0.3734 | 0.2495 | 4.344 | 69.76 | 0.6300 | 0.6632 | 0.7011 | Loses on all 9 metrics; hallucinates under heavy blur |
| w/o shallow band (layers 2–9) | 16.43 | 0.5179 | 0.5194 | 0.3807 | 5.021 | 70.66 | 0.6585 | 0.6454 | 0.5994 | Fidelity collapses (+40.2% worse), perception barely drops |
| w/o deep band (layers 17–24) | 24.60 | 0.6565 | 0.3079 | 0.2088 | 4.687 | 66.75 | 0.6134 | 0.6177 | 0.6622 | Fidelity rises (-2.1%), perception degrades clearly |
| w/o deep band + broadcast mean | **24.99** | **0.6642** | 0.3237 | 0.2220 | 4.746 | 63.35 | 0.5606 | 0.5639 | 0.6205 | Widens dissociation; falls back to generic texture |
| w/o random 8-layer band (3-seed mean) | 20.48 | 0.6069 | 0.3728 | 0.2733 | 4.884 | 69.59 | 0.6402 | 0.6497 | 0.6482 | No directional dissociation, confirming shallow/deep split |

### Key Findings
- **The substrate drives the gain, not decoder capacity**: Keeping the 415M ViT decoder and three-stage training recipe fixed while swapping DINOv3-L for SD3-VAE degrades every single metric (LPIPS worsens by 0.0722, DISTS by 0.0524), with the largest reference-perceptual gap on heavily degraded LSDIR (LPIPS +0.081), where the VAE variant hallucinates wrong semantics such as turning a tractor into a pond.
- **Clean functional dissociation between shallow and deep layers**: Masking layers 2-9 causes PSNR to plunge by 7.29 dB and LPIPS to jump to 0.5194 (severe color/structure drift) while MUSIQ even ticks up slightly; masking layers 17-24 plus the broadcast term raises PSNR/SSIM but slashes MANIQA by 0.1111 and MUSIQ by 7.10 as the decoder defaults to safe generic textures.
- **Latent-line interpolation directly verifies manifold proximity**: Decoding straight latent paths $z_\alpha = (1-\alpha)z_{\mathrm{LR}} + \alpha z_{\mathrm{HR}}$ over 2,000 LSDIR images with clean-reconstruction decoders shows the fused DINOv3-L latent crossing $\mathrm{NIQE}\le 5$ at $\alpha=0.47$ (vs. 0.65 for SD3-VAE and 0.68 for SD2.1-VAE) and $\mathrm{LPIPS}\le 0.35$ at $\alpha=0.50$ (vs. 0.63 for both VAEs). Random-direction and wrong-target controls rule out decoder sharpening bias or noise-augmentation invariance.
- **Best efficiency-quality frontier**: Across twelve published restorers, RAESR ranks first on DISTS, NIQE, and MANIQA and second on LPIPS, MUSIQ, and TOPIQ, running $1.6\times$ faster than the fastest one-step diffusion baseline (AdcSR) and $59$-$514\times$ faster than 20-50-step diffusion methods; compared with its closest rival TSD-SR, RAESR is $3.1\times$ smaller, $2.8\times$ faster, and uses $3.2\times$ less GPU memory.

## Highlights & Insights
- **Replacing the latent substrate instead of scaling diffusion priors**: Rather than layering ever-larger T2I diffusion priors and external semantic adapters on top of VAE latents, this work identifies the reconstruction-oriented substrate itself as the root bottleneck and backs the claim with controlled geometric and ablation evidence.
- **Half-patch offset cropping to eliminate ViT patch seams**: Feeding the Stage-3 critic a $496\times 496$ center crop shifts DINOv3-B's 16px patch grid by 8px relative to the decoder's 16px output grid, exposing faint patch-border seams right in the center of critic patches—a simple, reusable trick for ViT-based pixel decoders.
- **Symmetric multi-layer design across encoder and critic**: Fusing 23 layers of DINOv3-L supplies multi-level conditioning to the decoder, while attaching 12 per-layer convolutional heads to frozen DINOv3-B supplies dense, position-paired realism supervision at every matching level of abstraction.
- **Direct transferability to broader image restoration**: Tasks such as deblurring, denoising, low-light enhancement, compression artifact removal, and blind video restoration face the same tension between manifold realism and input fidelity; substituting a frozen multi-layer vision-foundation substrate for a VAE could enable fast one-pass restorers across low-level vision.

## Limitations & Future Work
- **No test-time compute scaling**: Because RAESR restores in a single deterministic forward pass, it cannot allocate extra inference steps to refine extremely ambiguous or severely degraded inputs the way multi-step diffusion restorers can.
- **Single encoder family validated**: The substrate characterization is thoroughly established for DINOv3-L against SD3-VAE and SD2.1-VAE, leaving open whether other self-supervised or vision-language backbones (such as SigLIP, MAE, or EVA-CLIP) exhibit comparable layer disentanglement and manifold proximity.
- **Arbitrary-resolution tiling and fine text fidelity remain underexplored**: Benchmarks focus on $128^2 \to 512^2$ $4\times$ restoration; despite 2D RoPE in the decoder, behavior under ultra-high-resolution tiled inference, small-text legibility, and extreme out-of-distribution degradations warrants further study.
- **Future directions**: Pairing the fused DINOv3 substrate with lightweight few-step flow matching (e.g., 2-4 steps) could unlock test-time scaling on hard scenes, while learnable input-adaptive layer gating could dynamically balance shallow pixel preservation against deep semantic synthesis based on degradation severity.

## Related Work & Insights
- **vs One-Step / Multi-Step T2I Diffusion SR (TSD-SR, OSEDiff, AdcSR, SUPIR, DiffBIR, DiT4SR)**: These methods keep a reconstruction-oriented VAE latent and rely on massive pretrained text-to-image priors to traverse the long distance back to the clean manifold; RAESR dispenses with both T2I priors and text prompts by switching to a frozen DINOv3-L substrate, achieving a superior fidelity-perception trade-off and human preference at 37.2 ms ($2.8\times$ faster than TSD-SR and $59$-$514\times$ faster than multi-step methods).
- **vs Pixel-Space GAN Restorers (Real-ESRGAN, Real-HAT-GAN)**: Both families perform fast one-pass adversarial restoration, but pixel space lacks semantics and embeds degraded inputs far from the manifold, leaving GAN baselines blurry and far behind on every perceptual metric and human preference (RAESR wins 86.2% against Real-HAT-GAN).
- **vs DINO-Conditioned Diffusion SR (VOSR, F2IDiff)**: Prior works inject DINOv2 features as auxiliary conditioning while keeping a VAE-based diffusion generator; RAESR instead makes the fused DINOv3 representation the latent space itself, outperforming VOSR-1.4B-os with $2.4\times$ fewer parameters and $7.6\times$ lower latency.
- **vs Representation Autoencoders (RAE, RAEv2)**: RAE and RAEv2 pioneered frozen self-supervised encoders and multi-layer fusion for generative diffusion and clean reconstruction; RAESR extends this substrate to blind real-world restoration and explains geometrically why it excels on degraded inputs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks out of the VAE-plus-diffusion paradigm with a clean, principled argument and compelling empirical proof that choosing the right latent substrate transforms the SR problem.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Four benchmarks, twelve official baselines, rigorous double-blind human evaluation, latent-line geometry with controls, layer-band ablations, and an exact VAE swap form an airtight attribution chain.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp manifold framing, tight alignment between hypothesis and analysis, and transparent engineering details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers both an immediately practical SOTA one-pass restorer (37.2 ms, 1.57 GiB) and a high-leverage research direction for low-level vision.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)
- [\[ICML 2026\] PODiff: Latent Diffusion in Proper Orthogonal Decomposition Space for Scientific Super-Resolution](../../ICML2026/image_restoration/podiff_latent_diffusion_in_proper_orthogonal_decomposition_space_for_scientific_.md)
- [\[ICLR 2027\] BAM! Bayesian Anything Model: a foundation model for generative computational imaging](bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag.md)
- [\[NeurIPS 2025\] Latent Harmony: Synergistic Unified UHD Image Restoration via Latent Space Regularization and Controllable Refinement](../../NeurIPS2025/image_restoration/latent_harmony_synergistic_unified_uhd_image_restoration_with_pre-trained_diffus.md)
- [\[ICLR 2027\] MambaVF: State Space Model for Efficient Video Fusion](mambavf_state_space_model_for_efficient_video_fusion.md)

</div>

<!-- RELATED:END -->
