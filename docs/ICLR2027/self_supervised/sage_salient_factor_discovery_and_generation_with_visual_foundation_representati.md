---
title: >-
  [Paper Note] SAGE: Salient Factor Discovery and Generation with Visual Foundation Representations
description: >-
  [ICLR 2027][Self-Supervised Learning][Contrastive Analysis] SAGE factorizes frozen RAEv2 (DINOv3) spatial latents into common and salient factors using only background/target labels, achieving rFID < 2, strong unsupervised subtype discovery, and salient-conditioned flow-matching generation.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - Contrastive Analysis
  - Representation Autoencoder
  - Salient Factor Discovery
  - Conditional Flow Matching
date: 2026-12-19
content_hash: 5d7dd1dce6a4b931
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/sage_salient_factor_discovery_and_generation_with_visual_foundation_representati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/sage_salient_factor_discovery_and_generation_with_visual_foundation_representati/) for clean math rendering, diagrams, and cross-venue search.

# SAGE: Salient Factor Discovery and Generation with Visual Foundation Representations

**Conference**: ICLR 2027  
**arXiv**: [2609.39635](https://arxiv.org/abs/2609.39635)  
**OpenReview**: [https://openreview.net/forum?id=m440IhB0kZ](https://openreview.net/forum?id=m440IhB0kZ)  
**Area**: Self-Supervised Learning  
**Keywords**: Contrastive Analysis, Salient Factor Discovery, Representation Autoencoder, Visual Foundation Models, Conditional Flow Matching  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/sage_salient_factor_discovery_and_generation_with_visual_foundation_representati/](https://en.papernotes.org/ICLR2027/self_supervised/sage_salient_factor_discovery_and_generation_with_visual_foundation_representati/)  

## TL;DR
Using only background/target dataset labels, SAGE decomposes the high-dimensional spatial latent of a frozen RAEv2 (DINOv3) autoencoder into additive common and salient factors, combining high-fidelity reconstruction (rFID below 2 on Digits-ImageNet and FFHQ) and unsupervised subtype discovery (0.950 linear-probe accuracy on Digits-ImageNet; 0.960 across three retinal OCT diseases) with salient-conditioned diffusion transformer generation that preserves discovered subtypes while varying shared content.

## Background & Motivation
Contrastive analysis (CA) separates salient variations unique to a target dataset (such as eyeglasses on faces or pathological findings in scans) from common content shared with a background dataset (such as facial identity, natural scenes, or normal anatomy) using only binary dataset labels. In domains like medical imaging, clinicians often know group membership (patient versus healthy control) without knowing in advance what imaging differences exist or how to describe them in text. Extracting salient representations that preserve instance-level detail enables both unsupervised discovery of unknown subtypes and synthesis of new examples belonging to those discovered subgroups.

Existing CA methods split awkwardly between semantic discovery and image decoding. Generative CA approaches such as cVAE, SepVAE, and Double-InfoGAN train decoders from scratch; they can map factors back to pixels, but reconstruct complex natural images poorly (rFID above 120) and leak shared background content into salient factors. Contrastive CA methods such as SepCLR learn stronger salient semantics under the InfoMax principle, yet have no decoder, and adding a reconstruction objective weakens factor separation. Moreover, compressing salient factors into low-dimensional global vectors discards local instance detail (e.g., frame geometry, color, and position), while prompt- or instruction-driven generative editing cannot even be invoked when a newly discovered subtype has no name or textual description.

Representation autoencoders (RAEs) such as RAEv2 pair a frozen DINOv3 visual foundation encoder with a pretrained ViT decoder, offering a high-dimensional spatial latent that is simultaneously semantically rich, faithfully decodable, and well suited for latent diffusion. However, raw DINOv3 latents entangle target attributes with background content, and reconstruction alone permits a collapsed zero salient factor or severe content leakage. **Core idea: factorize the frozen RAEv2 spatial latent additively into common and salient maps trained with swap adversarial matching, sparsity priors, dual-space cycle consistency, and cross-factor Cycle NCE, then freeze the salient encoder to condition a flow-matching diffusion transformer on pooled reference salient features for label-free, prompt-free subtype generation.**

## Method

### Overall Architecture
SAGE operates in two stages using only dataset labels $d \in \{b, t\}$ distinguishing background ($\mathcal{D}_b$) from target ($\mathcal{D}_t$) images, without subtype annotations. In Stage 1, trainable common ($E_c$) and salient ($E_s$) encoders split the frozen RAEv2 spatial latent $z = E(x)$ (DINOv3-L/16 with multi-layer summation) into same-shape additive factors $z_c$ and $z_s$ decoded by the frozen RAEv2 decoder $D$; asymmetric reconstruction, swap adversarial training, sparsity penalties, and consistency objectives isolate clean, instance-specific target details inside $z_s$. In Stage 2, $E$ and $E_s$ are frozen, and a reference target image's salient map is compressed via global max pooling into a single condition token $c_s$ that guides an RAEv2-initialized diffusion transformer trained with conditional flow matching on target images to synthesize diverse samples sharing the reference's salient subtype.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["BG / TG Images<br/>Frozen RAEv2 Encoder E"] --> B["Frozen RAE Spatial Factorization<br/>Ec -> zc, Es -> zs (same shape)<br/>Asymmetric Rec D(zc,0) & D(zc+zs)"]
    B --> C["Swap Adversarial & Sparsity Priors<br/>Cross-group Swap + Multi-Expert Disc.<br/>BG L2 / TG L1 Sparsity Regularizers"]
    C --> D["Dual-Space Consistency & Cycle NCE<br/>Image Re-encode + Latent Permute<br/>Cross-Factor NCE Preserving Clusters"]
    D -->|Freeze E & Es, Extract Reference zs| E["Salient-Conditioned Flow Matching<br/>Channel-wise GMP -> Condition Token cs<br/>DiT Flow Matching + IG / CFG"]
    E --> F["Frozen Decoder D Output<br/>Preserved Subtype + Varied Common Content"]
```

### Key Designs

**1. Frozen RAE Spatial Factorization: Preserving Semantic Richness and Local Instance Detail**

Standard diffusion VAEs prioritize pixel reconstruction over semantic structure, whereas scratch-trained CA generators fail on complex natural scenes. SAGE keeps both the RAEv2 encoder (DINOv3-L with multi-layer summation and latent normalization) and ViT decoder frozen, factorizing the full $1024 \times 16 \times 16$ spatial grid directly without a low-dimensional bottleneck so that localized details—such as eyeglass frame thickness, lens tint, or digit stroke and placement—stay intact. Both $E_c$ and $E_s$ follow a lightweight `Conv3x3 -> Transformer Block -> Conv3x3` architecture outputting same-shape maps $z_c$ and $z_s$, composed additively as $D(z_c, z_s) := D(z_c + z_s)$ so every composition remains on the frozen decoder's manifold.

To reflect the asymmetry between groups, SAGE reconstructs background images from the common factor alone, $\hat{x}^b = D(z_c^b, \mathbf{0})$, and target images from the sum, $\hat{x}^t = D(z_c^t, z_s^t)$. Alongside pixel $\ell_2$ and LPIPS losses, latent anchoring terms $\|z_c^b - z^b\|_2^2$ and $\|z_c^t + z_s^t - z^t\|_2^2$ tie composed inputs directly to real RAEv2 latents, preventing the encoders from drifting off-manifold.

**2. Swap Adversarial & Sparsity Priors: Pushing Target Variation into $z_s$ While Suppressing Leakage**

Reconstruction alone admits the trivial solution $z_c^t = z^t, z_s^t = \mathbf{0}$. SAGE therefore zero-initializes the final convolution of $E_s$ so the salient branch begins empty and only acquires features when forced by cross-group swapping: erasing a target's salient factor yields a fake background $\hat{x}_{\mathrm{fake}}^b = D(z_c^t, \mathbf{0})$, while adding it to a background common factor yields a fake target $\hat{x}_{\mathrm{fake}}^t = D(z_c^b, z_s^t)$. Separate background and target discriminator heads ($\Delta_b, \Delta_t$) sit atop a shared frozen DINOv1 ViT-S/8 multi-layer feature extractor (independent of DINOv3). Crucially, the discriminators treat reconstructed images ($\hat{x}^b, \hat{x}^t$)—not raw inputs—as real samples, stopping them from exploiting RAE decoding artifacts.

Because adversarial swapping alone does not stop shared content from riding along in $z_s$, SAGE adds asymmetric sparsity regularizers: a squared $\ell_2$ penalty $\mathcal{L}_{\mathrm{BG\text{-}sp}} = \mathbb{E}[\|z_s^b\|_2^2]$ collapses background salient maps to zero, while a dataset-weighted $\ell_1$ penalty $\mathcal{L}_{\mathrm{TG\text{-}sp}} = \lambda \mathbb{E}[\|z_s^t\|_1]$ keeps target salient activations sparse so shared faces and scenes stay in $z_c$.

**3. Dual-Space Consistency & Cycle NCE: Locking In Instance Details and Separating Factor Subspaces**

Distribution-level adversarial loss cannot stop $z_s^t$ from encoding a generic eyeglass template while instance specifics remain in $z_c^t$. SAGE enforces recoverability at two levels. First, image-space cycle consistency ($\mathcal{L}_{\mathrm{cyc}}$) re-encodes $\hat{x}_{\mathrm{fake}}^t$ and $\hat{x}_{\mathrm{fake}}^b$ through frozen $E$ and trainable $E_c, E_s$, requiring exact $\ell_2$ recovery of the stop-gradient source factors $z_c^b, z_s^t, z_c^t$ and zero salient activation after erasure. Second, latent-space swap consistency ($\mathcal{L}_{\mathrm{lsc}}$) skips decoding entirely, forming random minibatch permutations $z_c^i + z_s^{\pi(i)}$ and penalizing recovery error after re-splitting, cheaply covering diverse cross-image compositions.

Recovery losses still allow redundant overlap between $z_c$ and $z_s$ (e.g., facial cues duplicated in both). SAGE resolves this with Cycle NCE ($\mathcal{L}_{\mathrm{cNCE}}$): after global average pooling and $\ell_2$ normalization, each re-encoded factor forms a positive pair with its original pre-swap counterpart, while **only representations from the opposite factor** (original and re-encoded across the minibatch) serve as negatives—same-factor off-diagonal samples are explicitly excluded. For the salient branch:

$$\ell_s = -\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp\!\left(\bar{\hat{z}}_s^{t,i}\cdot\mathrm{sg}[\overline{z_s^{t,i}}]/\kappa\right)}{\exp\!\left(\bar{\hat{z}}_s^{t,i}\cdot\mathrm{sg}[\overline{z_s^{t,i}}]/\kappa\right)+\sum_{j=1}^{B}\left[\exp\!\left(\bar{\hat{z}}_s^{t,i}\cdot\mathrm{sg}[\overline{z_c^{b,j}}]/\kappa\right)+\exp\!\left(\bar{\hat{z}}_s^{t,i}\cdot\bar{\hat{z}}_c^{t,j}/\kappa\right)\right]}$$

With a symmetric common-side term $\ell_c$, $\mathcal{L}_{\mathrm{cNCE}} = (\ell_s + \ell_c)/2$. Using the swap cycle eliminates handcrafted augmentations, and excluding same-factor negatives pushes the common and salient subspaces apart without dispersing samples that belong to the same subtype cluster.

**4. Salient-Conditioned Flow Matching: Exemplar-Driven Generation of Discovered Subtypes**

Once Stage 1 finishes, $E$ and $E_s$ are frozen ($E_c$ is discarded) to condition generation on any reference target image without text prompts or subtype labels. Because $z_s^t$ is spatially sparse, SAGE applies channel-wise global max pooling (GMP) to obtain $c_s = \mathrm{GMP}(z_s^t) \in \mathbb{R}^{1024}$, discarding the reference's fixed spatial coordinates while preserving salient channels active in only a few tokens. A linear projection turns $c_s$ into a single condition token concatenated with the noisy latent and timestep embeddings.

A Decoupled Diffusion Transformer (DiT with RAEv2's DDT head), initialized from RAEv2's pretrained ImageNet checkpoint, is fine-tuned exclusively on target images via flow matching. Given $z^\tau = (1-\tau)z^t + \tau\epsilon$, the network predicts the clean latent $F_\theta(z^\tau, \tau, c_s)$ and matches target velocity $\epsilon - z^t$ via $\hat{v}_\theta = (z^\tau - F_\theta)/\max(\tau, \tau_{\min})$. Dropping $c_s$ to a learnable null token with probability $p_{\mathrm{uncond}} = 0.1$ enables classifier-free guidance (CFG) alongside RAEv2's intermediate-head internal guidance (IG). Integrating from Gaussian noise at $\tau=1$ to $\tau=0$ and decoding through frozen $D$ varies common content across random seeds while holding the reference's salient subtype steady.

### Loss & Training
Stage 1 encoders minimize the unit-weighted sum $\mathcal{L}_{\mathrm{SAGE}} = \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{swap}}^G + \mathcal{L}_{\mathrm{BG\text{-}sp}} + \mathcal{L}_{\mathrm{TG\text{-}sp}} + \mathcal{L}_{\mathrm{cyc}} + \mathcal{L}_{\mathrm{lsc}} + \mathcal{L}_{\mathrm{cNCE}}$, with only the target $\ell_1$ weight $\lambda$ tuned per dataset ($\lambda = 1.0$ on Digits-ImageNet; $\lambda = 0.01$ on FFHQ and OCT-Kermany; background $\ell_2^2$ weight fixed at 1.0). Discriminator heads minimize a hinge loss alternating step-by-step with the encoders using AdamW (lr $3\times 10^{-5}$, weight decay 0.01, bfloat16, global batch size 128, or 64 on OCT) for 200 epochs on FFHQ, 3 on Digits-ImageNet, and 60 on OCT-Kermany. Stage 2 fine-tunes all DiT parameters with AdamW (cosine lr $10^{-4} \to 2\times 10^{-5}$, EMA 0.9995, effective batch size 32) for 40 epochs on FFHQ and 20 on Digits-ImageNet, sampling with 50 Euler steps, IG scale $\omega = 1.78$ over $\tau \in [0.10, 1.0]$, and CFG 1.5 on Digits-ImageNet (1.0 on FFHQ).

## Key Experimental Results

### Main Results
Table 1 summarizes reconstruction quality and unsupervised subtype discovery on Digits-ImageNet (ImageNet scenes overlaid with 10 MNIST digit subtypes) and FFHQ eyeglasses (evaluated on manually audited labels; all methods at $256\times 256$ except Double-InfoGAN at its native $128\times 128$).

| Dataset | Method | rFID ↓ | PSNR ↑ | LPIPS ↓ | BG/TG Sil. ↑ | LP Acc. ↑ | ARI / NMI ↑ |
|---------|--------|--------|--------|---------|--------------|-----------|-------------|
| Digits-ImageNet | cVAE | 151.0 | 18.33 | 0.673 | 0.006 | 0.135 | 0.001 / 0.003 |
| Digits-ImageNet | SepVAE | 162.5 | 17.50 | 0.696 | 0.006 | 0.145 | 0.009 / 0.019 |
| Digits-ImageNet | Double-InfoGAN | 171.4 | 15.97 | 0.668 | 0.013 | 0.281 | 0.001 / 0.003 |
| Digits-ImageNet | SepCLR | N/A | N/A | N/A | 0.546 | 0.180 | 0.000 / 0.001 |
| Digits-ImageNet | DINOv3 + SepCLR | N/A | N/A | N/A | 0.642 | 0.148 | 0.000 / 0.001 |
| Digits-ImageNet | **SAGE (Ours)** | **1.78** | **20.56** | **0.216** | **0.820** | **0.950** | **0.337 / 0.472** |
| FFHQ | Double-InfoGAN | 122.5 | 16.73 | 0.458 | 0.050 | 0.964 | 0.298 / 0.299 |
| FFHQ | SepCLR | N/A | N/A | N/A | 0.752 | 0.970 | 0.822 / 0.696 |
| FFHQ | DINOv3 + SepCLR | N/A | N/A | N/A | 0.551 | 0.976 | 0.915 / 0.825 |
| FFHQ | **SAGE (Ours)** | **1.65** | **23.02** | **0.163** | **0.873** | **0.983** | **0.939 / 0.865** |

Table 2 compares Stage 2 salient-conditioned generation against conditioning on the unfactorized DINOv3 latent pooled identically (Raw DINOv3 GMP). Vendi measures within-reference perceptual diversity across 16 samples (DINOv2-L features), while Cos-to-ref measures average cosine similarity to the reference image (lower indicates less background/identity copying).

| Dataset | Conditioning | Uncond. gFID ↓ | Cond. gFID ↓ | Subtype Acc. (%) ↑ | Vendi ↑ | Cos-to-ref ↓ |
|---------|--------------|----------------|--------------|--------------------|---------|--------------|
| Digits-ImageNet | Real images | – | – | 99.3 | 15.79 | – |
| Digits-ImageNet | Raw DINOv3 GMP | 8.86 | **2.40** | 27.70 | 2.65 | 0.794 |
| Digits-ImageNet | **SAGE Salient GMP** | **4.76** | 4.09 | **90.48** | **12.50** | **0.116** |
| FFHQ | Real images | – | – | 99.1 | 10.09 | – |
| FFHQ | Raw DINOv3 GMP | 16.07 | **11.17** | **98.5** | 2.32 | 0.779 |
| FFHQ | **SAGE Salient GMP** | **15.80** | 16.03 | 96.6 | **6.96** | **0.470** |

On retinal OCT (OCT-Kermany), trained strictly with normal-versus-disease labels, SAGE separates the three unseen disease subtypes (CNV, DME, DRUSEN) on the 1,000-image patient-disjoint test set with **0.960** linear-probe accuracy and **0.415 / 0.415** $k$-means ARI/NMI (reconstruction PSNR 24.55, SSIM 0.448, rFID 27.21).

### Ablation Study
Table 3 ablates each Stage 1 objective on Digits-ImageNet. Common-only rFID measures how closely $D(z_c, \mathbf{0})$ matches the underlying digit-free ImageNet photo; lower Salient ImageNet LP indicates less shared-scene leakage into $z_s$.

| Config | Full rFID ↓ | Common-only rFID ↓ | Salient Digit LP ↑ | Salient ImageNet LP ↓ | ARI / NMI ↑ | Note |
|--------|-------------|--------------------|--------------------|-----------------------|-------------|------|
| Raw $z$ (unfactorized) | 0.39 | N/A | 0.328 | N/A | 0.000 / 0.001 | Digit signal buried by scene in raw RAEv2 latent |
| **SAGE (full model)** | 1.78 | 1.89 | 0.950 | **0.045** | 0.337 / 0.472 | Cleanest salient space with minimal scene leakage |
| w/o $\mathcal{L}_{\mathrm{swap}}^G$ | 1.01 | 4.88 | 0.123 | 0.169 | 0.000 / 0.001 | Salient branch stays near zero; discovery collapses |
| w/o $\mathcal{L}_{\mathrm{TG\text{-}sp}}$ | 1.15 | 1.36 | 0.923 | 0.302 | 0.274 / 0.409 | Severe ImageNet background leakage into $z_s$ |
| w/o $\mathcal{L}_{\mathrm{cNCE}}$ | 1.29 | 1.58 | 0.950 | 0.100 | 0.348 / 0.479 | Shared-category leakage more than doubles |
| w/o $\mathcal{L}_{\mathrm{cyc}}$ | 2.84 | 3.46 | 0.951 | 0.086 | 0.360 / 0.496 | Noticeably degrades reconstruction and erasure |
| w/o $\mathcal{L}_{\mathrm{lsc}}$ | 1.82 | 2.25 | 0.953 | 0.107 | 0.361 / 0.494 | Doubles shared-content leakage into $z_s$ |

### Key Findings
- **Swap adversarial loss drives factorization; the remaining terms purify it**: Removing $\mathcal{L}_{\mathrm{swap}}^G$ drops digit probe accuracy from 0.950 to 0.123 and ARI/NMI to nearly zero, confirming $E_s$ stays collapsed near its zero initialization. Removing target $\ell_1$ sparsity, Cycle NCE, or either consistency loss leaves digit accuracy intact (0.923–0.953) but raises ImageNet scene leakage in $z_s$ from 0.045 up to 0.086–0.302.
- **Discovering finer structure and dataset label noise**: Within FFHQ sunglasses, SAGE separates Wayfarer-like thick frames ($n=168$), Aviator-like thin-rimmed lenses ($n=175$), and mixed styles ($n=390$) without style labels. It also isolates an unexpected cluster C of faces without glasses, prompting a manual audit of all 3,437 validation targets that uncovered 125 (3.64%) Azure Face API errors; 34 of 39 audited no-glasses images land in cluster C, giving $k=3$ ARI/NMI of 0.937/0.865 versus 0.453/0.550 for DINOv3 + SepCLR.
- **Factorization unlocks true controllable diversity**: Although Raw DINOv3 GMP posts lower conditional gFID, it achieves this by near-verbatim copying of the reference person or scene (Cos-to-ref 0.794/0.779; Vendi only 2.65/2.32) and frequently loses the reference digit (27.70% accuracy). Conditioning on SAGE's salient factor boosts Digits-ImageNet subtype accuracy to 90.48% while raising Vendi diversity to 12.50 (close to the real-data reference of 15.79).

## Highlights & Insights
- **Additive factorization directly in a frozen RAE spatial latent**: Bypassing scratch decoders and low-dimensional bottlenecks by splitting frozen DINOv3/RAEv2 feature maps as $z_c + z_s$ simultaneously enables semantic discovery, localized factor editing (swap, erasure, interpolation), and high-fidelity latent diffusion.
- **Reconstructions as real discriminator samples + cross-factor-only Cycle NCE**: Feeding reconstructed images as real samples stops the GAN from gaming decoder artifacts, while excluding same-factor negatives in Cycle NCE resolves the classic contrastive tension between separating factor subspaces and preserving intra-subtype clusters—a trick easily portable to other disentanglement frameworks.
- **GMP as a position-stripping bridge for sparse salient maps**: Pooling sparse spatial salient features with channel-wise GMP instead of GAP retains localized attribute cues while dropping fixed spatial coordinates, letting Stage 2 place discovered attributes naturally into novel scenes and faces.

## Limitations & Future Work
- **Clean salient factor rather than complete two-way disentanglement**: As noted in Appendix E, binary dataset labels do not uniquely determine how correlated attributes split—$z_c$ retains linearly decodable digit information (0.336, similar to 0.328 in raw $z$) even though decoding $D(z_c, \mathbf{0})$ visually erases the digit.
- **Natural-image RAE priors limit biomedical fidelity**: Because frozen RAEv2 is pretrained on natural images, reconstruction quality drops on OCT-Kermany (SSIM 0.448 vs. 0.723 on FFHQ), and Stage 2 generation is not yet evaluated on OCT; swapping in a domain-pretrained medical RAE is a natural drop-in upgrade.
- **Manual sparsity tuning and scope**: Target sparsity $\lambda$ requires per-dataset tuning (1.0 on Digits-ImageNet vs. 0.01 on FFHQ/OCT), and the framework has not yet been tested on concurrent multi-attribute targets, global non-local style shifts, or 3D volumetric medical scans such as brain MRI.

## Related Work & Insights
- **vs SepCLR / DINOv3 + SepCLR**: SepCLR compresses salient factors into a 32-D vector without a decoder; even when equipped with the exact same frozen DINOv3 backbone and Transformer encoders (DINOv3 + SepCLR), it fails to separate Digits-ImageNet subtypes (LP 0.148 vs. 0.950) and cannot reconstruct, edit, or generate images, highlighting the impact of SAGE's spatial additive decomposition and cycle objectives.
- **vs cVAE / SepVAE / Double-InfoGAN**: Earlier generative CA models train decoders from scratch over low-dimensional vectors, producing blurry natural-image reconstructions (rFID 122–197) and leaking shared content into salient decodings; SAGE leverages frozen foundation RAEs to push rFID below 2 while keeping local geometry sharp.
- **vs RCG (Representation-Conditioned Generation) & Prompt-Based Editing**: RCG conditions on unfactorized self-supervised representations and therefore copies reference scenes and identities, while text-guided editing requires known, nameable attributes. SAGE fills the gap by conditioning generation on an unsupervisedly discovered salient exemplar.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Factorizing a frozen RAE spatial latent for contrastive analysis and linking it directly to salient-conditioned flow matching cleanly unifies discovery, editing, and prompt-free generation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic natural scenes, real faces (with a thorough manual label audit), and clinical OCT across discovery, editing, generation diversity, and ablations; only Stage 2 generation on OCT is missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, transparent discussion of limitations (residual info in $z_c$ and medical reconstruction gap), and thorough reproducibility details in the appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, reusable paradigm for label-free subtype discovery and exemplar-based synthesis in both computer vision and scientific/medical imaging.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Learning from Semantic Dictionaries: Discriminative Codebook Contrastive Learning for Unified Visual Representation and Generation](../../CVPR2026/self_supervised/learning_from_semantic_dictionaries_discriminative_codebook_contrastive_learning.md)
- [\[CVPR 2026\] Beyond the Static World: Continual Category Discovery under Visual Drift](../../CVPR2026/self_supervised/beyond_the_static_world_continual_category_discovery_under_visual_drift.md)
- [\[CVPR 2026\] Scaling Dense Event-Stream Pretraining from Visual Foundation Models](../../CVPR2026/self_supervised/scaling_dense_event-stream_pretraining_from_visual_foundation_models.md)
- [\[ECCV 2024\] MarineInst: A Foundation Model for Marine Image Analysis with Instance Visual Description](../../ECCV2024/self_supervised/marineinst_a_foundation_model_for_marine_image_analysis_with_instance_visual_des.md)
- [\[NeurIPS 2025\] Foundation Models for Scientific Discovery: From Paradigm Enhancement to Paradigm Transition](../../NeurIPS2025/self_supervised/foundation_models_for_scientific_discovery_from_paradigm_enhancement_to_paradigm.md)

</div>

<!-- RELATED:END -->
