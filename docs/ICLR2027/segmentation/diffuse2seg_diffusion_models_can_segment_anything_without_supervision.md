---
title: >-
  [Paper Note] Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision
description: >-
  [ICLR 2027][Segmentation][Unsupervised Instance Segmentation] Diffuse2Seg repurposes frozen Stable Diffusion 2 self-attention with edge-preserving p-Laplacian prompt propagation and two-round crop self-training to generate dense multi-granular masks, outperforming UnSAM by 4.3-7.1 p.p. across five domains.
tags:
  - ICLR 2027
  - Segmentation
  - Unsupervised Instance Segmentation
  - Diffusion Models
  - Open-World Entity Segmentation
date: 2026-12-19
content_hash: 7cfca8cb868e2b26
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/) for clean math rendering, diagrams, and cross-venue search.

# Diffuse2Seg: Diffusion Models Can Segment Anything Without Supervision

**Conference**: ICLR 2027  
**arXiv**: [2609.06491](https://arxiv.org/abs/2609.06491)  
**OpenReview**: [https://openreview.net/forum?id=JOTNFTxGnP](https://openreview.net/forum?id=JOTNFTxGnP)  
**Area**: Segmentation  
**Keywords**: Unsupervised Instance Segmentation, Open-World Entity Segmentation, Diffusion Models, Self-Attention Graph Propagation, Multi-Granular Pseudo-Labels  
**Web**: [https://en.papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/](https://en.papernotes.org/ICLR2027/segmentation/diffuse2seg_diffusion_models_can_segment_anything_without_supervision/)  

## TL;DR
Diffuse2Seg repurposes frozen text-to-image diffusion self-attention via edge-preserving non-linear $p$-Laplacian point-prompt propagation and hierarchical agglomerative clustering to automatically generate dense, multi-granular instance pseudo-labels without supervision or retraining, then distills them into a lightweight Mask2Former via two-round crop-refined self-training, beating UnSAM by 4.3-7.1 p.p. in cross-domain pseudo-label $\mathrm{AR}_{1000}$ and setting new unsupervised and semi-supervised SOTA on open-world entity segmentation.

## Background & Motivation
Open-world entity segmentation aims to partition an image into all coherent visual entities across multiple granularities—from countable foreground "things" and amorphous background "stuff" to fine-grained object parts—without being restricted to a closed taxonomy. SAM established a strong standard through its SA-1B data engine of 11M images and over 1B annotated masks, but multi-round manual annotation is expensive and hard to scale. To remove human supervision, prior unsupervised instance segmentation methods such as CutLER, SOHES, and UnSAM extract graph cuts or hierarchical clusters from self-supervised ViT representations like DINO. However, discriminative self-supervised features are inherently biased toward salient foreground objects ("things"); for instance, the prior state of the art UnSAM relies on an ImageNet-pretrained CutLER detector to propose coarse objects before splitting them into parts, meaning any missed object or low-objectness stuff region—along with all of its sub-parts—is lost completely.

In parallel, text-to-image diffusion models must internalize global scene composition, contextual relationships, and fine spatial boundaries in order to synthesize coherent images from noise, making their internal self-attention naturally cover both stuff and things. Yet existing training-free diffusion segmentation methods fall short of automatic multi-granular entity labeling: DiffSeg and DiffCut emphasize semantic clustering and suffer from cross-domain instability or single-level granularity, while M2N2 extracts instance masks directly from diffusion attention but requires interactive user clicks and yields only one granularity per prompt.

This paper adapts SAM's recipe—automatic mask generation from a point grid followed by multi-round self-training—into a purely unsupervised diffusion-feature pipeline using a frozen Stable Diffusion 2 (SD2) UNet. **Core idea: aggregate high-resolution self-attention from a single denoising step of SD2 into a token affinity graph, propagate an equidistant grid of point prompts via edge-preserving non-linear $p$-Laplacian regularization into soft object maps, consolidate them into dense multi-granular pseudo-labels through multi-threshold symmetric-KL clustering and deduplication, and distill them into a lightweight Mask2Former with two-round parent-crop self-training that also serves as a label-efficient semi-supervised initialization.**

## Method

### Overall Architecture
Diffuse2Seg requires no retraining of the diffusion backbone and runs in three sequential stages. First, it encodes an input image with the frozen SD2 VAE and performs a single denoising forward pass to aggregate multi-layer, highest-resolution UNet decoder self-attention into a single token-to-token affinity matrix. Second, it places an equidistant grid of one-hot point prompts on the latent grid, propagates them in parallel via edge-preserving non-linear $p$-Laplacian smoothing to form soft object maps, and converts those maps into full-resolution, multi-granular instance pseudo-labels through hierarchical clustering, connected-component isolation, area-sorted NMS, and optional boundary refinement. Third, it trains a lightweight Mask2Former (ResNet-50 backbone) on the generated pseudo-labels for two rounds, where the second round enriches fine-grained details via parent-crop re-inference. The resulting unsupervised checkpoint can further be frozen at the encoder and decoder-fine-tuned on small labeled sets as Diffuse2Seg-Semi.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image (1120×1120)"] --> B["Single-Step Self-Attention Extraction<br/>SD2 VAE encode + t=150 single-step denoise<br/>Aggregate highest-res decoder attention"]
    B --> C["Edge-Preserving p-Laplacian Propagation<br/>Parallel propagation of equidistant grid prompts<br/>into soft object maps"]
    C --> D["Multi-Granular Merging & Post-Processing<br/>Symmetric-KL clustering → Connected components<br/>→ Area-descending NMS"]
    D --> E["Two-Round Self-Training & Crop Refinement<br/>Round 1 initial training → Round 2 parent-crop<br/>child mask enrichment"]
    E --> F["Lightweight Mask2Former<br/>Zero-shot entity seg / Semi-supervised FT"]
```

### Key Designs

**1. Single-Step Self-Attention Extraction: obtaining a class-agnostic affinity graph without retraining**

Multi-step reverse diffusion is computationally prohibitive for dataset-scale labeling, while Diffusion Transformer (DiT) backbones downsample VAE latents more aggressively and lose small objects. Diffuse2Seg therefore uses the UNet-based SD2 model and resizes input images to $1120\times 1120$ (latent grid $140\times 140$), slightly beyond SD2's native training resolution. The image is encoded by the VAE without adding forward noise and passed through a single UNet denoising step at an early timestep $t=150$ using null text embeddings. Using an early timestep preserves fine textures and local spatial boundaries needed for multi-granular instances rather than collapsing into coarse global semantics, and omitting text prompts keeps the extracted image-to-image self-attention strictly class-agnostic.

To preserve spatial detail, only the first two self-attention layers at the highest resolution of the UNet decoder are cached. Each layer is averaged across attention heads and combined with fixed weights ($w_1=0.85, w_2=0.15$) into a single $N\times N$ affinity matrix $\mathbf{A}$, followed by temperature sharpening with $\tau_{\mathrm{att}}=0.55$. This condenses the generative model's spatial grouping of both foreground objects and background regions into one reusable graph representation.

**2. Edge-Preserving $p$-Laplacian Propagation: turning sparse self-attention into dense soft object maps**

Although diffusion self-attention concentrates on semantically coherent regions and drops sharply across object boundaries, raw attention matrices are too sparse for direct thresholding (as in ProMerge), which yields fragmented masks. Diffuse2Seg treats $\mathbf{A}$ as a weighted graph, initializes an equidistant grid of one-hot point prompts $\mathbf{f}^0 \in \mathbb{R}_+^N$ with spacing $s=6$ on the latent grid, and solves a non-local $p$-Laplacian graph regularization objective for all prompts in parallel:

$$E_A^p(\mathbf{f}, \mathbf{f}^0, \lambda) = \frac{1}{p}\sum_{i=1}^{N}\left(\sum_{j=1}^{N} A_{ij}(f_j - f_i)^2\right)^{p/2} + \frac{\lambda}{2}\|\mathbf{f} - \mathbf{f}^0\|_2^2$$

The first term diffuses the prompt signal across high-affinity neighbors while the second weakly anchors the solution to the initial seed ($\lambda = 1\times 10^{-5}$). Setting $p=2$ reduces to linear diffusion, which bleeds across weak boundaries; choosing $p < 2$ ($p=1.6$ to balance recall and precision) non-linearly throttles diffusion where attention gradients are large, allowing prompts to fill object interiors while halting cleanly at edges. The objective is minimized via vectorized Gauss-Jacobi iterations until the squared update norm drops below $\tau_{\mathrm{prop}} = 10^{-4}$, yielding crisp, continuous soft object maps.

**3. Multi-Granular Merging & Post-Processing: consolidating redundant soft maps into hierarchical instances**

Nearby grid prompts often converge to overlapping regions, and a single soft map does not explicitly separate parts from whole objects. Each soft map is normalized into a probability distribution $\mathbf{p}_k = \mathbf{f}_k / \sum_i f_{k,i}$, and pairwise dissimilarity between prompts is measured using the symmetric Kullback-Leibler (KL) divergence:

$$d_{\mathrm{KL}}(\mathbf{p}_{(k)}, \mathbf{p}_{(k')}) = \frac{1}{2}\Big(D_{\mathrm{KL}}(\mathbf{p}_{(k)} \parallel \mathbf{p}_{(k')}) + D_{\mathrm{KL}}(\mathbf{p}_{(k')} \parallel \mathbf{p}_{(k)})\Big)$$

Average-linkage agglomerative clustering is run on the resulting distance matrix, and the dendrogram is cut at $L=6$ log-spaced thresholds in $[0.186, 2.99]$: smaller thresholds yield finer clusters that isolate parts and small objects, while larger thresholds merge regions into whole instances and broad stuff areas. Within each cluster at each level, constituent distributions are averaged, upsampled to the original image resolution, and converted to a discrete label map via pixel-wise $\arg\max$. Connected-component labeling then separates spatially disjoint instances of the same cluster, and regions smaller than $100$ pixels are discarded. Finally, candidates across all six levels are deduplicated via area-descending non-maximum suppression ($\tau_{\mathrm{IoU}}=0.9$, capped at $N_{\max}=1000$ masks per image) to remove duplicates while keeping nested multi-granular masks, with optional CascadePSP boundary refinement (capped at crop side $L_{\max}=480$ for speed).

**4. Two-Round Self-Training & Crop Refinement: overcoming latent resolution limits with a lightweight student**

Running the diffusion model at test time is costly, and SD2's latent resolution inevitably misses very small objects and intricate parts. Inspired by SAM's multi-round data engine, Diffuse2Seg distills the pseudo-labels into a lightweight Mask2Former with a DINO-initialized ResNet-50 backbone ($2,000$ queries, $1024\times 1024$ input). Round 1 trains directly on the generated pseudo-labels using hierarchical copy-paste augmentation (pasting small objects below $4096$ pixels with probability $0.8$) to boost small-instance diversity. In the optional detector-augmented setting, CutLER proposals (confidence $>0.1$) are mixed stochastically per iteration (50% both sources, 20% CutLER only, 30% Diffuse2Seg only).

Round 2 applies a "Predict-and-Conquer" enrichment pass that never depends on CutLER. The Round 1 model first infers on the full image; top-$k$ predictions above confidence $\theta$ with area fraction in $[0.003, 0.30]$ and pairwise IoU $\le 0.30$ are selected as parent regions. Each parent is padded by 5%, cropped, resized to $1024\times 1024$, and re-inferred by the Round 1 model to discover fine-grained child masks. A child prediction is retained only if its containment within its parent satisfies $\mathrm{area}(\mathrm{child}\cap\mathrm{parent}) / \mathrm{area}(\mathrm{child}) \ge 0.70$, preventing re-detection of the parent itself. Surviving global and crop masks are merged into the Round 1 pool—replacing any original mask with IoU $> \tau_{\mathrm{merge}}=0.5$ and appending the rest—and used to fine-tune the student on 0.1M refined images.

### Loss & Training
Mask2Former is trained with a class-agnostic instance segmentation loss:

$$\mathcal{L} = \lambda_{\mathrm{dice}}\,\mathcal{L}_{\mathrm{dice}} + \lambda_{\mathrm{bce}}\,\mathcal{L}_{\mathrm{bce}} + \lambda_{\mathrm{cls}}\,\mathcal{L}_{\mathrm{cls}}$$

where $\mathcal{L}_{\mathrm{dice}}$ and $\mathcal{L}_{\mathrm{bce}}$ supervise mask quality and $\mathcal{L}_{\mathrm{cls}}$ learns binary objectness, weighted by $\lambda_{\mathrm{cls}}=2$ and $\lambda_{\mathrm{dice}}=\lambda_{\mathrm{bce}}=5$. Training uses AdamW (learning rate $5\times 10^{-5}$, backbone multiplier $0.1$, weight decay $0.05$, gradient clipping $0.01$, batch size $16$ on 4 A100 GPUs for $\approx 8$ epochs per budget). For semi-supervised Diffuse2Seg-Semi, the Round 2 unsupervised checkpoint trained at the 4% SA-1B budget is loaded, **the ResNet-50 encoder is frozen to preserve open-world generalization, and only the Mask2Former decoder is fine-tuned** on 100 to 10k labeled SA-1B images.

## Key Experimental Results

### Main Results
All pseudo-label hyperparameters are tuned once on a held-out 1k SA-1B split and frozen across five diverse domains (evaluated without post-processing using class-agnostic $\mathrm{AR}_{1000}$). Among training-free label generators, Diffuse2Seg ranks first on every benchmark, outperforming UnSAM by 4.3-7.1 p.p. and even surpassing the 1.3M-image trained CutLER on SA-1B, EntitySeg, and PACO.

| Method | Backbone | SA-1B | ADE20K | EntitySeg | UVO | PACO |
|--------|----------|-------|--------|-----------|-----|------|
| CutLER (trained ref.) | DINO R50 | 17.0 | 24.8 | 22.1 | 32.3 | 10.7 |
| SOHES (DINO) | DINO ViT-B/8 | 11.0 | 11.6 | 11.6 | 19.3 | 5.2 |
| UnSAM (DINO) | DINO ViT-B/8 | 16.4 | 16.0 | 19.3 | 22.8 | 9.3 |
| DiffSeg (Diffusion) | SD2 | 16.0 | 14.1 | 17.5 | 18.9 | 9.8 |
| M2N2 (Diffusion) | SD2 | 9.7 | 18.9 | 19.7 | 29.7 | 9.6 |
| **Diffuse2Seg (Ours)** | **SD2** | **20.7** | **22.5** | **23.8** | **29.9** | **13.6** |

Zero-shot instance segmentation results ($\mathrm{AR}_{1000}$) after training Mask2Former on SA-1B pseudo-labels and evaluating on Things (COCO/LVIS), Stuff+Things (ADE20K/EntitySeg/SA-1B), and Parts (PACO):

| Method | Detector | # Images | Things (COCO / LVIS / Avg.) | Stuff+Things (ADE / Entity / SA-1B / Avg.) | Parts (PACO) |
|--------|----------|----------|-----------------------------|--------------------------------------------|--------------|
| SAM (supervised ref.) | None | 11M | 49.6 / 46.1 / 47.9 | 45.8 / 45.9 / 60.8 / 50.8 | 18.1 |
| CutLER | None | 1.3M | 28.1 / 20.2 / 24.2 | 26.3 / 23.1 / 17.0 / 22.1 | 8.9 |
| SOHES | None | 0.2M | 30.5 / 29.1 / 29.8 | 31.1 / 33.5 / 33.3 / 32.6 | 17.1 |
| **Diffuse2Seg (Ours)** | **None** | **0.1M** | **37.4 / 36.9 / 37.2** | **37.6 / 39.7 / 43.5 / 40.3** | **27.1** |
| UnSAM | CutLER | 0.1M | 40.5 / 37.7 / 39.1 | 35.7 / 39.6 / 41.9 / 39.1 | 27.5 |
| **Diffuse2Seg (Ours)** | **CutLER** | **0.1M** | **41.0 / 38.7 / 39.9** | **39.8 / 42.2 / 45.5 / 42.5** | **28.9** |
| UnSAM | CutLER | 0.4M | 42.0 / 40.5 / 41.3 | 39.1 / 41.1 / 44.8 / 41.7 | 29.7 |
| **Diffuse2Seg (Ours)** | **CutLER** | **0.4M** | **42.2 / 40.0 / 41.1** | **40.5 / 43.2 / 47.8 / 43.8** | **29.8** |

In the semi-supervised evaluation against a strong fully supervised reference trained from scratch on 100k labeled SA-1B images (51.1 mean AR across domains, vs. 44.4 for SAM), decoder-only fine-tuning of Diffuse2Seg-Semi recovers **93.5%** of the 100k supervised performance with just **100** labeled images (vs. 90.7% for UnSAM), matches the 100k supervised reference at **5k** images, and surpasses it by **+1.4 p.p.** at **10k** images.

### Ablation Study
Impact of supervision sources at a 0.1M SA-1B image budget ($\mathrm{AR}_{1000}$):

| Config | Things (COCO / LVIS) | Stuff+Things (ADE / Entity / SA-1B) | Parts (PACO) | Note |
|--------|----------------------|-------------------------------------|--------------|------|
| Diffuse2Seg global labels | 35.6 / 35.0 | 36.0 / 38.2 / 39.8 | 25.8 | Already beats SOHES across all groups |
| + Crop labels | 37.4 / 36.9 | 37.6 / 39.7 / 43.5 | 27.1 | +3.7 p.p. on SA-1B, +1.3 p.p. on PACO |
| + CutLER mixing | 41.0 / 38.7 | 39.8 / 42.2 / 45.5 | 28.9 | +3.6 p.p. on COCO, +2.5 p.p. on EntitySeg |

Key post-processing and self-training ablations:

| Ablation Axis | Setting Sweep | SA-1B / Zero-Shot $\mathrm{AR}_{1000}$ | Note |
|---------------|---------------|------------------------------------------|------|
| Hierarchy levels $L$ | 3 → 5 → 6 | 16.3 → 17.7 → 18.1 | More levels capture broader granularity |
| Cross-level NMS $\tau_{\mathrm{IoU}}$ | 0.5 → 0.7 → 0.8 → 0.9 | 15.4 → 17.0 → 17.8 → 18.5 | Conservative 0.9 preserves nested masks |
| Stage 2 self-training (w/ CutLER, 0.1M) | Stage 1 → Stage 2 (global) → Stage 2 (+crop) | Stuff+Things: 40.3 → 40.7 → 42.5 | Global-only adds +0.4; crop adds +2.2 |

### Key Findings
- **Data and backbone efficiency without a detector**: Trained purely on diffusion pseudo-labels, Diffuse2Seg beats SOHES by +7.4, +7.7, and +10.0 p.p. on Things, Stuff+Things, and Parts using half the training images (0.1M vs. 0.2M) and a much smaller backbone (ResNet-50 vs. ViT-B). On EntitySeg, it comes within 2.7 p.p. of supervised SAM trained on 11M images.
- **Clear complementarity between diffusion and CutLER**: On SA-1B pseudo-labels, Diffuse2Seg dominates large objects ($\mathrm{AR}_L=38.9$ vs. UnSAM's 26.0) while trailing on small objects ($\mathrm{AR}_S=2.6$ vs. 5.7) due to VAE latent resolution. Mixing with CutLER proposals combines both strengths, outperforming UnSAM on Stuff+Things by +3.4, +2.6, and +2.1 p.p. across 1%, 2%, and 4% SA-1B budgets.
- **Precision-recall trade-off in diffusion hyperparameters**: Recall—especially for small objects—degrades monotonically at larger denoising timesteps $t$, making $t=150$ a sweet spot that peaks mAP while keeping strong mAR. Likewise, smaller $p$ boosts recall (peaking at $p=1.2$) at the cost of noisy fragments, whereas $p=1.6$ maximizes mAP and yields cleaner student supervision.

## Highlights & Insights
- **Non-local $p$-Laplacian propagation unlocks sparse diffusion self-attention**: Rather than clustering raw attention or applying fragile thresholds, framing diffusion self-attention as a weighted graph with edge-stopping $p<2$ regularization turns grid prompts into clean, dense soft masks without any training.
- **Parent-crop self-training directly remedies latent downsampling**: Ablations show that UnSAM-style global-only Round 2 self-training barely helps (+0.4 p.p.), whereas re-inferring padded parent crops with a strict $\tau_{\mathrm{cont}}=0.70$ containment filter recovers missing parts and small objects (+2.2 p.p.) with zero external detector dependency.
- **Frozen-encoder semi-supervised transfer**: Keeping the unsupervised ResNet-50 encoder frozen and fine-tuning only the Mask2Former decoder reaches 93.5% of 100k fully supervised performance with 100 images and surpasses it at 5k-10k images, demonstrating high practical leverage for low-label domains.
- **Transferable blueprint**: The decoupled pipeline (single-step affinity extraction → $p$-Laplacian grid propagation → symmetric-KL hierarchical clustering) can naturally extend to video diffusion models for unsupervised video object segmentation or incorporate cross-attention for open-vocabulary multi-granular masks.

## Limitations & Future Work
- **Small-object recall constrained by latent resolution**: Because SD2 operates on downsampled VAE latents, raw pseudo-label recall on small instances remains lower than detector-based pipelines ($\mathrm{AR}_S=2.6$ vs. UnSAM's 5.7 on SA-1B), relying on copy-paste augmentation, crop refinement, or CutLER mixing to close the gap.
- **Texture sensitivity causing over-segmentation of large stuff**: Early denoising features encode both semantics and fine texture, which can over-segment uniform large regions such as the sky; integrating objectness ranking or coarse-to-fine merging from SSL literature is a promising fix.
- **Backbone scope and runtime accounting**: Experiments focus exclusively on SD2 UNet (excluding DiT architectures such as SD3/FLUX due to stronger VAE downsampling and parameter cost), and the paper omits wall-clock per-image pseudo-labeling runtime comparisons against UnSAM and SOHES.

## Related Work & Insights
- **vs UnSAM (NeurIPS 2024)**: UnSAM combines DINO features with an ImageNet-pretrained CutLER detector in a divide-and-conquer pipeline, excelling on foreground things and small objects but losing coverage whenever CutLER misses objects or under-scores background stuff. Diffuse2Seg replaces this with diffusion self-attention for dense stuff+things coverage without a detector, and beats UnSAM by 2.1-3.4 p.p. on Stuff+Things when paired with the same CutLER proposals.
- **vs DiffSeg (CVPR 2024) & M2N2 (CVPR 2025)**: Both also exploit frozen SD2 attention without training, but DiffSeg lacks an edge-preserving propagation step and degrades sharply across domains (up to 11.0 p.p. behind Diffuse2Seg on UVO), whereas M2N2 requires user clicks and outputs only a single granularity per prompt. Diffuse2Seg bridges both gaps via $p$-Laplacian grid propagation and multi-threshold symmetric-KL clustering.
- **vs SOHES (ICLR 2024)**: SOHES is the strongest prior detector-free baseline, using global and local DINO ViT-B clustering; Diffuse2Seg outperforms it by +7.4 to +10.0 p.p. across all benchmark groups with half the training images and a smaller ResNet-50 encoder.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First to pair frozen diffusion self-attention with edge-preserving $p$-Laplacian grid propagation and parent-crop self-training for unsupervised multi-granular entity segmentation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across five cross-domain pseudo-label benchmarks, six zero-shot segmentation datasets, semi-supervised scaling curves, and comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, complete algorithms and hyperparameter documentation, though wall-clock pseudo-labeling runtime comparisons are missing.
- Value: ⭐⭐⭐⭐⭐ Demonstrates strong generative priors for open-world stuff+things segmentation and remarkably label-efficient semi-supervised transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] Can Generative Geospatial Diffusion Models Excel as Discriminative Geospatial Foundation Models?](../../ICCV2025/segmentation/can_generative_geospatial_diffusion_models_excel_as_discriminative_geospatial_fo.md)
- [\[ECCV 2024\] Diffusion Models for Open-Vocabulary Segmentation](../../ECCV2024/segmentation/diffusion_models_for_open-vocabulary_segmentation.md)
- [\[ICLR 2026\] SAM 3: Segment Anything with Concepts](../../ICLR2026/segmentation/sam_3_segment_anything_with_concepts.md)
- [\[ICML 2026\] Segment Anything with Robust Uncertainty-Accuracy Correlation](../../ICML2026/segmentation/segment_anything_with_robust_uncertainty-accuracy_correlation.md)
- [\[AAAI 2026\] Segment Anything Across Shots: A Method and Benchmark](../../AAAI2026/segmentation/segment_anything_across_shots_a_method_and_benchmark.md)

</div>

<!-- RELATED:END -->
