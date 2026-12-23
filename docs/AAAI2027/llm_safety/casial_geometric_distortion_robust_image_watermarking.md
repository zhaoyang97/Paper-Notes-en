---
title: >-
  [Paper Note] CASIAL: Geometric Distortion Robust Image Watermarking
description: >-
  [AAAI 2027][Safety][Image Watermarking] CASIAL spreads cover-aware watermark evidence and aggregates it with spatial attention, reaching 99.40% mean bit accuracy on the reported white-box benchmark.
tags:
  - AAAI 2027
  - Safety
  - Image Watermarking
  - Geometric Robustness
  - Spatial Attention
date: 2026-12-09
content_hash: 51101f0086fa150a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/casial_geometric_distortion_robust_image_watermarking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/casial_geometric_distortion_robust_image_watermarking/) for clean math rendering, diagrams, and cross-venue search.

# CASIAL: Geometric Distortion Robust Image Watermarking

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2607.26729](https://arxiv.org/abs/2607.26729)  
**Area**: Safety  
**Keywords**: image watermarking, geometric robustness, spatial attention, perceptual masking  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/casial_geometric_distortion_robust_image_watermarking/](https://en.papernotes.org/AAAI2027/llm_safety/casial_geometric_distortion_robust_image_watermarking/)  

## TL;DR

CASIAL uses cover-aware spreading to distribute watermark evidence and spatial attention to aggregate displaced evidence, achieving 99.40% mean bit accuracy across 16 white-box distortions while retaining a digital-image PSNR of 40.82 dB.

## Background & Motivation

Image watermarking embeds bits with minimal visible change so that they can later be read for copyright verification or provenance tracing. Methods such as HiDDeN apply differentiable distortions between the encoder and decoder to learn tolerance to compression or noise. Geometric changes do more than perturb pixel values: missing regions erase the evidence they contained, whereas spatial desynchronization moves usable evidence away from the positions where the decoder expects it. A decoder can fail in both cases, but for different reasons.

Broadcasting the message across the image widens coverage, but injecting the same cover-independent representation everywhere can burden smooth backgrounds with redundant changes. Even when the signal is broadly distributed, a decoder that relies on fixed spatial layouts may struggle to combine evidence after a warp. The challenge is therefore not merely to add more training distortions, but to redesign how the watermark is laid out and how it is read.

**Core Idea: use the content of the entire cover to represent each bit, then aggregate evidence according to its spatial context rather than requiring it to remain at its original coordinates.**

## Method

### Overall Architecture

At embedding time, a variational autoencoder (VAE) maps the cover image into a latent representation. Cover-aware spreading (CAS) converts the bit string into message features with the same spatial dimensions. Invariance alignment learning (IAL) fuses content and message features and helps produce a raw watermarked image, after which perceptual residual attenuation adjusts where changes appear.

At readout, another VAE extracts features from the image to be checked, decoder-side IAL gathers displaced evidence, and a readout head predicts message bits rather than restoring the image. Dashed edges show the simulated distortion and bit supervision used only during training; readout starts directly from the image to be checked.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Cover image and bits"] --> B["Cover-aware spreading"]
    B --> C["Invariance alignment learning<br/>encoding side"]
    C --> D["Perceptual residual attenuation"]
    D --> W["Watermarked image"]
    W -. Simulated training distortion .-> E["Image to check"]
    E --> F["Invariance alignment learning<br/>decoding side"]
    F --> G["Predicted message bits"]
    A -. Training bit supervision .-> G
```

### Key Designs

**1. Cover-aware spreading: each bit selects a full spatial feature map**

The encoder-side VAE represents an image of height $H$ and width $W$ at a latent resolution of $H/4$ by $W/4$. Two separate IAL blocks produce candidates for zero and one from the same cover features. All bits share this pair of candidate maps rather than learning separate extractors for each position. For the $k$-th bit $m_k$, a parameter-free gate selects one of the two:

$$
S_k = (1-m_k)F^{(0)} + m_k F^{(1)}.
$$

CAS concatenates the selected maps along the channel dimension in bit order, then uses an IAL block to return the stack to the channel width of the cover features. Each watermark bit selects cover-derived evidence across the entire latent feature map rather than being written at a fixed location. Bit positions are distinguished by concatenation order, while the spatial shape follows the input. This is a content-adaptive redundant representation, not a claim that each pixel independently carries the full message.

**2. Invariance alignment learning: weight evidence using spatial context**

On the encoding side, IAL fuses the concatenated cover and CAS message features before the VAE decoder maps them back to image space. The resulting image-space features are concatenated with the original cover, and a final encoder-side IAL block produces the raw watermarked image. The cover therefore both determines the bit candidates and helps turn the joint representation into changes that can be written into the image.

On the decoding side, a second VAE first extracts features from the image to be checked. IAL uses spatial attention to exchange information across positions, reducing dependence on fixed coordinates. A VAE decoder, adaptive spatial average pooling, and a linear layer then produce a fixed-length message prediction. Alignment here means aggregating evidence more reliably under geometric changes, not estimating and inverting a spatial transform on the input. The paper does not establish exact invariance to arbitrary transformations.

**3. Perceptual residual attenuation: control where small changes appear**

The encoder subtracts the cover from the raw watermarked image to obtain a residual, scales the residual pointwise with a cover-derived just-noticeable-difference (JND) mask, then adds it back to the cover. A change in a smooth background can be more visible than an equally large change in a textured region, so a constraint on average distortion alone does not determine where to put the residual.

This step redistributes embedding strength and does not align evidence at readout. In supplementary Table S6, the two settings have similar PSNR but markedly different SSIM and LPIPS, demonstrating that perceptual masking and image-wide pixel error are distinct concerns.

### A Worked Example

For the default 64-bit message, the cover first produces two spatial candidate maps. If the first bit is zero, the first channel group uses the zero candidate; if the next bit is one, the second group uses the one candidate. Fusion therefore acts on 64 ordered groups of full-image features, not 64 predetermined image blocks.

If only part of the image remains, the reader does not reconstruct the original. CAS lets the remaining region carry evidence for multiple bits, and IAL exchanges information across positions before pooling. Success is measured by the predicted bits, not by whether the missing content can be reconstructed.

### Loss & Training

The image loss is the mean squared error between the cover and final watermarked image. The message loss is the mean squared error between the source bits and the predictions after distortion. The reported objective uses these two terms rather than adding a separate loss that matches clean and distorted features point by point.

$$
\mathcal{L}_{\mathrm{Total}} = \lambda_1\mathcal{L}_{\mathrm{Image}} + \lambda_2\mathcal{L}_{\mathrm{Message}}.
$$

The supplement reports training on MS-COCO and testing on USC-SIPI by default, using $128\times128$ images, a 64-bit message, $\lambda_1=20$, and $\lambda_2=1$. Adam uses a learning rate of $10^{-5}$. The 11 main baselines are retrained with the same distortion settings, resolution, and message length. Differentiable white-box distortions are used in training; black-box style edits are held out for transfer evaluation.

## Key Experimental Results

### Main Results

ACC is the proportion of correctly recovered bits, not the fraction of messages recovered in full. Higher PSNR and SSIM and lower LPIPS are better; these metrics compare the images before and after embedding, not the quality of restoration after distortion. The table selects aggregate results from Tables 1–3 and chooses the baseline separately for each row.

| Condition | Metric | CASIAL | Best baseline in table | Difference |
|---|---|---:|---|---:|
| Digital watermarked image | PSNR | 40.82 dB | FIN: 37.12 dB | +3.70 dB |
| Digital watermarked image | SSIM | 0.9779 | MBRS (Spread): 0.9750 | +0.0029 |
| Digital watermarked image | LPIPS | 0.0074 | MBRS (Spread): 0.0093 | −0.0019 |
| 16 white-box distortions | Mean ACC | 99.40% | ChunkySeal: 94.46% | +4.94 percentage points |
| 5 black-box style distortions | Mean ACC | 99.55% | ChunkySeal: 98.30% | +1.25 percentage points |

Across the six geometric transformations in Table 2, the lowest bit accuracy for CASIAL is 98.44%. This does not imply a lead on every transformation, nor is the lowest observed value a real-world guarantee.

### Ablation Study

Table 4 evaluates CAS and IAL. Table S6 reports the JND comparison separately on COCO-test without hard PSNR clipping; the two tables are not one controlled decomposition on a single dataset.

| Source | Config | PSNR | SSIM | LPIPS | Mean ACC |
|---|---|---:|---:|---:|---:|
| Table 4 | Full model | 40.82 dB | — | — | 99.40% |
| Table 4 | Without CAS | 38.85 dB | — | — | 76.46% |
| Table 4 | Without IAL | 39.96 dB | — | — | 79.97% |
| Table S6 | Without JND | 40.79 dB | 0.9673 | 0.0202 | 99.82% |
| Table S6 | With JND | 40.82 dB | 0.9779 | 0.0074 | 99.40% |

### Key Findings

- On mean ACC in Table 4, removing CAS costs 22.94 percentage points, while removing IAL costs 19.43 points. This supports complementary roles but does not establish that the overall differences are independent contributions.
- JND chiefly improves SSIM and lowers LPIPS; mean ACC in that comparison is instead 0.42 percentage points lower. Nearly identical PSNR conceals the difference in perceptual quality.
- The five input shapes in Table S2 yield mean ACC of 99.40%–99.99%. The six additional unseen operators in Table S4 average 98.48%, with 91.00% for perspective, while screen–camera capture yields 90.45% in Table S5. These are separate protocols, not a single generalization score.

## Highlights & Insights

- Separating missing information from coordinate misalignment gives the writer and reader distinct jobs. The writer determines where evidence is likely to survive; the reader determines how to combine evidence that remains.
- The single-bit comparison in Figure 4 distinguishes broad residual coverage from residual patterns that change with the cover. The decoder attention comparison in Figure 5 provides qualitative evidence of spatial aggregation, not a proof of mechanism.
- Table S6 illustrates what pixel error misses about visibility. Reporting both pixel and perceptual metrics better describes the cost of the watermark residual than reporting PSNR alone.

## Limitations & Future Work

- The text cache provides numerical summaries and captions but not the figures themselves. The discussion of residual and attention maps is therefore limited to the authors’ captions and interpretation.
- The default payload and resolution are fixed. Varying input shape is not a joint evaluation of capacity, runtime cost, and fidelity; higher-resolution studies should also measure attention and message-fusion costs.
- Bit accuracy does not establish the false-positive rate, full-message success rate, or choice of decision threshold for provenance verification. Paired tests across devices and datasets could report true and false positives alongside full-message accuracy.

## Related Work & Insights

- **vs VideoSeal / ChunkySeal**: These baselines broadcast the message across spatial positions, whereas CASIAL uses bits to select candidates derived from the cover. Broadcasting can also spread evidence widely; CASIAL makes the form of that evidence depend on the input.
- **vs DWSF**: DWSF uses block redundancy, explicit synchronization, and message fusion, whereas CASIAL aggregates in feature space using attention. Table S3 reports DWSF at its native payload and image size, so the comparison is not strictly matched.

## Rating

- Novelty: 4/5. Bit-controlled selection combines full-spatial spreading with cover conditioning.
- Experimental Thoroughness: 4/5. Comparisons and ablations cover diverse conditions, but deployment-level detection statistics are still missing.
- Writing Quality: 4/5. Failure modes map clearly to the modules; some evaluation details require consulting the supplement.
- Value: 4/5. The work informs image provenance verification and suggests ways to test coverage and alignment.
