---
title: >-
  [Paper Note] Where Displacement Evidence Survives: Photon-Limited Alignment in Few-Bit Quanta Video Restoration
description: >-
  [AAAI2027][Image Restoration][Photon Counting] A finite-exposure model explains local displacement evidence, while simulations identify an efficient intermediate alignment range for low-light video restoration.
tags:
  - AAAI2027
  - Image Restoration
  - Photon Counting
  - Alignment Detectability
  - Deformable Alignment
content_hash: 6c9734531374ff28
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_restoration/where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_restoration/where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_/) for clean math rendering, diagrams, and cross-venue search.

# Where Displacement Evidence Survives: Photon-Limited Alignment in Few-Bit Quanta Video Restoration

**Conference**: AAAI2027 (acceptance reported by the authors only; not independently verified)  
**arXiv**: [2612.07646](https://arxiv.org/abs/2612.07646)  
**Code**: [https://github.com/samuelthen/DualQuanta](https://github.com/samuelthen/DualQuanta)  
**Area**: Image Restoration  
**Keywords**: low-light video restoration, photon counting, alignment detectability, deformable alignment, heterogeneous sensing  
**Web**: [https://en.papernotes.org/AAAI2027/image_restoration/where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_/](https://en.papernotes.org/AAAI2027/image_restoration/where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_/)  

## TL;DR

A finite binary-exposure model explains where normal-displacement evidence survives in low-light video, and photon-counting simulations show that one deformable alignment stage at an intermediate scale preserves most of the multiscale cascade's restoration gain at about half the computation.

## Background & Motivation

Single-photon avalanche diodes (SPADs) can spread a limited photon budget across many short exposures without accumulating conventional read noise at each readout. The trade-off is that many exposures register nothing in low light, and a triggered exposure cannot count additional arrivals. Fusing neighboring frames helps suppress noise, but without alignment, measurements at the same coordinates may come from different scene structures.

Quanta Burst Photography (QBP) already faces a dilemma: small spatial blocks have noisy counts, while large blocks can cross motion boundaries. Learned restorers such as QUIVER use explicit optical flow to aid alignment, but a dense field estimated from degraded frames does not imply that the measurements constrain motion at every location. Two questions matter: what a location can constrain on its own, and how far the method can pool nearby evidence without mixing incompatible motions.

**Core idea**: use the sensor model to identify where measurements constrain local displacement, compare that offline diagnostic with the restorer's sampling behavior, and test how to allocate alignment across scales and sensing across intensity and chromaticity.

## Method

### Overall Architecture

The paper uses the Normal-Displacement Diagnostic to analyze what motion evidence survives few-bit counting, then uses Single-Stage Deformable Alignment to restore the center frame of each burst. The color variant, DualQuanta, adds Intensity–Chromaticity Separation after the grayscale pathway: the broadband SPAD supplies structural information, and a synchronized RGGB-CMOS guide supplies chromaticity. The diagram shows inference only; the Normal-Displacement Diagnostic needs a clean reference and appears neither in the diagram nor in the training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Broadband SPAD burst"] --> B["NAFNet encoder"]
    B --> C["Single-Stage<br/>Deformable Alignment"]
    C --> D["Temporal fusion and decoding<br/>Center-frame intensity"]
    D -->|Color pathway| E["Intensity–Chromaticity<br/>Separation"]
    G["RGGB-CMOS guide"] --> E
    E --> F["Center-frame RGB"]
```

### Key Designs

**1. Normal-Displacement Diagnostic: separate gradient direction from finite-exposure photon information**

Let $\lambda$ be the expected photon count at a pixel over a full frame. Each frame accumulates $B$ independent binary sub-exposures, each recording only whether at least one photon was detected. The trigger probability is $1-e^{-\lambda/B}$, so the total number of triggers follows a binomial distribution. The network receives that count divided by $B$, not the individual sub-exposures. With $B=7$, the accumulated count has $8$ levels, or $3$ bits, rather than $7$ stored bits per frame. The simulator shares one exposure gain across the burst to reach the target mean photon count while preserving relative brightness within that burst.

Under brightness constancy, small translation, and known local structure, moving along an isophote does not change the reading to first order, whereas moving along the gradient changes the trigger probability. The per-pixel displacement Fisher information matrix is therefore rank one where the gradient is nonzero. Let $c$ denote relative contrast, the gradient magnitude divided by local photon intensity, and $d_n$ the displacement projected onto the gradient direction. Equation (2) uses the Cramér–Rao variance lower bound to upper-bound the squared signal-to-noise ratio of unbiased estimation:

$$
\frac{d_n^2}{\operatorname{Var}(\hat d_n)}\le D_{\mathrm{align}}=(c d_n)^2\kappa(\lambda,B),\qquad
\kappa(\lambda,B)=\frac{\lambda^2}{B(e^{\lambda/B}-1)}.
$$

At low occupancy, $\kappa$ is approximately $\lambda$; at fixed $B$, it peaks at $\lambda/B\approx1.5936$ and falls as triggering saturates. Even a large displacement can give a low score if it lies almost entirely along the isophote. To construct spatial maps, the paper computes photon gradients from clean frames, obtains reference displacement from clean-input RAFT, and mean-pools the diagnostic onto the alignment grid. The RAFT reference is not ground-truth motion. The score is neither a two-dimensional flow confidence measure nor an input available to the restorer.

**2. Single-Stage Deformable Alignment: pool context without discarding motion boundaries**

For a window with shared normal displacement, conditionally independent pixels, and similar photon factors, the information grows roughly with squared window width, so the variance lower bound falls with its reciprocal. The paper adds a heuristic cost that grows with squared window width to model evidence mixing across motion boundaries. Holding motion-coherence length, penalty weight, and contrast fixed gives an optimal width proportional to $\kappa^{-1/4}$ (Eq. 3). Reducing exposure from $3.25$ to $1$ PPP/frame at $B=7$ predicts only a $1.29$-fold increase in width. This motivates testing intermediate scales but does not single out a network layer: changing pyramid levels also changes features and receptive fields.

A compact NAFNet U-Net encodes the $11$-frame burst into a feature pyramid. At the selected $H/s$ level, paired neighbor and center features predict sampling offsets and modulation weights for DCNv2. The monochrome restorer aligns neighboring frames to the center frame before fusion, then decodes the center frame's photon-domain intensity. The default aligns only at $H/8$; comparisons remove alignment, change its single-stage placement, or use a coarse-to-fine cascade that refines offsets at each level. The explicit-flow alternatives estimate flow from few-bit frames, convert it to displacements on the feature grid, and add a learned residual. Direct alignment does not first commit to a dense displacement field.

The offline analysis averages the squared norms of $72$ sampling-offset vectors at each location, then divides by the spatial mean for the same frame pair. Locations are grouped into within-pair detectability deciles. Mean normalized energy in the highest decile gives its enrichment factor. The authors aggregate neighboring pairs within each scene before resampling scenes. This metric shows where the network makes larger sampling adjustments; it does not measure optical-flow error or establish a one-to-one correspondence between sampling points and physical displacements.

**3. Intensity–Chromaticity Separation: preserve structure with broadband counts and supplement it with an independent color guide**

Equation (4) considers spatially uniform scalar transmission: if a filter attenuates photon counts without changing relative contrast, local detectability retains approximately the transmitted fraction at low occupancy. Actual Bayer sampling also measures different colors at different pixels, and demosaicking affects the final scores. At higher occupancy, attenuation can even delay binary saturation. The corollary therefore does not predict a universal PSNR ordering or a particular gap in dB.

DualQuanta uses a frozen broadband SPAD restorer to estimate center-frame photon intensity $\hat S^{\mathrm{phot}}$. A separate network reads both the intensity estimate and the packed RGGB-CMOS guide, then applies softmax to the chromaticity logits to obtain three channel proportions $\hat q$. The recomposition $\hat X^{\mathrm{phot}}=\hat S^{\mathrm{phot}}\hat q$ fixes the sum of the three photon-domain color channels to the intensity pathway's estimate; the chromaticity pathway allocates that total. Very short CMOS integrations leave more noise, while long ones can mix colors from different positions. The paper freezes the intensity network and retrains the chromaticity network for each guide window rather than swapping windows only at test time.

### Loss & Training

The intensity network trains against a center-frame photon-domain target matched to burst exposure, using a Charbonnier loss and a gradient term weighted by $0.1$. Neither flow nor diagnostic maps supervise the offsets. For chromaticity training, the intensity network stays frozen and a Charbonnier loss compares the recomposed photon-domain RGB with the exposure-matched target.

Compact models train with AdamW for $100$ epochs, batch size $4$, and $256\times256$ training crops. Compared models share the forward sensing model, photon-domain target, and evaluator, while the larger retrained QUIVER uses a separate optimization schedule. Evaluation returns predictions to scene scale using the simulator's known gain, then computes metrics in gamma-encoded space. Estimating that gain from degraded observations was not validated.

## Key Experimental Results

### Main Results

Selected rows from Table 1 use a default exposure of $3.25$ photons per pixel per frame (PPP/frame) and $B=7$, with $11$ frames for multiframe methods. Compute is measured on $256\times256$ inputs, and X4K1000FPS evaluation uses no fine-tuning. These rows compare methods under a common simulation protocol, not under each paper's original protocol.

| Method | Parameters (M) | GFLOPs | I2-2000FPS PSNR / SSIM | X4K1000FPS PSNR / SSIM |
|---|---:|---:|---:|---:|
| QUIVER (protocol-matched retraining) | 156.75 | 5556 | 30.68 / 0.895 | 24.72 / 0.888 |
| Single-frame NAFNet | 4.28 | 3.6 | 35.28 / 0.886 | 35.17 / 0.908 |
| Multiframe without alignment | 4.29 | 6.3 | 36.53 / 0.918 | 36.07 / 0.919 |
| Direct DCN, H/8 | 5.15 | 22.4 | 37.14 / 0.924 | 36.89 / 0.929 |
| SPyNet-guided DCN, H/2 | 4.67 | 34.4 | 37.14 / 0.926 | 36.84 / 0.928 |
| Multiscale cascade | 5.53 | 44.2 | 37.34 / 0.927 | 37.03 / 0.931 |

At nominal exposure, single-stage H/8 alignment reaches 37.14 and 36.89 dB on I2-2000FPS and zero-shot X4K1000FPS, respectively. On I2-2000FPS, the $6.46$ dB gap over QUIVER breaks down into $4.60$ dB from switching to the single-frame backbone, $1.25$ dB from adding unaligned temporal fusion, and $0.61$ dB from adding H/8 alignment. The full gap cannot be attributed to alignment.

### Ablation Study

The table summarizes reconstruction and diagnostic results by scale (Tables 1, S11, and S13). Both PSNR columns use I2-2000FPS; each scale is retrained at the lower photon budget, while top-decile enrichment is measured only at nominal exposure.

| Single-stage direct alignment | 3.25 PPP PSNR (dB) | 1 PPP PSNR (dB) | Top-decile offset-energy enrichment |
|---|---:|---:|---:|
| H/2 | 36.88 | 35.14 | 2.153× |
| H/4 | 37.10 | 35.39 | 3.073× |
| H/8 | 37.14 | 35.35 | 2.822× |
| H/16 | 36.54 | 34.96 | 2.347× |

Color comparisons are from Tables 2 and S8. Direct RGB and DualQuanta use the same dual-sensor inputs and $T_c=3$. The RGGB-SPAD system has no independent CMOS guide, so the comparison against the dual-sensor systems does not control the total photon budget.

| Color method | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| RGGB-SPAD | 33.72 | 0.868 | 0.244 |
| Dual-sensor direct RGB output | 34.25 | 0.910 | 0.192 |
| DualQuanta | 34.33 | 0.911 | 0.190 |

### Key Findings

- **Theory calibration is not a restoration test.** On an asymmetric $16$-pixel profile, the authors jointly estimate shift and unknown gain over $10,000$ trials per condition. Across the $12$ conditions that pass the boundary-hit criterion, empirical variance is $0.987$–$1.039$ times the finite-$B$ bound and $1.58$–$4.98$ times the Poisson bound (Fig. 2 and Table S1). Conditions with mean exposure of $1$ PPP were excluded because of boundary hits in the fixed search domain, so this calibration does not establish reliable estimation at extremely low exposure.
- **The intermediate scales form a range, not a unique optimum.** In-domain, H/8 leads H/4 by $0.04$ dB on the first run, but the second seed reverses the order. SPyNet improves over direct alignment at matched H/2 by $0.26$ / $0.30$ dB (in-domain / zero-shot), but does not improve consistently over direct H/8 and costs more computation. Clean-input RAFT is a reference with more informative observations, not a practical baseline.
- **The photon factor chiefly sharpens the high-evidence grouping.** At H/8 the full diagnostic has a Spearman correlation of $0.4802$ with offset energy; spatial shuffling within each pair reduces it to $0.0002$. Compared with geometry alone, which uses contrast and normal displacement, the increment is $0.0139$, with a paired $95\%$ interval of $[-0.0049,0.0352]$ that spans zero. The paired increment in top-decile enrichment is $0.1233$ times the pair-average energy, with an interval of $[0.0605,0.1982]$ times that energy (Table S12 and Appendix F.7).
- **The color gains have distinct sources.** At matched nominal SPAD exposure, broadband and RGGB pathways achieve grayscale PSNR of $37.14$ and $35.38$ dB, respectively, a $1.76$ dB gap that incorporates filtering, spatial sampling, and restoration. In the separate RGB comparison, the dual-sensor gain cannot be attributed to chromaticity recomposition alone: with the same inputs, direct versus factorized RGB differs by only $0.08$ dB. The guide's PSNR peaks at $T_c=3$; its LPIPS ties $T_c=5$ at $0.190$ (Table S7).

## Highlights & Insights

- The same photon factor can explain absolute precision and saturation without substantially reordering most spatial locations. Keeping variance calibration, global rank association, and the high-evidence tail separate prevents one correlation coefficient from standing in for the whole argument.
- The unaligned multiframe baseline separates the benefit of temporal fusion from that of sampling alignment. Related studies can likewise hold the backbone and measurement model fixed before changing alignment representation or placement, avoiding attribution of backbone gains to motion estimation.

## Limitations & Future Work

- The variance bound assumes brightness constancy, small translation, known local structure, and unbiased estimation. Occlusion, weak texture, and changes in brightness limit its interpretation. Clean references are unavailable for actual low-light inputs, so deriving a reliable alignment diagnostic from degraded observations remains open.
- Two exposure settings and discrete pyramid levels cannot validate the fourth-root exponent, and scene-bootstrap intervals do not capture training randomness. Future work could vary spatial support at a fixed feature level and test the trend across more exposures and backbones.
- The dual-sensor results use synchronized, registered, calibrated simulations, with independent optical paths rather than a split photon budget. Smooth saturated regions and fine chromatic boundaries can still be reconstructed poorly on individual scenes. Equal-total-photon comparisons, misregistration controls, and real-sensor validation remain open.

## Related Work & Insights

- **vs QBP**: QBP pools temporal blocks and spatial patches to balance photon counts against motion coherence. This paper expresses a similar trade-off through a finite-sub-exposure variance term and a heuristic coherence cost, then tests it by changing the restoration network's alignment level.
- **vs QUIVER**: QUIVER uses flow-guided recurrent restoration; this paper uses direct deformable sampling without an explicit flow prior. The retrained reference shares the measurement and evaluation protocol, but its model size and optimization schedule differ.
- **vs gQIR**: gQIR uses a generative prior; this paper uses the released checkpoint only for perceptual diagnosis. Its exposure convention and training objective differ, and the diagnostic fits a scene-wise affine calibration from clean targets, so it is not an architecture ranking under a common protocol.

## Rating

- Novelty: 4/5. Connects established intensity information and aperture geometry to the spatial allocation of reconstruction-trained offsets.
- Experimental Thoroughness: 4/5. Includes matched baselines, statistical controls, and repeat training, but lacks real-sensor and equal-photon controls.
- Writing Quality: 4/5. The main text and appendix distinguish offline diagnosis, theoretical validation, and restoration results.
- Value: 4/5. Gives testable guidance on alignment placement and measurement allocation for low-light video restoration.
