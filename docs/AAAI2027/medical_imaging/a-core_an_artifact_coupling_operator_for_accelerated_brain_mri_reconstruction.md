---
title: >-
  [Paper Note] A-CORE: An Artifact Coupling Operator for Accelerated Brain MRI Reconstruction
description: >-
  [AAAI2027][Medical Imaging][Brain MRI Reconstruction] A-CORE couples local and global artifact corrections with a soft data-consistency refresh, reaching 35.11 dB on UKB-T1 at unseen 20× acceleration.
tags:
  - AAAI2027
  - Medical Imaging
  - Brain MRI Reconstruction
  - k-Space Undersampling
  - Data Consistency
content_hash: c9f77ba5c35b32a8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/medical_imaging/a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/medical_imaging/a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# A-CORE: An Artifact Coupling Operator for Accelerated Brain MRI Reconstruction

**Conference**: AAAI2027 (acceptance reported by the authors)  
**arXiv**: [2612.10175](https://arxiv.org/abs/2612.10175)  
**Area**: Medical Imaging  
**Keywords**: brain MRI reconstruction, k-space undersampling, artifact coupling, neural operators, data consistency  
**Web**: [https://en.papernotes.org/AAAI2027/medical_imaging/a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction/](https://en.papernotes.org/AAAI2027/medical_imaging/a-core_an_artifact_coupling_operator_for_accelerated_brain_mri_reconstruction/)  

## TL;DR

A-CORE combines local and global corrections for brain MRI undersampling artifacts and reinjects acquired data between two reconstruction readouts, reaching 35.11 dB on UKB-T1 at an unseen 20× acceleration.

## Background & Motivation

Accelerated magnetic resonance imaging (MRI) shortens scans by acquiring fewer k-space coefficients. But filling the remaining locations with zeros before inversion can spread a strong signal across distant regions and weaken tissue boundaries. The sampling mask’s point-spread response determines how this effect propagates; the same response can produce very different errors in uniform tissue and at a tissue boundary.

Deep unfolding methods such as MoDL know which frequencies were measured but generally leave the details of artifact correction to an implicit image prior. Image restoration methods such as Restormer can learn complex degradations but do not inherently know which frequencies were actually acquired. A-CORE does not seek a universal rule for restoring brain texture. Instead, it aims to adapt the correction both to the current image and to the acceleration factor within a mask family.

**Core idea**: Use the displacement range of the mask’s point-spread response to design local and global branches, combine their corrections at each position, then let measured frequencies inform the final readout.

## Method

### Overall Architecture

A-CORE zero-fills undersampled k-space and encodes the resulting image with a shared encoder. Local response MSNO and global response GSCO receive the encoded features and an acceleration prompt, using relative and absolute coordinates, respectively. Artifact coupling AC produces a first full-grid magnitude prediction, then the soft refresh and shared readout uses acquired Fourier coefficients to update the intermediate state, stops gradients through that state, and reuses the shared network to produce the final brain MRI magnitude image.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Undersampled k-space"] --> B["Zero-filling and encoding"]
    B --> L["Local response MSNO"]
    B --> G["Global response GSCO"]
    L --> C["Artifact coupling AC<br/>First magnitude prediction"]
    G --> C
    C --> D["Soft refresh and<br/>shared readout"]
    A -->|Acquired coefficients| D
    D --> E["Final brain MRI magnitude image"]
    E -.->|Training only| T["Loss against reference magnitude"]
```

### Key Designs

In the single-coil centered Cartesian forward model, let $u$ be the reference image, $a_c$ the zero-filled result under acquisition condition $c$, and $h_c$ the inverse Fourier transform of the binary mask. Retaining the zero frequency gives $h_c$ an integral of 1 over the periodic domain. Rather than expressing $u-a_c$ only as the inverse transform of missing frequencies, the paper writes it as a weighted sum of image differences across displacements (Eqs. 1–3):

$$
u(x)-a_c(x)=\int h_c(r)\,[u(x)-u(x-r)]\,\mathrm{d}r.
$$

Here, $r$ is a displacement on the periodic domain, and the implementation replaces integration with summation. The mask weights each displacement, while the image determines the signal difference across it. Splitting the integration domain at $\lVert r\rVert_\infty\le\tau$ yields the exact decomposition in Eq. 5. This describes the forward error; it does not mean the network branches independently recover the two analytic integrals.

**1. Local response MSNO: let neighborhood differences guide the correction**

Looking only at the query location makes it difficult to distinguish an attenuated tissue boundary from local intensity variation. The Multi-Scale Neural Operator (MSNO) centers a neighborhood at the query, concatenates offsets, encoded features at those offsets, and the sampling-rate prompt, then projects this representation. The main text uses $\tau=6$, giving 168 nonzero integer displacements. This is the range of explicit local differences, not the receptive field of the full network.

The prompt $(\mathrm{AF}^{-1/2},\mathrm{AF}^{-1/2})$ lets the same local modes adapt to the acceleration factor (AF); it does not specify the full binary mask. Each learned mode aggregates contributions over displacements, and the current neighborhood determines the mode weights. The same offset can thus yield different corrections at different tissue boundaries. MSNO outputs an uncoupled proposal rather than the analytic near-field error computed directly from measurements (Eqs. 9–10).

**2. Global response GSCO: handle long-range propagation in the spectral domain**

Folding from regular Cartesian undersampling can span several neighborhoods. Enlarging a local window alone does not specify which distant signals interfere. The Global Spectral Context Operator (GSCO) first uses a pointwise perceptron to combine normalized absolute coordinates, shared encoded features, and the same sampling-rate prompt. It then updates spectral features over the whole image. Absolute coordinates retain the location in the full image rather than treating the query as the origin of a neighborhood.

For regular sampling, the invertible spectral representation described in the main text places coefficients from a common aliasing class in adjacent class channels, helping it learn how periodic responses vary with AF. Each layer adds a pointwise channel map to a nonlinear spectral update transformed back into the spatial domain, then applies an activation. A final pointwise projection produces the global proposal (Eqs. 11–13). Spectral mixing is a learned correction, not deconvolution with the analytic point-spread response, and it does not show that AF alone suffices for arbitrary masks.

**3. Artifact coupling AC: select each proposal’s contribution per pixel**

A tissue boundary and a region contaminated by folding from a distant structure need not use the same mix of corrections. Artifact coupling (AC) examines both unweighted proposals pointwise and uses a sigmoid to produce a local weight $\gamma_c(x)$ and its complement $1-\gamma_c(x)$ for the global proposal. It adds both weighted corrections to the initial image: it is not averaging two complete reconstructions.

The first prediction must cover the full grid rather than a few query points because the next step transforms the predicted image back into the Fourier domain. The connection between the coupled terms and the near and far fields comes from the architecture and inputs. There are no component labels, so the weight map should not be read as a ground-truth near-field artifact annotation.

**4. Soft refresh and shared readout: carry measurement errors into the next pass**

Phase lifting converts the first magnitude prediction into a complex state with Fourier coefficients $k_c^{(0)}$. With sampling mask $M_c$ and measured k-space data $y_c$, the intermediate soft refresh is (Eq. 14):

$$
k_c^{(1)}=k_c^{(0)}+\tfrac12 M_c\odot(y_c-k_c^{(0)}).
$$

This moves predicted coefficients halfway toward the measured values at acquired locations only; unacquired coefficients retain their first-pass estimates. After inversion, the model stops gradients through the refreshed state, re-encodes with the shared network, and queries it again to produce a final magnitude with a learned residual. Stop-gradient cuts the path through the intermediate state back to the first pass; it does not freeze shared parameters. There is no hard projection after the final readout, so halving the intermediate sampled-frequency residual does not guarantee a corresponding final error reduction.

### A Worked Example

For UKB-T1 at 16×, unacquired frequencies are first filled with zeros. Consider a tissue boundary in the initial image. The local branch inspects a neighborhood centered on it, while the global branch uses whole-image spectral features to account for signals that may have folded in from farther away. The model weights the two proposals per pixel to form a full-grid first magnitude prediction, rather than refreshing the spectrum for a single query point.

If the first-pass error in an acquired coefficient is $e$, the refresh reduces it to $e/2$; a nearby unacquired coefficient is unchanged by that update. The second pass sees the refreshed image formed by both kinds of coefficients, not simply a mask or error map. This illustrates the mechanism rather than reporting measurements from an individual slice.

### Loss & Training

The main text specifies an $\ell_1$ image loss between the final prediction and reference magnitude. It does not supervise the analytic near- and far-field terms separately or list a separate first-pass loss. The model uses an EDSR encoder and trains with Adam for 30 epochs at a learning rate of $4\times10^{-5}$ and batch size of 192 on two NVIDIA A800 GPUs. Training covers AFs 4–16, with 20× used to test extrapolation within the relevant mask family.

## Key Experimental Results

### Main Results

UKB-T1 uses disjoint groups of 44,500 training and 4,950 test subjects. The same T1w checkpoint is evaluated directly on UKB-T2, IXI-T1, IXI-T2, and IXI-MRA. In contrast, the fastMRI model is trained separately from raw complex k-space with two-dimensional Poisson-disc masks on a split of 9,054 training and 1,005 test cases. Table 2 averages 4×, 8×, and 16×; it does not measure transfer of the UKB model to fastMRI.

| Dataset and condition | Metric | A-CORE | Best completed baseline | Difference |
|---|---|---:|---|---:|
| UKB-T1, 4× | PSNR (dB) ↑ | 41.42 | Unified MRI 40.17 | +1.25 |
| UKB-T1, 16× | PSNR (dB) ↑ | 35.92 | SRNO 35.23 | +0.69 |
| UKB-T1, 20× | PSNR (dB) ↑ | 35.11 | SRNO 33.72 | +1.39 |
| UKB-T2, 20× | PSNR (dB) ↑ | 34.22 | SRNO 33.89 | +0.33 |
| IXI-MRA, 20× | PSNR (dB) ↑ | 42.18 | SRNO 39.98 | +2.20 |
| IXI-T2, 16× | KCE ↓ | 0.063 | AdaIR 0.043 | +0.020 (worse) |
| fastMRI, mean over seen AFs | PSNR (dB) ↑ | 41.46 | Restormer 37.54 | +3.92 |
| fastMRI, mean over seen AFs | SSIM ↑ | 0.9691 | Restormer 0.9526 | +0.0165 |

At the unseen UKB-T1 20× condition in Table 1, A-CORE reaches 35.11 dB PSNR, versus 33.72 dB for SRNO, the best completed baseline. IXI-T2 KCE is a counterexample to uniformly superior measurement agreement despite strong image metrics. KCE is the normalized discrepancy between the final prediction’s Fourier coefficients at acquired locations and the measurements; nHFEN measures normalized high-frequency error. The main text describes computing metrics per volume and averaging across the cohort; no implementation details for these errors are inferred from the cache.

### Ablation Study

The following UKB-T1 ablations are selected from Table 1. Fixed fusion replaces adaptive AC, and the exact smaller value of $\tau$ is not given in the table. PSNR differences are relative to the full model and do not estimate additive, independent module contributions.

| Config | 4× PSNR (dB) ↑ | 20× PSNR (dB) ↑ | 20× KCE ↓ | 20× nHFEN ↓ |
|---|---:|---:|---:|---:|
| Full model | 41.42 | 35.11 | 0.035 | 0.805 |
| Without MSNO | 39.99 | 34.48 | 0.054 | 0.837 |
| Without GSCO | 38.74 | 34.14 | 0.062 | 0.844 |
| Fixed fusion | 35.61 | 33.47 | 0.086 | 0.867 |
| Smaller $\tau$ | 37.38 | 34.00 | 0.072 | 0.854 |
| Without relative coordinates | 41.00 | 34.72 | 0.043 | 0.828 |
| Without absolute coordinates | 41.04 | 34.61 | 0.052 | 0.831 |

### Key Findings

- Fixed fusion incurs the largest PSNR loss among the listed variants: 5.81 dB at 4× and 1.64 dB at 20×. This supports adapting the fusion by position rather than merely including both branches.
- At 20×, removing GSCO costs 0.97 dB and removing MSNO costs 0.63 dB. The coordinate ablations produce smaller but consistent drops. The ablations do not isolate the effect of the soft refresh or stop-gradient.
- The 2.20 dB gain at IXI-MRA 20× involves both modality and AF shifts, but it still uses the source checkpoint’s evaluation protocol. It is not zero-shot evidence for arbitrary mask families.

## Highlights & Insights

- The displacement split decomposes a single MRI forward error rather than assigning separate frequency bands to the branches after the fact. It explains why one branch should examine relative offsets and the other should allow whole-image interactions.
- The soft refresh makes measurement agreement part of the second pass’s input, not just an evaluation metric. The transferable distinction is between a verifiable intermediate update and a final learned readout without strict consistency guarantees.

## Limitations & Future Work

- The authors note that the statistical boundary on response range needs recalibration in other tasks. This note uses only the main text. The referenced Appendix B.4 was not verified, so the correlation-length estimation procedure and claims about the threshold’s universality are not inferred.
- The analysis centers on a single-coil model. Cross-dataset and cross-sequence gains do not validate transfer across coil configurations or mask families, or establish clinical utility. The separately trained fastMRI model does not answer these questions either.
- A controlled experiment could compare no refresh, soft refresh, and hard projection with the same data, mask, and training budget. Reporting KCE before and after the refresh and again after the second readout would help determine whether final measurement agreement and high-frequency errors improve together.

## Related Work & Insights

- **vs MoDL**: MoDL alternates a shared learned regularizer with data-consistency updates in an unfolded iteration. A-CORE uses an analytic displacement decomposition to shape the learned prior and places data consistency between two queries. Both use a physical model, but they do not implement the same optimization process.
- **vs LMO**: LMO also combines local and global interactions for MRI reconstruction. A-CORE motivates its asymmetric branches by partitioning the mask’s point-spread response by displacement, then reinjects measured coefficients in the spectral domain.

## Rating

- Novelty: 4/5. The exact displacement decomposition provides a common physical rationale for the two branches and their different coordinate inputs.
- Experimental Thoroughness: 4/5. The experiments cover unseen AFs, zero-shot transfer, and an external protocol, but do not isolate the refresh design.
- Writing Quality: 4/5. The paper distinguishes analytic components from learned proposals, though the main text alone does not suffice to reproduce several implementation details.
- Value: 4/5. The design is a concrete example of using acquisition physics in learned brain MRI reconstruction, but clinical benefit remains unproven.
