---
title: >-
  [Paper Note] ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration
description: >-
  [AAAI 2027][Image Restoration][Low-Dose CT] ADAPT uses aligned residuals to correct registration and weight denoising supervision without pretraining, reaching 37.76 dB with adaptive transfer on AAPM-Mayo.
tags:
  - AAAI 2027
  - Image Restoration
  - Low-Dose CT
  - Test-Time Optimization
  - Slice Registration
date: 2026-12-09
content_hash: e8c691ace4e7f745
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/medical_imaging/adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/medical_imaging/adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_/) for clean math rendering, diagrams, and cross-venue search.

# ADAPT: Adaptive Discrepancy Alignment for Pretraining-Free Test-Time Low-Dose CT Restoration

**Conference**: AAAI 2027 (acceptance as stated by the authors)  
**arXiv**: [2612.08723](https://arxiv.org/abs/2612.08723)  
**Area**: Medical Imaging  
**Keywords**: low-dose CT, test-time optimization, slice registration, sparse residuals, self-supervised learning  
**Web**: [https://en.papernotes.org/AAAI2027/medical_imaging/adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_/](https://en.papernotes.org/AAAI2027/medical_imaging/adapt_adaptive_discrepancy_alignment_for_pretraining-free_test-time_low-dose_ct_/)  

## TL;DR

Without pretraining, ADAPT uses aligned residuals between adjacent low-dose CT slices to correct registration and weight denoising supervision; transferring both networks reaches 37.76 dB on AAPM-Mayo, while a fixed budget of 32 updates reaches 36.63 dB in 0.47 seconds per subsequent slice.

## Background & Motivation

Reducing CT dose means fewer detected photons, which leads to signal-dependent noise and can produce streaks along highly attenuating paths. Models trained on normal-dose images may not transfer across scanners or acquisition protocols, and a deployment site may lack paired images for retraining. Test-time optimization methods such as DIP avoid offline training, but restarting on every slice repeats the fitting cost, and a run that goes on too long can fit the noise itself.

Adjacent slices offer extra observations, but they are not repeat exposures of the same anatomical plane. In-plane registration can account for a shifted vessel cross-section; near the end of a nodule, the neighboring slice may no longer contain the corresponding structure. Skipping registration blurs structures that do correspond, whereas forcing deformation to explain every discrepancy can distort regions that have no match. Simply rejecting large residuals also discards information they could provide about the deformation fit.

**Core idea: extract a signed sparse residual after alignment, use its sign to correct the two registration directions, use its magnitude to weight denoising supervision, and initialize each neighboring target from previously fitted weights.**

## Method

### Overall Architecture

ADAPT takes reconstructed noisy low-dose CT slices as its only image inputs and returns a denoised image on the target grid, not a registration field or a nodule prediction. The default $N=3$ uses the target and its immediate predecessor and successor in physical order; $N=2$ uses the successor only, and targets without the requested supports are ineligible. The local observations undergo noise calibration and a generalized Anscombe transform (GAT), followed by iterative sparse discrepancy decomposition, discrepancy-corrected registration, and reliability-weighted denoising.

Checkpoint selection and slice weight transfer determine when to return the current prediction and how to initialize the next target. Dashed arrows denote supervision or state feedback during test-time fitting. The output comes from the target's own denoised prediction, returned to the original normalized intensity scale with an approximate inverse GAT. That output does not enter the next fit.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy target and supports<br/>Local noise calibration and GAT"] --> B["Sparse discrepancy decomposition"]
    B -.->|Signed correction| C["Discrepancy-corrected registration"]
    C -.->|Fixed aligned observation| D["Reliability-weighted denoising"]
    B -.->|Soft weights| D
    D -.->|EMA estimates for next iteration| B
    C -.->|Registration loss| E["Checkpoint selection and slice weight transfer"]
    D -->|Denoising loss and target prediction| E
    E --> F["Inverse GAT<br/>Restored target slice"]
    E -.->|Online weights only| A
```

### Key Designs

**1. Sparse discrepancy decomposition: separate ordinary residuals from localized discrepancies**

For each local fit, ADAPT models the relation between intensity and variance using the mean and squared difference of paired target and support observations. Huber iteratively reweighted least squares estimates the noise parameters, and GAT then reduces the dependence of noise variance on intensity. Squared differences also reflect anatomy, so these parameters calibrate the image domain rather than independently measuring scanner noise. Registration uses detached estimates from an exponential moving average (EMA) copy of the denoiser. Over the first 100 updates of the initial half-resolution stage, it transitions linearly from transformed observations to EMA estimates so that randomly initialized predictions do not dominate registration.

Subtracting the target estimate from the aligned support estimate gives residual $r_k$ for support $k$. Valid foreground pixels on the target side are pooled across supports; their median absolute deviation (MAD), divided by the 75th percentile of the standard normal, gives the robust scale $\hat\sigma_r$. Each iteration shares a threshold $\tau=3\hat\sigma_r$, while the correction and weights remain support-specific:

$$
\widehat{\Delta A}_k=\operatorname{sign}(r_k)\max(|r_k|-\tau,0),\qquad
M_k=H_k^+\odot\max\!\left(10^{-6},\exp\!\left[-\frac{|\widehat{\Delta A}_k|}{s_{\mathrm{GAT}}\gamma}\right]\right).
$$

Here $H_k^+$ is the binary validity mask on the target side, $s_{\mathrm{GAT}}=2/\sqrt K$, $K$ is the estimated gain, and $\gamma=0.005$. Small residuals produce no extra correction. Large residuals retain their sign but shrink, and the corresponding support receives less weight. This is the exact $\ell_1$ proximal solution for the current threshold, not a proof of convergence to a fixed objective or of a unique separation between anatomical discrepancy and noise.

**2. Discrepancy-corrected registration: keep deformation from chasing structures without a match**

A small coordinate MLP takes in-plane coordinates and the relative support offset and predicts a stationary velocity field. Scaling-and-squaring integration of the positive and negative velocities yields two pull fields: the forward one samples the support on the target grid, while the backward one samples the target on the support grid. The backward field is not the pointwise negative of the forward field. Each comparison uses its own valid foreground pixels, and spatial finite differences of the velocity regularize the deformation.

On the target grid, registration subtracts the signed residual from the aligned support. On the support grid, it adds the same residual after backward resampling. The two comparisons use EMA estimates and binary validity masks rather than soft weights. This lets the fit account for some local mismatch without asking the velocity field to explain it all, although the residual can still absorb structured artifacts or anatomy that is not yet well aligned.

**3. Reliability-weighted denoising: let supports supervise rather than replace the target input**

A shared five-layer residual CNN takes a transformed observation and subtracts a predicted noise residual. The denoising block first pulls the noisy support onto the target grid, then holds the aligned observation and soft weights fixed while updating only the denoiser. Let $\tilde z_k$ denote the aligned noisy support, $z_t$ the transformed noisy target, and $G_\phi$ the online denoiser. Equation (7) combines forward and backward cross-prediction with agreement between denoised estimates:

$$
\mathcal L_{\mathrm{rest}}^{(k)}=
\|G_\phi(z_t)-\tilde z_k\|_{M_k}^2
+\lambda_b\|G_\phi(\tilde z_k)-z_t\|_{M_k}^2
+\lambda_c\|G_\phi(z_t)-G_\phi(\tilde z_k)\|_{M_k}^2.
$$

The weighted squared error scales the error by $s_{\mathrm{GAT}}$ and normalizes by the sum of weights. All three terms use $M_k$, with $\lambda_b=\lambda_c=0.1$. The sparse residual enters the denoising objective only through the weights and never acts as a clean label. In low-weight regions, the target observation and parameters shared across the image do most of the work. There is no direct self-reconstruction of the noisy target or guarantee that fine structures will survive there. Adjacent slices and data-dependent weights do not satisfy the exact unbiased-risk identity of Noise2Noise.

**4. Checkpoint selection and slice weight transfer: reuse the previous fit, not its output image**

Within each adaptive resolution stage, ADAPT monitors the latest 100 evaluations of the sum of pre-update registration and restoration losses. After burn-in, it retains the current state if the moving mean improves by more than $10^{-6}$ and ends the stage after 100 eligible evaluations without such an improvement. Each loss is averaged over supports first. The two networks take separate Adam steps on their own objectives: monitoring the sum does not imply joint back-propagation through both parameter blocks.

Within a scan, only the eligible target nearest the physical midpoint is fitted from scratch. Two copies of its online weights initialize independent chains in opposite directions. Adaptive Transfer passes the selected checkpoint, whereas Budgeted Transfer passes the weights after exactly $B$ update pairs without rollback. Each new target resets Adam state, initializes the EMA from the online weights, and recalculates transform parameters and residual weights from its own observations. This is a parameter warm start, not propagation of the previous denoised image through the volume.

### A Worked Example

The LIDC-IDRI nodule-boundary test uses a target at 12,500 photons and its physical successor ($N=2$). Suppose part of the target nodule boundary lacks a reliable match after alignment. If the discrepancy exceeds the current threshold, the surviving residual corrects the registration comparison and reduces supervision from the support at that location. The prediction still comes from the target observation. This example explains the mechanism, not guaranteed preservation; a missing support annotation does not establish that the nodule is absent from the image. Contours and reference images are used only after fitting to measure error.

### Loss & Training

Scratch fitting starts at half resolution and proceeds to full resolution only if updates remain under the shared limit of 2,500 update pairs. The configured half-resolution cap of 5,000 in the appendix does not increase that per-target limit. Half-resolution and adaptive full-resolution stages start retaining checkpoints after burn-ins of 500 and 100 updates, respectively. Transferred targets run only at full resolution. Switching resolutions within a target is distinct from moving to another target, which does not preserve optimizer state.

The registration smoothness weight is 0.0025, and the coordinate MLP has hidden width 128. Both Adam learning rates are $5\times10^{-4}$ on AAPM-Mayo and $10^{-3}$ on the other two datasets. Each update pair includes one registration step and one denoising step. The output uses a closed-form approximate inverse GAT and is clipped to $[0,1]$.

## Key Experimental Results

### Main Results

AAPM-Mayo provides quarter-dose abdominal CT; Piglet pairs 5% and full-dose scans of the same animal. LIDC-IDRI simulates dose by applying projection-domain Poisson noise before filtered backprojection. The table uses PSNR from Table 1 and Appendix Table S7, with the strongest non-ADAPT method that does not use clean training targets in each condition. Noise2Sim still trains on a noisy dataset and is not a slice-wise zero-shot method.

| Dataset and condition | Metric | ADAPT ($N=3$) | Strongest non-ADAPT baseline | Gain |
|---|---|---:|---|---:|
| AAPM-Mayo, quarter dose | PSNR | 37.76 dB (Adaptive Transfer) | Noise2Sim, 37.38 dB | +0.38 dB |
| Piglet, 5% dose | PSNR | 34.06 dB (Adaptive Transfer) | Noise2Sim, 34.04 dB | +0.02 dB |
| LIDC-IDRI, 12,500 photons | PSNR | 30.84 dB (scratch) | Noise2Sim, 30.61 dB | +0.23 dB |
| LIDC-IDRI, 25,000 photons | PSNR | 32.35 dB (scratch) | NS-N2N, 31.75 dB | +0.60 dB |
| LIDC-IDRI, 50,000 photons | PSNR | 33.53 dB (scratch) | NS-N2N, 33.27 dB | +0.26 dB |

Higher PSNR does not imply higher structural scores. At 12,500 photons, scratch ADAPT obtains 0.7980 SSIM versus 0.8686 for Noise2Sim. For Piglet, the paired 95% interval around the 0.02 dB difference is $[-0.029,0.070]$ dB (Appendix Table S8), so the observed lead is inconclusive. ESAU-Net uses clean training targets and reaches 38.48 dB on AAPM-Mayo (Appendix Table S6); it is excluded from the ranking above.

### Ablation Study

At 12,500 photons on LIDC-IDRI, a separate test fits each last annotated nodule section from scratch with its successor only. It measures the mean absolute error (MAE) of normalized intensity inside the same target contour. Table 2 isolates the two roles of the residual; it does not report whole-image results from the three-slice setting.

| Config | Nodule MAE (lower is better) | Note |
|---|---:|---|
| Neither correction nor weighting | 0.0401 | Both residual roles disabled |
| Registration correction only | 0.0363 | Signed correction only |
| Denoising weighting only | 0.0337 | Soft weights only |
| Correction and weighting, no deformation | 0.0368 | Identity warp |
| Full model | 0.0319 | Both roles with learned deformation |

In the separate whole-image scratch ablation using two supports, disabling both residual roles lowers PSNR by 0.43 and 1.22 dB on AAPM-Mayo and LIDC-IDRI (12,500 photons), respectively. Hard masking lowers PSNR by 0.26 and 0.86 dB, respectively (Appendix Table S12). These two ablations differ in regions, metrics, and number of supports.

### Key Findings

- Within the annotated target contours, the full model reaches 0.0319 MAE, below registration correction alone at 0.0363 and denoising weighting alone at 0.0337. Even with both residual roles, an identity warp yields 0.0368, suggesting that the residual cannot simply replace learned alignment in this test (Table 2).
- On a single RTX 5090, AAPM-Mayo transfer with 64 fixed updates reaches 37.12 dB in 1.22 seconds per subsequent target, against 37.10 dB in 41.70 seconds per target from scratch (Table 3). With 32 updates, the time is 0.47 seconds per subsequent target or 0.648 seconds per target including the central fit once. Relative to ZS-N2N, the fastest measured slice-wise baseline, these are 21.0-fold and 15.2-fold speedups, respectively. Timing excludes image I/O and metric computation.
- The checkpoint with the best reference PSNR on the same optimization trajectory is identified only after fitting. Adaptive selection trails it by 0.09, 0.11, and 0.08 dB on average for AAPM-Mayo, LIDC-IDRI (12,500 photons), and Piglet, respectively (Appendix Table S5). This measures the cost of checkpoint selection, not the gap to a global optimum.

## Highlights & Insights

- One residual answers two distinct questions: how to compare the two grids and how much supervision the support should contribute. Using its sign and magnitude separately makes better use of large discrepancies than simply rejecting them and permits separate tests of the two roles inside nodule contours.
- Weight transfer separates speed from quality. Transferring only the registration weights accelerates AAPM-Mayo fitting but lowers PSNR from 37.10 dB from scratch to 36.15 dB. Transferring both networks reaches 37.76 dB (Appendix Table S2).
- A transferable design principle is to test which differences between consecutive observations can be explained by geometry, then weight supervision by the remaining mismatch. In other imaging tasks, this calls for checking noise scale, spatial correspondence, and missing structures rather than reusing the CT threshold unchanged.

## Limitations & Future Work

- Greater slice spacing, abrupt anatomical change, and structured artifacts can violate the smooth in-plane registration assumption. The residual flags mismatch without identifying its cause; there is no explicit fidelity loss for details found only in the target.
- Independent fits with a warm start do not constrain consistency between adjacent outputs. Piglet contains one animal, LIDC-IDRI uses simulated low doses, and MAE within a nodule contour is not a detection rate. The study does not establish diagnostic performance.
- Future work could stratify evaluation by physical slice spacing and structure type, test on independent scanners and real low-dose cases, and measure longitudinal consistency and subtle-lesion preservation separately instead of using whole-image PSNR as a proxy for diagnostic value.

## Related Work & Insights

- **vs Deformed2Self**: Both align supports to enable self-supervised denoising. ADAPT explicitly estimates sparse differences that survive alignment and uses them for registration correction and denoising weights.
- **vs Noise2Sim**: Noise2Sim trains on a noisy dataset and excludes dissimilar pixels. ADAPT fits to the current target and supports, correcting bidirectional registration as well as weighting supervision. A single PSNR ranking does not capture their different training conditions or SSIM results.
- **vs DIP**: DIP fits a single target from random input. ADAPT conditions on the noisy target, uses supports for cross-prediction, and warm-starts subsequent slices in an ordered scan, at the cost of requiring at least one usable neighbor.

## Rating

- Novelty: 4/5. The residual's two roles combine existing registration and self-supervised denoising ideas into a testable mechanism.
- Experimental Thoroughness: 4/5. Three datasets, mechanism ablations, and startup-inclusive timing cover the main claims, but there is no clinical-task validation.
- Writing Quality: 4/5. Warp directions, masks, and checkpoints are well defined, although the comparison protocols require reading the main text alongside the appendix.
- Value: 4/5. The paper offers concrete quality–latency choices for pretraining-free low-dose CT restoration and clearly bounds their scope.
