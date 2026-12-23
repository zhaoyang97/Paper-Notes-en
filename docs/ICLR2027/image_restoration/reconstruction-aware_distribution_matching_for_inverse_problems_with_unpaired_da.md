---
title: >-
  [Paper Note] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data
description: >-
  [ICLR 2027][Image Restoration][Inverse Problems] Adds a clean-side distribution matching loss via differentiable DPIR reconstruction to unpaired explicit forward-operator learning, improving PSF calibration and blind restoration.
tags:
  - ICLR 2027
  - Image Restoration
  - Inverse Problems
  - Unpaired Data
  - Distribution Matching
  - Plug-and-Play Restoration
date: 2026-12-19
content_hash: 0ddb9484c3da10fd
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/) for clean math rendering, diagrams, and cross-venue search.

# Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data

**Conference**: ICLR 2027  
**arXiv**: [2610.06297](https://arxiv.org/abs/2610.06297)  
**OpenReview**: [https://openreview.net/forum?id=XSUChuUG9R](https://openreview.net/forum?id=XSUChuUG9R)  
**Code**: [https://github.com/inria-thoth/reco-aware-ddm](https://github.com/inria-thoth/reco-aware-ddm)  
**Area**: Image Restoration  
**Keywords**: image inverse problems, unpaired data, distribution matching, forward operator estimation, plug-and-play restoration  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/](https://en.papernotes.org/ICLR2027/image_restoration/reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/)  

## TL;DR
This paper augments unpaired explicit forward-operator learning with a clean-side distribution matching objective computed through a differentiable plug-and-play restorer (DPIR), resolving the low-SNR insensitivity of measurement-only matching and substantially improving operator calibration and restoration across uniform blur, spatially varying chromatic PSF fields, blind super-resolution, and real lens capture.

## Background & Motivation
Solving an imaging inverse problem $y = A_{\theta^\star}x + \varepsilon$ typically assumes either a known forward operator $A_{\theta^\star}$ or paired clean/degraded supervision $(x, y)$, both of which are difficult to obtain in practice. Optical point spread function (PSF) calibration requires specialized hardware such as coded targets or fluorescent beads and must be repeated for every lens, while real paired datasets suffer from brightness shifts and subpixel misalignment. Unpaired approaches relax this requirement by learning from an independent clean set $X$ and a degraded set $Y$ without per-image correspondence. Among them, explicitly estimating $A_\theta$ via conditional flow-matching distribution matching (Meanti et al., 2025) is particularly attractive because the learned operator serves directly as a physical calibration and can be plugged into any non-blind solver such as DPIR or DiffPIR.

However, evaluating a candidate operator solely in measurement space—matching the distribution of synthetically degraded clean images $A_\theta X + \varepsilon$ to real measurements $Y$—suffers from a fundamental asymmetry whenever the forward model removes information. Image components strongly attenuated by $A_{\theta^\star}$ (such as high spatial frequencies or broad off-axis lens blur) are nearly buried under measurement noise, so degraded-side matching barely constrains how $A_\theta$ acts on them. Yet downstream inversion aims precisely to recover those attenuated components. Through a scalar sensitivity analysis (Theorem 1), the authors show that for a component with post-degradation SNR $\rho \ll 1$, the curvature (Fisher information) of measurement-side matching vanishes at rate $\Theta(\rho^2)$, whereas the excess reconstruction MSE curvature decays only at rate $\Theta(\rho)$. Consequently, two operators that look nearly identical as forward models can behave very differently once inverted.

To bridge this gap, the paper evaluates the same candidate operator from the opposite end of the inverse problem: restoring real measurements $Y$ with $A_\theta$ and matching the resulting restorations to the clean image distribution $P_X$. Even though a point-estimate restorer introduces bias, Theorem 1 proves that the clean-side objective retains slope and curvature of order $\Theta(\sqrt{\rho})$ in the low-SNR regime, acting as an informative prior where measurement matching is nearly flat. **Core idea: combine forward measurement matching with clean-side reconstruction matching through a differentiable plug-and-play DPIR solver using one-step truncated backpropagation and asymmetric gradient-norm balancing, directly optimizing an explicit, reconstruction-friendly forward operator from unpaired data without training an inverse network.**

## Method

### Overall Architecture
Given unpaired clean images $X \sim P_X$ and real degraded measurements $Y \sim P_Y$, the method optimizes a shared explicit forward operator $A_\theta$ (such as a convolution kernel or a grid of spatially varying PSFs) through two complementary branches. The forward branch applies $A_\theta$ to clean patches with additive noise and aligns the synthetic measurement distribution to $P_Y$, yielding gradient $g_F$. The reconstruction branch embeds the same $A_\theta$ into a fixed differentiable plug-and-play solver (DPIR) to restore real measurements $Y$, and aligns the restored distribution to $P_X$, yielding gradient $g_G$. The two stochastic gradients are fused via asymmetric gradient-norm balancing to update $\theta$, followed by explicit kernel centering constraints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    X["Unpaired Clean Images X"] --> F["Measurement IKL Matching F(θ)<br/>align A_θX + ε to P_Y → g_F"]
    Y["Real Measurements Y"] --> R["Differentiable Plug-and-Play<br/>DPIR (K=8, truncated K_bp=1)"]
    R --> G["Reconstruction IKL Matching G(θ)<br/>align R_θ(Y) to P_X → g_G"]
    subgraph Dual["Dual-Sided Distribution Matching"]
        direction TB
        F
        G
    end
    F --> B["Asymmetric Gradient-Norm Balancing<br/>g_k = g_F + λ c_k g_G"]
    G --> B
    B --> P["Operator Parameterization & Centering<br/>Softplus + local mean-shift alignment"]
    P -.->|update shared A_θ| F
    P -.->|update shared A_θ| R
```

### Key Designs

**1. Dual-Sided Distribution Matching: constraining low-SNR components where measurement matching is flat**

Because measurement-only matching $F(\theta) = D(P_{Y,\theta} \| P_Y)$ loses sensitivity at rate $\Theta(\rho^2)$ on strongly attenuated components, the paper adds a clean-side reconstruction objective $G(\theta) = D(Q_\theta \| P_X)$, where $Q_\theta = \mathrm{Law}(R_\theta(Y))$ is the distribution of real measurements restored with $A_\theta$, forming $L(\theta) = F(\theta) + \lambda G(\theta)$. Both branches share the same integrated KL (IKL) distribution-matching gradient estimator based on conditional flow matching: a frozen teacher velocity field $v^{\mathrm{tc}}$ is pretrained once on the target distribution ($P_Y$ or $P_X$), while an auxiliary velocity field $v^{\mathrm{aux}}$ is updated online on current generated samples ($A_\theta X + \varepsilon$ or $R_\theta(Y)$).

$$\nabla_\theta \mathrm{IKL}(P_\theta \| Q) = \int_0^1 \mathbb{E}\!\left[(J_\theta Z_1)^\top \big(v_{P_\theta}(Z_t, t) - v_Q(Z_t, t)\big)\right] dt$$

Here $Z_t = (1-t)Z_0 + t Z_1(\theta)$ with $Z_0 \sim \mathcal{N}(0, I)$, and $Z_1(\theta)$ is set to $A_\theta X + \varepsilon$ in the measurement branch and $R_\theta(Y)$ in the reconstruction branch. Mechanistically, $F$ anchors the forward physics (attaining its minimum at $\theta^\star$), while $G$—despite being biased for point-estimate restorers—retains $\Theta(\sqrt{\rho})$ sensitivity at low SNR and acts as a selection prior favoring operators whose restorations resemble clean images. Appendix E.7 also evaluates an unbiased variant $\tilde{G}(\theta) = D(Q_\theta \| \mathrm{Law}(R_\theta(A_\theta X + \varepsilon)))$ and finds virtually identical restoration quality ($-0.01\text{ dB}$ mean difference across 10 deblurring tasks) at roughly double the runtime, confirming that the bias of $G$ is benign in practice.

**2. Differentiable Plug-and-Play Reconstruction: one-step truncated backpropagation through fixed DPIR**

To backpropagate clean-side quality directly into $A_\theta$ without introducing a separate inverse network (which, as in CycleGAN, can compensate for poor kernel estimates), the method instantiates $R_\theta$ with DPIR, a plug-and-play half-quadratic splitting solver. Each DPIR iteration alternates an explicit data-fidelity step involving $A_\theta$ with a fixed pretrained denoiser (DRUNet), so $R_\theta$ depends on $\theta$ exclusively through $A_\theta$.

Full backpropagation through all $K = 8$ solver iterations requires storing activations for every denoiser call and amplifies gradients across steps. Instead, the method uses truncated backpropagation that differentiates only through the final $K_{\mathrm{bp}} = 1$ step (one-step differentiation), detaching the state after iteration $K - K_{\mathrm{bp}}$. This cuts activation memory from $O(K)$ to $O(K_{\mathrm{bp}})$ (2.2 GB peak memory on uniform blur) and empirically outperforms longer horizons ($K_{\mathrm{bp}} = 2, 4$), which amplify reconstruction gradient norms and degrade kernel accuracy. Moreover, the detached restoration $R_\theta(Y)$ is reused directly to train the clean-side auxiliary flow $v_X^{\mathrm{aux}}$, keeping overhead to a single solver call per operator update.

**3. Asymmetric Gradient-Norm Balancing: preventing solver-amplified gradients from overwhelming forward fit**

While $g_F$ differentiates through a single application of $A_\theta$, $g_G$ differentiates through an iterative inverse solver, causing their gradient norms to vary widely across iterations and kernel shapes. Fixed weights fail to generalize: small weights forfeit the clean-side gain, whereas larger weights diverge on complex motion blur. The method therefore combines the two stochastic gradients via an asymmetric normalization rule:

$$g_k = g_F + \lambda c_k g_G, \qquad c_k = \min\!\left(1,\; \frac{\|g_F\|_2}{\|g_G\|_2 + \epsilon}\right)$$

When the reconstruction gradient exceeds the measurement gradient in norm, $c_k$ scales it down to match $\|g_F\|_2$; when it is smaller, it is left untouched rather than amplified. Setting $\lambda = 1$ across all tasks guarantees $c_k \|g_G\|_2 \le \|g_F\|_2$ and hence $\langle g_F + c_k g_G, g_F \rangle \ge 0$, ensuring that the reconstruction branch steers the descent of $F$ without ever opposing forward data fidelity. Because early restorations from a randomly initialized operator are uninformative, $\lambda$ is linearly warmed up from $0$ to $1$ over the first $K_{\mathrm{warm}}$ updates.

**4. Explicit Operator Parameterization & Kernel Centering: removing translation ambiguity while preserving chromatic shifts**

Each kernel is parameterized from an unconstrained tensor $\theta$ via softplus and unit-sum normalization to enforce non-negativity and energy preservation by construction; spatially varying PSF fields are represented on a regular grid ($8\times 8$ or $9\times 12$) and bilinearly interpolated at each patch center. Because shifting a blur kernel leaves a translation-invariant measurement distribution unchanged, the method resolves translation ambiguity without a fragile global center-of-mass penalty. After each update, it computes a robust centroid via five local mean-shift iterations ($w = 10$ pixels): the integer shift circularly permutes $\theta$ without interpolation while shifting Adam moment buffers and EMA weights identically, and the sub-pixel residual is applied on the fly with detached bilinear shifting during each forward pass so interpolation errors never accumulate. For color operators with chromatic aberration, a single shift is estimated from the green channel and applied jointly to RGB, eliminating common translation while preserving relative inter-channel displacements.

### Loss & Training
- **Teacher and auxiliary velocity fields**: Conditional flow-matching U-Nets (32 base channels, multipliers $(1,2,3,4)$, attention at $32\times 32$) conditioned on normalized patch coordinates $\ell$ (omitted in blind super-resolution). Teachers are trained once per task on $8\times 10^6$ patches and frozen; auxiliary fields are initialized from their corresponding teachers and receive one update per operator update.
- **Optimization recipe**: Adam with learning rate $3\times 10^{-3}$ (cosine schedule) for $\theta$ and $10^{-4}$ for auxiliary fields, batch size 32, $64\times 64$ patches, DPIR with $K = 8$ and $K_{\mathrm{bp}} = 1$, $\lambda = 1$, and an operator exponential moving average ($\beta = 0.999$) for evaluation.
- **Task budgets and noise**: Uniform blur, measured PSF field, and real lens calibration use a budget of $4\times 10^6$ images ($K_{\mathrm{warm}} = 1/4$); single-image blind super-resolution follows the cross-scale patch recurrence setup ($32^2$ vs. $64^2$ crops) with a budget of $5\times 10^5$ ($K_{\mathrm{warm}} = 1/2$). Noise level $\sigma$ is fixed to the known level on synthetic tasks (or estimated within $<1\%$ via standard noise estimators) and calibrated from camera RAW files ($8\times 10^{-3}$) for the real lens capture.

## Key Experimental Results

### Main Results
The table below summarizes quantitative comparisons on spatially uniform blur (FFHQ-256, mean over 9 kernels), a measured chromatic PSF field (Canon EF 24mm f/1.4L USM $8\times 8$ grid, 76 DPDD test images), and blind $\times 2$ super-resolution (DIV2KRK, 100 images, all evaluated with the same Gaussian post-processing and DPIR restorer). Kernel error is aligned MAE ($\times 10^{-4}$).

| Task & Dataset | Method | Kernel err. ↓ | PSNR / PSNR-Y ↑ | LPIPS ↓ |
|---|---|---|---|---|
| Uniform blur (FFHQ-256, 9 kernels) | Measurement-only (Meanti et al., 2025) | 2.16 | 31.57 | 0.110 |
| Uniform blur (FFHQ-256, 9 kernels) | **Ours** | **1.56** | **32.02** | **0.106** |
| Uniform blur (FFHQ-256, 9 kernels) | True operator (oracle) | — | 32.18 | 0.105 |
| Measured chromatic PSF (DPDD, 76 imgs) | Restormer (supervised) | — | 28.57 | 0.205 |
| Measured chromatic PSF (DPDD, 76 imgs) | OmniLens (supervised lens lib.) | — | 29.06 | 0.203 |
| Measured chromatic PSF (DPDD, 76 imgs) | Measurement-only | 8.68 | 23.85 | 0.207 |
| Measured chromatic PSF (DPDD, 76 imgs) | **Ours** | **5.52** | **32.41** | **0.132** |
| Measured chromatic PSF (DPDD, 76 imgs) | True operator (oracle) | — | 35.52 | 0.111 |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | KernelGAN | 3.42 | 34.22 (Y) / 32.46 | 0.2714 |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | DCLS | 6.97 | 33.59 (Y) / 31.84 | 0.3129 |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | DIP-DKP | 2.57 | 34.54 (Y) / 32.77 | **0.2599** |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | Measurement-only | 2.96 | 33.95 (Y) / 32.20 | 0.2677 |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | **Ours** | **2.15** | **34.99 (Y) / 33.21** | **0.2601** |
| Blind SR $\times 2$ (DIV2KRK, 100 imgs) | True operator (oracle) | — | 35.62 (Y) / 33.81 | 0.2435 |

On the real lens proof of concept (Panasonic Lumix GX9 with 25mm lens; 7 full-frame f/16 diffraction-blurred shots as $Y$ and 8 center-cropped sharp f/5.6 shots as $X$, estimating a $9\times 12$ grid of $13\times 13$ RGB kernels), the learned green-channel kernels achieve an average MTF50 of **0.191 cycles/pixel**—within 2% of the closed-form diffraction theory prediction (0.194), with 89% of all 108 kernels within 20% of theory—whereas measurement-only matching collapses to 0.079 (severely over-smoothed, only 26% within 20%).

### Ablation Study
The table below consolidates key ablations on replacing $G$ with cycle consistency or the unbiased loss $\tilde{G}$, varying the backpropagation horizon $K_{\mathrm{bp}}$, and substituting fixed weights for gradient-norm balancing.

| Config | Metric (Kernel err. ↓ / PSNR ↑) | Note |
|---|---|---|
| **Ours (default: $G$, $K_{\mathrm{bp}}=1$, balancing)** | Uniform `1.56 / 32.02`; PSF `5.52 / 32.41` | Full model; 2.2 GB (uniform) / 3.2 GB (PSF) peak memory |
| w/o reconstruction branch (Meas.-only, $\lambda=0$) | Uniform `2.16 / 31.57`; PSF `8.68 / 23.85` | Severe collapse on space-varying PSF field (-8.56 dB) |
| Cycle consistency $\|A_\theta R_\theta(Y)-Y\|^2$ in place of $G$ | Uniform `9.29 / 30.06`; PSF `10.99 / 32.30` | Kernel error worsens 2–11×; PSF LPIPS degrades to 0.186 |
| Unbiased loss $\tilde{G}$ in place of $G$ | 10-task mean PSNR `32.04` (vs. `32.06`) | Negligible $-0.01\text{ dB}$ delta at ~2× compute cost |
| $K_{\mathrm{bp}} = 2$ (fixed recipe) | $\sigma=1$: `1.34 / 34.34`; `mbcomplex`: `2.20 / 32.13` | Worse than $K_{\mathrm{bp}}=1$ (`0.87 / 34.75`, `1.71 / 32.18`); 3.4 GB, 1.4× time |
| $K_{\mathrm{bp}} = 4$ (fixed recipe) | $\sigma=1$: `1.56 / 33.96`; `mbcomplex`: `3.76 / 32.28` | 5.8 GB memory, 1.8× time; -0.79 dB on $\sigma=1$ Gaussian |
| Fixed weight ($0.3\times$ median $c_k$) | $\sigma=1$: `1.64 / 34.08`; `mbcomplex`: `3.02 / 31.91` | Loses a substantial share of the clean-side gain |
| Fixed weight ($1\times$ or $3\times$ median $c_k$) | $\sigma=1$: `1.18 / 34.66`; `mbcomplex`: `17.30 / 13.57` | Diverges on complex motion blur, confirming need for balancing |

### Key Findings
- **Gains scale with operator complexity and attenuation**: On uniform blur, reconstruction-aware matching closes 74% of the PSNR gap to the true operator (0.61 → 0.16 dB, improving on 8/9 kernels, $p=0.008$). On the high-dimensional $8\times 8$ chromatic PSF field—where broad corner PSFs strongly attenuate high frequencies—measurement-only matching fails badly (23.85 dB), whereas our method jumps to 32.41 dB and outperforms supervised direct restorers Restormer (28.57 dB) and OmniLens (29.06 dB).
- **Cycle consistency cannot substitute for clean-side distribution matching**: Replacing $G$ with $\|A_\theta R_\theta(Y)-Y\|^2$ inflates kernel error by 2–11× across all settings because cycle loss rewards under-blurring operators that reproduce the noisy measurement, leaving residual blur in restorations that $G$ explicitly penalizes.
- **Strong cross-solver transfer and training stability**: Operators learned with 8-step DPIR retain their advantage without retraining when evaluated with 4/16-step DPIR or 100-step DiffPIR (e.g., +7.4 dB over measurement-only with DiffPIR on the PSF field, 30.11 vs. 22.74 dB). Across three random seeds, PSNR standard deviation is at most 0.08 dB, and results are insensitive to random diffuse vs. near-delta initialization.
- **Asymmetric sensitivity to noise misspecification**: Overestimating $\sigma$ by $2\times$ remains benign (within 0.41 dB of the true-operator reference), whereas underestimating $\sigma$ by $0.5\times$ under-regularizes DPIR and amplifies noise, causing $G$ to favor under-blurring kernels that inflate kernel error (though restoration PSNR still exceeds measurement-only matching).

## Highlights & Insights
- **Sharp low-SNR asymptotics explaining forward-vs-inverse divergence**: Theorem 1 establishes a clean hierarchy—$\Theta(\rho^2)$ measurement Fisher information, $\Theta(\rho)$ excess reconstruction risk, and $\Theta(\sqrt{\rho})$ clean-side Wasserstein-2 sensitivity—providing a rigorous explanation for why measurement-only matching fails on broad PSFs and why a biased clean-side objective acts as an effective prior.
- **Inverse-network-free PnP coupling with geometric gradient anchoring**: Coupling both branches solely through $A_\theta$ inside a fixed DPIR solver eliminates inverse-network error masking, while the asymmetric rule $c_k = \min(1, \|g_F\|_2/(\|g_G\|_2+\epsilon))$ at $\lambda = 1$ guarantees $\langle g_k, g_F \rangle \ge 0$. This simple anchoring trick transfers cleanly to other dual-objective problems combining a physical data-fit term with a differentiable iterative solver.
- **Minimal-effort real optical calibration**: Recovering a diffraction-consistent $9\times 12$ spatially varying PSF field from just 15 unpaired natural outdoor photographs (reframed and rotated across two apertures) demonstrates a practical path toward hardware-free lens and microscope calibration.

## Limitations & Future Work
- **Higher calibration-time compute**: Adding one iterative solver call and a clean-side auxiliary flow per operator update increases training time by 5.7×–6.6× (while leaving test-time restoration cost unchanged). Faster approximate solvers or distilled single-step restorers could reduce this overhead.
- **Assumed Gaussian noise and known noise level**: The noise level $\sigma$ is not estimated jointly with $A_\theta$, and underestimating $\sigma$ biases $G$ toward under-blurring kernels. Extending the framework to signal-dependent Poisson-Gaussian noise and joint noise estimation would broaden applicability to low-light imaging.
- **Independent local PSF parameterization and omitted geometric distortion**: Each kernel on the $8\times 8$ or $9\times 12$ grid is optimized as an independent free parameter without spatial smoothness or radial aberration priors, and per-tile centering removes geometric distortion. Incorporating low-dimensional optical basis functions or spatial regularization could further close the remaining 3.1 dB gap on real lens fields.

## Related Work & Insights
- **vs Measurement-only DDM (Meanti et al., 2025)**: Both share conditional flow-matching IKL for unpaired explicit operator learning, but Meanti et al. evaluate operators solely in degraded space. Adding clean-side DPIR matching with truncated backpropagation and asymmetric gradient balancing turns failed high-dimensional PSF estimates into accurate calibrations.
- **vs Explicit-kernel CycleGAN and cycle-consistency methods (Lim et al., 2020; Sanghvi et al., 2022)**: Training an inverse network (Lim et al.) allows it to hide inaccurate forward kernels, while direct cycle loss $\|A_\theta R_\theta(Y)-Y\|^2$ biases toward under-blurring kernels that fit observation noise. Pairing a fixed PnP solver with clean-side distribution matching avoids both failure modes.
- **vs Specialized single-image blind SR and lens-correction networks (DIP-DKP, KernelGAN, OmniLens)**: Specialized blind SR methods rely on compact Gaussian priors and lens networks rely on synthetic lens libraries; this paper uses a single generic unpaired objective to outperform DIP-DKP (+0.45 dB on DIV2KRK) and OmniLens (+3.35 dB on the measured Canon PSF field), underscoring the value of system-specific explicit calibration.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies low-SNR theoretical analysis with differentiable plug-and-play clean-side distribution matching for unpaired explicit operator learning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 9 uniform blurs, a measured chromatic PSF field, blind SR, and a 15-photo real lens capture validated against diffraction MTF theory, alongside rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, seamless flow from Theorem 1 to algorithmic design, and transparent reporting of compute overhead and failure modes.
- Value: ⭐⭐⭐⭐⭐ Establishes a general, solver-agnostic paradigm for hardware-free optical calibration and unpaired blind image restoration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Livin' on a Prior: Likelihood Score Approximation for Inverse Problems](livin_on_a_prior_likelihood_score_approximation_for_inverse_problems.md)
- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[ICLR 2026\] Flower: A Flow-Matching Solver for Inverse Problems](../../ICLR2026/image_restoration/flower_a_flow-matching_solver_for_inverse_problems.md)
- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)
- [\[ICML 2026\] UOTIP: Unbalanced Optimal Transport Mapping for Unpaired Inversion Problems](../../ICML2026/image_restoration/uotip_unbalanced_optimal_transport_map_for_unpaired_inverse_problems.md)

</div>

<!-- RELATED:END -->
