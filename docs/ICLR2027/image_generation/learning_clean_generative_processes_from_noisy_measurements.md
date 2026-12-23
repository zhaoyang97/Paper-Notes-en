---
title: >-
  [Paper Note] Learning Clean Generative Processes from Noisy Measurements
description: >-
  [ICLR 2027][Image Generation][Non-Gaussian Diffusion] Builds forward generative processes directly from known non-Gaussian measurement laws, combining generalized Noise2Noise regression with self-simulated consistency to learn clean image generation solely from noisy observations.
tags:
  - ICLR 2027
  - Image Generation
  - Non-Gaussian Generative Models
  - Noise2Noise
  - Consistency Loss
date: 2026-12-19
content_hash: 3fd10795cc3d3aab
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/learning_clean_generative_processes_from_noisy_measurements/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/learning_clean_generative_processes_from_noisy_measurements/) for clean math rendering, diagrams, and cross-venue search.

# Learning Clean Generative Processes from Noisy Measurements

**Conference**: ICLR 2027  
**arXiv**: [2610.42036](https://arxiv.org/abs/2610.42036)  
**OpenReview**: [https://openreview.net/forum?id=9N6imeDiHG](https://openreview.net/forum?id=9N6imeDiHG)  
**Area**: Image Generation  
**Keywords**: Non-Gaussian Generative Processes, Noise2Noise, Consistency Loss, Stochastic Localization, Jump Processes  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/learning_clean_generative_processes_from_noisy_measurements/](https://en.papernotes.org/ICLR2027/image_generation/learning_clean_generative_processes_from_noisy_measurements/)  

## TL;DR
This paper constructs forward information-accumulating generative processes directly from known physical measurement laws (Gaussian, Poisson, binomial, Gamma, and negative binomial), pairing generalized Noise2Noise regression below the training information level with a self-simulated consistency loss above it to learn clean image generation from noisy observations alone, cutting CIFAR-10 continuation FID by 5.3x–14.7x and outperforming GAP on photon-counting microscopy.

## Background & Motivation
Across scientific imaging domains—such as low-dose photon-counting microscopy, synthetic aperture radar (SAR) speckle imaging, and cryo-electron tomography—the physical noise distribution is known, yet clean ground-truth images are physically unattainable. Standard diffusion models rely on clean images as regression targets and therefore cannot be trained directly on these datasets. Recent advances combining Noise2Noise (N2N) with consistency regularization (e.g., Daras et al., 2024) enable training Gaussian diffusion models solely from noisy images by supervising denoisers at noisier levels via N2N and extrapolating to cleaner levels via consistency.

That pipeline breaks down once the measurement law is non-Gaussian. Applying Gaussian diffusion to Poisson photon counts, Gamma radar speckle, or overdispersed negative-binomial counts stacks Gaussian corruption on top of a different noise law, so reversing the diffusion merely returns noisy measurements rather than clean images. Variance-stabilizing workarounds such as the Anscombe transform still suffer severe mismatch and bias at low photon counts. Moreover, existing theoretical guarantees explaining why consistency uniquely identifies the clean continuation rely heavily on Gaussian-specific machinery—the heat equation and assuming the score is a gradient field—which does not apply to neural networks that directly predict jump rates for non-Gaussian processes.

Rather than forcing non-Gaussian data into Gaussian diffusion, the authors turn the physical observation law itself into the generative process, indexed by a monotonically increasing information level so that training measurements naturally sit at an interior point along the sampling trajectory. **Core idea: unify Gaussian, Poisson, binomial, Gamma, and negative-binomial measurement laws as forward information-accumulating Markov processes, train their driving posterior predictions via generalized Noise2Noise regression at and below the data's information level, supervise continuation toward clean images with a self-simulated tower-property consistency loss, and establish mild conditions under which consistency uniquely identifies the true clean continuation.**

## Method

### Overall Architecture
The framework indexes an observation state $Z_a$ by an information level $a \in [0, a_{\max})$ (precision for Gaussian, exposure for Poisson, detection probability for binomial, and shape parameter for Gamma and negative binomial) such that normalized states converge almost surely to the clean image $X$ as $a$ increases. Training assumes access to pairs of noisy measurements $(Y_{\rm in}, Y_{\rm tar})$ that are conditionally independent given $X$ (obtainable either from repeated/split acquisitions or data thinning of a single view), with $Y_{\rm in}$ at level $a_{\rm in}$. The pipeline has four tightly linked components: formulating the measurement-induced degradation kernels and forward dynamics, learning the required posterior predictions at $a \le a_{\rm in}$ through generalized N2N regression, supervising continuation at $b > a_{\rm in}$ via self-simulated consistency paths, and grounding that continuation in uniqueness theorems. At inference time, the learned process runs forward from the empty state $Z_0=0$ for unconditional generation or from an observed noisy image for posterior sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy Measurement Pair (Y_in, Y_tar)<br/>at information level a_in"] --> B["Observation Processes & Posterior Predictions<br/>Degradation kernels and forward dynamics"]
    B -->|Degrade to a <= a_in| C["Generalized Noise2Noise Regression<br/>Unbiased noisy targets for h_hat"]
    C -->|Simulate forward paths to b > a_in| D["Self-Simulated Consistency Continuation<br/>Unbiased two-path consistency loss"]
    D --> E["Uniqueness Guarantees<br/>Identifiability of clean continuation"]
    E --> F["Forward Sampling from Z_0=0 or Observation<br/>Clean image generation"]
```

### Key Designs

**1. Observation Processes & Posterior Predictions: Unifying five measurement laws as information-accumulating generative dynamics**

To eliminate mismatch between the generative sampler and physical measurement noise, the method recasts each noise law as a Markov process evolving in information level $a$. Drawing from stochastic localization, reparameterizing Gaussian diffusion by precision $a=1/t$ yields $Z_a = aX + V_a$, where increasing $a$ accumulates independent observations; identically, Poisson counts accumulate photons at pixelwise rate $X_i$ as exposure $a$ grows, and binomial, Gamma, and negative-binomial observations follow analogous forward accumulation laws paired with known clean-image-free degradation kernels $\overleftarrow{K}_{b,a}$ (such as binomial thinning for Poisson counts). Because degradation depends only on the current state, $(Z_a)$ is Markov, meaning forward generation requires only the current state $Z_a$.

Conditioning on $Z_a$ replaces clean-image functions $\psi_\xi(X)$ in the true dynamics with their posterior predictions $h_{\xi,a}(z) = \mathbb{E}[\psi_\xi(X) \mid Z_a = z]$. While Gaussian, Poisson, and binomial dynamics depend only on the posterior mean $\mathbb{E}[X_i \mid Z_a]$, Gamma jump rates require the pixelwise Laplace transform $\mathbb{E}[e^{-w/X_i} \mid S_a]$ across continuous jump sizes $w>0$, and negative-binomial jump rates require all posterior moments $\mathbb{E}[q_i(X)^k \mid N_a]$ for integer jumps $k \ge 1$. Substituting powers of the posterior mean instead of true posterior moments misspecifies the process and degrades sample quality.

**2. Generalized Noise2Noise Regression: Learning arbitrary posterior predictions up to the data's information level**

For any level $a \le a_{\rm in}$, applying the known degradation kernel $\overleftarrow{K}_{a_{\rm in}, a}$ to $Y_{\rm in}$ produces a valid training input $Z_a$ distributed exactly like a measurement at level $a$. The obstacle for general measurement laws is supervising non-mean targets $\psi_\xi(X)$ without ever observing $X$.

Using the conditionally independent second measurement $Y_{\rm tar}$, the authors derive explicit target transformations $T_\xi(Y_{\rm tar})$ satisfying $\mathbb{E}[T_\xi(Y_{\rm tar}) \mid X] = \psi_\xi(X)$ (for instance, $Y_{\rm tar}/a_{\rm tar}$ for Poisson counts). By conditional independence and the tower property, regressing the network output $\widehat{h}_{\xi,a}(Z_a)$ onto $T_\xi(Y_{\rm tar})$ under squared error—or any Bregman divergence sharing the same minimizer—uniquely recovers the true posterior predictions $h_{\xi,a}(Z_a)$:

$$\mathcal{L}_{\rm N2N}(\widehat{h}) = \mathbb{E}_{(a,\xi)\sim\rho}\left[\left\|\widehat{h}_{\xi,a}(Z_a) - T_\xi(Y_{\rm tar})\right\|^2\right]$$

When only a single acquisition is available for Gaussian, Poisson, Gamma, or negative-binomial data, existing data-thinning or fission rules split that acquisition into two conditionally independent views at reduced information levels.

**3. Self-Simulated Consistency Continuation: Supervising trajectories above the training information level via the tower property**

Degradation cannot create inputs at $b > a_{\rm in}$, leaving the network unsupervised precisely where the sampler must go to produce clean images. Exploiting the Markov structure of $(Z_a)$, the true posterior predictions satisfy the tower property along any forward transition $\overrightarrow{K}_{a,b}$: the prediction at level $a$ must equal its expected value after evolving to any higher level $b > a$, i.e., $h_{\xi,a}(z) = \mathbb{E}[h_{\xi,b}(Z_b) \mid Z_a = z]$.

Since the true transition is unknown, the method substitutes the transition $\widehat{\overrightarrow{K}}_{a,b}$ simulated by the current network $\widehat{h}$ itself, starting from training observations at $a = a_{\rm in}$ and stepping forward coarsely to $b > a_{\rm in}$:

$$\mathcal{L}_{\rm cons}(\widehat{h}) = \mathbb{E}_{(a,b,\xi)\sim\rho_{\rm cons}}\left[\left\|\widehat{h}_{\xi,a}(Z_a) - (\widehat{\overrightarrow{K}}_{a,b}\widehat{h}_{\xi,b})(Z_a)\right\|^2\right]$$

To avoid sampling-variance bias when estimating the squared expectation, the implementation simulates two conditionally independent paths from the same state $z$ to level $b$ and takes the inner product of their residuals $\langle \mathcal{R}^{(1)}, \mathcal{R}^{(2)} \rangle$, giving an unbiased Monte Carlo estimate of the consistency loss.

**4. Uniqueness Guarantees: Proving that consistency uniquely determines the non-Gaussian continuation**

Zero consistency loss alone does not automatically rule out self-consistent trajectories that drift away from $p_{\rm clean}$. The authors first leverage the injectivity of the degradation kernels $\nu \mapsto \nu \overleftarrow{K}_{b,a_*}$ across all five noise models: if a learned process initialized at the true marginal $p_{a_*}$ preserves the known degradation kernels as its backward transitions, its marginals and joint distributions at all higher levels must match the true observation process.

They then provide two proofs that consistency implies this identification without invoking the Gaussian heat equation. First, if all learned predictions derive from a single common density ratio $\widehat{F}_a$ relative to a reference process (analogous to the gradient-field condition in Gaussian diffusion), the nonlinear consistency equation $(\partial_a + \mathcal{A}_a[\widehat{h}])\widehat{h}_{\xi,a}=0$ linearizes and preserves the backward kernels for all five models. Second, addressing actual neural networks that predict rates directly without a shared density ratio, Theorem 3.1 establishes a Grönwall-type uniqueness result for all four jump laws (Poisson, binomial, Gamma, and negative binomial) under mild boundedness, moment-decay, and Gamma Lipschitz assumptions. Crucially, because the forward transition operator from $a_{\rm in}$ is injective on the relevant function spaces for these four jump laws, starting all simulated consistency paths solely at $a_{\rm in}$ suffices to enforce consistency between arbitrary higher levels $a < b$, avoiding the Gaussian requirement of starting paths at every intermediate level.

### Loss & Training
Training proceeds in two stages: first minimizing $\mathcal{L}_{\rm N2N}$ alone (using Bregman divergences with the same minimizer as squared error, such as $I$-divergence for Poisson/binomial and BCE plus squared posterior mean for Gamma), and then refining with the combined objective $\mathcal{L}_{\rm N2N}(\widehat{h}) + \lambda_{\rm cons}\mathcal{L}_{\rm cons}(\widehat{h})$ (e.g., 2000 total epochs on CIFAR-10 with $\lambda_{\rm cons}>0$ in the final 200 epochs; 20 refinement epochs on Conv-PC). Experiments use a 60M-parameter U-Net on CIFAR-10 and a 9M-parameter U-Net on SAR. For Gamma measurements, the network outputs a four-component inverse-Gamma mixture per pixel so that $\mathbb{E}[e^{-w/X_i}\mid S_a]$ can be evaluated analytically for any jump size $w>0$. On SAR, an additional rollout regression term from simulated states back to the second half-look stabilizes predictions at $L_{\rm obs}$ without replacing the consistency loss.

## Key Experimental Results

### Main Results
On CIFAR-10, images are corrupted with four non-Gaussian measurement laws using conditionally independent measurement pairs, and FID is evaluated on 50,000 EMA samples against the clean training set (mean $\pm$ std over two seeds). Continuing past $a_{\rm in}$ without consistency severely degrades generation (FID 30.66–181.55, with Gamma diverging), whereas consistency refinement cuts FID by 5.3x–14.7x and outperforms stopping at $a_{\rm in}$ in 8 of 11 settings.

| Process | Training Measurement | Stop at $a_{\rm in}$ (N2N) | Continue (No Consistency) | Continue (Consistency) |
|---|---|---|---|---|
| Poisson | 613.1 counts | $7.30 \pm 0.60$ | $30.66 \pm 0.03$ | **$3.98 \pm 0.13$** |
| Poisson | 178.4 counts | $9.06 \pm 0.06$ | $63.80 \pm 9.24$ | **$4.34 \pm 0.03$** |
| Poisson | 16.1 counts | $17.23 \pm 0.44$ | $109.14 \pm 11.19$ | **$8.19 \pm 0.30$** |
| Binomial | 180.1 counts | **$9.41 \pm 0.06$** | $61.17 \pm 2.48$ | $11.65 \pm 0.12$ |
| Binomial | 100.0 counts | $11.68 \pm 0.51$ | $95.23 \pm 7.47$ | **$11.63 \pm 1.65$** |
| Binomial | 25.1 counts | $16.18 \pm 0.24$ | $152.38 \pm 12.55$ | **$13.23 \pm 0.61$** |
| Binomial | 8.0 counts | $22.70 \pm 0.12$ | $181.55 \pm 8.38$ | **$19.68 \pm 0.15$** |
| Neg. binomial | $r_{\rm obs}=5$ | $19.99 \pm 0.17$ | $95.63 \pm 1.29$ | **$14.22 \pm 0.96$** |
| Neg. binomial | $r_{\rm obs}=16$ | $13.54 \pm 0.18$ | $79.53 \pm 4.85$ | **$10.99 \pm 0.42$** |
| Neg. binomial | $r_{\rm obs}=50$ | $7.78 \pm 0.15$ | $65.58 \pm 2.55$ | **$7.64 \pm 0.03$** |
| Gamma | $L_{\rm obs}=64$ | $9.32 \pm 0.06$ | Diverges (—) | **$7.01 \pm 0.27$** |

On real photon-counting microscopy data (Conv-PC, 0.04–0.07 photons/pixel per frame, evaluated against 512-frame sums), training via single-frame photon splitting and continuing to 512 frames with consistency beats GAP across both $64^2$ and $256^2$ crop scales:

| Method | FID ($64^2$) | FID ($256^2$) | Note |
|---|---|---|---|
| GAP ($\beta=0.1$) | 98.1 | 58.4 | Photon-accumulation baseline |
| GAP ($\beta=0.05$) | 97.2 | 55.8 | Finer step photon accumulation |
| N2N, stop at one frame | 114.1 | 55.7 | N2N only, no continuation |
| N2N, continue to 512 frames | 267.4 | 339.4 | Unsupervised continuation collapses |
| N2N + consistency, continue to 512 frames | **$93.3 \pm 2.5$** | **$44.7 \pm 2.5$** | Every run outperforms GAP at $256^2$ |

### Ablation Study
To test measurement-law misspecification, two Gaussian diffusion baselines (global variance and Anscombe-transformed) are trained on identical CIFAR-10 Poisson measurements for 1800 epochs and stopped at the training noise level (Table 9):

| Assumed Measurement Law (Stop at $a_{\rm in}$) | 613.1 counts | 178.4 counts | 16.1 counts |
|---|---|---|---|
| Poisson (Ours) | **$6.50 \pm 0.42$** | **$8.62 \pm 0.03$** | **$16.74 \pm 0.18$** |
| Gaussian, one variance | $17.49 \pm 0.77$ | $25.58 \pm 2.73$ | $110.02 \pm 1.91$ |
| Gaussian after Anscombe | $21.13 \pm 0.74$ | $26.16 \pm 0.83$ | $111.03 \pm 13.47$ |

On Sentinel-1 SAR data (split into two $L_{\rm obs}=1/2$ half-looks from squared real/imaginary components), Table 12 isolates the contribution of the consistency loss versus the rollout regression stabilizer by measuring the fraction of the network's own predicted per-pixel posterior spread realized along sampled trajectories (ideal = 1.0):

| SAR Refinement Config (40 epochs) | Seed 1 Spread Ratio | Seed 0 Spread Ratio | Note |
|---|---|---|---|
| Unrefined checkpoint | 0.947 | 0.947 | N2N pretraining only |
| Neither term (same budget) | 0.969 | 0.964 | Extra training gives ~40%–50% of the gain |
| Rollout regression only | 0.916 | 0.934 | Drops below unrefined checkpoint |
| Consistency loss only | **0.990** | **0.992** | Realizes spread, less stable at $L_{\rm obs}$ |
| Both terms (final model) | 0.986 | 0.984 | Balances spread realization and stability |

### Key Findings
- Consistency supervision is essential whenever sampling continues past the training information level: omitting it increases CIFAR-10 FID by 5.3x–14.7x (and causes Gamma divergence), collapses Conv-PC generation to FID 339.4, and fails to realize the predicted posterior spread on SAR even when a rollout regression term is added.
- Matching the physical noise model and its exact posterior statistics matters dramatically: at 16.1 Poisson counts, Gaussian and Anscombe baselines suffer over 6x higher FID than the Poisson process, and replacing negative-binomial posterior moments $\mathbb{E}[q_i(X)^k \mid N_a]$ with powers of the posterior mean raises FID from 9.61 to 18.50 even when stopping at $r_{\rm obs}=50$.
- Joint forward sampling captures spatial pixel dependence missed by marginal sampling: on held-out Sentinel-1 $16\times 16$ block sums, nominal 90% predictive intervals achieve 88.6%–89.2% coverage under the learned joint sampler versus 82.5%–83.2% under independent per-pixel sampling, which fragments bright structures into isolated pixels at $32L_{\rm obs}$.
- Continuation is not universally superior when measurements are already nearly clean: at 180.1 binomial counts on CIFAR-10, continuing slightly worsens FID from 9.41 to 11.65, indicating that discretization and approximation errors can outweigh continuation gains near the clean limit.

## Highlights & Insights
- **Measurement law as generative process**: Indexing physical noise accumulation by information level places noisy training observations directly on the generative trajectory. This unifies unconditional generation from an empty state with posterior sampling conditioned on a single noisy acquisition.
- **Non-Gaussian uniqueness without a gradient-field assumption**: Moving beyond heat-equation proofs for Gaussian diffusion, the paper proves via Grönwall estimates that directly predicted jump rates uniquely determine the clean continuation for four non-Gaussian laws, while showing that single-anchor paths starting at $a_{\rm in}$ are theoretically sufficient.
- **Inverse-Gamma mixture parameterization for continuous jump sizes**: Because Gamma jump dynamics require $\mathbb{E}[e^{-w/X_i} \mid S_a]$ over a continuum of $w>0$, predicting a four-component inverse-Gamma mixture per pixel yields analytic Laplace transforms at arbitrary jump sizes—a reusable blueprint for other continuous-jump or full-posterior scientific imaging models.

## Limitations & Future Work
- **Gap between theory and practical approximation**: Theorem 3.1 assumes exact global minimizers, exact continuous simulation, infinitely many negative-binomial moments, and uniform Lipschitz/boundedness conditions, whereas experiments rely on coarse path steps, truncated moments, and partial clipping. Error-propagation bounds grow exponentially with image size and continuation length, reflected empirically in underestimated SAR intensity spread beyond $16L_{\rm obs}$ and the lack of a stopping criterion for continuation length.
- **Reliance on known measurement laws and pixelwise noise independence**: The framework requires knowing both the exact noise law and the training information level $a_{\rm in}$, and assumes conditional independence across pixels given $X$. Correlated speckle in raw Sentinel-1 SAR forces splitting images into four interlaced sublattices, reducing effective resolution.
- **Concrete next steps**: Developing higher-order or adaptive-step jump simulators to curb continuation drift, extending the framework to jointly estimate unknown information levels or spatially correlated noise, and designing calibration-based stopping criteria for deciding how far to continue past $a_{\rm in}$.

## Related Work & Insights
- **vs Consistent Diffusion Meets Tweedie (Daras et al., 2024)**: Daras et al. combine N2N and consistency to train Gaussian diffusion models from noisy images, requiring Gaussian noise and consistency paths started at every noise level. This paper generalizes the paradigm to five measurement laws with unbiased non-mean targets, removes the gradient-field/density-ratio requirement for jump processes, and proves that paths started solely at $a_{\rm in}$ suffice.
- **vs Generative Accumulation of Photons (GAP, Krull et al., 2024)**: GAP trains a photon-accumulating model from noisy microscopy frames via photon splitting but has no principled supervision beyond the single-frame exposure. Adding self-simulated consistency enables continuation to 512 frames and lowers $256^2$ FID on Conv-PC from 55.8 to 44.7.
- **vs Non-Gaussian Diffusion & Jump Processes (Chen & Zhou, 2023; Blackout Diffusion; Generator Matching)**: Prior non-Gaussian Markov generative models assume clean training data; this work builds on Poisson and binomial jump formulations, extends them to Gamma and negative-binomial laws, and solves the core problem of learning and identifying the continuation from noisy interior measurements alone.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unifies stochastic localization, generalized Noise2Noise targets, and non-Gaussian consistency identifiability into a single framework for learning clean generators from non-Gaussian noisy measurements.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly validates across four non-Gaussian CIFAR-10 settings, real photon-counting microscopy, and Sentinel-1 SAR with strong misspecification and refinement ablations, though long-range SAR spread underestimation and stopping criteria remain open.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from unified Table 1 intuition to Theorem 3.1 and candid discussion of theory-to-practice gaps.
- Value: ⭐⭐⭐⭐⭐ Directly addresses a foundational bottleneck in scientific imaging (microscopy, SAR, tomography) where noise physics are known but clean training data do not exist.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Blameless Users in a Clean Room: Defining Copyright Protection for Generative Models](../../NeurIPS2025/image_generation/blameless_users_in_a_clean_room_defining_copyright_protection_for_generative_mod.md)
- [\[ICML 2026\] Adapting Noise to Data: Generative Flows from Learned 1D Processes](../../ICML2026/image_generation/adapting_noise_to_data_generative_flows_from_1d_processes.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)
- [\[ICLR 2027\] Rethinking Generative Image Compression at Extremely Low Bitrates](rethinking_generative_image_compression_at_extremely_low_bitrates.md)
- [\[ICLR 2027\] One-Step Generative Modeling via Unbalanced Optimal Transport](one-step_generative_modeling_via_unbalanced_optimal_transport.md)

</div>

<!-- RELATED:END -->
