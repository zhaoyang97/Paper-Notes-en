---
title: >-
  [Paper Note] BAM! Bayesian Anything Model: a foundation model for generative computational imaging
description: >-
  [ICLR 2027][Image Restoration][Computational Imaging] BAM upgrades a 36M-parameter operator-conditioned RAM backbone into a conditional flow map via Lagrangian self-distillation, enabling 3-step physics-aware posterior sampling across diverse inverse problems.
tags:
  - ICLR 2027
  - Image Restoration
  - Computational Imaging
  - Conditional Flow Map
  - Posterior Sampling
date: 2026-12-19
content_hash: 4b9350257640f6f3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/) for clean math rendering, diagrams, and cross-venue search.

# BAM! Bayesian Anything Model: a foundation model for generative computational imaging

**Conference**: ICLR 2027  
**arXiv**: [2609.39660](https://arxiv.org/abs/2609.39660)  
**OpenReview**: [https://openreview.net/forum?id=yOjWFGknrm](https://openreview.net/forum?id=yOjWFGknrm)  
**Paper**: [Project Page](https://bayesian-anything-model.github.io/)  
**Area**: Image Restoration  
**Keywords**: computational imaging, inverse problems, conditional flow map, posterior sampling, foundation model  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/](https://en.papernotes.org/ICLR2027/image_restoration/bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/)  

## TL;DR
BAM upgrades the 36M-parameter operator-conditioned RAM backbone into a conditional flow map via noise-aware measurement conditioning and Lagrangian self-distillation, drawing high-quality, physics-aware Bayesian posterior samples in just 3 steps across diverse linear and mildly nonlinear inverse problems without likelihood approximations or guidance tuning.

## Background & Motivation
Core computational imaging tasks—including deblurring, super-resolution, inpainting, compressed sensing, and sparse-view CT—are ill-posed inverse problems where recovering an unknown image from noisy measurements benefits greatly from Bayesian posterior sampling. Unlike deterministic point estimators that average over plausible solutions and blur high-frequency textures, posterior sampling yields sharp realizations while supporting spatial uncertainty quantification and credible regions. Yet generative Bayesian imaging has been split into two incompatible camps. Plug-and-play (PnP) and zero-shot diffusion solvers (such as DPS, TReg, and LATINO-PRO) pair billion-parameter pretrained diffusion or latent consistency priors with inference-time approximate likelihood guidance, incurring systematic approximation bias, fragile guidance-weight tuning, and tens to hundreds of neural function evaluations (NFEs). Conversely, physics-aware end-to-end generative models (such as I2SB and UD2M) avoid likelihood bias but remain tied to a fixed degradation operator, noise level, and dataset, forcing costly retraining whenever the imaging instrument changes.

The underlying tension is straightforward: because the measurement $y$ already carries rich physical structure about the unknown image, posterior sampling should require far fewer parameters than unconditional image synthesis, yet existing methods trade away either physical accuracy or cross-operator generality. The Reconstruct Anything Model (RAM) recently showed that a lightweight 36M-parameter operator-conditioned DRUNet can ingest arbitrary linear forward operators at inference time and generalize across imaging tasks, but RAM is trained as a deterministic MMSE point estimator and cannot sample the posterior distribution.

This paper bridges the two camps by turning a compact, physics-aware restoration backbone directly into a generative transport map rather than steering a massive unconditional prior from the outside. **Core idea: upgrade the 36M-parameter operator-conditioned RAM backbone into a few-step conditional flow map trained with noise-aware normalized measurement conditioning and Lagrangian self-distillation, so that a single network draws unbiased posterior samples in 3 steps with instrument physics supplied at inference time.**

## Method

### Overall Architecture
Targeting the observation model $y = Ax^\star + \sigma_y w$ with known linear forward operator $A$ and Gaussian noise level $\sigma_y$ at inference time, BAM learns a conditional flow map that transports a standard Gaussian reference to the target posterior $p(\bm{x} \mid y, A, \sigma_y)$. The pipeline flows through four tightly coupled stages: measurements and noise levels are first mapped into a scale-consistent stochastic interpolant, then processed by a modified RAM backbone that fuses physics-aware operator features with a dedicated flow-state branch to predict the average velocity field. Training combines diagonal flow matching with off-diagonal Lagrangian self-distillation from an EMA teacher, and inference draws independent posterior samples via a noise-aligned 3-step re-noising schedule.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: measurement y, operator A, noise σ_y"] --> B["Noise-Aware Measurement Conditioning<br/>Rescaled y_σ and operator α_σ A"]
    B --> C["Dual-Branch Physics-Aware Backbone<br/>RAM physics features + flow-state 1×1 fusion"]
    C --> D["Lagrangian Self-Distillation Training<br/>Diagonal FM + EMA teacher JVP distillation"]
    D --> E["Noise-Aligned 3-Step Sampling<br/>3 NFEs re-noising and jumping to s=0"]
    E --> F["Output: independent posterior samples & uncertainty"]
```

### Key Designs

**1. Noise-Aware Measurement Conditioning: stabilizing multi-scale inputs for a compact backbone**

Feeding raw measurements $y$, forward operators $A$, noise levels $\sigma_y$, and flow times $(t, s)$ directly into a 36M-parameter network is numerically fragile: $\sigma_y$ and $(t, s)$ span several orders of magnitude while the spectrum of $A$ stays fixed, causing inconsistent input scales across training. BAM eliminates this instability by conditioning on a rescaled stochastic interpolant of the measurement:

$$\bm{y}_\sigma = \alpha_\sigma A\bm{x} + \varsigma_\sigma \bm{w}, \qquad \frac{\varsigma_\sigma}{\alpha_\sigma} = \sigma$$

At inference time, the network simply receives the rescaled measurement $y_\sigma = \alpha_\sigma y$ and rescaled operator $\alpha_\sigma A$, with no explicit embedding pathway for $\sigma_y$ because the noise level is already encoded in the signal-to-noise scale of $y_\sigma$. During training, $\sigma$ is coupled to the flow time via the monotonic schedule $\sigma(t) = \sigma_{\max}\gamma t / (1 - (1-\gamma)t)$, concentrating network capacity on the critical regime where $\bm{y}_\sigma$ and the noisy iterate $\bm{x}_t$ carry comparable noise and the flow must bend to reconcile both physics and prior.

**2. Dual-Branch Physics-Aware Backbone: decoupling flow state from stacked operator updates**

BAM retains RAM's 36M-parameter DRUNet encoder-decoder, including its proximal initialization from $A^\top y$ and multiscale Krylov subspace modules that embed forward and adjoint operator evaluations directly inside the network, while reassigning RAM's two noise-level embedding slots to the source and target flow times $(t, s)$. However, simply feeding the flow state $x_t$ and measurement $y_\sigma$ through a single stacked-operator block degrades fine structures and introduces artifacts on strongly underdetermined tasks like 80% random inpainting.

In the final measurement-conditioned residual block, BAM splits the computation into two dedicated pathways—physics-aware features extracted from $y_\sigma$ and state features extracted from $x_t$ and $(s, t)$—and merges them via learned scalar gains and a $1\times 1$ convolution:

$$\bm{h}_{x_t y_\sigma} = C_{1\times 1}\big([\theta_y \bm{h}_{y_\sigma},\, \theta_x \bm{h}_{x_t}]\big)$$

Negating the backbone output yields the average velocity $\bm{v}_\theta$, defining the conditional flow map $\bm{X}_{t,s}^\theta(x \mid y_\sigma, \alpha_\sigma A) = x + (s - t)\bm{v}_\theta(x, t, s, y_\sigma, \alpha_\sigma A)$ that satisfies the identity boundary condition $\bm{X}_{t,t}^\theta(x) = x$ by construction. This lightweight dual-branch modification adds negligible parameters while noticeably improving perceptual convergence and structural fidelity.

**3. Lagrangian Self-Distillation Training: Jacobian-free distillation without adversarial losses**

To support few-step jumps from pure noise to clean posterior samples, the velocity field must match the conditional probability-flow drift on the diagonal ($s=t$) and remain trajectory-consistent off the diagonal ($s<t$). Rather than using the Eulerian characterization—which requires expensive high-dimensional spatial Jacobians—BAM enforces the Lagrangian condition by differentiating the flow map only with respect to the endpoint time $s$. The derivative $\partial_s \bm{X}_{t,s}^\theta$ is computed cheaply via an automatic-differentiation Jacobian-vector product (JVP) along the all-ones time direction and matched against the diagonal velocity predicted by a detached EMA teacher (decay $0.9999$) at the transported point.

Joint pretraining across heterogeneous image corpora and diverse forward operators naturally introduces intensity and dynamic-range mismatches that cause over-saturated outputs. Instead of adding an unstable adversarial discriminator—which ablations show yields no measurable LPIPS benefit—BAM attaches a one-sided multiscale contrast penalty active only near $s \approx 0$. Computed over non-overlapping $16\times 16$, $32\times 32$, and $64\times 64$ windows plus the global frame before clipping, this term penalizes only excessive standard deviation relative to the ground truth and is turned off ($\lambda_c = 0$) during single-dataset fine-tuning.

**4. Noise-Aligned 3-Step Sampling: matching the training locus with Brownian-bridge fallback**

Because training couples $\sigma(t)$ to $t$, each step along the decreasing schedule $1 = t_1 > t_2 > t_3$ pairs the current iterate $\bm{x}_{t_k}$ with a measurement interpolant at $\sigma_k = \sigma(t_k)$. Whenever $\sigma_k > \sigma_y$, BAM synthesizes a consistent noisier measurement by injecting the missing Gaussian variance with a fixed noise realization $\bm{\varepsilon}$ across steps:

$$\bm{y}_{\sigma_k} = \alpha_{\sigma_k} y + \sqrt{\varsigma_{\sigma_k}^2 - \alpha_{\sigma_k}^2 \sigma_y^2}\,\bm{\varepsilon}, \qquad \bm{\varepsilon} \sim \mathcal{N}(\bm{0}, \mathrm{Id})$$

At each step, the previous clean prediction is re-noised to $t_k$ and mapped directly back to $s=0$ via one evaluation of $\bm{X}_{t_k, 0}^\theta$, rather than chaining consecutive partial jumps. For small $\sigma_y$, the final step lands directly at $\sigma_3 = \sigma_y$ with no measurement re-noising; for large $\sigma_y$, stopping at $\sigma_y$ would force an overly long final jump and introduce bias, so BAM instead hits $\sigma_2 = \sigma_y$ at step two and takes a final step at $\sigma_3 < \sigma_y$ using a Brownian bridge between $A\hat{\bm{x}}^{(2)}$ and the rescaled measurement. Randomness from initialization, measurement re-noising, and step-to-step re-noising ensures independent runs yield independent posterior samples.

### Loss & Training
The full training objective combines diagonal flow matching $\ell_b$, off-diagonal Lagrangian self-distillation $\ell_{\mathrm{LSD}}$, and two auxiliary terms weighted by $g(s) = \exp(-4s)$ near $s \approx 0$:

$$\mathcal{L}(\theta) = \mathbb{E}\Big[\lambda_b \ell_b + \lambda_L \ell_{\mathrm{LSD}} + g(s)\big\{\lambda_p \ell_{\mathrm{LPIPS}}(\hat{\bm{x}}_{t,s}, \bm{x}_0) + \lambda_c \ell_{\mathrm{ctr}}(\hat{\bm{x}}_{t,s}, \bm{x}_0)\big\}\Big]$$

Training warms up on the diagonal objective for 5,000 updates before enabling the off-diagonal branch with probability $p_D = 0.25$ and endpoint sampling $s = U^4(t - 10^{-4})$ biased toward clean images. Weights are set to $\lambda_b = \lambda_L = 10^{-2}$ and $\lambda_p = 10^{-1}$ (SqueezeNet LPIPS ramped from update 100), optimized with AdamW (learning rate $10^{-5}$, weight decay $10^{-3}$, gradient clipping at 1.5). Initialized from the public RAM checkpoint, baseline BAM pretrains jointly across all operators for 170 hours on 8 H100 GPUs; dataset-specific fine-tuning ($\text{BAM}^\star$, with $\lambda_c = 0$) takes only 16 hours on 2 H100 GPUs across all problems simultaneously.

## Key Experimental Results

### Main Results
Across 40 evaluation settings spanning four datasets (DIV2K, FFHQ, AFHQ, LSUN), five linear inverse problems, and two noise levels ($\sigma_y \in \{0.025, 0.05\}$), a 3-step BAM variant achieves the best LPIPS in **38/40** settings and the best CMMD in **36/40** settings. The table below summarizes the core DIV2K and FFHQ comparisons at $\sigma_y = 0.05$ from Table 1 (`–` denotes unsupported high-resolution or unavailable baselines):

| Task | Method | NFEs | DIV2K PSNR↑ | DIV2K LPIPS↓ | DIV2K CMMD↓ | FFHQ PSNR↑ | FFHQ LPIPS↓ | FFHQ CMMD↓ |
|------|--------|------|-------------|--------------|-------------|------------|-------------|------------|
| Gaussian Deblurring | **BAM** | 3 | 24.48 | **0.35** | 0.06 | 29.63 | 0.25 | 0.10 |
| Gaussian Deblurring | **$\text{BAM}^\star$** | 3 | 24.44 | **0.35** | **0.04** | 30.16 | 0.25 | 0.08 |
| Gaussian Deblurring | $\text{RAM}^\star$ | 1 | **26.00** | 0.42 | 0.34 | **31.53** | 0.34 | 1.07 |
| Gaussian Deblurring | LATINO-PRO | 65 | 23.55 | 0.54 | 0.49 | 23.40 | 0.46 | 1.17 |
| Gaussian Deblurring | SILO | 200 | 17.20 | 0.62 | 1.84 | 24.92 | 0.38 | 0.25 |
| Gaussian Deblurring | I2SB | 50 | – | – | – | 30.24 | **0.24** | **0.02** |
| Gaussian Deblurring | UD2M | 12 | – | – | – | 29.30 | 0.29 | 0.72 |
| Super-Resolution ($\times 4$) | **BAM** | 3 | 24.30 | **0.36** | **0.08** | 28.84 | **0.27** | **0.19** |
| Super-Resolution ($\times 4$) | **$\text{BAM}^\star$** | 3 | 23.56 | 0.37 | 0.09 | 29.37 | **0.27** | **0.19** |
| Super-Resolution ($\times 4$) | $\text{RAM}^\star$ | 1 | **25.88** | 0.42 | 0.27 | 31.01 | 0.35 | 1.52 |
| Super-Resolution ($\times 4$) | LATINO-PRO | 65 | 22.82 | 0.54 | 0.59 | 23.18 | 0.53 | 0.90 |
| Super-Resolution ($\times 4$) | SILO | 200 | 16.53 | 0.64 | 2.04 | 25.04 | 0.37 | 0.20 |
| Super-Resolution ($\times 4$) | UD2M | 12 | – | – | – | 28.16 | 0.31 | 0.30 |
| Inpainting (80% Mask) | **BAM** | 3 | 26.61 | **0.27** | **0.02** | 31.50 | 0.23 | 0.08 |
| Inpainting (80% Mask) | **$\text{BAM}^\star$** | 3 | 25.66 | **0.27** | 0.03 | 31.57 | **0.20** | **0.05** |
| Inpainting (80% Mask) | $\text{RAM}^\star$ | 1 | **27.61** | 0.32 | 0.18 | **32.40** | 0.29 | 1.12 |
| Inpainting (80% Mask) | LATINO-PRO | 65 | 11.25 | 0.71 | 2.01 | 13.44 | 0.79 | 2.63 |
| Inpainting (80% Mask) | SILO | 200 | 12.92 | 0.73 | 2.91 | 17.46 | 0.52 | 1.00 |
| Inpainting (80% Mask) | UD2M | 12 | – | – | – | 29.29 | 0.25 | 0.21 |

BAM also transfers effectively beyond standard linear natural-image tasks. On nonlinear noisy JPEG restoration (FFHQ, $Q=10$), fine-tuned $\text{BAM}^\star$ reaches 30.95 dB PSNR, 0.236 LPIPS, and 0.12 CMMD, clearly outperforming UD2M (30.95 / 0.283 / 0.42) and $\text{RAM}^\star$ (30.44 / 0.424 / 0.63). On unseen spatially varying blind motion deblurring paired with a pretrained Kernel Prediction Network (KPN), BAM achieves 23.37 dB PSNR and 0.340 LPIPS on DIV2K—beating RAM (22.85 / 0.388)—and produces visibly sharper restorations on real Köhler camera-shake photographs. On 51-view LIDC-IDRI sparse-view CT, 10 hours of fine-tuning recovers fine lung vessels smoothed out by RAM, while the 64-sample pixelwise standard deviation closely tracks the empirical mean error $|\mathrm{GT} - \mathrm{mean}|$ in both spatial pattern and magnitude. Finally, TensorRT INT8 quantization combined with PhysicsBlock kernel reformulation cuts $512\times 512$ latency on an NVIDIA A40 GPU from 280.56 ms to 79.91 ms ($3.51\times$ speedup) without quantization-aware fine-tuning.

### Ablation Study
The table below consolidates key ablations on measurement conditioning (Appendix D.1), sampling step count on 64 FFHQ images (Tables 2 and 3), and posterior mean accuracy versus MMSE regression (Table 10):

| Ablation Axis | Config / Task | PSNR↑ | LPIPS↓ | CMMD↓ | Note |
|---------------|---------------|-------|--------|-------|------|
| Conditioning (LSDIR Deblur, $\sigma_y=0.05$) | Raw measurement $y$ | 22.22 | – | – | Unscaled input suffers scale mismatch |
| Conditioning (LSDIR Deblur, $\sigma_y=0.05$) | Noise-aware $y_\sigma$ | **26.23** | – | – | ~+4.0 dB gain over raw $y$ |
| Sampling Steps (FFHQ Deblur, $\sigma_y=0.025$) | BAM 1-step | 26.56 | 0.323 | 0.334 | Blurry single-step jump |
| Sampling Steps (FFHQ Deblur, $\sigma_y=0.025$) | BAM 2-step | 29.68 | 0.249 | 0.149 | Large jump in fidelity and realism |
| Sampling Steps (FFHQ Deblur, $\sigma_y=0.025$) | BAM 3-step | **30.63** | **0.232** | **0.089** | Best across all metrics |
| Sampling Steps (FFHQ Inpaint, $\sigma_y=0.05$) | BAM 1-step | 26.66 | 0.372 | 0.276 | Weak single-step recovery |
| Sampling Steps (FFHQ Inpaint, $\sigma_y=0.05$) | BAM 2-step | 31.06 | **0.214** | 0.126 | Slightly lower LPIPS at high noise |
| Sampling Steps (FFHQ Inpaint, $\sigma_y=0.05$) | BAM 3-step | **31.50** | 0.228 | **0.078** | Best PSNR and distributional CMMD |
| Posterior Mean vs MMSE (FFHQ CS, $\sigma_y=0.025$) | BAM single-draw avg | 34.58 | – | – | Sharp individual realizations |
| Posterior Mean vs MMSE (FFHQ CS, $\sigma_y=0.025$) | BAM 64-draw mean | **36.18** | – | – | Surpasses dedicated $\text{RAM}^\star$ (33.74 dB) |

### Key Findings
- **Noise-aware measurement rescaling ($y_\sigma$) is the single highest-leverage design choice**: Replacing raw $y$ with the stochastic-interpolant measurement $y_\sigma$ boosts mean PSNR on LSDIR Gaussian deblurring from 22.22 dB to 26.23 dB (+4.0 dB), confirming that harmonizing noise and operator scales is essential for compact backbones.
- **Individual samples stay sharp while their empirical mean beats MMSE regression**: Averaging 64 independent BAM draws outperforms problem-specific $\text{RAM}^\star$ in PSNR on 4 of 5 FFHQ tasks (deblurring 32.49 vs. 32.31 dB, inpainting 34.20 vs. 33.36 dB, demosaicing 38.10 vs. 37.36 dB, compressed sensing 36.18 vs. 33.74 dB), demonstrating calibrated posterior diversity without mean bias.
- **Two vs. three steps expose a mild distortion-perception trade-off, and GAN losses are unnecessary**: At $\sigma_y = 0.05$, 3 steps always deliver the best PSNR and CMMD, whereas 2 steps achieve slightly lower LPIPS on super-resolution, inpainting, demosaicing, and compressed sensing. Adding a UD2M-style discriminator during FFHQ super-resolution fine-tuning produces nearly identical LPIPS curves, justifying the discriminator-free recipe.
- **Fine-tuning helps narrow OOD domains more than diverse corpora**: Short fine-tuning yields large LPIPS and FID gains on domain-specific datasets (FFHQ, AFHQ, LSUN), whereas the generalist pretrained BAM already performs slightly better on diverse high-resolution DIV2K scenes.

## Highlights & Insights
- **Challenging the billion-parameter prior orthodoxy in inverse problems**: Because measurements strongly constrain the solution manifold, posterior sampling does not require massive unconditional diffusion priors; BAM pushes the quality-cost Pareto frontier outward with just 36M parameters and 3 NFEs, making generative Bayesian imaging accessible on modest hardware.
- **Implicit noise conditioning via normalized measurement interpolants**: Encoding $\sigma_y$ into the rescaled observation $\bm{y}_\sigma$ rather than a separate embedding vector eliminates cross-scale numerical instability while giving inference-time re-noising and high-noise Brownian-bridge fallback a clean probabilistic grounding.
- **A transferable blueprint for upgrading any unrolled physics network**: Pairing an existing unrolled restoration architecture with a dual-branch state fusion block and Lagrangian self-distillation converts deterministic MMSE solvers into few-step posterior samplers, providing a direct template for MRI, microscopy, seismic inversion, and computational astronomy.

## Limitations & Future Work
- **Restricted noise and forward-model assumptions**: BAM currently assumes additive Gaussian noise and linear or mildly nonlinear forward operators (approximating JPEG rounding with linear chroma subsampling), leaving Poisson shot noise, speckle noise, and strongly nonlinear physics (e.g., phase retrieval) unaddressed.
- **Non-blind setup and lack of misspecification detection**: The forward operator must be supplied externally (blind deblurring still depends on a pretrained KPN), and BAM provides no built-in out-of-distribution or operator-misspecification warning, risking silently unreliable posteriors under severe shift.
- **Open theoretical guarantees and post-quantization recovery**: Formal convergence and posterior-accuracy bounds for amortized conditional flow maps remain open; on the deployment side, INT8 quantization currently incurs a 1.3 dB PSNR drop that quantization-aware fine-tuning and broader operator libraries could close.

## Related Work & Insights
- **vs RAM (ICLR 2026)**: RAM uses the same 36M-parameter operator-conditioned DRUNet across linear inverse problems, but trains for deterministic MMSE point estimates that blur fine detail and lack uncertainty maps; BAM upgrades the backbone into a 3-step conditional flow map to enable realistic posterior sampling and spatial uncertainty quantification.
- **vs Zero-Shot Diffusion Solvers (TReg, LATINO-PRO, SILO)**: These methods rely on billion-parameter latent diffusion priors with inference-time approximate likelihood guidance over 65–200 NFEs, often introducing hallucinations or noise artifacts; BAM embeds the physical operator directly into a compact conditional flow map, eliminating guidance weights and winning in 3 NFEs.
- **vs Task-Specific Conditional Samplers (I2SB, UD2M, FlowMapSR)**: I2SB and UD2M require separate checkpoints per dataset, operator, and noise level, while FlowMapSR transports deterministically from low-resolution latents without operator conditioning; BAM unifies cross-operator amortization and random-source posterior sampling in one lightweight model.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Upgrading a lightweight unrolled restoration backbone into a Lagrangian self-distilled conditional flow map cleanly bridges the gap between zero-shot flexibility and physics-aware fidelity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 4 natural image benchmarks, 5 linear tasks, blind motion deblurring, nonlinear JPEG, sparse-view CT uncertainty maps, and TensorRT INT8 deployment.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition with crisp motivation, transparent ablations, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ A 36M-parameter, 3-step foundation model lowers the compute and data barrier for Bayesian computational imaging, with strong immediate utility for scientific and medical imaging.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Reconstruct Anything Model: A Lightweight General Model for Computational Imaging](../../ICLR2026/image_restoration/reconstruct_anything_model_a_lightweight_general_model_for_computational_imaging.md)
- [\[ICLR 2027\] Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)
- [\[ICLR 2027\] MambaVF: State Space Model for Efficient Video Fusion](mambavf_state_space_model_for_efficient_video_fusion.md)
- [\[ICLR 2027\] RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution](relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re.md)
- [\[ICLR 2027\] Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate](super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate.md)

</div>

<!-- RELATED:END -->
