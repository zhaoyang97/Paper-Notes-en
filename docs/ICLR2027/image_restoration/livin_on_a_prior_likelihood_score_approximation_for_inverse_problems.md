---
title: >-
  [Paper Note] Livin' on a Prior: Likelihood Score Approximation for Inverse Problems
description: >-
  [ICLR 2027][Image Restoration][Inverse Problems] LSA keeps a pretrained unconditional generative prior frozen and learns a lightweight, decoupled likelihood score network from few real pairs or self-generated samples, matching or surpassing posterior samplers with orders-of-magnitude fewer NFEs and supporting zero-retraining prior swapping.
tags:
  - ICLR 2027
  - Image Restoration
  - Inverse Problems
  - Likelihood Score Approximation
  - Stochastic Interpolants
date: 2026-12-19
content_hash: a20075a335e5809e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/) for clean math rendering, diagrams, and cross-venue search.

# Livin' on a Prior: Likelihood Score Approximation for Inverse Problems

**Conference**: ICLR 2027  
**arXiv**: [2609.34446](https://arxiv.org/abs/2609.34446)  
**OpenReview**: [https://openreview.net/forum?id=PojV5P2w7y](https://openreview.net/forum?id=PojV5P2w7y)  
**Area**: Image Restoration  
**Keywords**: Inverse Problems, Likelihood Score Approximation, Diffusion Models, Stochastic Interpolants, Image and Speech Restoration  
**Web**: [https://en.papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/](https://en.papernotes.org/ICLR2027/image_restoration/livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/)  

## TL;DR
This paper introduces Likelihood Score Approximation (LSA), which keeps a pretrained unconditional generative prior frozen and trains an independent, lightweight likelihood-score network from either scarce real pairs or prior self-generated samples, outperforming posterior-sampling and low-data adaptation baselines across image and speech inverse problems with orders-of-magnitude fewer NFEs while enabling post-training prior swapping without retraining.

## Background & Motivation
Image super-resolution, deblurring, inpainting, and high-dynamic-range reconstruction—as well as speech enhancement, bandwidth extension, and STFT phase retrieval—all share the structure of an inverse problem: recovering a clean signal $x_0$ from a corrupted observation $y = \mathcal{A}(x_0) + \eta$. Under a Bayesian view, the posterior $p(x_0 \mid y) \propto p(y \mid x_0)p(x_0)$ cleanly separates a reusable clean-data prior from a task-specific observation likelihood. Existing diffusion and flow-matching solvers, however, split into two disconnected regimes. When the degradation operator $\mathcal{A}$ is known, inference-time posterior samplers (such as DPS, DAPS, RED-diff, and RePS) pair an unconditional prior with operator-based guidance during sampling; they need no paired training data, yet repeatedly backpropagate through the operator and denoiser, costing thousands of network function evaluations (NFEs) and failing whenever $\mathcal{A}$ is unknown. Conversely, paired conditional adaptation methods (such as ControlNet, LoRA, or end-to-end conditional models) handle unknown degradations, but either overfit under extreme data scarcity or tightly couple observation branches to the prior's weights and intermediate activations, forcing full retraining whenever the prior is upgraded or changed.

The core tension is that practical inverse problems span both regimes—unknown degradations with tiny paired datasets and known degradations where one wants zero real pairs and fast inference—yet current methods either push all observation physics into expensive test-time backpropagation or entangle the task adaptation inside the prior backbone, failing to realize the modularity promised by Bayes' rule.

Formulating both unconditional and observation-conditioned generation along a single Gaussian stochastic-interpolant path, the authors show that the difference between the posterior and prior vector fields is strictly proportional to the interpolation-time likelihood score $\nabla_x \log p_t(y \mid x)$ in both score and velocity coordinates. **Core idea: freeze the pretrained unconditional prior completely and train a standalone likelihood-score approximator (LSA) taking only $(x, y, t)$ via additive residual regression—using scarce real pairs (e.g., 1 min of speech or 25–128 images) when the degradation is unknown, or prior self-generated samples passed through $\mathcal{A}$ when it is known—achieving extreme data efficiency, low-NFE inference, and zero-retraining prior swapping in one unified framework.**

## Method

### Overall Architecture
LSA operates on a one-sided Gaussian stochastic-interpolant path $X_t = \alpha_t X_0 + \sigma_t \epsilon$ that places the unconditional prior and the conditional posterior on the same probability path. The pipeline unfolds in three stages: first, paired training data are assembled either from a small fixed real dataset or from prior self-generated samples passed through a known operator; next, the unconditional prior is kept frozen while an independent, lightweight LSA network sharing no weights or intermediate features is trained via stop-gradient residual regression to close the gap between the prior and posterior vector fields; finally, at inference time, the frozen prior can optionally be swapped for any path-compatible prior without retraining, and deterministic ODE or stochastic SDE sampling is run with time-dependent guidance scaling and restart refinement to produce the restored signal $\hat{x}_0$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inverse Problem & Frozen Prior<br/>Unknown Degradation / Known Operator A"] --> B["Dual-Regime Paired Data Construction<br/>Scarce Real Pairs or Self-Generated (X0, Y)"]
    B --> C["Decoupled Additive Likelihood Approximation<br/>Frozen Prior f_theta + Standalone l_psi Regression"]
    C -->|Optional upgrade or domain shift| D["Post-Training Prior Swapping<br/>Swap Path-Compatible Prior Zero-Shot"]
    C -->|Keep original prior| E["Guided & Restart Posterior Sampling<br/>ODE/SDE + Guidance zeta_t + Restart Refinement"]
    D --> E
    E --> F["Restored Clean Signal x_hat_0"]
```

### Key Designs

**1. Dual-Regime Paired Data Construction: Unifying Scarce Real Pairs and Known-Operator Self-Generation**

Prior approaches typically treat unknown-operator paired learning and known-operator posterior sampling as separate algorithms. LSA unifies both behind a single paired-data interface $(X_0, Y) \sim \pi_{\mathrm{pair}}$. When the degradation operator is unknown, training uses a tiny fixed set of real clean-observation pairs—such as 1 or 10 minutes of EARS speech ($\sim 0.16\%$ and $1.6\%$ of the training split), 128 ImageNet-256 pairs ($\sim 0.01\%$), or as few as 25 ImageNet-512 pairs—repeated within epochs with pair-preserving dihedral augmentations ($90^\circ$ rotations and horizontal flips), without ever accessing or resampling the degradation operator.

When the degradation operator $\mathcal{A}$ is known and real paired data are unavailable, LSA switches to a self-generated regime: at each training epoch, 128 clean samples are drawn from the frozen prior into a growing pool and corrupted on the fly by $\mathcal{A}$. This effectively amortizes expensive test-time operator backpropagation into a one-time offline likelihood-learning phase, reducing inference to tens of forward passes with no operator differentiation.

**2. Decoupled Additive Likelihood Approximation: Coordinate-Agnostic Composition with Zero Prior Coupling**

Standard adapters such as ControlNet and LoRA inject residuals into or modify internal prior blocks, while residual-correction methods like DEFT still feed prior Tweedie estimates or operator-derived likelihood features into the auxiliary network, binding it to a specific prior or operator. Exploiting the exact affine relation between score and velocity along a Gaussian interpolant, the authors prove that the posterior-minus-prior residual equals the same interpolation-time likelihood score up to a known time-dependent factor across score, velocity, and data-prediction coordinates:

$$s_{\mathrm{post}}(x,y,t) - s_{\mathrm{prior}}(x,t) = \ell_t(x,y), \qquad v_{\mathrm{post}}(x,y,t) - v_{\mathrm{prior}}(x,t) = \kappa_t \ell_t(x,y)$$

where $\kappa_t = \sigma_t(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t)/\alpha_t$ (and $\sigma_t^2/\alpha_t$ in data-prediction coordinates). Consequently, any frozen prior—whether natively trained as a score model (NCSN++) or a flow-matching velocity model (PixelDiT)—is analytically converted to the chosen target coordinate $f \in \{s, v\}$ and summed directly with the standalone LSA output: $\widehat{f}_{\theta,\psi}(x, y, t) = f_\theta(x, t) + \widehat{\ell}_\psi^f(x, y, t)$. Because LSA takes only $(x, y, t)$ and shares neither parameters nor intermediate features with the prior, a compact 1.01M–2.16M NCSN++ network suffices to steer a frozen 797M PixelDiT-XL prior on ImageNet, curbing overfitting in ultra-low-data regimes.

**3. Post-Training Prior Swapping: Zero-Retraining Model Upgrades and Domain Adaptation**

At the unrestricted population optimum, the trained LSA network converges to $\widehat{\ell}^{f*} = \ell_t^f(x,y) + \bigl(f_{\mathrm{prior}}(x,t) - f_\theta(x,t)\bigr)$, capturing the true likelihood score plus the frozen prior's approximation error $\Delta_\theta^f$. Because the prior and LSA interact exclusively by adding their output vector fields, the frozen prior can be replaced after training by any other generative model sharing the same $(\alpha_t, \sigma_t)$ schedule—whether a larger-data prior, a target-domain prior, or even a different architecture—without retraining LSA.

Although swapping priors does not preserve the exact prior-error compensation term $\Delta_\theta^f$, empirically the likelihood component dominates. On out-of-domain VoiceBank-DEMAND speech enhancement, keeping the EARS-trained LSA fixed while replacing the EARS prior with an Urgent or VoiceBank prior substantially improves PESQ and FAD; replacing an NCSN++ speech prior with an ADM prior trained on the same dataset likewise maintains comparable restoration quality.

**4. Guided & Restart Posterior Sampling: Balancing Fidelity and Perceptual Quality at Low NFE**

Once the additive posterior field is formed, the analytical score–velocity conversion enables both deterministic probability-flow ODE sampling and stochastic-interpolant SDE sampling ($w_t = \rho w_t^{\mathrm{KL}}$, with $\rho=0$ recovering the ODE) without training a second model. To sharpen restoration at very low NFE budgets, the authors add two inference-time refinements. First, a linear time-dependent guidance weight $\zeta_t = (1-t)\zeta_0 + t\zeta_1$ modulates the LSA contribution relative to the prior along the trajectory via $\widehat{f}_\zeta = f_\theta + \zeta_t \widehat{\ell}_\psi^f$. Second, a single-step restart refinement re-noises the initial clean estimate $\widehat{X}_0$ back to an intermediate time $\tau$ along the same Gaussian path, $X_\tau = \alpha_\tau \widehat{X}_0 + \sigma_\tau \epsilon$, using fresh Gaussian noise and integrates back to $t=0$ conditioned on the same observation $y$. All refinement evaluations are counted in the reported NFE, and step count, $(\zeta_0, \zeta_1)$, and $\tau$ are tuned on held-out validation pairs via HyperOpt.

### Loss & Training

With the prior output wrapped in a stop-gradient operator, LSA is trained over sampled pairs $(X_0, Y)$, Gaussian noise $\epsilon$, and $t \sim \mathcal{U}(t_{\mathrm{eps}}, 1-t_{\mathrm{eps}})$ via time-weighted squared-error residual regression:

$$\mathcal{L}_{\mathrm{LSA}}^{f}(\psi) = \mathbb{E}_{(X_0, Y), t, \epsilon}\!\left[\lambda_f(t)\left\|\operatorname{sg}\!\left[f_\theta(X_t, t)\right] + \widehat{\ell}_\psi^f(X_t, Y, t) - T_t^f\right\|_2^2\right]$$

where $T_t^s = -\epsilon/\sigma_t$ for score, $T_t^v = \dot{X}_t$ for velocity, and $T_t^d = X_0$ for data prediction. Under compatible representations $\widehat{\ell}_\psi^v = \kappa_t \widehat{\ell}_\psi^s$, the velocity and score losses differ pointwise by $\kappa_t^2$, making the two objectives identical when $\lambda_s(t) = \kappa_t^2 \lambda_v(t)$. All experiments use the linear Gaussian path $\alpha_t = 1-t, \sigma_t = ct$ with $c=1$ for images and $c=0.5$ for magnitude-compressed complex-STFT speech ($\alpha=0.5, \beta=0.15$). Models are optimized with Adam (batch size 64, learning rate stepped from $2\times 10^{-4}$ down to $2.5\times 10^{-5}$ over 150 epochs), and the final checkpoint is used directly without metric-based early stopping.

## Key Experimental Results

### Main Results

On the ImageNet-256 DAPS benchmark (100 test images, additive Gaussian noise $\sigma_y=0.05$, known-operator self-generated regime with zero real paired training data; reported NFEs include restart steps), LSA compares against strong posterior samplers and ControlNet as follows:

| Task | Method | NFE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|------|--------|-------|--------|--------|---------|-------|
| Super-resolution ($4\times$) | DMAP | ~300 | 25.39 | .661 | .229 | 74.65 |
| Super-resolution ($4\times$) | DAPS | 1k | **25.89** | .694 | .276 | 83.57 |
| Super-resolution ($4\times$) | ControlNet | 26 | 25.06 | .675 | .237 | 92.15 |
| Super-resolution ($4\times$) | LSA (Ours) | **23** | 25.57 | **.700** | **.215** | **70.38** |
| Gaussian deblurring | DAPS | 1k | **26.15** | .684 | .253 | 75.68 |
| Gaussian deblurring | ControlNet | 26 | 25.08 | .668 | .242 | 99.82 |
| Gaussian deblurring | LSA (Ours) | **21** | 25.39 | **.690** | **.212** | **69.34** |
| Motion deblurring | RePS | 1k | **28.95** | .801 | .169 | 53.15 |
| Motion deblurring | DAPS† | 1k | – | .769 | .175 | 47.09 |
| Motion deblurring | LSA (Ours) | **42** | 28.18 | **.802** | **.130** | **32.45** |
| Nonlinear deblurring | RED-diff | 1k | **30.07** | .754 | .211 | 51.22 |
| Nonlinear deblurring | DAPS | 4k | 27.73 | .724 | .169 | 59.87 |
| Nonlinear deblurring | LSA (Ours) | **18** | 27.10 | **.789** | **.148** | **41.78** |
| Inpainting (box) | MAS | – | 21.15 | **.817** | .168 | 95.96 |
| Inpainting (box) | DAPS | 1k | **21.43** | .725 | .214 | 109.85 |
| Inpainting (box) | LSA (Ours) | **34** | 20.42 | .782 | **.161** | **92.43** |
| Inpainting (random) | RePS | 1k | **28.97** | .829 | .115 | 27.52 |
| Inpainting (random) | LSA (Ours) | **12** | 28.75 | **.847** | **.113** | **27.36** |
| High dynamic range (HDR) | RePS | 4k | 26.37 | .843 | .157 | 37.23 |
| High dynamic range (HDR) | DAPS | 4k | 26.30 | .717 | .175 | 64.19 |
| High dynamic range (HDR) | LSA (Ours) | **20** | **28.30** | **.871** | **.120** | **25.64** |

LSA also leads consistently in ultra-low-data real-pair benchmarks across both modalities. On ImageNet-512 $8\times$ super-resolution (CSE protocol), LSA reaches FID 40.76 with only 25 real pairs and 12 NFEs (vs. 75.64 at 500 NFEs for DPS+CSE), and with 100 real pairs (FID 36.48) outperforms DMAP+CSE trained on 1,000 pairs (FID 36.64). On ImageNet-256 with 128 real pairs, LSA beats ControlNet, LoRA, and DEFT on both LPIPS and FID across all five evaluated tasks (e.g., nonlinear deblurring FID 52.21 vs. 100.87 for LoRA and 119.78 for ControlNet). On EARS speech restoration, 1-minute paired speech enhancement achieves PESQ 1.63 / FAD 0.58 (vs. 1.48 / 0.74 for ControlNet and 1.44 / 1.95 for direct posterior training), while self-generated STFT phase retrieval reaches near-lossless PESQ 4.55 and FAD 0.011.

### Ablation Study

The table below summarizes two key ablations: (1) inference-time refinement on the fixed 1-minute EARS speech-enhancement LSA model, and (2) parameterization and backbone choices on ImageNet-256 Gaussian deblurring with 128 real pairs.

| Ablation Axis | Config | NFE ↓ | Key Metric 1 | Key Metric 2 | Note |
|---------------|--------|-------|--------------|--------------|------|
| Inference (1-min speech) | No restart, $\zeta=1$ | – | PESQ 1.36 | FAD 1.11 | Vanilla ODE baseline (Avg. nMOS 2.76) |
| Inference (1-min speech) | Restart, $\zeta=1$ | – | PESQ 1.47 | FAD 0.70 | Single restart markedly improves perceptual quality |
| Inference (1-min speech) | Restart, $\zeta=2$ | – | PESQ 1.51 | FAD 1.82 | Constant high guidance boosts SI-SDR (10.56) but degrades FAD |
| Inference (1-min speech) | No restart, $\zeta: 3\to 0$ | – | PESQ **1.52** | FAD 1.29 | Decaying guidance raises PESQ but FAD stays high without restart |
| Inference (1-min speech) | Restart, $\zeta: 3\to 0$ | – | PESQ 1.51 | FAD **0.35** | Joint refinement yields best Avg. nMOS (3.81) and FAD |
| Parameterization (IN256) | Score (obs. marginal, $t_{\mathrm{start}}=.878$) | 41 | LPIPS .217 | FID 72.86 | Requires $t_{\mathrm{start}}<1$ to avoid endpoint singularity |
| Parameterization (IN256) | Velocity (Gaussian, $t_{\mathrm{start}}=.907$) | 49 | LPIPS .216 | FID 70.23 | Best FID and supports direct $t_{\mathrm{start}}=1.0$ sampling |
| Parameterization (IN256) | Data pred (obs. marginal, $t_{\mathrm{start}}=.819$) | 31 | LPIPS .229 | FID 75.72 | Slightly higher PSNR (25.10) but weaker perceptual metrics |
| Backbone (IN256) | PixelDiT LSA (0.98M, $t_{\mathrm{start}}=.840$) | **22** | LPIPS **.213** | FID **68.31** | Halves NFE and improves FID over 1.01M NCSN++ |

### Key Findings
- **Guidance decay and restart refinement work synergistically**: In the 1-minute speech-enhancement ablation, raising guidance to a constant $\zeta=2$ pushes SI-SDR to 10.56 but degrades FAD to 1.82 due to over-conditioning; decaying guidance linearly from $\zeta_1=3$ (noise end) to $\zeta_0=0$ (data end) together with a single restart drops FAD to 0.35 and lifts Avg. nMOS to 3.81.
- **Zero-retraining prior swapping mitigates domain shift**: Evaluated out-of-domain on VoiceBank-DEMAND, the EARS-trained LSA paired with the EARS prior scores PESQ 2.19 and FAD 1.02; keeping LSA untouched while swapping in the Urgent or VoiceBank prior raises PESQ to 2.32 and cuts FAD to 0.78 and 0.52, respectively, surpassing full-data direct posterior training (PESQ 2.23, FAD 0.89).
- **Robustness across parameterizations and mild stochasticity**: Score, velocity, and data-prediction coordinates perform closely on 128-pair Gaussian deblurring, with velocity offering both singularity-free $t=1$ initialization and the strongest FID; moreover, mild SDE stochasticity ($\rho \in [0.09, 0.18]$) provides consistent gains over deterministic ODE sampling ($\rho=0$) on speech bandwidth extension.
- **Strong quality-compute trade-off**: Across all ImageNet-256 tasks, LSA needs only 12–42 NFEs (1–2 orders of magnitude fewer than the 1k–4k NFEs of DAPS and RePS) while winning on FID, LPIPS, and SSIM, trading off only modest PSNR on a few deblurring tasks against distortion-oriented high-NFE baselines.

## Highlights & Insights
- **Pure vector-field-level conditioning interface**: LSA injects no intermediate activations into the prior and consumes neither prior Tweedie estimates nor operator gradients—combining the two models solely by summing their output fields. This minimal interface allows a 1M-parameter network to steer an 800M-parameter prior without overfitting at $0.01\%$ data, while naturally unlocking post-training prior swapping across checkpoints, datasets, and architectures (e.g., NCSN++ to ADM).
- **Amortizing known-operator posterior sampling via self-generated residuals**: When $\mathcal{A}$ is known, instead of backpropagating through the operator at every sampling step like DPS/DAPS, LSA draws clean samples from the frozen prior to train a compact likelihood network offline, eliminating test-time operator differentiation and compressing inference from thousands of NFEs to tens.
- **Transferable modular conditioning paradigm**: The exact residual equivalence across score, velocity, and data-prediction coordinates transfers directly to medical image reconstruction, physics-based scientific inverse problems, and compositional multi-condition generation—any domain with strong evolving unconditional priors and scarce paired observations can reuse frozen priors with lightweight additive likelihood heads.

## Limitations & Future Work
- **Per-task offline training overhead**: In the known-operator setting, zero-shot posterior samplers (DAPS, RePS) work immediately given $\mathcal{A}$, whereas LSA requires generating prior samples and training a dedicated likelihood network per degradation, paying off mainly when many test samples share the same operator.
- **Prior-error mismatch under prior swapping**: Because the population optimum $\widehat{\ell}^{f*} = \ell_t^f + \Delta_\theta^f$ absorbs the original prior's approximation error $\Delta_\theta^f$, swapping to a substantially different prior can introduce residual mismatch, and the replacement prior must strictly adhere to the same $(\alpha_t, \sigma_t)$ probability path.
- **Validation-based inference hyperparameter search**: Optimal NFE, guidance endpoints $(\zeta_0, \zeta_1)$, start time $t_{\mathrm{start}}$, and restart time $\tau$ are currently selected via 150 HyperOpt trials on held-out validation pairs; developing tuning-free adaptive schedules and extending a single LSA model to handle multiple or blind degradations jointly are natural next steps.

## Related Work & Insights
- **vs DAPS / RePS / RED-diff (inference-time posterior samplers)**: These methods require no task-specific training when $\mathcal{A}$ is known, but incur 1k–4k NFEs via repeated operator guidance and cannot handle unknown degradations; LSA shifts operator knowledge into lightweight offline training (from scarce real pairs or self-generated data), slashing inference to 12–42 NFEs while covering unknown degradations.
- **vs ControlNet / LoRA (low-data conditional adaptation)**: ControlNet duplicates half of the prior blocks (125M trainable parameters) and LoRA modifies internal attention projections, binding both tightly to a single prior architecture and making them prone to overfitting on 25–128 pairs; LSA uses a standalone 1M–2M network added only at the output field, outperforming both and supporting zero-retraining prior swapping.
- **vs DEFT / Supervised Guidance Training (residual $h$-transform learning)**: DEFT also learns a posterior–prior score residual via simulation-free denoising, but conditions on prior-derived Tweedie estimates and operator-informed likelihood features within score-based diffusion; LSA conditions solely on $(x, y, t)$ without prior outputs or operator features and unifies score, velocity, and data-prediction coordinates with ODE/SDE sampling.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly decouples additive likelihood residual learning from the frozen prior under stochastic interpolants, unifying few-pair unknown degradations, self-generated known operators, and zero-retraining prior swapping.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across speech and image modalities, 10+ inverse problems, extreme low-data regimes, and thorough ablations on parameterizations, backbones, stochasticity, inference refinements, and prior swapping.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous and transparent derivations, well-documented appendices covering all implementation details, and tight alignment between figures, tables, and prose.
- Value: ⭐⭐⭐⭐⭐ Delivers extreme data efficiency, 1–2 orders of magnitude faster sampling, and modular prior reuse, offering high practical value for diffusion and flow-based inverse problem solvers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)
- [\[ICLR 2027\] Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)
- [\[ICLR 2026\] FAST-DIPS: Adjoint-Free Analytic Steps and Hard-Constrained Likelihood Correction for Diffusion-Prior Inverse Problems](../../ICLR2026/image_restoration/fastdips_adjointfree_analytic_steps_and_hardconstrained_likelihood_correction_fo.md)
- [\[NeurIPS 2026\] Exact Posterior Score Estimation for Solving Linear Inverse Problems](../../NeurIPS2026/image_restoration/exact_posterior_score_estimation_for_solving_linear_inverse_problems.md)
- [\[CVPR 2026\] Dual Ascent Diffusion for Inverse Problems](../../CVPR2026/image_restoration/dual_ascent_diffusion_for_inverse_problems.md)

</div>

<!-- RELATED:END -->
