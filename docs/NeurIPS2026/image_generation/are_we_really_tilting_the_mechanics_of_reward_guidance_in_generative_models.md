---
title: >-
  [Paper Note] Are we really tilting? The mechanics of reward guidance in flow and diffusion models
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Models] Reveals that reward hacking in reward-guided diffusion stems fundamentally from finite-particle plug-in estimation of the Doob h-transform, and proposes a zero-compute closed-form reward damping schedule to eliminate within-mode bias alongside best-of-N sampling for cross-mode selection.
tags:
  - NeurIPS 2026
  - Image Generation
  - Diffusion Models
  - Flow Matching
  - Reward Guidance
date: 2026-12-01
content_hash: 2606028840000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/) for clean math rendering, diagrams, and cross-venue search.

# Are we really tilting? The mechanics of reward guidance in flow and diffusion models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02884](https://arxiv.org/abs/2606.02884)  
**Code**: [https://github.com/sanjitdp/reward-guidance](https://github.com/sanjitdp/reward-guidance)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Flow Matching, Reward Guidance, Reward Hacking, Best-of-N Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/](https://en.papernotes.org/NeurIPS2026/image_generation/are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models/)  

## TL;DR
This paper proves that reward hacking during test-time reward guidance in diffusion and flow models stems fundamentally from the bias of finite-particle plug-in estimators of the Doob $h$-transform, and introduces a zero-cost closed-form reward damping schedule to rectify within-mode variance collapse and mean overshoot while elucidating best-of-$N$ sampling for mode selection.

## Background & Motivation
Flow matching and diffusion generative models have emerged as the foundational paradigm for high-fidelity synthesis across text-to-image generation, computational chemistry, and protein engineering. In numerous downstream scenarios, however, unconditionally sampling from the learned distribution is insufficient. Instead, practitioners aim to steer generation at inference time—without modifying or fine-tuning model parameters—toward a reward-tilted measure $\tilde{\rho}_1(x) \propto \rho_1(x) e^{\lambda r(x)}$ defined by an external reward (such as aesthetic metrics, human preferences, or chemical binding affinities). Conceptually, the Doob $h$-transform under the stochastic interpolant framework offers a mathematically grounded formulation rooted in stochastic optimal control to realize exact reward tilting.

Nevertheless, in practical deployments, reward guidance algorithms are notoriously vulnerable to reward hacking: as the guidance strength $\lambda$ increases, generated samples aggressively over-optimize the surrogate reward at the expense of distribution fidelity, resulting in unnatural artifacts, severe color saturation, or the outright deletion of key prompt concepts. Previous investigations have largely attributed this degradation to the vulnerabilities of neural reward functions or implicit training biases in diffusion models. Concurrently, practitioners often rely on best-of-$N$ sampling as an empirical patch to salvage generation quality, yet the precise mechanics explaining why best-of-$N$ succeeds where trajectory guidance fails have remained poorly understood.

The core tension lies in the intractability of the exact Doob $h$-function $h_t(x) = \mathbb{E}[e^{\lambda r(X_1)} \mid X_t=x]$, which compels all practical guidance pipelines (e.g., GLASS flows, Diamond maps, or flow map guidance) to rely on a finite-particle plug-in estimator. **The core idea of this work is that even in elementary Gaussian settings with quadratic rewards, finite-particle plug-in estimators provoke two analytically provable failure modes—within-mode reward hacking characterized by exponential covariance collapse and mean overshoot, and an inability to perform long-range mode selection; a closed-form, zero-compute reward damping schedule resolves the within-mode bias, while best-of-$N$ sampling compensates for mode selection.**

## Method

### Overall Architecture
Under the probability flow ODE $\dot{x}_t = b_t(x_t)$ associated with stochastic interpolants, sampling from the reward-tilted measure requires adding the score drift $\frac{1}{2}(\sigma_t \sigma_t^\top) \nabla \log h_t(x_t)$ with a memoryless noise schedule $\sigma_t = \sqrt{2(1-t)/t} I_d$. Practical algorithms approximate $h_t(x)$ via a $k$-particle Monte Carlo average $\hat{h}_t^{(k)}(x) = \frac{1}{k}\sum_{i=1}^k e^{\lambda r(X_1^{(i)})}$. The paper proves that as the numerical integration step size vanishes, continuous trajectories converge to an idealized deterministic "plug-in flow". By evaluating this flow in closed form for Gaussian targets and mixtures, the authors derive an exact damping correction alongside an analysis of multi-mode selection dynamics.

The end-to-end framework and corrective mechanisms are structured as follows:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Pretrained Flow Matching Model & Reward Function"] --> B["Plug-in Flow Bias Analysis<br/>Within-mode mean overshoot & exponential covariance contraction"]
    B --> C["Mode Selection Failure Proof<br/>Vanishing gradients to distant modes preclude long-range attraction"]
    C --> D["Within-mode Correction: Reward Damping Schedule<br/>Time-dependent scalar schedule cancels single-particle collapse"]
    D --> E["Cross-mode Compensation: Best-of-N Seed Sampling<br/>Independent trajectories select high-reward modes"]
    E --> F["Output: Samples Faithfully Recovering Reward-Tilted Measure"]
```

### Key Designs

**1. Theoretical Characterization of Plug-in Flow Bias: Analytical Proof of Exponential Contraction**

For a Gaussian target $\rho_1 = \mathcal{N}(\mu, \Sigma)$ and quadratic reward $r(x) = -\|x-a\|_2^2$, the ground-truth analytic tilt yields a terminal Gaussian $\tilde{x}_1 \sim \mathcal{N}(\mu - 2\lambda\Sigma(I_d+2\lambda\Sigma)^{-1}(\mu-a), \Sigma(I_d+2\lambda\Sigma)^{-1})$. In stark contrast, when applying the $k=1$ particle plug-in estimator under the memoryless schedule, the resulting plug-in drift $u_t^{(1)}(x) = -2\lambda t \Sigma \Sigma_t^{-1}(\mu_{1|t}(x) - a)$ drives the covariance into an exponential collapse:

$$\Sigma^{(1)} = \Sigma \exp(-2\lambda\Sigma)$$

Simultaneously, the eigenvalues of the mean pull operator $T_{\mathrm{pull}}^{(1)}$ along an eigen-direction of $\Sigma$ with eigenvalue $\sigma$ behave as $\lambda_v(T_{\mathrm{pull}}^{(1)}) = \sqrt{\pi x} e^{-x} \operatorname{erfi}(\sqrt{x})$ (where $x = \lambda \sigma$), overshooting past 1 around $x \approx 0.854$. Crucially, Theorem 3 proves that in the $\infty$-Wasserstein metric, $W_\infty(\tilde{\rho}_1^{(k)}, \tilde{\rho}_1^{(1)}) \lesssim \sqrt{\log k}$, demonstrating that particle count $k$ must scale exponentially to overcome the single-particle bias, rendering multi-particle scaling computationally impractical.

**2. Closed-Form Reward Damping Schedule: Zero-Compute Within-Mode Bias Correction**

To restore the true analytic tilt under the efficient $k=1$ regime without extra ODE particle evaluations, the authors analytically solve for a time-dependent reward schedule $\lambda_t$. For isotropic Gaussian targets $\rho_1 = \mathcal{N}(\mu, \sigma^2 I_d)$, substituting a monotonically decaying schedule precisely cancels the exponential shrinkage, aligning the terminal mean and covariance with the exact tilt. In practical complex models (such as high-dimensional text-to-image transformers), the damping parameter $\sigma_{\mathrm{damp}}$ is treated as an easily tunable scalar hyperparameter:

$$\lambda_t = \frac{\lambda}{(1 + 2\lambda \sigma_{\mathrm{damp}}^2 (1-t))^2}$$

**3. Inability of Plug-in Guidance to Select Modes and the Role of Best-of-$N$ Sampling**

Extending the analysis to Gaussian mixture targets $\sum_{i=1}^m \pi_i \mathcal{N}(\mu_i, \Sigma_i)$, the exact Doob $h$-transform introduces global weighting factors $w_{it} \propto \pi_i \rho_{it}(x) h_{it}(x)$ that exert exponential long-range attraction toward distant high-reward modes. However, for plug-in estimators, the guidance drift reduces to $u_t^{(1)}(x) = -2\lambda \mathbb{E}[\nabla\bar{X}_1(x)^\top (\bar{X}_1(x)-a)]$. Because transition samples $\bar{X}_1(x)$ generated by lookahead flows almost surely land in the vicinity of the local mode occupied by $x$, the gradient signal from distant modes vanishes. Theorem 6 proves that for symmetric two-component Gaussians with a step reward, plug-in guidance selects the correct mode with probability exactly $1/2$ regardless of $\lambda$. Conversely, running $n$ independent trajectories and choosing the top output via best-of-$N$ guarantees an exponential success rate of $1 - 2^{-n}$. This establishes a clean functional separation: reward damping rectifies intra-mode geometry, while best-of-$N$ resolves inter-mode selection.

## Key Experimental Results

### Main Results
Empirical evaluations were conducted on a 2D checkerboard benchmark (18 multimodal squares with a localized Gaussian bump reward) and the 12-billion-parameter FLUX.1-dev text-to-image diffusion model guided by pixel-level metrics, ImageReward human preference scores, and Qwen2.5-VL-3B visual-language model prompts.

On the 2D checkerboard under guidance scale $\lambda=10$, comparing against rejection-sampled ground truth:

| Method | Mean Reward ($\uparrow$) | Covariance Trace ($\approx 0.457$) | Mode Selection & Sample Quality Notes |
|---|---|---|---|
| Analytic Tilt (Ground Truth) | $0.914 \pm 0.003$ | $0.457 \pm 0.021$ | Ideal balance between reward maximization and data support |
| Plug-in ($k=1$) | $0.764 \pm 0.004$ | $1.930 \pm 0.048$ | Mode selection fails; samples diffuse into low-reward regions |
| Plug-in ($k=8$) | $0.804 \pm 0.007$ | $1.397 \pm 0.068$ | $8\times$ computation; marginal mode-selection improvement |
| Best-of-2 ($k=1$) | $0.914 \pm 0.003$ | $0.520 \pm 0.026$ | Matches analytic reward; covariance trace near ground truth |
| Best-of-4 ($k=1$, undamped) | $0.978 \pm 0.002$ | $0.107 \pm 0.010$ | Reward hacking occurs; severe variance collapse |
| **Best-of-4 + Damping ($\sigma_{\mathrm{damp}}=0.2$)** | $\mathbf{0.920 \pm 0.004}$ | $\mathbf{0.429 \pm 0.022}$ | **Simultaneously overcomes mode failure and variance collapse** |

On FLUX.1-dev text-to-image generation scored by Qwen2.5-VL-3B evaluating the prompt condition "clear neon sign with text 'ECLIPSE'":

| Sampling Strategy | $n=1$ | $n=2$ | $n=4$ | $n=8$ | $n=16$ |
|---|---|---|---|---|---|
| Unguided Baseline | $0.781 \pm 0.074$ | $0.857 \pm 0.032$ | $0.885 \pm 0.021$ | $0.899 \pm 0.014$ | $0.904 \pm 0.008$ |
| Naive Guided ($k=1$) | $0.626 \pm 0.104$ | $0.761 \pm 0.081$ | $0.840 \pm 0.054$ | $0.879 \pm 0.041$ | $0.901 \pm 0.037$ |
| Multi-particle Guided ($k=8$) | $0.776 \pm 0.070$ | $0.851 \pm 0.033$ | $0.881 \pm 0.022$ | $0.897 \pm 0.020$ | $0.910 \pm 0.024$ |
| **Guided + Damped (Ours)** | $\mathbf{0.826 \pm 0.029}$ | $\mathbf{0.863 \pm 0.024}$ | $\mathbf{0.887 \pm 0.022}$ | $\mathbf{0.904 \pm 0.020}$ | $\mathbf{0.914 \pm 0.018}$ |

### Ablation Study
Empirical verification of Theorem 6 on a 1D symmetric Gaussian mixture under a discontinuous step-function reward ($r(x) = \mathbf{1}_{x\ge 0}$):

| Candidate Budget $n$ | Theoretical Probability $1-(1/2)^n$ | Empirical Probability $\tilde{p}_n^{(1)}$ | Behavioral Note |
|---|---|---|---|
| $n=1$ | 0.500 | $0.506 \pm 0.032$ | Plug-in guidance receives zero gradient, behaving symmetrically |
| $n=2$ | 0.750 | $0.740 \pm 0.028$ | Best-of-2 halves the erroneous mode selections |
| $n=4$ | 0.938 | $0.931 \pm 0.016$ | Substantial suppression of negative modes |
| $n=8$ | 0.996 | $0.996 \pm 0.004$ | Matches theory within standard error |
| $n=16$ | 1.000 | $1.000 \pm 0.000$ | Near-certain selection of the positive reward mode |

### Key Findings
- **Inefficacy of scaling particle counts**: The logarithmic upper bound $\sqrt{\log k}$ of Theorem 3 confirms that simply increasing $k$ fails to prevent reward hacking. In FLUX.1 generation, $k=8$ increases inference latency by $3.5\times$ to $8\times$ while yielding inferior image quality compared to single-particle damped guidance.
- **Visual evidence of reward hacking mitigation**: In FLUX.1 experiments with a masked brightness reward, naive guidance deletes the central welder character to brighten the scene artificially; reward damping preserves the character while appropriately illuminating the background. In ImageReward guidance, naive steering produces disfigured human anatomy, whereas damping preserves realistic details.
- **Theoretical equivalence to Flow Map Reward Guidance (FMRG)**: The authors demonstrate in Appendix E that deterministic FMRG behaves identically to single-endpoint plug-in flows regarding mode selection failure and exponential covariance shrinkage.

## Highlights & Insights
- Identifies that reward hacking is an inherent algorithmic flaw of finite-particle approximations to the Doob $h$-transform, rather than solely a defect of neural reward networks or generative priors.
- Formulates a closed-form reward damping schedule that eliminates within-mode over-concentration and mean overshoot at zero marginal computational cost.
- Demarcates the dual roles of guidance damping and best-of-$N$ sampling: damping controls local intra-mode geometry, whereas best-of-$N$ addresses global mode discovery.

## Limitations & Future Work
- Closed-form derivations depend on Gaussian target distributions, quadratic rewards, and memoryless noise schedules; extensions to general non-Gaussian, non-convex reward landscapes require empirical tuning of $\sigma_{\mathrm{damp}}$.
- Best-of-$N$ sampling remains fundamentally constrained when target mode probabilities under the base prior are exponentially small.
- Extending reward damping principles to policy optimization in continuous-time reinforcement learning and generative molecular design presents a promising future direction.

## Related Work & Insights
- **vs GLASS & Diamond maps (Holderrieth et al., 2026)**: While these methods introduced efficient lookahead approximations, they did not identify the systematic finite-sample bias causing covariance collapse; the proposed damping schedule acts as an immediate drop-in enhancement.
- **vs Flow Map Reward Guidance (Huang et al., 2026)**: FMRG avoids diffusion noise via probability flow backpropagation, but this work proves it suffers from identical mode-selection blindness and covariance contraction.
- **vs CFG Weight Schedulers (Wang et al., 2024)**: Whereas prior weight schedules were empirical heuristics, the proposed damping schedule is mathematically derived from first principles to counteract Gaussian plug-in bias.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical proof identifying plug-in bias as the primary root of reward hacking.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive verification ranging from 1D/2D analytics to state-of-the-art 12B diffusion transformers.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid mathematical formulations with rigorous, step-by-step physical interpretations.
- Value: ⭐⭐⭐⭐⭐ Delivers an actionable, zero-overhead technique to enhance test-time alignment in generative diffusion and flow models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Balancing Frequencies and Pixels in Flow Matching](balancing_frequencies_and_pixels_in_flow_matching.md)
- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[NeurIPS 2026\] Hierarchical Variational Policies for Reward-Guided Diffusion](https://en.papernotes.org/NeurIPS2026/image_generation/hierarchical_variational_policies_for_reward_guided_diffusion/)
- [\[NeurIPS 2026\] CAB: Accelerating Flow and Diffusion Sampling via Rectification and Corrected Adams-Bashforth](https://en.papernotes.org/NeurIPS2026/image_generation/cab_accelerating_flow_and_diffusion_sampling_via_rectification_and_corrected_ada/)
- [\[NeurIPS 2026\] Diff-CA: Separating Common and Salient Factors with Diffusion Models](https://en.papernotes.org/NeurIPS2026/image_generation/diff-ca_separating_common_and_salient_factors_with_diffusion_models/)

</div>

<!-- RELATED:END -->
