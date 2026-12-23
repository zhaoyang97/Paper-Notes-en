---
title: >-
  [Paper Note] Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Image Generation][Flow Matching Models] Flow-DPPO measures per-step policy drift using closed-form Gaussian KL divergence without additional model forward passes and improves rollout reuse in image-generation experiments with an asymmetric mask.
tags:
  - "NeurIPS 2026"
  - "Image Generation"
  - "Flow Matching Models"
  - "Reinforcement Learning Fine-Tuning"
  - "Trust Region Policy Optimization"
  - "KL Divergence Mask"
  - "Catastrophic Forgetting"
content_hash: 534bcd2e2294d65b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/) for clean math rendering, diagrams, and cross-venue search.

# Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11025](https://arxiv.org/abs/2606.11025)  
**OpenReview**: [https://openreview.net/forum?id=drpFiVnG8v](https://openreview.net/forum?id=drpFiVnG8v)  
**Area**: Image Generation  
**Keywords**: Flow Matching Models, Reinforcement Learning Fine-Tuning, Trust Region Policy Optimization, KL Divergence Mask, Catastrophic Forgetting  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/)  

## TL;DR
Flow-DPPO measures per-step policy drift using closed-form Gaussian KL divergence without additional model forward passes and improves rollout reuse in image-generation experiments with an asymmetric mask.

## Background & Motivation
Flow matching has emerged as the dominant generative framework for high-fidelity text-to-image and text-to-video synthesis. To align continuous-time velocity field models with downstream human preferences and complex compositional prompts, recent advances such as Flow-GRPO and DanceGRPO transform the deterministic probability-flow ordinary differential equation (ODE) into an equivalent stochastic differential equation (SDE) with identical marginal distributions. By inducing a per-step Gaussian policy across discretized denoising steps, these methods apply online reinforcement learning with proximal policy optimization (PPO) style importance ratio clipping to prevent off-policy drift during multiple gradient updates.

The paper’s finite-horizon improvement bound (Theorem 2) uses the squared maximum total variation (TV) across states to control the surrogate error. Ratio clipping only looks at a sampled action: at a fixed state, $|r-1|/2$ is a one-sample estimate of TV. For equal-covariance Gaussian policies with KL divergence $D$, the log-ratio under the old policy has mean $-D$ and variance $2D$. Typical ratios fall below one, but the exact density ratio still has conditional expectation one; empirical shifts are not a change in that expectation. This skew can make clipping uneven for positive and negative advantages. Empirical recentering, as in GRPO-Guard, leaves the sampling noise.

At a stochastic denoising step, the velocity network determines the policy mean and the scheduler fixes the covariance, so KL can be evaluated from existing model outputs. **Core idea: use closed-form KL as the distance threshold while retaining the sampled ratio both in the surrogate and in the mask’s directional test.**

## Method

### Overall Architecture
The old policy generates a group of trajectories per prompt using Flow-SDE or Coefficients-Preserving Sampling (CPS), caching conditional means and action log-probabilities at stochastic steps. Terminal rewards are normalized using the group mean and standard deviation to assign a shared advantage to each trajectory. During optimization, closed-form Gaussian KL measures policy drift at sampled states, and the asymmetric divergence mask filters surrogate gradients according to the direction of the sampled action’s probability update. The updated policy is used in subsequent rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text Prompts c and Gaussian Latent x_T"] --> B["Stochastic Denoising Rollout & Mean Caching<br/>Flow-SDE / CPS Sampling with Cached μ_old"]
    B --> C["Terminal rewards and group advantages<br/>Single reward or multi-reward GDPO"]
    C --> D["Closed-form Gaussian KL<br/>Compare current and old policy means"]
    D --> E["Asymmetric divergence mask<br/>Check advantage and ratio direction"]
    E --> F["Policy update<br/>Keep reference KL regularization"]
```

### Key Designs

**1. Closed-form Gaussian KL: separate policy distance from action noise**

Standard flow RL approaches assume that the per-step probability ratio $r_t^i(\theta) = \frac{p_\theta(x_{t-\Delta t}^i \mid x_t^i, c)}{p_{\theta_{\text{old}}}(x_{t-\Delta t}^i \mid x_t^i, c)}$ reliably bounds policy movement. In an isotropic Gaussian reverse step parameterized by mean $\mu_{\theta_{\text{old}}}$ and variance $\sigma^2(t)\mathbf{I}$, the sampled action is expressed as $x_{t-\Delta t}^i = \mu_{\theta_{\text{old}}} + \sigma \epsilon$, where $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Defining the displacement vector between policy means as $d = \mu_\theta - \mu_{\theta_{\text{old}}}$, expanding the log-ratio reveals an exact decomposition:

$$\log r_t^i(\theta) = \frac{\|\sigma\epsilon\|^2 - \|\sigma\epsilon - d\|^2}{2\sigma^2} = \frac{\epsilon^\top d}{\sigma} - \frac{\|d\|^2}{2\sigma^2}$$

This identity proves that the log-ratio consists of a deterministic signal term $-\frac{\|d\|^2}{2\sigma^2} = -D_{\text{KL}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta)$ corrupted by a stochastic noise term $\frac{\epsilon^\top d}{\sigma}$. Because this noise term follows $\mathcal{N}(0, \frac{\|d\|^2}{\sigma^2})$, its standard deviation is exactly $\sqrt{2 D_{\text{KL}}}$. At the illustrative divergence $D_{\text{KL}} = 0.5$, the standard deviation of $\log r_t$ is $1.0$, giving a factor of about $e$ per log standard deviation. Appendix D compares this with an illustrative PPO threshold of $0.2$ (log interval $[-0.22,0.18]$): action noise can move the ratio across a clipping boundary even when the underlying policies stay fixed. This is not the experimental clipping threshold.

Rather than relying on noisy single-sample Monte Carlo proxies, Flow-DPPO exploits the analytical properties of Gaussian distributions. The exact KL divergence between two isotropic Gaussians $p = \mathcal{N}(\mu_1, \sigma^2 \mathbf{I})$ and $q = \mathcal{N}(\mu_2, \sigma^2 \mathbf{I})$ with shared covariance is deterministic and symmetric:

$$D_{\text{KL}}(p \parallel q) = \frac{\|\mu_1 - \mu_2\|^2}{2\sigma^2}$$

For Flow-SDE with variance $\sigma^2 = \sigma_t^2 \Delta t$, this yields the exact step-level divergence:

$$D_{\text{KL}}^{\text{SDE}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) = \frac{\Delta t}{2}\left(\frac{\sigma_t(1-t)}{2t} + \frac{1}{\sigma_t}\right)^2 \|v_\theta(x_t, t) - v_{\theta_{\text{old}}}(x_t, t)\|^2$$

For Coefficients-Preserving Sampling (CPS), where the mean displacement scalar is $c(t) = -(1-(t-\Delta t))t + (t-\Delta t)(1-t)\cos(\frac{\eta\pi}{2})$, the analytical divergence retains full variance normalization:

$$D_{\text{KL}}^{\text{CPS}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) = \frac{c(t)^2 \|v_\theta(x_t, t) - v_{\theta_{\text{old}}}(x_t, t)\|^2}{2(t-\Delta t)^2 \sin^2(\eta\pi/2)}$$

The CPS expression applies only to stochastic steps with nonzero variance, not the deterministic final step. Retaining the variance normalization makes a given mean displacement count more when the noise scale is smaller. The policy-gradient calculation already needs $v_\theta(x_t,t,c)$, so no additional model forward pass is needed, but computing the mean difference and squared norm still takes work.

**2. Asymmetric divergence mask: filter by the action’s update direction above the threshold**

The finite-horizon bound uses the maximum TV to control the surrogate error; for equal-covariance Gaussians, TV and KL both grow with the standardized mean displacement. The algorithm does not solve the worst-state constraint. It replaces PPO clipping with an asymmetric divergence mask on sampled states:

$$M_t^i = \begin{cases} 0, & \text{if } \left(\hat{A}^i > 0 \land r_t^i > 1 \land D_t > \delta\right) \lor \left(\hat{A}^i < 0 \land r_t^i < 1 \land D_t > \delta\right) \\ 1, & \text{otherwise} \end{cases}$$

$D_t$ is the old-to-current policy KL at the sampled state and $\delta$ is the threshold. For example, if a positive-advantage action is already more likely under the current policy and $D_t>\delta$, the mask removes its reward-gradient term. If that action is still less likely than under the old policy, the mask preserves the gradient that raises its probability. The direction test acts on the sampled action’s ratio, not on the actual change in distributional KL (Appendix E). It does not guarantee a global divergence bound or improvement at every parameter update.

### Loss & Training
The overall training objective of Flow-DPPO combines the masked importance-sampled advantage with a pre-trained reference policy KL regularization penalty:

$$\mathcal{L}^{\text{Flow-DPPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{T}\sum_{t=0}^{T-1} \left(M_t^i \cdot r_t^i(\theta) \cdot \hat{A}^i - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})\right)\right]$$

The main mask thresholds are $10^{-7}$ for Flow-SDE and $10^{-6}$ for CPS. Reference KL compares the current policy with the fixed pretrained model, not the rollout policy used by the mask; $\beta=10^{-3}$ performed well in the FLUX2-9B multi-reward CPS ablation in Appendix G.3.2. All methods use MixGRPO, randomly selecting three stochastic steps in the first half and using ODE integration otherwise. The main setting uses 64 groups and one inner loop (G64-I1); two inner loops are tested separately and do not imply halving total compute.

## Key Experimental Results

### Main Results
Empirical evaluations are conducted across Stable Diffusion 3.5 Medium (SD3.5), FLUX2-klein-base-9B (FLUX2-9B), and FLUX.1-dev. GenEval2 supplies 20k synthetic training prompts and 800 official evaluation prompts; the out-of-domain prompts come from PickScore and are used only for evaluation. The table below is the multi-reward setting from Table 1, where GDPO gives equal weight to GenEval2, CLIP, PickScore and HPSv2 advantages. The CPS variant reaches 51.6 on SD3.5 GenEval2 but trails Diffusion-NFT on out-of-domain PickScore (22.51 versus 22.52). On FLUX2-9B, the non-CPS variant leads on GenEval2 (57.7 versus 55.2).

| Model & Algorithm | GenEval2 (In-Domain) | CLIP (In-Domain) | PickScore (In-Domain) | HPSv2 (In-Domain) | CLIP (Out-Domain) | PickScore (Out-Domain) | HPSv2 (Out-Domain) |
|---|---|---|---|---|---|---|---|
| **SD3.5 Base (Pretrained)** | 12.4 | 0.250 | 21.00 | 0.213 | 0.244 | 19.99 | 0.210 |
| SD3.5 + Flow-GRPO | 39.9 | 0.358 | 25.09 | 0.399 | 0.273 | 22.07 | 0.349 |
| SD3.5 + Flow-CPS | 44.6 | 0.359 | 25.51 | 0.407 | 0.265 | 22.08 | 0.343 |
| SD3.5 + GRPO-Guard | 47.8 | 0.353 | 25.64 | 0.409 | 0.272 | 22.32 | 0.354 |
| SD3.5 + Diffusion-NFT | 42.5 | 0.334 | 25.30 | 0.394 | 0.269 | 22.52 | 0.355 |
| **SD3.5 + Flow-DPPO (Ours)** | **48.1** | 0.345 | 25.63 | 0.409 | **0.273** | **22.58** | **0.360** |
| **SD3.5 + Flow-DPPO+CPS (Ours)** | **51.6** | **0.369** | **25.72** | **0.415** | **0.279** | 22.51 | **0.361** |
| **FLUX2-9B Base (Pretrained)** | 25.4 | 0.281 | 20.92 | 0.228 | 0.254 | 20.05 | 0.230 |
| FLUX2-9B + Flow-GRPO | 46.8 | 0.371 | 25.61 | 0.412 | 0.277 | 22.62 | 0.357 |
| FLUX2-9B + Flow-CPS | 47.1 | 0.361 | 25.70 | 0.416 | 0.276 | 22.85 | 0.364 |
| FLUX2-9B + GRPO-Guard | 49.0 | 0.375 | 25.27 | 0.411 | 0.269 | 21.99 | 0.349 |
| FLUX2-9B + Diffusion-NFT | 47.3 | 0.336 | 24.87 | 0.389 | 0.274 | 22.47 | 0.351 |
| **FLUX2-9B + Flow-DPPO (Ours)** | **57.7** | 0.364 | 25.76 | 0.418 | **0.282** | **22.90** | **0.368** |
| **FLUX2-9B + Flow-DPPO+CPS (Ours)** | **55.2** | **0.386** | **26.15** | **0.427** | **0.287** | **22.97** | **0.370** |

### Ablation Study
The table excerpts reference-policy KL from Table 2, in units of $10^{-3}$. Lower values indicate less drift from the pretrained model, not a direct measure of forgetting. Figure 3 separately ablates the mask and threshold.

| Method & Setup | FLUX2-9B Single KL ($\times 10^{-3}$) | FLUX2-9B Multi KL ($\times 10^{-3}$) | SD3.5 Single KL ($\times 10^{-3}$) | SD3.5 Multi KL ($\times 10^{-3}$) |
|---|---|---|---|---|
| Flow-GRPO (Baseline) | 0.77 | 0.79 | 2.34 | 3.81 |
| GRPO-Guard (Ratio Norm) | 1.07 | 1.01 | 2.05 | 3.33 |
| Flow-CPS (CPS Schedule) | 0.24 | 1.66 (Collapsed) | 2.41 | 3.18 |
| **Flow-DPPO (Ours)** | **0.17** | **0.49** | **1.16** | **2.49** |
| **Flow-DPPO + CPS (Ours)** | 0.68 | **0.70** | **1.60** | **2.52** |

The SD3.5 CPS single-reward ablation (Figure 3) shows collapse without the asymmetric direction test. The $10^{-5}$ threshold was less stable, while $10^{-7}$ learned more slowly initially but was more stable later. The 84.1% in Table 3 is the GenEval2 Soft TIFA$_{\mathrm{GM}}$ result for the main SD3.5 + Flow-DPPO+CPS single-reward configuration, not a score for the $10^{-7}$ ablation; GRPO-Guard scored 85.8% under single-reward training on SD3.5.

### Key Findings
- **Robustness Against Catastrophic Forgetting**: As fine-tuning proceeds, baselines exhibit severe degradation on OOD evaluation metrics (PickScore, HPSv2) as they over-fit in-domain compositional scores, with Flow-CPS suffering total collapse around epoch 480 on FLUX2-9B. The variants usually retain lower reference KL and more stable out-of-domain scores, but the CPS variant’s single-reward KL on FLUX2-9B is $0.68\times 10^{-3}$ versus $0.24\times 10^{-3}$ for Flow-CPS (Table 2).
- **Superior Sample Efficiency via Multi-Epoch Training**: In rollout-intensive regimes where samples are reused across multiple inner gradient updates (G32-I2, G64-I2), baselines plateau or degrade. On SD3.5 (Figure 5), the variants sustained longer-term gains. G32-I2 halves the groups per rollout relative to G64-I1 while reusing each batch twice; G64-I2 keeps the rollout size and increases optimization effort.

## Highlights & Insights
- **First-Principles Derivation of Ratio Noise**: Formally unmasks why standard PPO clipping struggles in continuous latent spaces by proving that Gaussian policy log-ratios carry a sampling noise term with standard deviation $\sqrt{2 D_{\text{KL}}}$, demonstrating that ratio clipping is fundamentally noisy and biased.
- **Exact local KL without extra model forward passes**: Leverages the mathematical tractability of Gaussian flow models to compute exact KL divergence directly from velocity field mean displacements, bypassing the heavy vocabulary approximations needed in LLMs.
- **Asymmetric filtering preserves corrective signals**: When KL is above the threshold, the mask can still admit reward gradients that move the sampled action’s ratio toward one instead of discarding every reward signal at that state.

## Limitations & Future Work
- **Reliance on Stochastic Samplers**: Flow-DPPO relies on stochastic SDE or CPS formulations to establish local Gaussian policy distributions; extending pure ODE deterministic trajectory optimization remains an open exploration.
- **Local Mean Approximations**: The current predictive derivation treats velocity means as locally independent actions, leaving broader neural network parameter coupling across timesteps as a promising avenue for higher-order curvature methods.

## Related Work & Insights
- **vs Flow-GRPO / DanceGRPO**: While sharing the SDE rollout formulation, prior works rely on noisy per-sample importance ratio clipping; Flow-DPPO uses closed-form KL instead as its distance measure, but masking direction and importance weighting still use the sampled ratio.
- **vs GRPO-Guard**: GRPO-Guard recenters the ratio distribution empirically to counter ratio drift; Flow-DPPO diagnoses the mathematical origin of the variance and replaces the ratio proxy with true analytical divergence.
- **vs LLM DPPO (Qi et al., 2026)**: While LLM DPPO requires approximate Top-K or binary vocabulary reductions to mitigate memory costs, Flow-DPPO shows that flow matching models naturally admit exact, closed-form divergence computation without an additional model forward pass.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an exact, closed-form divergence calculation for flow matching and uses that divergence as the threshold in an asymmetric mask.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensively verified across SD3.5, FLUX2-9B, and FLUX.1-dev with single/multi-reward settings across 140,000 GPU hours.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs connecting performance difference identities to Gaussian variance decomposition, paired with intuitive visual analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, robust, and foundational optimization algorithm for aligning continuous diffusion and flow matching models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Training-Free Refinement of Flow Matching with Divergence-based Sampling](https://en.papernotes.org/ECCV2026/image_generation/training-free_refinement_of_flow_matching_with_divergence-based_sampling/)
- [\[ICML 2026\] Principled RL for Flow Matching Emerges from the Chunk-level Policy Optimization](../../ICML2026/image_generation/principled_rl_for_flow_matching_emerges_from_the_chunk-level_policy_optimization.md)
- [\[NeurIPS 2026\] Contextual Flow Matching: Adaptive Step Selection in Flow Models for Efficient Visual Generation](https://en.papernotes.org/NeurIPS2026/image_generation/contextual_flow_matching_adaptive_step_selection_in_flow_models_for_efficient_vi/)
- [\[NeurIPS 2026\] Learning Domain Trajectories with Flow Matching for Gradual Domain Adaptation](https://en.papernotes.org/NeurIPS2026/image_generation/learning_domain_trajectories_with_flow_matching_for_gradual_domain_adaptation/)
- [\[NeurIPS 2026\] Balancing Frequencies and Pixels in Flow Matching](balancing_frequencies_and_pixels_in_flow_matching.md)

</div>

<!-- RELATED:END -->
