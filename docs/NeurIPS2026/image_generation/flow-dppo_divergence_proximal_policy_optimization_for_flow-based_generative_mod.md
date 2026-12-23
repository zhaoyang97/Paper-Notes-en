---
title: "Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models"
distinctions: [Spotlight]
description: "Detailed notes on Flow-DPPO (NeurIPS 2026): replacing high-variance ratio clipping with exact Gaussian closed-form KL divergence and asymmetric masking for flow matching RL fine-tuning."
tags:
  - image-generation
  - flow-matching
  - reinforcement-learning
  - trust-region
  - ppo
  - dppo
date: "2026-12-01"
content_hash: 7007017eed9fc6fa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/) for clean math rendering, diagrams, and cross-venue search.

# Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11025](https://arxiv.org/abs/2606.11025)  
**Area**: Image Generation  
**Keywords**: Flow Matching Models, Reinforcement Learning Fine-Tuning, Trust-Region Optimization, KL Divergence Masking, PPO Ratio Clipping  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/](https://en.papernotes.org/NeurIPS2026/image_generation/flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/)  

## TL;DR
Flow-DPPO replaces PPO ratio clipping with a mask that uses closed-form per-step Gaussian KL divergence without an additional model forward pass, improving rollout reuse in image-generation experiments.

## Background & Motivation
Reinforcement learning (RL) has become an essential methodology for aligning generative models with downstream task objectives and human preferences. Following breakthroughs in large language models with algorithms like PPO, DPO, and GRPO, the generative vision community has adapted online RL to flow matching (rectified flow) frameworks. Prominent works such as Flow-GRPO and DanceGRPO transform the deterministic probability-flow ordinary differential equation (ODE) into an equivalent stochastic differential equation (SDE), subsequently applying PPO-style probability ratio clipping across denoising trajectories to constrain optimization within a safe trust region.

However, the theoretical foundation of Trust Region Policy Optimization (TRPO) guarantees monotonic improvement only when the policy updates remain tightly bounded by the true divergence (such as Total Variation or KL divergence) between the old and new policies. In contrast, PPO's importance ratio clipping uses a sampled action to approximate distribution drift. For Gaussian policies the log-ratio contains a zero-mean noise term with standard deviation $\sqrt{2D}$, compared with a signal of magnitude $D$. At a fixed state and KL divergence $D$, the log-ratio under the old policy has mean $-D$ and variance $2D$. Typical ratios fall below one, but the exact density ratio has conditional expectation one. The TV estimator is $|r-1|/2$, not the ratio itself. As a result, the standard symmetric clipping bracket $[1-\epsilon, 1+\epsilon]$ acts as an ineffective and biased constraint, failing to curb over-optimization (reward hacking) for positive-advantage samples while excessively penalizing and discarding negative-advantage updates.

While recent heuristics such as GRPO-Guard attempt to re-center the ratio distribution via batch normalization, they only alleviate the superficial symptom without eliminating the underlying high-variance Monte Carlo estimation noise. The key structural insight of this paper is that flow models enjoy an analytical geometry unavailable in discrete token domains: each step-wise transition policy is an isotropic Gaussian whose mean is predicted by the velocity field network and whose variance is predetermined by the time schedule. Consequently, the true KL divergence between old and new policies can be evaluated in an exact, deterministic closed form using two velocity forward passes that are already executed during standard policy gradient training. **Core idea: use closed-form Gaussian KL as the mask’s distance threshold and keep the sampled ratio both in the surrogate and in the direction test.**

## Method

### Overall Architecture
Flow-DPPO formulates the discrete reverse denoising process of flow matching models as a finite-horizon Markov Decision Process (MDP). The training loop iterates across two alternating phases: in the rollout phase, trajectories are generated under the current behavior policy $\theta_{\text{old}}$ using either Flow-SDE or Coefficients-Preserving Sampling (CPS), caching the conditional means and transition log-likelihoods at stochastic steps, followed by terminal evaluation where group-relative advantages $\hat{A}^i$ are derived from scalar rewards; in the optimization phase, the masked surrogate is maximized on minibatches. Closed-form Gaussian KL measures policy drift at sampled states, and the asymmetric divergence mask filters surrogate gradients using the direction of the sampled action’s probability update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt and initial noise"] --> B["Old-policy rollout<br/>G trajectories per prompt"]
    B --> C["Terminal rewards and group advantages"]
    C --> D["Closed-form Gaussian KL<br/>Compare current and old policy means"]
    D --> E["Asymmetric divergence mask<br/>Check advantage and ratio direction"]
    E --> F["Policy update<br/>Keep reference KL regularization"]
```

### Key Designs

**1. Closed-form Gaussian KL: measure policy distance at a fixed state**

In existing ratio-clipped flow RL frameworks, evaluating an action $\bm{x}_{t-\Delta t} = \bm{\mu}_{\theta_{\text{old}}} + \sigma \bm{\epsilon}$ yields a log-importance ratio of $\log r_t(\theta) = \frac{\bm{\epsilon}^\top \bm{d}}{\sigma} - \frac{\|\bm{d}\|^2}{2\sigma^2}$, where $\bm{d} = \bm{\mu}_\theta - \bm{\mu}_{\theta_{\text{old}}}$. The stochastic component $\frac{\bm{\epsilon}^\top \bm{d}}{\sigma}$ possesses zero mean and a substantial variance of $\frac{\|\bm{d}\|^2}{\sigma^2} = 2 D_{\text{KL}}$, causing individual ratio estimates to swing wildly and trigger spurious clipping regardless of actual policy distance. Flow-DPPO recognizes that the per-step policy conditioned on $\bm{x}_t$ is an isotropic Gaussian $p_\theta(\bm{x}_{t-\Delta t} \mid \bm{x}_t) = \mathcal{N}(\bm{\mu}_\theta(\bm{x}_t, t), \sigma^2(t)\mathbf{I})$. The KL divergence between two isotropic Gaussians sharing identical variance equals their squared Euclidean mean distance divided by twice the variance:
$$D_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid \bm{x}_t) \,\|\, \pi_\theta(\cdot \mid \bm{x}_t)\big) = \frac{\|\bm{\mu}_{\theta_{\text{old}}}(\bm{x}_t, t) - \bm{\mu}_\theta(\bm{x}_t, t)\|^2}{2\sigma^2(t)}$$
For Flow-SDE, this evaluates to a time-scaled squared norm of the velocity prediction error $\|\bm{v}_\theta - \bm{v}_{\theta_{\text{old}}}\|^2$; for CPS, it rigorously retains the time-dependent variance normalization factor $\sigma_{\text{CPS}}^{-2} \propto (t-\Delta t)^{-2}$, so the same mean displacement yields larger KL at lower nonzero noise scales. The expression does not apply at the deterministic final step. The ratio computation already needs the model outputs, so the divergence requires no additional model forward pass, only arithmetic on the means.

**2. Asymmetric divergence mask: block gradients that push an action ratio further from one**

The paper establishes a finite-horizon policy improvement lower bound for flow models, showing that policy degradation is bounded quadratically by the maximum per-step divergence: $J(\pi_\theta) - J(\pi_{\theta_{\text{old}}}) \ge L'_{\theta_{\text{old}}}(\pi_\theta) - 2\xi(K-1)(K-2)(D_{\text{TV}}^{\max})^2$. However, naively zeroing gradients whenever $D_t > \delta$ would freeze the policy if an update overshoots the trust boundary. Flow-DPPO introduces a directional, asymmetric mask $M_t^i$:
$$M_t^i = \begin{cases} 0, & \text{if } \big(\hat{A}^i > 0 \text{ and } r_t^i > 1 \text{ and } D_t > \delta\big) \text{ or } \big(\hat{A}^i < 0 \text{ and } r_t^i < 1 \text{ and } D_t > \delta\big) \\ 1, & \text{otherwise} \end{cases}$$
Above the KL threshold, the mask drops a sample’s reward-gradient term if its direction would push that action’s ratio farther from one. The opposite sign remains eligible, for example with positive advantage and $r_t^i<1$. This test is about the action ratio and does not guarantee a decrease in KL; the worst-state TV bound is not a proof of monotonic improvement for this sampled mask.

Appendix E proposes predictive variants and leaves their empirical validation to future work. For a single gradient-ascent step on $r_t\hat A$ with the policy mean treated as a free vector, the post-update KL has an exact quadratic expansion in the step size. It is not an exact prediction for an update of shared network parameters:
$$D_t^{\text{new}} = D_t + \frac{\eta \hat{A} r_t}{\sigma^2}(\log r_t - D_t) + \frac{\eta^2 \hat{A}^2 r_t^2}{2\sigma^6}\|\sigma\bm{\epsilon}-\bm{d}\|^2$$
The first-order directional indicator $\operatorname{sgn}\big(\hat{A}(\log r_t - D_t)\big)$ demonstrates that the heuristic sign test $\operatorname{sgn}\big(\hat{A}(r_t-1)\big)$ is valid when $D_t \ll 1$, but requires a corrective $-D_t$ offset once the policy begins drifting. Furthermore, the quadratic second-order term explicitly accounts for step size and gradient magnitude near the boundary. These masks are not equivalent: the full variant tests predicted post-update KL against the threshold and can therefore block even a decrease that leaves KL above the threshold.

### Loss & Training
The complete Flow-DPPO objective integrates group advantage weighting, asymmetric divergence masking, and reference model regularization:
$$\mathcal{L}^{\text{Flow-DPPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T}\sum_{t=0}^{T-1}\left(M_t^i \cdot r_t^i(\theta)\cdot \hat{A}^i - \beta D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right)\right]$$
During optimization, a group size of $G=16$ with 64 groups per epoch is utilized. Training is conducted on NVIDIA H20 96GB GPUs via LoRA ($r=32, \alpha=64$ on SD3.5; $r=64, \alpha=128$ on FLUX models). Divergence thresholds $\delta$ are set to $1\times 10^{-7}$ for Flow-SDE and $1\times 10^{-6}$ for CPS. Additionally, MixGRPO is adopted to selectively inject SDE stochasticity into only 3 steps within the first half of the denoising trajectory, accelerating convergence while maintaining policy exploration.

## Key Experimental Results

### Main Results
Evaluations were conducted across Stable Diffusion 3.5 Medium (SD3.5) and FLUX2-klein-base-9B (FLUX2-9B) using GenEval2 as the in-domain compositional benchmark, alongside PickScore, CLIP score, and HPSv2 to monitor out-of-domain (OOD) generalization and catastrophic forgetting.

| Model & Algorithm | GenEval2 (In-Domain) | CLIP (In-Domain) | PickScore (In-Domain) | CLIP (Out-of-Domain) | PickScore (Out-of-Domain) | HPSv2 (Out-of-Domain) |
|---|---|---|---|---|---|---|
| **SD3.5-medium (Pretrained)** | 12.4 | 0.250 | 21.00 | 0.244 | 19.99 | 0.210 |
| SD3.5 + Flow-GRPO | 39.9 | 0.358 | 25.09 | 0.273 | 22.07 | 0.349 |
| SD3.5 + Flow-CPS | 44.6 | 0.359 | 25.51 | 0.265 | 22.08 | 0.343 |
| SD3.5 + GRPO-Guard | 47.8 | 0.353 | 25.64 | 0.272 | 22.32 | 0.354 |
| SD3.5 + Diffusion-NFT | 42.5 | 0.334 | 25.30 | 0.269 | 22.52 | 0.355 |
| **SD3.5 + Flow-DPPO (Ours)** | 48.1 | 0.345 | 25.63 | 0.273 | 22.58 | 0.360 |
| **SD3.5 + Flow-DPPO+CPS (Ours)** | **51.6** | **0.369** | **25.72** | **0.279** | **22.51** | **0.361** |
| **FLUX2-9B (Pretrained)** | 25.4 | 0.281 | 20.92 | 0.254 | 20.05 | 0.230 |
| FLUX2-9B + Flow-GRPO | 46.8 | 0.371 | 25.61 | 0.277 | 22.62 | 0.357 |
| FLUX2-9B + Flow-CPS | 47.1 | 0.361 | 25.70 | 0.276 | 22.85 | 0.364 |
| FLUX2-9B + GRPO-Guard | 49.0 | 0.375 | 25.27 | 0.269 | 21.99 | 0.349 |
| FLUX2-9B + Diffusion-NFT | 47.3 | 0.336 | 24.87 | 0.274 | 22.47 | 0.351 |
| **FLUX2-9B + Flow-DPPO (Ours)** | **57.7** | 0.364 | 25.76 | 0.282 | 22.90 | 0.368 |
| **FLUX2-9B + Flow-DPPO+CPS (Ours)** | 55.2 | **0.386** | **26.15** | **0.287** | **22.97** | **0.370** |

In the separate single-reward GenEval2 setting (Soft TIFA$_{\mathrm{GM}}$), Flow-DPPO+CPS on FLUX2-9B scored **92.6%**, versus 84.5% for Flow-GRPO and 82.7% for Flow-CPS (Table 3). In the same setting, its out-of-domain PickScore was 20.79, below Flow-CPS’s 21.15 (Table 4).

### Ablation Study
The table excerpts reference-policy KL from Table 2, in units of $10^{-3}$. Lower values indicate less drift from the pretrained model, not a direct measurement of forgetting or reward hacking. This reference is distinct from the old rollout policy used by the mask.

| Configuration | FLUX2-9B (Single KL) | FLUX2-9B (Multi KL) | SD3.5 (Single KL) | SD3.5 (Multi KL) | Behavior & Stability |
|---|---|---|---|---|---|
| Flow-GRPO (Baseline) | 0.77 | 0.79 | 2.34 | 3.81 | Heavy noise leads to spurious clipping and distribution drift |
| GRPO-Guard (Ratio Normalized) | 1.07 | 1.01 | 2.05 | 3.33 | Re-centering alleviates mean shift but preserves sample noise |
| Flow-CPS (Baseline) | 0.24 | 1.66 | 2.41 | 3.18 | SDE variance controlled; multi-reward run collapsed at epoch 480 |
| **Flow-DPPO (Ours)** | **0.17** | **0.49** | **1.16** | **2.49** | Closed-form constraint reduces drift to a fraction of baselines |
| **Flow-DPPO + CPS (Ours)** | 0.68 | **0.70** | **1.60** | **2.52** | Superior compositional reward while retaining low reference drift |

Figure 3 tests the mask only on SD3.5 + CPS with single-reward GenEval2 training: disabling the direction test led to collapse; $10^{-5}$ was less stable, while $10^{-7}$ learned more slowly at first but was more stable and ended slightly higher. This ablation does not report single- or multi-reward reference-KL values for the table above.

### Key Findings
- **High Sample Efficiency via Multi-Epoch Training**: Baselines (Flow-GRPO, Flow-CPS) saturate or degrade rapidly when reusing rollout batches across multiple gradient steps (e.g., G32-I2 or G64-I2) due to unchecked off-policy drift. In contrast, Flow-DPPO variants sustain steady performance gains under multi-epoch sample reuse. On SD3.5, G32-I2 halves the groups per rollout relative to G64-I1, whereas G64-I2 keeps the same rollout size. These image experiments do not quantify savings for video generation.
- **Out-of-domain retention**: Under GenEval2-only training, the paper reports less degradation in out-of-domain metrics for Flow-DPPO variants in several runs. This is an empirical trend, not a hard constraint on distance from the pretrained model.
- **Multi-reward trade-offs**: GDPO combines equally weighted advantages for GenEval2, CLIP, PickScore and HPSv2. On SD3.5, the CPS variant scores 51.6 on GenEval2, but its out-of-domain PickScore of 22.51 trails both the non-CPS variant (22.58) and Diffusion-NFT (22.52). On FLUX2-9B, the non-CPS variant scores 57.7 on GenEval2 versus 55.2 for CPS. These are not universal Pareto improvements. Table 2 also has an exception: FLUX2-9B single-reward reference KL for the CPS variant is $0.68\times 10^{-3}$ versus $0.24\times 10^{-3}$ for Flow-CPS.

## Highlights & Insights
- **Capitalizing on Continuous Gaussian Geometry**: In discrete NLP token spaces, computing exact TV or KL divergence over vocabulary sizes exceeding 100K is intractable, forcing algorithms like DPPO to resort to Top-K approximations. Flow matching models provide an exact, closed-form Gaussian KL divergence without an additional model forward pass.
- **Asymmetric filtering preserves corrective signals**: Even when KL exceeds the threshold, the mask can retain reward gradients that move the sampled action’s ratio toward one.
- **Mathematical Deconstruction of Ratio Noise**: The paper explicitly demonstrates that the single-sample log-ratio contains a noise component whose standard deviation equals $\sqrt{2 D_{\text{KL}}}$, formally explaining why standard symmetric ratio clipping is fundamentally unsuited for high-dimensional continuous diffusion trajectories.

## Limitations & Future Work
- **Memory Overhead from Cached Means**: Caching old-policy transition means at stochastic steps adds rollout-buffer storage. The paper does not quantify that cost; stored rollout data are distinct from activations retained for backpropagation.
- **Local Parameter Approximation**: The theoretical predictive mask models velocity predictions $\bm{\mu}$ as unconstrained parameters, omitting neural network parameter-sharing Jacobian interactions across timesteps.
- **Extension to Long-Horizon Video Diffusion**: The multi-epoch sample reuse capability provides an ideal match for video generation models (e.g., Sora, HunyuanVideo), which represent an attractive frontier for future validation.

## Related Work & Insights
- **vs Flow-GRPO**: Flow-GRPO naively applies PPO ratio clipping to flow models, falling victim to Gaussian noise-induced left-shifting; Flow-DPPO replaces noisy ratio boundaries with exact closed-form KL divergence masks, substantially improving stability and alignment metrics.
- **vs GRPO-Guard**: GRPO-Guard normalizes the empirical ratio distribution to counteract mean shifts, but leaves sample variance untouched; Flow-DPPO directly targets the true distribution divergence without relying on empirical heuristics.
- **vs Flow-CPS**: Flow-CPS redesigns the stochastic scheduling to preserve coefficients; Flow-DPPO is fully orthogonal to CPS, with the combination showing gains on several settings, but not leading on every metric.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Brilliant recognition that continuous flow matching admits exact zero-cost Gaussian KL divergence, solving the fundamental flaw of noisy ratio clipping.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning SD3.5, FLUX.1-dev, and FLUX2-9B across single/multi-reward, CFG, and multi-epoch regimes (totaling 140K GPU hours).
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs paired with clean intuitive derivations and structured empirical validation.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the stability bottleneck in online reinforcement learning for modern diffusion and flow models with minimal engineering overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models](flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models.md)
- [\[NeurIPS 2026\] FLINT: Coupling Proximal Initialization and Bounded Stochasticity for Flow-Matching Inverse Problems](https://en.papernotes.org/NeurIPS2026/image_generation/flint_coupling_proximal_initialization_and_bounded_stochasticity_for_flo/)
- [\[NeurIPS 2026\] Generative Control as Optimization: Time Unconditional Flow Matching for Trajectory Optimization](https://en.papernotes.org/NeurIPS2026/image_generation/generative_control_as_optimization_time_unconditional_flow_matching_for_traject/)
- [\[NeurIPS 2026\] Bernoulli Flow Models: Self-Consistent Generative Modeling for Binary Data](https://en.papernotes.org/NeurIPS2026/image_generation/bernoulli_flow_models_self-consistent_generative_modeling_for_binary_data/)
- [\[CVPR 2026\] Neighbor GRPO: Contrastive ODE Policy Optimization Aligns Flow Models](../../CVPR2026/image_generation/neighbor_grpo_contrastive_ode_policy_optimization_aligns_flow_models.md)

</div>

<!-- RELATED:END -->
