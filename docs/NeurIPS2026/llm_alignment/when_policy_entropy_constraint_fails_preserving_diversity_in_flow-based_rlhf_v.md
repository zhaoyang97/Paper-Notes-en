---
title: >-
  [Paper Note] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][LLM Alignment][Flow Matching] Explains why fixed-schedule transition entropy misses diversity collapse in flow-based RLHF, and uses perceptual reward shaping (PEC/PCVAE) to improve the measured quality–diversity trade-off.
tags:
  - NeurIPS 2026
  - LLM Alignment
  - Flow Matching
  - RLHF
  - Perceptual Entropy
date: 2026-12-01
content_hash: 612866186b701f3d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/) for clean math rendering, diagrams, and cross-venue search.

# When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12112](https://arxiv.org/abs/2605.12112)  
**Area**: LLM Alignment  
**Keywords**: Flow Matching, RLHF, Flow-GRPO, Diversity Collapse, Perceptual Entropy  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/)  

## TL;DR
With a fixed noise schedule, reverse-transition policy entropy cannot detect visual diversity collapse during flow-based RLHF. PEC and PCVAE use a perceptual entropy proxy to improve the measured quality–diversity trade-off.

## Background & Motivation
Flow matching and diffusion models have emerged as standard backbones for modern text-to-image synthesis, with reinforcement learning from human feedback (RLHF)—notably online policy gradient methods like Flow-GRPO—widely employed to optimize human aesthetic preferences, semantic alignment, and safety. However, post-training via RLHF frequently triggers severe diversity collapse: across identical or similar prompts, generation outputs converge toward homogeneous visual patterns, rendering identical facial identities, poses, lighting, furnishings, and stylistic backdrops. This collapse not only impairs the creative utility of generative models in downstream applications, but also sharply curtails exploration during online RL, degrading the breadth of feedback and harming subsequent learning.

In the reinforcement learning literature for large language models (LLMs), generation diversity is standardly characterized by policy entropy, which directly motivates entropy regularization to prevent mode collapse. When extending this intuition to continuous-time flow matching, however, an unexpected paradox emerges: visual and perceptual diversity collapses dramatically while per-step policy entropy and joint trajectory entropy remain entirely invariant. As a result, standard entropy regularization techniques fail completely. This invariance stems from the fact that reverse-time SDE Gaussian transitions have covariances strictly fixed by the predetermined noise schedule, rendering conditional log-likelihood expectations mathematically independent of flow model parameters. The paper links the local unclipped update direction to a mode-seeking tendency, offering an explanation for concentration near a few high-reward visual modes.

To resolve this impasse where generative latent space entropy cannot reflect visual diversity, the paper shifts from the latent space to the human-perceived visual representation manifold. **Core idea: introduce "Perceptual Entropy" to measure sample dispersion on semantic feature manifolds, uncover its empirical negative exponential relationship with reward, and incorporate it into Flow-GRPO via perceptual reward shaping (PEC and PCVAE) to prevent mode collapse with negligible computational overhead.**

## Method

### Overall Architecture
During training, the old policy samples reverse trajectories from noise. Perceptual entropy proxy construction uses intermediate samples and their transition means, while the final image supplies the task reward. Perceptual regularization selects PEC or PCVAE, and perceptual reward shaping combines its score with the task reward before computing group-relative advantages. The fixed-covariance and mode-seeking analysis diagnoses the baseline; it is not a training step. The perceptual scoring branch is not needed at inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt and initial noise"] --> B["Old-policy reverse sampling"]
    B --> C["Perceptual entropy proxy construction"]
    B --> R["Final-image task reward"]
    C --> D["Perceptual regularization<br/>PEC or PCVAE"]
    D --> E["Perceptual reward shaping"]
    R --> E
    E --> F["Normalize advantages within group<br/>Update Flow-GRPO policy"]
```

### Key Designs

**Diagnosis: fixed covariance decouples policy entropy from final-sample diversity**

In flow matching, generation is governed by reverse-time stochastic differential equations (SDEs), where each reverse transition step follows a Gaussian policy $p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t, c) = \mathcal{N}\bigl(\mathbf{x}_{t-1}; \mu_\theta(\mathbf{x}_t, t, c), \sigma_t^2\mathrm{d}t\,\mathbf{I}\bigr)$. Computing the conditional differential entropy yields:
$$\mathcal{H}_t(p_\theta) = -\mathbb{E}\left[\log p_\theta(\mathbf{x}_{t-1}\mid\mathbf{x}_t, c)\right] = \frac{d}{2} - C_t, \quad C_t = -\frac{d}{2}\log\bigl(2\pi\sigma_t^2\mathrm{d}t\bigr)$$
where $d$ denotes the latent dimension. Because the covariance $\sigma_t^2\mathrm{d}t\,\mathbf{I}$ is completely prescribed by the noise schedule, updating the network weights $\theta$ only shifts the predicted mean $\mu_\theta$ without altering the covariance. Consequently, policy entropy remains strictly invariant across training. Concurrently, the unclipped trajectory policy gradient satisfies $\nabla_\theta \mathcal{J}(\theta) = \nabla_\theta \bigl(-D_{\mathrm{KL}}(p_\theta \parallel p_\mathcal{A}) + D_{\mathrm{KL}}(p_\theta \parallel p_{\theta_{\text{old}}})\bigr)$, where $p_\mathcal{A} \propto p_{\theta_{\text{old}}}\exp(\mathcal{A})$ is the advantage-induced target distribution. The old policy and advantages are fixed within an update. The reverse KL to the target helps explain concentration around a few sampled high-reward modes; the identity does not describe the full clipped GRPO surrogate or prove inevitable single-mode collapse. With fixed initial noise, joint trajectory entropy is also invariant, but the final-sample marginal entropy need not be.

**1. Perceptual entropy proxy construction: quantify dispersion in visual feature space**

To capture diversity collapse where humans and evaluation models actually perceive it, the authors define the composite feature mapping $\phi = \mathcal{E}_p \circ \mathcal{D}_{\text{vae}}$, where $\mathcal{D}_{\text{vae}}$ is the pretrained VAE image decoder and $\mathcal{E}_p$ is a visual perceptual encoder (such as PickScore's feature extractor, DINO, or CLIP). For rollout sample $\mathbf{x}_{t-1}^k$ and old policy mean $\mathbf{m}^k = \mu_{\theta_{\text{old}}}(\mathbf{x}_t^k, t, c)$, the perceptual transition probability is defined as $p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c) := \mathcal{N}\bigl(\phi(\mathbf{x}_{t-1}^k); \phi(\mathbf{m}^k), \sigma_t^2\mathrm{d}t\,\mathbf{I}\bigr)$, yielding the perceptual entropy proxy:
$$\mathcal{H}_{\text{perc}}(p_\theta) = \mathbb{E}_{t, k}\left[-\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)\right]$$
Under a local mean-preserving approximation, the Taylor expansion in Appendix B.4 motivates interpreting the score as noise-weighted conditional feature variance (the covariance trace). It is not total variance across final images or exact entropy under a change of variables. Figure 5 fits the empirical relation $\mathcal{R}=-a\exp(\mathcal{H}_{\text{perc}})+b$; it is not a general law.

**2. Perceptual regularization: PEC encourages dispersion, PCVAE uses a latent transition reference**

With a valid proxy established, two regularization strategies are formulated: Perceptual Entropy Constraint (PEC) directly maximizes the proxy alongside expected reward:
$$\max_\theta \mathcal{J}_{\text{PEC}}(\theta) = \mathbb{E}_{\mathbf{x}\sim p_\theta}[\mathcal{R}(\mathbf{x}, c)] + \lambda \mathcal{H}_{\text{perc}}(p_\theta)$$
which explicitly expands exploration within the perceptual feature space. Alternatively, Perceptual Constraints on Generation Space (PCVAE) penalizes the divergence between the perceptual distribution and the generative latent distribution:
$$\max_\theta \mathcal{J}_{\text{PCVAE}}(\theta) = \mathbb{E}_{\mathbf{x}\sim p_\theta}[\mathcal{R}(\mathbf{x}, c)] - \lambda D_{\mathrm{KL}}\bigl(p_\theta^{\text{perc}} \parallel p_\theta^{\text{vae}}\bigr)$$
In the implementation, PCVAE uses the VAE latent transition as a reference, not a uniform distribution or the initial Gaussian prior. The log-score difference below is a KL-style surrogate, not an exact KL between heterogeneous feature and latent spaces.

**3. Perceptual reward shaping: combine the scores before group normalization**

Directly optimizing an auxiliary regularizer gave less stable training curves in Fig. 6. Instead, the method uses scores computed on fixed old-policy rollouts as part of each trajectory reward:
$$\tilde{\mathcal{R}}_{\text{PEC}}^k = \mathcal{R}(\mathbf{x}_0^k, c) - \lambda \mathbb{E}_t\left[\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)\right]$$
$$\tilde{\mathcal{R}}_{\text{PCVAE}}^k = \mathcal{R}(\mathbf{x}_0^k, c) - \lambda \mathbb{E}_t\left[\log p_\theta^{\text{perc}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c) - \log p_\theta^{\text{vae}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)\right]$$
The shaped scalar reward is normalized within the rollout group to obtain the group-relative advantage. The policy update still uses the per-step latent likelihood ratio; it does not backpropagate through the perceptual encoder. The stability result in Fig. 6 is empirical.

### Loss & Training
For each prompt $c$, $K$ rollout trajectories are sampled under the stochastic reverse process. Group-relative advantages $\hat{\mathcal{A}}_k^m$ ($m \in \{\text{PEC}, \text{PCVAE}\}$) are computed via:
$$\hat{\mathcal{A}}_k^m = \frac{\tilde{\mathcal{R}}_m^k - \mathrm{mean}\{\tilde{\mathcal{R}}_m\}}{\mathrm{std}\{\tilde{\mathcal{R}}_m\}}$$
The flow model is then optimized with the clipped proximal surrogate:
$$\mathcal{J}_{m\text{-GRPO}}(\theta) = \mathbb{E}_{c, \{\mathbf{x}_t^k\}}\left[\min\left(\rho_{t, k}(\theta)\hat{\mathcal{A}}_k^m, \;\operatorname{clip}(\rho_{t, k}(\theta), 1-\epsilon, 1+\epsilon)\hat{\mathcal{A}}_k^m\right)\right]$$
where $\rho_{t, k}(\theta) = \frac{p_\theta(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)}{p_{\theta_{\text{old}}}(\mathbf{x}_{t-1}^k\mid\mathbf{x}_t^k, c)}$ and $\epsilon$ is the clipping threshold. Hyperparameter $\lambda \in \{0.03, 0.05, 0.10\}$ balances quality and diversity.

## Key Experimental Results

### Main Results
Experiments are performed on FLUX.dev fine-tuned on Pick-a-Pic (37,523 prompts) with PickScore reward and evaluated on HPD (400 prompts $\times$ 30 images = 12,000 samples). Metrics include quality rewards (PickScore, Aesthetic v2.5, ImageReward, CLIP, HPSv2.1, Unified Reward) and diversity measures (DINO/CLIP feature variances and Vendi Scores across four representations).

| Method | Perceptual Space | Norm. Quality Avg↑ | DINO Var↑ | CLIP Var↑ | $\mathrm{V.S.}_{\mathrm{CLIP}}$↑ | $\mathrm{V.S.}_{\mathrm{DINO}}$↑ | Norm. Diversity Avg↑ | Overall Score↑ |
|---|---|---|---|---|---|---|---|---|
| FLUX.dev (Base) | – | 0.000 | 104.76 | 1.11 | 13.45 | 27.05 | 0.753 | 0.376 |
| Flow-GRPO (Baseline) | – | 0.685 | 84.17 | 0.81 | 7.18 | 16.91 | 0.047 | 0.366 |
| Flow-GRPO w/ KL | – | 0.319 | 101.11 | 1.08 | 12.32 | 25.42 | 0.599 | 0.459 |
| Entropy Reg. | VAE | 0.473 | 88.32 | 0.94 | 9.15 | 20.02 | 0.247 | 0.360 |
| Entropy Reg. | PickScore | 0.478 | 96.25 | 1.01 | 10.71 | 25.75 | 0.519 | 0.498 |
| KL-Cov | PickScore | 0.783 | 96.82 | 0.91 | 9.96 | 23.82 | 0.393 | 0.588 |
| **PCVAE ($\lambda=0.03$)** | DINO | **0.876** | 92.76 | 0.99 | 9.67 | 20.14 | 0.342 | 0.609 |
| **PCVAE ($\lambda=0.10$)** | DINO | 0.546 | **118.09** | 1.26 | 12.68 | 27.94 | 0.884 | 0.715 |
| **PEC ($\lambda=0.05$)** | PickScore | 0.842 | 105.01 | 1.09 | 10.73 | 26.11 | 0.626 | **0.734** |
| **PEC ($\lambda=0.10$)** | DINO | 0.468 | 116.97 | **1.34** | 13.23 | **30.41** | **0.989** | 0.728 |

### Ablation Study
Ablations evaluate replacing perceptual entropy $\mathcal{H}_{\text{perc}}$ with native per-step entropy $\mathcal{H}$, as well as profiling computational efficiency and memory footprints across perceptual encoders.

| Configuration | Entropy Formulation | Aesthetic v2.5↑ | ImageReward↑ | CLIP Score↑ | DINO Variance↑ |
|---|---|---|---|---|---|
| PEC ($\lambda=0.05$) | Native Policy Entropy $\mathcal{H}$ | 6.372 | 1.439 | 0.405 | 89.98 |
| **PEC ($\lambda=0.05$)** | **Perceptual Entropy $\mathcal{H}_{\text{perc}}$** | **6.412** | **1.446** | **0.412** | **105.01** |

| Method | Perceptual Encoder | Normalized Iteration Time | Peak GPU Memory |
|---|---|---|---|
| Flow-GRPO Baseline | None | $1.00\times$ | 78.7 GB |
| PEC (Ours) | PickScore Encoder (reused) | $1.01\times$ | 78.7 GB |
| PEC (Ours) | Frozen DINO Encoder | $1.03\times$ | 79.2 GB |

### Key Findings
- **Diversity–quality trade-off**: In Table 1, Flow-GRPO drops from 0.753 to 0.047 in normalized diversity. DINO-PEC ($\lambda=0.10$) reaches 0.989 and an overall score of 0.728, but its normalized quality is lower than Flow-GRPO's (0.468 vs. 0.685).
- **The best overall score uses a different setting**: PickScore-PEC ($\lambda=0.05$) scores 0.734 overall in Table 1, although its PickScore is lower than Flow-GRPO's (0.240 vs. 0.243). Within-table normalized scores should not be compared directly across tables. The bold PCVAE quality value at $\lambda=0.03$ is the best in this excerpt, not in the full table: the PickScore setting reaches 0.962.
- **Measured overhead**: In Table 4, reusing PickScore adds $1\%$ to iteration time with unchanged peak memory; DINO adds $3\%$ and 0.5 GB of peak memory.
- **Rule-based reward experiment**: With SD3.5-M and a frozen CLIP encoder, PEC increases the GenEval overall score from 0.95 to 0.97 and normalized diversity in Table S2 from 0.000 to 1.000. These diversity values are relative to the table, not absolute zero or perfect coverage.

## Highlights & Insights
- **Unveiling the Constant-Entropy Illusion in Flow Matching**: Rigorously proves that per-step reverse SDE Gaussian transition entropy is strictly governed by the pre-set noise schedule, dismantling the standard reinforcement learning assumption that policy probability entropy tracks sample diversity.
- **Perceptual reward shaping**: Scores on fixed trajectories are normalized together with the task reward, without backpropagating through a separate perceptual loss.
- **Encoder choice and human evaluation**: The experiments reuse PickScore features or use a separate DINO or CLIP encoder. In the 100 blind judgments in Appendix A.1, PEC was selected in 82% of diversity judgments and 64% of overall-preference judgments. For image quality alone, the split was 38% PEC, 43% Flow-GRPO, and 19% no clear preference.

## Limitations & Future Work
- **Reliance on Feature Representation Manifolds**: The efficacy of perceptual entropy is bounded by the semantic sensitivity of the chosen encoder; uncaptured visual attributes (e.g., fine micro-textures or unusual artistic styles) might remain unregularized if absent from encoder representations.
- **Local Approximation**: The Gaussian is a scoring model, not the exact distribution induced by the nonlinear feature map. The authors omit the Jacobian term; interpreting the score as conditional variance relies on local approximate mean preservation.
- **Broadening Generative Modalities**: Current validations focus primarily on flow-matching text-to-image synthesis under GRPO; extending this framework to text-to-video, audio flow models, and alternative RL formulations (such as DPO and DDPO) represents an important future direction.

## Related Work & Insights
- **vs Flow-GRPO**: Retains group-relative advantages and clipping, adding perceptual scores to mitigate the diversity collapse observed in the experiments.
- **vs Native Transition Entropy Regularization**: The true conditional entropy is constant under fixed covariance; finite-rollout statistics can still vary. In Table 1, VAE entropy regularization partially improves diversity (0.247 vs. 0.047) but slightly lowers the overall score (0.360 vs. 0.366).
- **vs Generative-Space Entropy Estimation**: Prior change-of-variables methods and terminal-entropy maximization target different generative-space quantities. This paper instead uses a local feature-space score without estimating an exact transformed density.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples policy entropy invariance from diversity collapse in flow models and introduces a mathematically elegant perceptual entropy formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning FLUX.dev and SD3.5-M, neural and rule-based rewards, three perceptual spaces, multi-representation Vendi scores, and human studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Logical narrative, cohesive derivations, and clear methodological distinctions throughout.
- Value: ⭐⭐⭐⭐⭐ Solves the critical and pervasive "same-face/same-style" mode collapse issue in text-to-image RLHF, highly applicable to industry pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF](https://en.papernotes.org/NeurIPS2026/llm_alignment/s2t-rlhf_hierarchical_credit_assignment_for_stable_pre/)
- [\[NeurIPS 2026\] Distributionally Robust Token Optimization in RLHF](https://en.papernotes.org/NeurIPS2026/llm_alignment/distributionally_robust_token_optimization_in_rlhf/)
- [\[NeurIPS 2026\] Stabilizing Off-policy LLM Optimization with Prefix Importance Sampling](https://en.papernotes.org/NeurIPS2026/llm_alignment/stabilizing_off_policy_llm_optimization_/)
- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](https://en.papernotes.org/NeurIPS2026/llm_alignment/scope-rl_%E5%9F%BA%E4%BA%8E%E6%B8%A9%E5%BA%A6%E8%87%AA%E9%80%82%E5%BA%94%E6%AD%A3%E6%A0%B7%E6%9C%AC%E7%9A%84%E7%AD%96%E7%95%A5%E7%86%B5%E7%A8%B3%E5%AE%9A%E4%B8%8E%E5%AE%9A%E9%87%8F%E6%8E%A7%E5%88%B6/)
- [\[NeurIPS 2026\] Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks](rethinking_rubric_generation_for_improving_llm_judge_an.md)

</div>

<!-- RELATED:END -->
