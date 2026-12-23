---
title: >-
  [Paper Note] When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Alignment & RLHF][Flow Matching] Reveals why standard policy entropy fails to preserve diversity in flow-based RLHF and proposes perceptual entropy regularization to balance generation quality and visual diversity.
tags:
  - NeurIPS 2026
  - Alignment & RLHF
  - Flow Matching
  - RLHF
  - Perceptual Entropy
date: 2026-10-30
content_hash: 2aab58c6a0d3d442
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/) for clean math rendering, diagrams, and cross-venue search.

# When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12112](https://arxiv.org/abs/2605.12112)  
**OpenReview**: [https://openreview.net/forum?id=2TmlUKr7RZ](https://openreview.net/forum?id=2TmlUKr7RZ)  
**Area**: Alignment & RLHF  
**Keywords**: Flow Matching, RLHF, Flow Model Alignment, Diversity Collapse, Perceptual Entropy  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/)  

## TL;DR
With a fixed noise schedule, per-step policy entropy stays constant during flow-based RLHF even as visual diversity can collapse; shaping rewards with perceptual feature dispersion improves the measured quality–diversity trade-off.

## Background & Motivation
Post-training text-to-image models with Flow-GRPO can improve preference scores while making candidates for the same prompt increasingly alike. Portraits repeat identities and poses; living rooms converge on similar layouts, lighting, and furnishings. Less variation also means fewer alternatives for online reinforcement learning to explore.

The final-sample marginal entropy is difficult to estimate directly. The tractable alternative, entropy of the reverse transition, depends only on the fixed noise schedule. Training can change where a step goes without changing the noise around its mean, so constant conditional entropy does not prevent final samples from concentrating in a few high-reward regions.

**Core idea: use perceptual entropy as a proxy for local visual feature dispersion, then shape the Flow-GRPO reward with the Perceptual Entropy Constraint (PEC) or Perceptual Constraints on Generation Space (PCVAE).**

## Method

### Overall Architecture
During training, the old policy samples several reverse denoising trajectories for each prompt. The final image supplies the task reward; intermediate samples and old-policy transition means supply the perceptual entropy proxy. Perceptual reward shaping combines both scores into a trajectory reward for the Flow-GRPO update. The perceptual scoring branch is not needed at inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt and initial noise"] --> B["Old-policy reverse sampling"]
    B --> C["Perceptual entropy proxy<br/>Decode and compare visual features"]
    B --> D["Final-image task reward"]
    C --> E["Perceptual reward shaping<br/>PEC or PCVAE"]
    D --> E
    E --> F["Normalize advantages within group<br/>Update Flow-GRPO policy"]
```

**Diagnosis: fixed covariance decouples policy entropy from final-sample diversity**

The velocity field determines the reverse Gaussian transition mean, while the noise schedule fixes its covariance $\sigma_t^2\mathrm{d}t\,\mathbf I$. At a fixed timestep the conditional differential entropy is $\mathcal H_t=\frac d2[1+\log(2\pi\sigma_t^2\mathrm{d}t)]$, independent of the model parameters. Because the initial Gaussian noise also has fixed entropy, the joint trajectory entropy is invariant; this does not imply invariant final-sample marginal entropy.

With the rollout policy and advantages held fixed, the local unclipped policy gradient corresponds to $-D_{\mathrm{KL}}(p_\theta\|p_{\mathcal A})+D_{\mathrm{KL}}(p_\theta\|p_{\theta_{\mathrm{old}}})$, where $p_{\mathcal A}\propto p_{\theta_{\mathrm{old}}}\exp(\mathcal A)$ and all distributions are over trajectories. The reverse KL to the advantage-weighted target helps explain concentration around a few sampled high-reward regions. It is neither an equivalence to the full clipped objective nor a proof of inevitable single-mode collapse.

### Key Designs

**1. Perceptual entropy proxy: compare each sampled step with its mean in visual feature space**

For each old-policy transition, the VAE decoder maps the sampled latent $\mathbf{x}_{t-1}^k$ and its old-policy transition mean $\mathbf m^k$ into pixel space. The vision encoder then extracts features, giving $\phi=\mathcal E_p\circ\mathcal D_{\mathrm{vae}}$. A local Gaussian $p^{\mathrm{perc}}$ centered at $\phi(\mathbf m^k)$ with covariance $\sigma_t^2\mathrm{d}t\,\mathbf I$ scores $\phi(\mathbf{x}_{t-1}^k)$. The proxy is the negative log score averaged over timesteps and trajectories. The experiments use either the existing PickScore encoder or a separate frozen DINO or CLIP encoder.

Under a local mean-preserving approximation, the score tracks noise-weighted conditional feature variance (the covariance trace). It is neither total variance across final images nor exact entropy after a change of variables. The relation $\mathcal R=-a\exp(\mathcal H_{\mathrm{perc}})+b$ in Fig. 5 is an empirical fit, not a universal law.

**2. Perceptual reward shaping: combine trajectory scores before group normalization**

PEC adds the average perceptual negative log score along the trajectory to the final image's task reward, encouraging local feature dispersion. PCVAE subtracts the VAE latent transition's negative log score from the per-step perceptual term, using the generation-space transition as a reference. The paper writes this as a KL-style constraint; in practice it uses a difference of log scores, not an exact KL between heterogeneous spaces or a match to the initial standard Gaussian prior.

Both scores are computed on fixed old-policy rollouts and combined with the task reward into one scalar, then normalized within the prompt group. This keeps the perceptual encoder outside the policy-gradient backpropagation path. Figure 6 shows better stability than direct auxiliary regularization in the reported comparison, not a convergence guarantee.

### Loss & Training
The parameters are optimized using the clipped surrogate objective of Flow-GRPO:

$$\mathcal{J}_{m\text{-GRPO}}(\theta) = \mathbb{E}_{c, \{\mathbf{x}_t^k\}}\left[\min\left(\rho_{t,k}(\theta) \hat{\mathcal{A}}_k^m, \operatorname{clip}(\rho_{t,k}(\theta), 1-\epsilon, 1+\epsilon)\hat{\mathcal{A}}_k^m\right)\right]$$

where $\rho_{t,k}(\theta) = \frac{p_\theta(\mathbf{x}_{t-1}^k \mid \mathbf{x}_t^k, c)}{p_{\theta_{\mathrm{old}}}(\mathbf{x}_{t-1}^k \mid \mathbf{x}_t^k, c)}$ denotes the probability ratio and the experiments consider $\lambda\in\{0.03,0.05,0.10\}$ to vary the weight of the perceptual term.

## Key Experimental Results

### Main Results
FLUX.dev is fine-tuned on 37,523 Pick-a-Pic prompts using PickScore as the task reward. On HPD, each method generates 30 images per prompt for 400 prompts (12,000 images). Quality metrics include PickScore, Aes.v2.5, ImageReward, and CLIP; diversity metrics include feature variance and Vendi Score (V.S., the effective rank of the normalized similarity matrix). The table below is an excerpt from Table 1.

| Method | Perceptual Space | Aes.v2.5↑ | ImageReward↑ | V.S. DINO↑ | Diversity Norm.Avg↑ | Overall Score↑ |
|---|---|---|---|---|---|---|
| Flux Dev (Base Model) | – | 5.837 | 1.089 | 27.05 | 0.753 | 0.376 |
| Flow-GRPO (Baseline) | – | 6.305 | 1.375 | 16.91 | 0.047 | 0.366 |
| Flow-GRPO w/ KL | – | 5.998 | 1.289 | 25.42 | 0.599 | 0.459 |
| Clip-Higher | – | 6.273 | 1.367 | 15.51 | 0.025 | 0.321 |
| Entropy Reg. | VAE | 5.965 | 1.362 | 20.02 | 0.247 | 0.360 |
| Entropy Reg. | PickScore | 6.079 | 1.365 | 25.75 | 0.519 | 0.498 |
| Clip-Cov | PickScore | 6.153 | 1.448 | 25.21 | 0.466 | 0.573 |
| KL-Cov | PickScore | 6.296 | 1.474 | 23.82 | 0.393 | 0.588 |
| **PCVAE (Ours, $\lambda=0.03$)** | DINO | 6.362 | 1.497 | 20.14 | 0.342 | 0.609 |
| **PEC (Ours, $\lambda=0.05$)** | PickScore | **6.412** | 1.446 | 26.11 | 0.626 | **0.734** |
| **PEC (Ours, $\lambda=0.10$)** | DINO | 6.195 | 1.327 | **30.41** | **0.989** | 0.728 |

### Ablation Study
Ablations isolating the impact of perceptual entropy over standard policy entropy and profiling computational overhead:

| Config | Entropy Formulation | Aes.v2.5↑ | ImageReward↑ | CLIP Score↑ | DINO Variance↑ |
|---|---|---|---|---|---|
| PEC (Standard Entropy) | Native transition entropy $\mathcal{H}$ | 6.372 | 1.439 | 0.405 | 89.98 |
| PEC (Perceptual Entropy) | Perceptual entropy $\mathcal{H}_{\mathrm{perc}}$ | **6.412** | **1.446** | **0.412** | **105.01** |

| Method | Perceptual Encoder | Relative Iteration Time | Peak GPU Memory |
|---|---|---|---|
| Flow-GRPO | None (–) | $1.00\times$ | 78.7G |
| PEC (Ours) | PickScore Encoder | $1.01\times$ | 78.7G |
| PEC (Ours) | DINO Encoder | $1.03\times$ | 79.2G |

### Key Findings
- In Table 1, regularizing native transition entropy raises normalized diversity from 0.047 to 0.247 but lowers the overall score from 0.366 to 0.360. DINO-PEC ($\lambda=0.10$) reaches the highest diversity score, 0.989, but has lower ImageReward than Flow-GRPO (1.327 vs. 1.375).
- PickScore-PEC ($\lambda=0.05$) achieves Table 1's highest aesthetic score (6.412) and overall score (0.734). This is a different setting from the diversity leader. The overall score averages the within-table normalized quality and diversity means; it is not directly comparable across tables. In Table 3, substituting perceptual entropy for native entropy raises DINO variance from 89.98 to 105.01.
- In Table 4, reusing PickScore adds about $1\%$ to iteration time and leaves peak memory unchanged. DINO adds about $3\%$ and 0.5 GB of peak memory.

## Highlights & Insights
- Pinpoints the theoretical inconsistency between constant policy entropy and perceptual diversity collapse in continuous flow matching, clarifying a fundamental mechanism in generative RLHF.
- Scores on fixed trajectories are normalized together with the task reward. Figure 6 shows better stability than optimizing a separate regularizer in the reported comparison.
- The experiments use PickScore, DINO, and CLIP as perceptual encoders. No change to the backbone architecture is required, but flow-model weights are still updated.

## Limitations & Future Work
- The current validation focuses on text-to-image synthesis with Flow-GRPO, leaving video flow matching and multi-modal generative flows for future exploration.
- The theoretical formulation omits the non-trivial Jacobian determinant of the non-linear VAE/perceptual mappings; dynamic adaptive tuning of $\lambda$ across training stages also warrants further study.

## Related Work & Insights
- **vs Flow-GRPO**: The paper's baseline uses only the task reward and falls to 0.047 in normalized diversity. Perceptual reward shaping retains group-relative advantages and clipping while mitigating the collapse observed in the experiments.
- **vs KL Divergence Penalties (Flow-GRPO w/ KL)**: In Table 1, the KL baseline raises normalized diversity from 0.047 to 0.599 while lowering the aesthetic score from 6.305 to 5.998. PEC offers different trade-off points. These measurements do not establish a convergence rate or quality ceiling.
- **vs Discrete LLM Entropy Regularization**: In discrete token generation, policy entropy dynamically reflects token-level branching; in flow matching, fixed transition noise breaks this relationship, mandating perceptual space evaluation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first theoretical proof of flow policy entropy invariance and provides a principled perceptual entropy formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across diverse base models, neural and rule rewards, multiple vision encoders, and comprehensive quality/diversity metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, clean taxonomy, intuitive visualizations, and consistent notation.
- Value: ⭐⭐⭐⭐⭐ Resolves a prevalent bottleneck in text-to-image preference alignment with minimal computational overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)
- [\[NeurIPS 2026\] S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF](https://en.papernotes.org/NeurIPS2026/llm_alignment/s2t-rlhf_hierarchical_credit_assignment_for_stable_preference-based_rlhf/)
- [\[NeurIPS 2026\] Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure](reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres.md)
- [\[NeurIPS 2026\] Distributionally Robust Token Optimization in RLHF](https://en.papernotes.org/NeurIPS2026/llm_alignment/distributionally_robust_token_optimization_in_rlhf/)
- [\[NeurIPS 2026\] When Helpfulness Becomes Sycophancy: Sycophancy is a Boundary Failure Between Social Alignment and Epistemic Integrity in Large Language Models](https://en.papernotes.org/NeurIPS2026/llm_alignment/when_helpfulness_becomes_sycophancy_sycophancy_is_a_boundary_failure_between_soc/)

</div>

<!-- RELATED:END -->
