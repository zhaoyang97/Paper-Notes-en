---
date: 2026-10-28
content_hash: bbbb17379064edba
description: '[NeurIPS 2026][Image Generation][Diffusion Models] The paper proposes
  Reward Score Matching (RSM), a unifying score-matching framework that reframes fragmented
  reward-based fine-tuning paradigms into regression against an optimal value-guided
  score target, explaining existing heuristics via bias-variance-compute tradeoffs
  and delivering redesigns that cut training cost by up to 5x.'
tags:
- NeurIPS 2026
- Image Generation
- Diffusion Models
- Flow Matching
- Reward Fine-Tuning
- Reward Score Matching
- Policy Gradient Alignment
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/) for clean math rendering, diagrams, and cross-venue search.

# Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models

**Conference**: NeurIPS 2026  
**arXiv**: [2604.17415](https://arxiv.org/abs/2604.17415)  
**OpenReview**: [https://openreview.net/forum?id=1kkqc5AcDy](https://openreview.net/forum?id=1kkqc5AcDy)  
**Code**: [https://github.com/jaylee2000/rsm](https://github.com/jaylee2000/rsm)  
**Area**: Image Generation  
**Keywords**: Diffusion Models, Flow Matching, Reward Fine-Tuning, Reward Score Matching, Policy Gradient Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/](https://en.papernotes.org/NeurIPS2026/image_generation/reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/)  

## TL;DR
The paper proposes Reward Score Matching (RSM), a unifying score-matching framework that reframes fragmented reward-based fine-tuning paradigms into regression against an optimal value-guided score target, explaining existing heuristics via bias-variance-compute tradeoffs and delivering redesigns that cut training cost by up to 5x.

## Background & Motivation
Reward-based fine-tuning has become indispensable for steering pretrained diffusion and flow-based generative models toward user-preferred, high-reward distributions without deviating excessively from the original generative prior. However, existing methodologies have been derived from starkly disparate paradigms: entropy-regularized reinforcement learning (Soft RL, such as DDPO, Flow-GRPO, and PCPO), continuous-time stochastic optimal control (Adjoint Matching), direct reward gradient backpropagation through Tweedie approximations (DRaFT, ReFL), and generative flow networks (Residual $\nabla$-DB). This conceptual divergence has resulted in a fragmented literature laden with heuristic stabilization tricks, separate notation conventions, and opaque optimization dynamics.

The core tension underlying these approaches stems from the intractability of optimal value guidance in high dimensions. To navigate around this barrier, gradient-based (first-order) methods resort to local Tweedie pullbacks that suffer from catastrophic approximation bias at low-SNR timesteps due to Jensen's inequality gaps. Conversely, gradient-free (zeroth-order policy gradient) methods rely on stochastic trajectory rollouts that are mathematically unbiased yet plagued by severe variance explosion at high-SNR timesteps. Existing algorithms conceal these pathology profiles behind complex auxiliary mechanisms—such as unmonitored residual neural networks, ad-hoc backward trajectory losses, and heavily tuned timestep-damping factors—which obscure the actual optimization bottlenecks and introduce substantial computational and memory overhead.

The angle of attack in this work is to step back from paradigm-specific derivations and establish a common continuous-time affine flow representation where alignment is formalized as an explicit target-matching problem. **Core idea: unify representative reward-based fine-tuning methods under a common Reward Score Matching (RSM) objective that casts fine-tuning as score regression against a value-guided target, systematically exposing the underlying bias-variance-compute tradeoffs across timesteps and guiding cleaner, Pareto-superior algorithmic redesigns.**

## Method

### Overall Architecture
The RSM framework models the reverse diffusion or flow generative process through an affine conditional flow parameterization, where intermediate reverse steps follow a Gaussian transition kernel parameterized by drift and score functions. The optimization objective regresses the parameterized score network toward an effective target composed of the pretrained reference score perturbed by an estimated value guidance vector, balanced against KL regularization and a historical policy trust region.

The end-to-end alignment pipeline proceeds through four sequential phases as illustrated below: sampling trajectories from the affine flow reverse SDE/ODE, constructing estimator-specific value guidance signals, weighting guidance across timesteps using the Normalized Influence Metric, and applying variance-aware fair trust-region clipping to compute the final canonical model updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Pretrained Flow/Diffusion Model<br/>Reference Score & Reward Function"] --> B["Stage 1: Affine Flow Trajectory Sampling<br/>Discrete Reverse SDE/ODE Rollouts"]
    B --> C["Stage 2: Value Guidance Estimator Construction<br/>Terminal Distillation vs Stochastic Rollout"]
    C --> D["Stage 3: Timestep Normalized Influence Reweighting<br/>SNR-Aware Guidance Strength Adjustment"]
    D --> E["Stage 4: Timestep-Fair Trust-Region Clipping<br/>Removing Variance Scale Asymmetry"]
    E --> F["Output: Canonical RSM Gradient Update<br/>Effective Guidance + KL Reg + Trust Region"]
```

### Key Designs

**1. Value Guidance Estimator Construction: Dissecting the Bias-Variance Tradeoff**

Under entropy-regularized optimal control, the optimal intermediate marginal distribution tilts the reference density exponentially by the state value function, dictating that the ideal score function takes the form ${\bm{s}}_t^\star({\bm{x}}_t) = {\bm{s}}_t^{\text{ref}}({\bm{x}}_t) + \frac{1}{\alpha}\nabla_{{\bm{x}}_t}V_t({\bm{x}}_t)$. Because the exact value gradient $\mathbf{\Psi}_{t_i}^\star$ requires evaluating an intractable posterior expectation over future trajectory descendants, practical algorithms construct distinct approximations $\hat{\mathbf{\Psi}}_{t_i}$:
- First-order (FO) current-state and single-step lookahead estimators evaluate the reward gradient through Tweedie clean-data projections $\nabla_{{\bm{x}}} r(\hat{\bm{x}}_{0|t_i})$. At early, noise-dominated (low-SNR) timesteps, the posterior mean $\hat{\bm{x}}_{0|t_i}$ heavily blurs multi-modal clean image details, introducing a severe structural bias due to the non-zero Jensen gap $V_t({\bm{x}}_t) - r(\hat{\bm{x}}_0({\bm{x}}_t))$. Although prior works train an auxiliary network $g_\phi$ to learn this residual, the lack of intermediate ground-truth supervision causes $g_\phi$ to collapse to zero under neural spectral bias.
- Zeroth-order (ZO) policy gradient methods apply Stein's identity across full stochastic rollouts ($j=0$), yielding an unbiased estimate of the unregularized hard value gradient. However, their conditional variance scales inversely with the noise-to-score coupling:
$$\mathrm{Cov}\left(\hat{\mathbf{\Psi}}_{t_i}^{\mathrm{LA},0} \mid {\bm{x}}_{t_i}\right) \propto \frac{1}{K_i}\left(\frac{\sigma_{t_i}}{\alpha\Omega(t_i)}\right)^2$$
This causes severe variance explosion at fine-grained, high-SNR timesteps under fixed particle width $K_i$. Based on this analysis, the authors' redesign discards the useless $g_\phi$ and local Jacobian pullbacks in first-order methods, replacing them with a lightweight reward score distillation surrogate using clean terminal image gradients $\nabla_{{\bm{x}}_0}r({\bm{x}}_0)$. For zeroth-order methods, compute budgets are dynamically shifted via branch width allocation $K_i$ to tame variance where it matters.

**2. Timestep Normalized Influence Reweighting: Unveiling Compensation Mechanisms**

Different methods utilize distinct model parameterizations (e.g., noise residual $\boldsymbol{\epsilon}$, velocity field $\boldsymbol{v}$, or unscaled score $\boldsymbol{s}$) paired with heuristic timestep-damping factors $\gamma(t_i)$. RSM eliminates this notation entanglement by introducing a parameter-conversion factor $\delta(t_i)$ and defining the Normalized Influence Metric $h(t_i)$, which quantifies the net gradient scaling applied to the reward signal across timesteps:
$$h(t_i) := \delta(t_i) C_1(t_i) \times \begin{cases} \gamma(t_i)/\alpha, & (\text{current-state FO}) \\ \gamma(t_i)\sigma_{t_i}^2 / (\alpha\Omega(t_i)), & (\text{lookahead FO/ZO}) \end{cases}$$
Visualizing $h(t_i)$ exposes a striking contrast in prior work: first-order methods (e.g., VGG-Flow, ReFL) aggressively downweight low-SNR timesteps to suppress severe Tweedie approximation bias, whereas improved zeroth-order methods suppress high-SNR timesteps to contain sampling noise. Rather than treating these dampening schedules as optimal inductive biases, RSM demonstrates that they merely compensate for flawed estimator quality. Guided by this insight, the redesigned first-order framework reverses the excessive low-SNR suppression (substituting $\gamma_{t_i} = (1-t_i)^2$ with a flatter $(1-t_i)/2$ schedule), restoring meaningful learning at foundational semantic stages. For zeroth-order semantic tasks, branching computation is purposefully directed toward low-SNR steps where global concepts are formed.

**3. Timestep-Fair Trust-Region Clipping: Rectifying Scale-Induced Gradient Deadlocks**

To stabilize iterative on-policy learning, reinforcement learning pipelines impose clipping thresholds or quadratic penalty anchors $C_2(t_i)$ against historical policy parameters $\theta^\dagger$. In flow matching and diffusion SDE discretizations, the local diffusion variance $\tilde{\sigma}_{t_i}^2 \Delta t_i$ varies substantially across trajectory steps. Standard implementations place this variance inside the PPO clipping operator, leading to highly disparate effective constraint boundaries across time. At high-SNR steps near terminal states (such as step $t_9$), minuscule variance scales blow up the argument, causing the vast majority of transitions to be clipped out immediately. Consequently, models waste expensive generative rollouts without acquiring parameter updates.

RSM resolves this pathology by moving the timestep-dependent variance normalization outside the clipping operator:
$$\text{clip}_{\xi}\left(\frac{\|\mu_{t_i}^\theta - \mu_{t_i}^{\theta^\dagger}\|^2}{2\tilde{\sigma}_{t_i}^2\Delta t_i}\right) \longrightarrow \frac{1}{\tilde{\sigma}_{t_i}^2\Delta t_i}\text{clip}_{\xi}\left(\frac{\|\mu_{t_i}^\theta - \mu_{t_i}^{\theta^\dagger}\|^2}{2}\right)$$
This fair clipping formulation guarantees equal geometric constraint elasticity across all diffusion intervals. Coupled with variance-aware budget pruning—which deactivates unlearnable, noise-dominated steps like $t_9$ and reallocates their branching budgets to responsive intermediate stages—the redesign eliminates deadlocks and stabilizes on-policy updates.

### Loss & Training
The master Reward Score Matching loss function is formalized as:
$$\mathcal{L}(\theta) = \mathbb{E}_{t_i, {\bm{x}}_{t_i}, \boldsymbol{\epsilon}}\left[ C_1(t_i)\left( \|{\bm{s}}_{t_i}^\theta - ({\bm{s}}_{t_i}^{\text{ref}} + \mathbf{\Psi}_{t_i})\|^2 + C_2(t_i)\|{\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\theta^\dagger}\|^2 \right) \right]$$
Taking gradients yields the Canonical Gradient Form separating three explicit optimization forces:
$$\nabla_\theta \mathcal{L}(\theta) = 2\mathbb{E}\left[\mathbf{J}_\theta({\bm{s}}_{t_i}^\theta)^\top C_1(t_i)\left( -\mathbf{\Psi}_{t_i}({\bm{x}}_{t_i}) + ({\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\text{ref}}) + C_2(t_i)({\bm{s}}_{t_i}^\theta - {\bm{s}}_{t_i}^{\theta^\dagger}) \right)\right]$$
where the first component supplies effective value guidance toward higher rewards, the second acts as reference policy KL regularization, and the third serves as the trust-region anchor enforcing monotonic optimization stability.

## Key Experimental Results

### Main Results
The redesigned algorithms were evaluated across flow matching (SD3.5-M) and diffusion (SD1.5) backbones using standard semantic and aesthetic benchmarks, including GenEval, HPSv2.1, and Aesthetic Score. Below is the primary comparison on the object-focused GenEval benchmark measuring text-to-image alignment and training efficiency:

| Benchmark / Model | Backbone | Overall GenEval | Single Obj. | Two Obj. | Counting | Colors | Position | Training Cost Factor |
|---|---|---|---|---|---|---|---|---|
| SD3.5-M Base | SD3.5-M | 0.63 | 0.98 | 0.78 | 0.50 | 0.81 | 0.24 | Baseline Base |
| TempFlow-GRPO Baseline | SD3.5-M | 0.97 | 1.00 | 1.00 | 0.96 | 0.95 | 0.99 | 1.0x (Baseline) |
| **RSM Zeroth-Order Redesign (Ours)** | SD3.5-M | **0.97** | 1.00 | 0.99 | **0.98** | 0.93 | 0.98 | **~0.2x (5x Speedup)** |

Cross-reward evaluations demonstrate that the optimization gains generalize without triggering catastrophic mode collapse or reward hacking:

| Model Setting | GenEval (Target) | CLIPScore (Alignment) | PickScore (Preference) | Evaluation Takeaway |
|---|---|---|---|---|
| SD3.5-M Base | 0.63 | 0.289 | 22.67 | Pretrained baseline reference |
| **RSM Finetuned (Ours)** | **0.97** | **0.316** | 22.28 | Significant CLIP improvement; preserved preference |

### Ablation Study
Ablations on algorithmic components across both zeroth-order (SD3.5-M with Aesthetic Score) and first-order (SD3.5-M and SD1.5 with HPSv2.1) regimes validate each proposed design modification:

| Configuration / Variant | Convergence Epochs | Wall-clock Compute | Drift Metric ($\mathcal{D}_{\text{KL}}$ / Mean Shift) | Core Observations |
|---|---|---|---|---|
| **RSM Full ZO Redesign** | ~30 epochs | 1.0x | Optimal Pareto Boundary | Fair clipping + variance-aware branching |
| Uniform ZO Reallocation | ~60 epochs | 1.8x | Comparable | Fair clipping with uniform $K_i$ allocation |
| Standard TempFlow-GRPO | ~150 epochs | 4.8x | Elevated | Asymmetric clipping locks terminal steps |
| **RSM Full FO Redesign** | ~50 epochs | 1.0x | Superior Pareto Tradeoff | Terminal reward distillation + flatter damping |
| FO + Linear Weight A | ~100 epochs | 1.9x | Slightly higher | Local Tweedie preserved; milder weighting only |
| Baseline VGG-Flow (with $g_\phi$) | ~200 epochs | 3.5x | Suboptimal Pareto | 2x VRAM consumption; collapsed auxiliary network |

### Key Findings
- **Auxiliary Networks are Redundant**: Measurements in Residual $\nabla$-DB and VGG-Flow confirm that the learned refinement norm $\|g_\phi\|$ is negligible compared to the analytic reward gradient throughout training ($\|g_\phi\| \ll \frac{\tilde{\gamma}_t}{\alpha}\|\nabla r(\hat{\bm{x}}_0)\|$). Removing $g_\phi$ along with the unstable backward loss $\mathcal{L}_{\text{backward}}$ slashes GPU memory usage by nearly 50% without any degradation in reward optimization or sample diversity.
- **Strategic Budget Allocation Achieves 5x Speedup**: In zeroth-order flow matching, reallocating branching particles from noise-heavy late timesteps to early semantic steps ($K=[6,6,8,10,0,0,0,0,0]$) matches the peak GenEval performance of TempFlow-GRPO with an estimated 5x reduction in overall GPU training hours.
- **Terminal Distillation Unlocks Low-SNR Potential**: In first-order methods, swapping the heavily biased local gradient $\nabla_{{\bm{x}}_t}r(\hat{\bm{x}}_{0|t})$ for the clean terminal gradient $\nabla_{{\bm{x}}_0}r({\bm{x}}_0)$ while mitigating low-SNR damping enables faster learning on complex prompts requiring compositional multi-object reasoning.

## Highlights & Insights
- **Unified Physical Underpinning**: Establishes that Soft RL, GFlowNets, optimal control, and direct reward backpropagation are not competing paradigms but different numerical realizations of regression against an optimal value-guided score target.
- **Debunking Damping Schedules as Band-Aids**: Demonstrates that method-specific temporal weightings ($\gamma(t)$) in existing literature primarily serve to mask estimator deficiencies—patching Tweedie bias at low SNR in first-order methods and masking sample variance at high SNR in zeroth-order methods.
- **Timestep-Fair Clipping**: Identifies a fundamental mathematical flaw in applying standard PPO clipping to continuous flow-matching SDEs, offering an elegant fix by factoring out variance scales that can be universally deployed across all flow-based RL algorithms.

## Limitations & Future Work
- **Vulnerability to Reward Model Errors**: While RSM optimizes the target objective with exceptional computational efficiency, it does not solve underlying reward misspecification or gaming when an external reward model exhibits blind spots.
- **Exclusion of Offline Preference Optimization**: The current RSM formulation explicitly unifies online reinforcement learning and value-guidance regression, but does not directly subsume purely offline pairwise preference algorithms like Diffusion-DPO.
- **Strictly Soft Value Function Exploration**: To maintain compatibility with existing implementations, the empirical evaluations employ hard-value rollouts with additive KL corrections; investigating fully soft-value Bellman returns throughout the entire denoising chain remains a promising theoretical direction.

## Related Work & Insights
- **vs Soft RL (DDPO / Flow-GRPO / PCPO)**: These methods approach fine-tuning from discrete MDP formulations and inherit empirical PPO clipping quirks; RSM proves they are zeroth-order multi-particle score matching instances, streamlining their design via fair clipping and variance-matched branching.
- **vs GFlowNets (Residual $\nabla$-DB)**: Derived via detailed balance and forward-looking energies with auxiliary networks; RSM exposes the practical redundancy of the auxiliary network $g_\phi$ and the backward loss, reducing the algorithm to an explicit damped first-order score-matching update.
- **vs Score/Velocity Matching (VGG-Flow / Adjoint Matching)**: While these formulate alignment via velocity fields or adjoint ODEs, RSM reveals the fundamental bias of their Tweedie assumptions at low-SNR timesteps and provides a Pareto-superior alternative via terminal reward distillation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an elegant, rigorous mathematical bridge that unites virtually all major reward-based flow and diffusion alignment paradigms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation encompassing 2D analytical proofs, memory/speed profiling, diverse backbones (SD1.5, SD3.5-M), and multiple reward benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, clean mathematical notation, and compelling narrative flow translating deep theoretical analysis into actionable design guidelines.
- Value: ⭐⭐⭐⭐⭐ Cleans up a cluttered field of ad-hoc heuristics, offering a definitive reference framework and practical recipes that drastically reduce alignment compute costs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Reward Sharpness-Aware Fine-Tuning for Diffusion Models](../../CVPR2026/image_generation/reward_sharpness-aware_fine-tuning_for_diffusion_models.md)
- [\[NeurIPS 2026\] Efficient Adjoint Matching for Fine-tuning Diffusion Models](efficient_adjoint_matching_for_fine-tuning_diffusion_models.md)
- [\[NeurIPS 2026\] Improved Techniques for Fine-Tuning Flow Models via Adjoint Matching: A Deterministic Framework](https://en.papernotes.org/NeurIPS2026/image_generation/improved_techniques_for_fine_tuning_flow_models_via_adjoint_matching_a_determini/)
- [\[NeurIPS 2026\] Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod.md)
- [\[CVPR 2025\] Reward Fine-Tuning Two-Step Diffusion Models via Learning Differentiable Latent-Space Surrogate Reward](../../CVPR2025/image_generation/reward_fine-tuning_two-step_diffusion_models_via_learning_differentiable_latent-.md)

</div>

<!-- RELATED:END -->
