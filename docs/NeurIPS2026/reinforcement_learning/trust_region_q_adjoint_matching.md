---
title: >-
  [Paper Note] Trust Region Q Adjoint Matching
description: >-
  [NeurIPS 2026][reinforcement_learning][Flow Matching] Internalizes adaptive trust-region parameter into stochastic optimal control sampling to bound path-space KL via dual descent, stabilizing off-policy RL fine-tuning of flow policies.
tags:
  - NeurIPS 2026
  - reinforcement_learning
  - Flow Matching
  - Stochastic Optimal Control
  - Trust Region
date: 2026-10-30
content_hash: b1e028b8cf471ef0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/trust_region_q_adjoint_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/trust_region_q_adjoint_matching/) for clean math rendering, diagrams, and cross-venue search.

# Trust Region Q Adjoint Matching

**Conference**: NeurIPS 2026  
**arXiv**: [2605.27079](https://arxiv.org/abs/2605.27079)  
**OpenReview**: [https://openreview.net/forum?id=o0QcqHlW1x](https://openreview.net/forum?id=o0QcqHlW1x)  
**Code**: [https://github.com/yonghdong/trqam](https://github.com/yonghdong/trqam)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, flow matching policy, stochastic optimal control, adjoint matching, trust region optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/trust_region_q_adjoint_matching/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/trust_region_q_adjoint_matching/)  

## TL;DR
Addressing catastrophic performance collapse caused by exponential amplification of critic errors during off-policy RL fine-tuning of flow policies, Trust Region Q Adjoint Matching (TRQAM) internalizes an adaptive trust-region parameter $\lambda$ inside the stochastic optimal control sampling dynamics and updates it via projected dual descent to enforce a strict path-space KL budget.

## Background & Motivation
Flow matching and diffusion policies have established themselves as dominant generative backbones for continuous control and embodied AI owing to their expressive modeling of multi-modal action distributions. However, generating an action requires simulating a multi-step denoising ordinary or stochastic differential equation (ODE/SDE). Performing standard policy gradient or actor-critic updates through this multi-step integration chain necessitates backpropagation-through-time, which is computationally prohibitive and numerically unstable. Recently, Q-learning with Adjoint Matching (QAM) elegantly resolved this issue by reframing policy improvement as a memoryless stochastic optimal control (SOC) problem, leveraging a lean backward adjoint state ODE to bypass backpropagation through the sampling trajectory.

Nevertheless, QAM inherits a fundamental structural vulnerability of critic-guided generative improvement: in offline and offline-to-online reinforcement learning, the learned critic inevitably suffers from function approximation errors, distributional shift, and temporal-difference bootstrapping overestimation. Under fixed-temperature exponential tilting, small critic errors are amplified exponentially into large policy deviations (as formalized by the total-variation distance bound scaling with $e^{2\beta\varepsilon} - 1$). In practice, this leads to exploding adjoint matching loss and catastrophic policy collapse, which cannot be prevented even with heuristic element-wise gradient clipping.

To resolve this instability without sacrificing policy expressiveness, this work avoids naive external action-level KL penalties added to the loss function. **Core idea: internalize a trust-region multiplier $\lambda$ directly into the drift of the stochastic optimal control sampling process, prove via Girsanov's theorem that $\lambda$ exactly weights the path-space KL divergence in the SOC objective, and adaptively track a prescribed KL budget via projected dual descent.**

## Method

### Overall Architecture
TRQAM targets stable offline and offline-to-online fine-tuning of a pretrained flow matching policy $\pi_{\text{base}}$. The end-to-end framework consists of five coordinated stages: temporal-difference critic training, forward SDE trajectory sampling parameterized by current trust-region multiplier $\lambda_n$, backward adjoint state integration, internal adjoint matching velocity field updates, and closed-form path-space KL surrogate estimation coupled with projected dual descent. Given environmental states $s$ and replay buffer transitions, the system outputs the optimized flow velocity field $v_\theta^{\text{ft}}$ and state-action critic $Q_\phi$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment state s and replay buffer batch"] --> B["Forward SDE trajectory sampling<br/>parameterized with current trust region λ_n"]
    B --> C["Critic action gradient computation<br/>a~_1 = -∇_a Q_ϕ(s, a)"]
    C --> D["Backward lean adjoint ODE solve<br/>propagating adjoint states a~_τ"]
    D --> E["Internal adjoint matching update<br/>optimizing policy velocity field v_θ^ft"]
    E --> F["Closed-form path-space KL estimation<br/>zero overhead statistics via velocity delta"]
    F --> G["Projected dual descent update for λ<br/>dynamically tracking target budget ε_KL"]
```

### Key Designs

**1. Internalized Trust-Region Parameterization in Stochastic Control Diffusions: Eliminating Loss-Level Regularization Failure**

In the memoryless optimal transport formulation, the base SDE and the controlled SDE share identical marginal distributions at each diffusion time $\tau \in [0, 1]$. TRQAM incorporates the parameter $\lambda$ directly into the diffusion scaling $\sigma(\tau) = \sqrt{2(1-\tau)/(\lambda \tau)}$, where the controlled drift is $b(X_\tau^u, \tau) + \sigma(\tau) u(X_\tau^u, \tau)$. Unlike conventional RL methods that append an external penalty $\lambda \cdot \mathcal{D}_{\text{KL}}$ to the objective, TRQAM embeds $\lambda$ inside the physical trajectory generation process. By Girsanov's theorem, the path-space KL divergence between the controlled measure $\mathbb{P}^u$ and the base measure $\mathbb{P}^{\text{base}}$ satisfies the exact identity:
$$D_{\mathrm{KL}}\bigl(\mathbb{P}^{u}\,\|\,\mathbb{P}^{\mathrm{base}}\bigr) = \mathbb{E}_{\mathbf{X}\sim\mathbb{P}^{u}}\!\bigg[\,\frac{1}{2\lambda}\int_{0}^{1}\|u(X_{\tau},\tau)\|^{2}\,d\tau\,\bigg]$$
Because the path-space KL strictly upper-bounds the terminal action-space KL ($D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s) \,\|\, \pi_{\text{base}}(\cdot\mid s)) \le D_{\mathrm{KL}}(\mathbb{P}^u \,\|\, \mathbb{P}^{\text{base}})$), increasing $\lambda$ directly contracts trajectory-level deviations, preventing strong critic gradients from overriding regularizers.

**2. Zero-Overhead Closed-Form Path-Space KL Estimator: Reusing Velocity Differences**

To enforce a user-specified path-space KL budget $\varepsilon_{\text{KL}}$, the algorithm requires continuous measurement of the realized trajectory divergence. Exploiting the discretization of the memoryless OT sampler on grid points $\tau_k = kh$ with diffusion schedule $\nu(\tau) = \sqrt{2(1-\tau)/\tau}$, each transition step behaves as a Gaussian Markov chain sharing an identical covariance matrix. Summing these closed-form per-step Gaussian KL divergences yields a Monte Carlo path-space KL surrogate $\widehat{D}_n$:
$$\widehat{D}_{n}=\mathbb{E}_{\mathbf{X}\sim\mathbb{P}^{u}}\!\bigg[\sum_{k=0}^{T-1}\frac{2h}{\nu(\tau_{k})^{2}}\bigl\|v^{\mathrm{ft}}_{\theta}(X_{\tau_{k}},\tau_{k})-v^{\mathrm{base}}(X_{\tau_{k}},\tau_{k})\bigr\|^{2}\bigg]$$
Crucially, this computation reuses the exact velocity difference $v_\theta^{\text{ft}} - v^{\text{base}}$ already evaluated during the forward pass of the Adjoint Matching loss, incurring zero additional neural network evaluations or simulation steps.

**3. Projected Dual Descent Adaptation: Reliable Tracking of Prescribed KL Budgets**

Framing fine-tuning as a constrained optimization problem—maximizing expected critic return subject to $D_{\mathrm{KL}}(\mathbb{P}^u \,\|\, \mathbb{P}^{\text{base}}) \le \varepsilon_{\text{KL}}$—treats $\lambda$ as the dual multiplier. To suppress estimation variance across mini-batches, the surrogate is smoothed via an exponential moving average (EMA) $\overline{D}_n \leftarrow (1-\rho_D)\overline{D}_{n-1} + \rho_D \widehat{D}_n$. The multiplier $\lambda$ is then updated via projected dual descent with learning rate $\eta_\lambda$:
$$\lambda_{n+1} \leftarrow \max\bigl\{0,\;\lambda_{n} + \eta_{\lambda}(\overline{D}_{n} - \varepsilon_{\mathrm{KL}})\bigr\}$$
When critic guidance drives the policy beyond $\varepsilon_{\text{KL}}$, $\lambda$ increases, dampening control magnitude and steering the sampler back toward the trusted pretrained prior; when within safe deviation bounds, $\lambda$ decreases to enable more aggressive policy improvement.

### Loss & Training
1. **Critic Temporal-Difference Learning**: Transition batches $\mathcal{B} = \{(s, a, r, s')\}$ are sampled from the replay buffer to minimize the standard TD objective:
   $$\mathcal{L}(\phi) = \frac{1}{|\mathcal{B}|} \sum_{(s,a,r,s') \in \mathcal{B}} \left[ Q_\phi(s,a) - r - \gamma Q_{\bar{\phi}}(s', a' \sim \pi_\theta(\cdot \mid s')) \right]^2$$
2. **Internal Adjoint Matching Objective**: Following backward integration of the lean adjoint ODE with boundary condition $\tilde{a}_1 = -\nabla_{X_1} Q_\phi(s, X_1)$, the policy parameters $\theta$ are updated without BPTT:
   $$\mathcal{L}_{\mathrm{Adj\text{-}Match}}(\theta) = \frac{1}{|\mathcal{B}|} \sum_{s \in \mathcal{B}} \sum_{\tau} \left\| \frac{2}{\sigma_n(\tau)} \bigl(v^{\mathrm{ft}}_{\theta}(s,X_{\tau},\tau) - v^{\mathrm{base}}(s,X_{\tau},\tau)\bigr) + \sigma_n(\tau)\tilde{a}_{\tau} \right\|^2$$
3. **Staged Fine-Tuning Schedule**: The base flow policy is pretrained for 300K steps using behavior cloning (BC). Offline fine-tuning proceeds for 1.0M steps on offline datasets, followed by 0.5M steps of online environment rollouts in the offline-to-online regime.

## Key Experimental Results

### Main Results
On the comprehensive OGBench suite spanning 50 tasks across 10 continuous control domains (evaluated at 1M steps across 8 random seeds), TRQAM substantially outperforms all baseline paradigms:

| Domain | Tasks | FQL (ICML'25) | CGQL-Linex | DSRL (ICLR'25) | IFQL | QAM (ICLR'26) | QAM-E | TRQAM (Ours) |
|---|---|---|---|---|---|---|---|---|
| antmaze-large (al) | 5 | 38 ± 9 | 48 ± 7 | 53 ± 2 | 29 ± 8 | 62 ± 9 | 86 ± 3 | **89 ± 4** |
| antmaze-giant (ag) | 5 | 2 ± 6 | 7 ± 5 | 1 ± 1 | 12 ± 3 | 29 ± 4 | 6 ± 8 | **41 ± 4** |
| humanoidmaze-med (hm) | 5 | 74 ± 5 | 57 ± 2 | 53 ± 10 | 93 ± 2 | 64 ± 7 | 60 ± 6 | **84 ± 3** |
| humanoidmaze-large (hl) | 5 | 2 ± 1 | 6 ± 3 | 1 ± 1 | 30 ± 7 | 4 ± 3 | 4 ± 5 | **36 ± 4** |
| scene | 5 | 70 ± 5 | 58 ± 1 | 80 ± 0 | 36 ± 1 | 64 ± 4 | 63 ± 6 | **79 ± 1** |
| puzzle-3x3 (p33) | 5 | 25 ± 10 | 0 ± 0 | 100 ± 0 | 64 ± 4 | 15 ± 3 | 89 ± 4 | **100 ± 0** |
| puzzle-4x4 (p44) | 5 | 9 ± 7 | 0 ± 0 | 61 ± 8 | 42 ± 4 | 1 ± 1 | 54 ± 8 | **99 ± 1** |
| cube-double (c2) | 5 | 44 ± 4 | 55 ± 2 | 72 ± 4 | 9 ± 2 | 71 ± 2 | 71 ± 3 | **81 ± 3** |
| cube-triple (c3) | 5 | 7 ± 5 | 0 ± 1 | 34 ± 6 | 24 ± 7 | 19 ± 6 | 11 ± 4 | **50 ± 5** |
| cube-quadruple (c4) | 5 | 9 ± 5 | 1 ± 1 | 9 ± 3 | 6 ± 3 | 18 ± 3 | 9 ± 3 | **19 ± 5** |
| **Overall (50 Tasks)** | **50** | **28%** | **23%** | **46%** | **35%** | **35%** | **45%** | **68%** |

### Ablation Study
To isolate the distinct effects of parameter adaptation versus internal SDE parameterization, mechanistic ablations on Robomimic-can manipulation demonstrate the criticality of internal trust regions:

| Variant | Robomimic-can Success | Adjoint Loss Divergence | KL Budget Tracking Precision | Note |
|---|---|---|---|---|
| **TRQAM (Internal Adaptive $\lambda$)** | **83.1% ± 3.2%** | **Completely Stable (bounded loss)** | **Tight Tracking (tracks $\varepsilon_{\text{KL}}$ perfectly)** | Girsanov equivalence enforces true trust region |
| **QAM + External KL (Loss Penalty)** | 61.4% ± 5.6% | Numerically Stable | Severe Drift (realized KL exceeds target budget) | Dominant critic gradients override external penalty |
| **QAM (Fixed $\lambda=1$)** | 0.0% ± 0.0% | Catastrophic Divergence ($> 10^{20}$) | No KL constraint | Exponential error amplification causes complete collapse |

### Key Findings
- **Internalization is Mandatory for Budget Enforcement**: While external KL penalties mitigate catastrophic divergence, strong critic guidance causes the realized KL to drift significantly above the target budget, degrading task performance. Only internal SDE parameterization strictly bounds policy deviation.
- **Unlocking Pretrained Prior Transfer**: Comparing fine-tuning against training from scratch shows that QAM and QAM-E curves virtually overlap with scratch training (failing to retain prior knowledge). TRQAM leverages the pretrained base policy to achieve rapid early learning gains.
- **Dominance in Long-Horizon Combinatorial Tasks**: The performance margin is most pronounced on high-dimensional, long-horizon challenges such as AntMaze-Giant (41% vs 6%), HumanoidMaze-Large (36% vs 4%), and Cube-Triple (50% vs 11%), where compounding critic errors otherwise derail learning.

## Highlights & Insights
- **Theoretically Rigorous Girsanov Equivalence**: Proving that the control cost in memoryless SDEs exactly matches path-space KL divergence provides an unassailable mathematical foundation for interpreting $\lambda$ as a trust-region multiplier.
- **Zero-Overhead Algorithmic Elegance**: The path-space KL estimator directly recycles the forward velocity field discrepancies required by the adjoint matching loss, achieving adaptive trust-region control without extra forward passes or simulation overhead.
- **Resolving the Fixed-Temperature Fragility Dilemma**: Formalizing the exponential amplification bound of critic errors under exponential tilting clarifies why heuristics such as gradient clipping fail and demonstrates the necessity of adaptive trust regions.

## Limitations & Future Work
- **Static Per-Domain KL Budgets**: While a universal budget of $\varepsilon_{\text{KL}} = 0.5$ delivers strong performance across most tasks (63%), domains with expansive state spaces like Puzzle-4x4 benefit from larger budgets. Designing dynamic state-dependent schedules remains an open direction.
- **Action Chunking Boundary Dynamics**: Manipulation experiments utilize action chunks of length 5; formalizing the theoretical interplay between path-space continuous diffusion constraints and multi-step action execution boundaries warrants future exploration.

## Related Work & Insights
- **vs. Q-learning with Adjoint Matching (QAM)**: QAM established adjoint matching for flow policies but suffers from extreme numerical instability under fixed temperature; TRQAM generalizes QAM by internalizing an adaptive trust region, ensuring monotonic stability.
- **vs. DSRL (Diffusion Space RL)**: DSRL limits RL optimization to the frozen latent noise space, restricting policy expressive capacity; TRQAM updates the flow velocity field directly, achieving superior policy expressiveness and generalization.
- **vs. PPO / TRPO**: While TRPO and PPO established trust-region principles for on-policy RL in action spaces, TRQAM translates this foundational stability guarantee into continuous-time path-space diffusions for off-policy flow policies.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant Girsanov-theoretic integration of path-space trust regions directly into continuous stochastic optimal control.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 50 OGBench tasks, Robomimic manipulation suites, multiple seeds, and deep mechanistic ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression from theoretical pathology to mathematical remedy and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Offers a dependable and practical stability foundation for RL fine-tuning of modern flow matching and diffusion-based VLA robot foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Scalable Maximum Entropy Reinforcement Learning for Diffusion Policies via Adjoint Matching](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/scalable_maximum_entropy_reinforcement_learning_for_diffusion_policies_via_adjoi/)
- [\[ICLR 2026\] Q-Learning with Adjoint Matching](../../ICLR2026/reinforcement_learning/q-learning_with_adjoint_matching.md)
- [\[ICLR 2026\] TRAPO: Trust-Region Adaptive Policy Optimization](../../ICLR2026/reinforcement_learning/trust-region_adaptive_policy_optimization.md)
- [\[NeurIPS 2026\] LASER: Latent Space Adjoint Matching for Support-Constrained Entropy-Regularized Offline RL](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/laser_latent_space_adjoint_matching_for_support_constrained_entropy_re/)
- [\[NeurIPS 2026\] LAFP: Preserving Latent Action Structure in Latent Policy Learning via Flow Matching](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lafp_preserving_latent_action_structure_in_latent_policy_learning_via_flow_match/)

</div>

<!-- RELATED:END -->
