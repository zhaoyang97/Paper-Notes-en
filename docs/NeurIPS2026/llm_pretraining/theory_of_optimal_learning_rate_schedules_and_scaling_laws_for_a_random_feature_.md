---
title: >-
  [Paper Note] Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model
description: >-
  [NeurIPS 2026][Pretraining][learning rate schedule] Closed-form optimal learning rate schedules derived via optimal control theory for powerlaw random feature models uncover easy vs hard phase transitions and scaling laws.
tags:
  - NeurIPS 2026
  - Pretraining
  - learning rate schedule
  - scaling laws
  - optimal control
date: 2026-10-30
content_hash: 260204774optimal
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/) for clean math rendering, diagrams, and cross-venue search.

# Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model

**Conference**: NeurIPS 2026  
**arXiv**: [2602.04774](https://arxiv.org/abs/2602.04774)  
**Area**: Pretraining  
**Keywords**: learning rate schedule, scaling laws, random feature model, optimal control theory, bias-variance tradeoff  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/)  

## TL;DR
Using optimal control theory on a powerlaw random feature model trained with SGD, this paper analytically derives closed-form global optimal learning rate schedules, revealing an "easy phase" (polynomial decay) and a "hard phase" (warmup-stable-decay like annealing), and explaining empirical learning rate transfer disparities between ResNets and Transformers.

## Background & Motivation
In deep learning pretraining and large-scale model optimization, selecting a learning rate (LR) schedule—such as cosine annealing, linear decay, or warmup-stable-decay (WSD)—predominantly relies on trial-and-error heuristics. While recent advancements such as maximal update parameterization ($\mu\text{P}$) enable zero-shot hyperparameter transfer across model widths, optimal learning rates consistently fail to transfer across training horizons $T$. As the token budget or iteration horizon changes, practitioners are forced to retune the learning rate and its decay trajectory without principled guidance.

The fundamental tension stems from the temporal dynamics of the bias-variance tradeoff under stochastic gradient descent (SGD). Minimizing terminal generalization error requires aggressive early updates to fit high-index spectral modes (bias suppression) while simultaneously suppressing gradient noise fluctuations toward the end of training (variance suppression). Early learning rate annealing halts bias reduction prematurely, whereas late annealing leaves residual noise variance unmitigated. Prior analytical explorations largely focus on tuning predefined parametric schedule families (e.g., heuristics or power laws), lacking a variational first-principles derivation of unconstrained global optimality.

This paper tackles the challenge by framing learning rate scheduling as a continuous-time functional variational problem on a solvable powerlaw random feature model with spectral decay exponents $b$ and $a$. By applying optimal control theory and Noether's conservation laws, the authors analytically deduce the exact extremal trajectories that minimize final excess test risk. **Core idea: Optimal learning rate scheduling exhibits an underlying phase transition governed by the ratio of feature capacity to task difficulty—yielding a polynomial decay schedule in the "easy phase" ($a > b$) that balances bias and variance concurrently, and a plateau-then-rapid-anneal (WSD-like) schedule in the "hard phase" ($a < b$) driven by stability saturation, strictly improving generalization error scaling exponents over constant and power-law schedules.**

## Method

### Overall Architecture
The framework models a linear student learning a teacher task over zero-mean Gaussian random features with covariance eigenvalues decaying as $\lambda_k \sim k^{-b}$ and teacher target weights scaling as $(w^*_k)^2 \lambda_k \sim k^{-a}$. In the diagonal eigenbasis, the expected parameter mode errors $c_{t,k} = \mathbb{E}[(w_{t,k} - w^*_k)^2]$ obey exact linear recurrences under SGD. In the asymptotic large-horizon regime ($T \gg 1$), the terminal excess risk is decoupled into an integrated learning rate $\chi(0) = \int_0^T \eta(s)ds$ bias term and an action-like trajectory variance integral. Optimal control theory via variational calculus is then deployed to determine the optimal schedule $\eta_T^*(t)$, batch size schedule $m_T^*(t)$, and momentum schedule $\beta_T^*(t)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Powerlaw Data & Task Spectra<br/>Eigenvalues λ_k ~ k^(-b), Teacher weights (w_k*)^2 λ_k ~ k^(-a)"] --> B["Mode Error Dynamical System<br/>Decouple Bias fa(2χ0) and Variance ∫ ℒ(χ', χ) dt"]
    B --> C["Optimal Control Variational Formulation<br/>Solve Euler-Lagrange via Noether Conservation Law"]
    C -->|a > b: Asymptotically Unconstrained| D["Easy Phase Optimal Schedule<br/>Polynomial decay η*(t) ~ T^(b/a-1)(1-t/T)^(2b-1)"]
    C -->|a < b: Stability Bound Active| E["Hard Phase Optimal Schedule<br/>Plateau at η_max + Rapid tail annealing (WSD)"]
    D --> F["Scaling Exponent Improvement<br/>Strictly outperforms Constant LR and Power-law Baselines"]
    E --> F
    F --> G["Joint Multi-Hyperparameter Schedules<br/>Batch Ramp (reduces wall-clock time) and Optimal Momentum"]
```

### Key Designs

**1. Mode-Decoupled Recurrence and Continuous Variational Functional**

To resolve stochastic gradient dynamics in an infinite-dimensional feature space, the update equations for parameter errors $\bm{\Delta}_t = \bm{w}^* - \bm{w}_t$ are evaluated under Gaussian fourth-moment contractions. The mode error variances $c_{t,k}$ satisfy the discrete closed recurrence:
$$c_{t+1,k} = \left(1-2\eta_t\lambda_k + \eta_t^2\frac{m_t+1}{m_t}\lambda_k^2\right)c_{t,k} + \frac{\eta_t^2}{m_t}\lambda_k (L_t - \sigma^2) + \frac{\sigma^2\eta_t^2}{m_t}\lambda_k$$
In the large-horizon ($T \gg 1$) small-eigenvalue limit ($\eta_t \lambda_k \ll 1$), subleading terms drop out, yielding a continuous-time terminal excess risk functional governed by the backward integrated learning rate $\chi(t) = \int_t^T \eta(s)ds$ with boundary condition $\chi(T) = 0$:
$$L_T - \sigma^2 \approx \chi(0)^{-\frac{a-1}{b}} + \frac{\sigma^2}{m}\int_0^T dt\ \dot{\chi}(t)^2 \chi(t)^{-2+\frac{1}{b}}$$
where the first term represents bias suppression determined solely by cumulative learning rate $\chi(0)$, and the second term accumulates gradient variance along the trajectory.

**2. Noether Conservation Laws and Easy vs. Hard Phase Transition**

Because the variational Lagrangian $\mathcal{L}(\dot{\chi}, \chi) = \dot{\chi}^2 A(\chi)$ does not explicitly depend on time $t$, Noether's theorem for time-translation invariance yields a first integral of motion: $\dot{\chi}\partial_{\dot{\chi}}\mathcal{L} - \mathcal{L} = \dot{\chi}^2 A(\chi) = c$. Integrating the resulting differential equation $\dot{\chi}(t) = -\sqrt{c/A(\chi(t))}$ uncovers two distinct physical regimes:
- **Easy Phase ($a > b$)**: The target function decays faster than the feature spectrum, making learning easier. The stability constraint remains asymptotically inactive. The optimal schedule exhibits pure polynomial decay: $\eta_T^*(t) \sim T^{b/a-1}(1 - t/T)^{2b-1}$. Here, bias and variance decrease simultaneously, saturating the minimax-optimal rate $T^{-(a-1)/a}$.
- **Hard Phase ($a < b$)**: The target function contains significant high-frequency components, causing slow bias reduction. Unconstrained optimization demands an initial learning rate scaling as $T^{b/a-1} \to \infty$, which violates the leading-mode numerical stability condition $\eta(t) \le \eta_{\max} = \Theta(1/\lambda_1)$. The optimal policy saturates $\eta_{\max}$ for the majority of training $t < t_s$, followed by rapid tail annealing:
$$\eta_T^*(t) = \begin{cases} \eta_{\max}, & t < t_s \\ \eta_{\max}\left(\frac{1-t/T}{1-t_s/T}\right)^{2b-1}, & t > t_s \end{cases}$$
The annealing time window shrinks sublinearly as $1 - t_s/T \sim T^{-\frac{b-a}{2b-1}}$, providing a theoretical derivation and first-principles justification for the Warmup-Stable-Decay (WSD) schedule.

**3. Batch Ramp and Momentum Joint Optimal Control**

Extending the framework to joint hyperparameter scheduling reveals additional scaling degrees of freedom. Under a fixed total token/sample budget $B_{\text{tot}} = \int_0^T m(t)dt$, optimizing over both $\eta(t)$ and batch size $m(t)$ yields a degenerate manifold of optima. Breaking this degeneracy by minimizing total wall-clock iterations $T$ mandates fixing $\eta(t) = \eta_{\max}$ while monotonically ramping the batch size:
$$m_T^*(t) = \frac{B_{\text{tot}}}{2bT}\left(1 - \frac{t}{T}\right)^{\frac{1}{2b}-1}$$
In the easy phase, this batch ramp accelerates wall-clock scaling from $T^{-(a-1)/a}$ to $T^{-(a-1)/b}$ without degrading sample efficiency. Furthermore, analyzing momentum SGD by tracking three coupled correlation variables ($C_{k,t}, V_{k,t}, R_{k,t}$) proves that dynamically scheduling the momentum parameter $\beta(t)$ alongside $\eta(t)$ strictly improves the scaling exponent in the hard phase beyond the fundamental barrier of standard SGD.

### Loss & Training
The terminal objective is the expected mean squared error (MSE). Discrete numerical optimization is formulated via direct single-shooting in CasADi using IPOPT with an L-BFGS Hessian approximation and MUMPS linear solver, directly verifying the analytical asymptotic solutions against exact finite-horizon dynamics.

## Key Experimental Results

### Main Results
The table compares theoretical and empirical scaling exponents $\zeta_T$ in excess test loss ($L_T - \sigma^2 \sim T^{-\zeta_T}$) across different schedule families for easy and hard phases.

| Schedule Type | Easy Phase Theory $\zeta_T$ ($a>b$) | Easy Empirical ($a=3.5, b=2$) | Hard Phase Theory $\zeta_T$ ($b>a$) | Hard Empirical ($a=3.5, b=5$) | Optimality Note |
|---|---|---|---|---|---|
| Optimal Constant LR | $\frac{a-1}{a+b-1}$ | 0.556 | $\frac{a-1}{a+b-1}$ | 0.333 | Suboptimal due to late-stage noise |
| Optimal Power-law LR | $\frac{a-1}{a+b-1}$ | 0.556 | $\frac{a-1}{a+b-1}$ | 0.333 | Asymptotically matches constant LR |
| Optimal LR Schedule (Ours) | $\frac{a-1}{a}$ | **0.714** | $\frac{a-1}{b}$ | **0.500** | Saturates minimax rate in easy phase |
| Joint LR + Batch Ramp (Ours) | $\frac{a-1}{b}$ (wall-clock) | **1.250** (wall-clock) | $\frac{a-1}{b}$ | **0.500** | Preserves sample budget while speeding wall-clock |

### Ablation Study
The table contrasts the impact of decay profile order $\delta$, annealing duration, and batch schedules.

| Configuration / Variant | Scaling Exponent $\zeta_T$ | Characteristic Behavior | Note |
|---|---|---|---|
| Optimal Decay Order ($\delta = 2b-1$) | $\min\left(\frac{a-1}{a}, \frac{a-1}{b}\right)$ | Edge variance term is asymptotically subleading | Theoretical optimum |
| Under-annealed Order ($\delta < b-1$) | $\frac{\delta+\xi}{\delta+1}$ | Divergence in edge variance degrades final convergence | Suboptimal schedule exponent |
| Constant Batch Baseline ($m=5, B_{\text{tot}}=10^5$) | Sample rate $\zeta_B = 0.714$ | Requires $T = 20,000$ sequential gradient steps | Standard training protocol |
| Batch Ramp Schedule ($\eta = \eta_{\max}$) | Sample rate $\zeta_B = 0.714$ | Reaches target loss in only $T \approx 600$ steps | **33× reduction in wall-clock steps** |
| Joint Momentum Optimization ($\text{SGD}+\text{Momentum}$) | $\zeta_T > \frac{a-1}{b}$ (hard phase) | Momentum $\beta(t)$ exhibits early dip and terminal rise | Outperforms SGD bound in hard tasks |

### Key Findings
- **Deficiency of Pure Power-law Schedules**: Optimizing any power-law schedule $\eta(t) \sim T^{-\nu}t^{-\delta}$ over all parameters asymptotically yields the exact same scaling exponent as optimal constant LR ($\frac{a-1}{a+b-1}$), proving that standard power-law decay cannot match variational optimal control.
- **Empirical Validation in Deep Architectures**:
    - **Hard-Phase Validation (ResNet on CIFAR-5M)**: In convolutional residual networks trained with SGD, polynomial/WSD annealing keeps the optimal base learning rate constant across varying horizons $T$, exactly matching hard-phase theoretical predictions.
    - **Easy-Phase Validation (GPT-2 on C4)**: In autoregressive language models trained with Adam, the optimal base learning rate shifts downward as horizon $T$ increases even under annealing, confirming easy-phase theoretical behavior where $T^{b/a-1}$ dictates horizon-dependent transfer.

## Highlights & Insights
- **First-Principles Variational Derivation**: Replaces empirical schedule tweaking with an analytical optimal control formulation, discovering exact closed-form schedules via Noether conservation.
- **Demystifying Warmup-Stable-Decay (WSD)**: Rather than relying on speculative "river valley" geometry arguments, WSD emerges as the mathematically optimal protocol for hard learning problems to maximize bias suppression before rapidly extinguishing variance.
- **Actionable Guidance for Scaling & Horizon Transfer**: Clarifies why hyperparameter transfer across token horizons succeeds in some setups (hard phase, constant base LR) but fails in others (easy phase, powerlaw shifting base LR), while validating batch ramps as wall-clock accelerators.

## Limitations & Future Work
- **Restriction to Kernel/Lazy Regimes**: The mathematical derivations assume linear or random feature dynamics, omitting deep non-linear feature learning representations.
- **Optimizer Scope**: Analysis centers on SGD and momentum SGD, leaving modern preconditioned and adaptive algorithms (AdamW, Muon, SOAP) for future theoretical modeling.
- **Practical Measurement of Spectral Exponents**: Determining the effective empirical exponents $(a,b)$ early in training for arbitrary complex datasets remains an open engineering challenge.

## Related Work & Insights
- **vs Li et al. (2025) (Functional Scaling Laws for LR Schedules)**: Explored similar powerlaw random feature setups but restricted analysis to parameter tuning over heuristic functional forms; the present work solves the unconstrained variational Euler-Lagrange equations directly.
- **vs Pillaud-Vivien et al. (2018) (Statistical Optimality in Hard Learning Problems)**: Demonstrated that SGD is suboptimal on hard problems without multiple passes; this work proves that time-dependent optimal LR and momentum scheduling directly elevate hard-phase single-pass scaling exponents.
- **vs Smith et al. (2017) (Don't Decay the Learning Rate, Increase the Batch Size)**: Proposed empirical batch increases; this work rigorously derives the batch ramp schedule through constrained optimal control to minimize wall-clock execution time.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First rigorous closed-form optimal control derivation of SGD learning rate schedules identifying easy and hard phase boundaries.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Excellent validation across discrete numerical optimization, toy theoretical models, and real ResNet/GPT-2 scaling runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Extremely clean mathematical exposition with intuitive physical interpretations.
- Value: ⭐⭐⭐⭐⭐ Provides foundational theoretical principles for learning rate scheduling, token-budget scaling, and batch-size ramping.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Optimal Scaling Laws in Learning Hierarchical Multi-Index Models](optimal_scaling_laws_in_learning_hierarchical_multi-index_models.md)
- [\[NeurIPS 2026\] Holistic Scaling Laws for Optimal Mixture-of-Experts Architecture Optimization](https://en.papernotes.org/NeurIPS2026/llm_pretraining/holistic_scaling_laws_for_optimal_mixture_of_experts_architecture_optimization/)
- [\[NeurIPS 2026\] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)
- [\[NeurIPS 2026\] On the Nonlinearity of Learning Rate Scaling for LLM Training](https://en.papernotes.org/NeurIPS2026/llm_pretraining/on_the_nonlinearity_of_learning_rate_scaling_for_llm_training/)
- [\[NeurIPS 2026\] Bridging Compute- and Data-Optimal Pretraining](https://en.papernotes.org/NeurIPS2026/llm_pretraining/bridging_compute_and_data_optimal_pretraining/)

</div>

<!-- RELATED:END -->
