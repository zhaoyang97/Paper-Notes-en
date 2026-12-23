---
title: >-
  [Paper Note] Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Reward Sparsity] An analytically solvable target-pursuit model showing spatial sparsity drives exponential slowdowns while temporal sparsity only delays path refinement, and high state-feature variance induces an implicit polynomial-time curriculum.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Reward Sparsity
  - Policy Gradient Dynamics
  - Implicit Curriculum
date: 2026-12-19
content_hash: b996c73311736a70
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning/) for clean math rendering, diagrams, and cross-venue search.

# Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning

**Conference**: ICLR 2027  
**arXiv**: [2611.37882](https://arxiv.org/abs/2611.37882)  
**OpenReview**: [https://openreview.net/forum?id=KuFXfejndl](https://openreview.net/forum?id=KuFXfejndl)  
**Area**: Reinforcement Learning  
**Keywords**: reward sparsity, policy gradient dynamics, spatial vs. temporal sparsity, implicit curriculum, reinforcement learning theory  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning/](https://en.papernotes.org/ICLR2027/reinforcement_learning/spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning/)  

## TL;DR
This paper introduces and analytically solves a minimal continuous target-pursuit model that disentangles spatial and temporal reward sparsity, proving that spatial sparsity causes exponential slowdowns in initial error and spatial dimension whereas temporal sparsity merely adds an exponentially fast trajectory-refinement phase, and showing that high-variance state features induce an implicit curriculum that reduces learning time from exponential to polynomial.

## Background & Motivation
Reward sparsity is widely regarded as a primary reason reinforcement learning (RL) is harder than supervised learning, yet "sparse reward" conflates two distinct bottlenecks. Spatial reward sparsity refers to the specificity of rewarding actions—only a tiny fraction of a large action space yields high return, as in continuous control and robotics. Temporal reward sparsity refers to delayed feedback across extended action sequences, where an agent receives reward only at the end of an episode and faces a temporal credit assignment problem, as in board games. Although either form can occur without the other, their separate effects on policy learning dynamics remain poorly understood.

Prior theoretical analyses of sparse-reward RL rarely separate these two mechanisms, largely because designing a tractable model that retains both is difficult. Realistic closed-loop nonlinear RL systems resist exact analytical treatment, while overly simplified single-step bandits strip away temporal credit assignment altogether. Without a setting where both spatial precision and multi-step horizon can be varied independently, it has been unclear which form of sparsity actually governs the worst-case learning slowdown.

The authors bridge this gap by formulating an open-loop continuous target-pursuit task with linear Gaussian policies and a localized Gaussian terminal reward, then analyzing its deterministic episodic REINFORCE ordinary differential equations (ODEs) in the small-learning-rate limit. **Core idea: disentangle spatial and temporal reward sparsity within an analytically tractable pursuit model, demonstrating that spatial sparsity alone drives exponential slowdowns while both explicit exploration curricula and high-variance state features (via an implicit curriculum) restore polynomial-time convergence through variance matching.**

## Method

### Overall Architecture
The theoretical framework models an episodic open-loop target pursuit task in $D \ge 1$ spatial dimensions over a fixed horizon $T > 0$ divided into $M$ steps of duration $\Delta t = T/M$. At the start of each episode, the agent observes an $F$-dimensional state feature vector drawn from $\mathcal{N}(\bm{0}, \bm{\Sigma})$ that linearly determines the target endpoint. The agent then outputs a sequence of $M$ control velocities whose time integral defines its final position.

The episodic return combines a per-step quadratic velocity effort penalty (weighted by $\alpha > 0$) with a Gaussian target-proximity reward of precision $\kappa$ and scale $g > 0$. Large $\kappa$ enforces spatial sparsity by shrinking the rewarding region around the target to radius $\sim 1/\sqrt{\kappa}$, while increasing $M$ creates temporal sparsity because the target reward depends solely on the time-averaged action sequence rather than individual steps. Each step uses an independent linear Gaussian policy (no parameter sharing across time) trained with episodic REINFORCE. By taking the small-learning-rate, large-episode limit, the authors obtain closed-form parameter ODEs and systematically dissect four regimes: spatial sparsity, temporal sparsity, explicit exploration curricula, and feature-driven implicit curricula.

### Key Designs

**1. Spatial Sparsity and Hitting-Probability-Driven Exponential Slowdown**

To isolate spatial sparsity first, the authors analyze the feature-free pure-bias case ($F=0$). Averaging over exploration noise yields an effective precision matrix $\tilde{\bm{B}}^{-1} = \frac{1}{\kappa}\bm{I} + \sum_{t=0}^{M-1}\bm{B}_t^{-1}\Delta t$ and a hitting probability $p_{\text{hit}}(\bm{b})$ that modulates the reward gradient. The endpoint ODE splits cleanly into two regimes governed by the normalized bias error $E = (\bm{b}-\bm{b}^f)^T\tilde{\bm{B}}(\bm{b}-\bm{b}^f)$: when $E \lesssim 1$ (dense regime), the dynamics linearize and converge exponentially fast; when $E \gtrsim 1$ (sparse regime), the Gaussian tail exponentially suppresses the gradient.

For isotropic effective precision $\tilde{\bm{B}} = \tilde{\beta}\bm{I}$ and negligible effort cost $\alpha/T$, integrating the error ODE gives an exact convergence time in terms of the exponential integral $\text{Ei}$, whose large-error asymptotics read:

$$t_* \approx \frac{1}{\eta g \tilde{\beta}^2}\left(\frac{2\pi}{\tilde{\beta}}\right)^{D/2} \frac{e^{\frac{\tilde{\beta}}{2}\|\bm{b}^0 - \bm{b}^f\|_2^2}}{\|\bm{b}^0 - \bm{b}^f\|_2^2}$$

Under standard variance-preserving initialization so that the initial endpoint variance does not blow up with $M$, the typical squared initial error scales linearly with $D$ and is independent of $M$. Consequently, convergence time grows exponentially in spatial dimensionality $D$ and initial squared error, yet remains completely insensitive to the number of time steps $M$.

**2. Temporal Sparsity and Spiked-Spectrum Trajectory Refinement**

Even though adding time steps does not induce an exponential slowdown, temporal sparsity still leaves a distinct two-phase signature in the learning trajectory. Because the target reward depends only on the average endpoint $\bm{b}$, individual per-step biases $\bm{b}_t$ remain largely unconstrained until $\bm{b}$ enters the dense regime around the target, after which the effort penalty equalizes velocities across steps into a straight path.

Rotating into the eigenbasis of $\tilde{\bm{B}}$ decouples spatial coordinates, leaving each coordinate governed by an $M \times M$ linear system with matrix $\bm{A} = \frac{\alpha}{T}\bm{I} + g_i \frac{\Delta t}{T}\bm{1}\bm{1}^T$. This matrix has a spiked spectrum: a single outlier eigenvalue $\lambda_* = \frac{\alpha}{T} + g_i$ aligned with the all-ones vector (the average endpoint) and $M-1$ bulk eigenvalues $\lambda_{\text{bulk}} = \frac{\alpha}{T}$ governing within-episode velocity variance. Matching this spectral split, total trajectory error decomposes orthogonally into endpoint error plus action variance:

$$E_{\text{tot}} = \sum_{i=1}^{D}(b_i - b_i^f)^2 + \sum_{i=1}^{D}\sum_{t=0}^{M-1}\frac{\Delta t}{T}(b_{ti} - b_i)^2 = E_{\text{end}} + E_{\text{var}}$$

Thus the agent learns to reach the target first (at rate $\lambda_*$) and only later refines its path into a minimum-effort straight line (at rate $\lambda_{\text{bulk}}$). Crucially, this refinement phase still converges exponentially fast at a rate independent of $M$, confirming that temporal sparsity is comparatively benign here.

**3. Explicit Optimal Exploration Curriculum via Variance Matching**

Recognizing that the endpoint ODE performs gradient ascent on an effective return $G_{\text{eff}}(\bm{b}, \bm{B})$, the authors derive an explicit curriculum by maximizing $G_{\text{eff}}$ over the aggregate exploration covariance $\bm{B}^{-1} = \sum_{t=0}^{M-1}\bm{B}_t^{-1}\Delta t \succeq 0$. The closed-form optimum is a rank-one matrix aligned purely with the current bias error $\Delta\bm{b} = \bm{b} - \bm{b}^f$:

$$\bm{B}_*^{-1}(\Delta\bm{b}) = \begin{cases} \left(1 - \frac{1}{\kappa\|\Delta\bm{b}\|_2^2}\right)(\Delta\bm{b})(\Delta\bm{b})^T & \text{if } \kappa\|\Delta\bm{b}\|_2^2 > 1 \\ \bm{0} & \text{if } \kappa\|\Delta\bm{b}\|_2^2 \le 1 \end{cases}$$

Whenever the agent is outside the target radius ($\kappa\|\Delta\bm{b}\|_2^2 > 1$), this policy enforces the variance-matching condition $(\Delta\bm{b})^T\tilde{\bm{B}}(\Delta\bm{b}) = 1$, keeping the hitting probability high without wasting variance in orthogonal directions; once inside, exploration shuts off. Replacing fixed exploration with this curriculum turns the exponential convergence time into a cubic polynomial in initial error, $t_* \propto \kappa^{3/2}\|\Delta\bm{b}^0\|_2^3$.

**4. Feature-Variability-Induced Implicit Curriculum**

Introducing $F \ge 1$ state features $\bm{z} \sim \mathcal{N}(\bm{0}, \bm{\Sigma})$ and learned weight matrices $\bm{W}_t$ adds $D \cdot F$ parameters and episode-to-episode variability, yet counterintuitively accelerates learning. In the coupled bias-weight ODEs, the effective covariance becomes $\bm{V} = \tilde{\bm{B}}^{-1} + (\bm{W}-\bm{W}^f)\bm{\Sigma}(\bm{W}-\bm{W}^f)^T$, meaning weight mismatch directly inflates the effective target size.

Under isotropic features $\bm{\Sigma} = s\bm{I}$ with large variance $s$ (so weights evolve faster than biases), the evolution of $\bm{V}$ obeys an algebraic Riccati equation with two fixed points. Whenever the bias error is large ($\tilde{\beta}\|\Delta\bm{b}\|_2^2 > 1$), the true-weight fixed point ($\bm{W}=\bm{W}^f$) becomes unstable, and the system is drawn to a stable nontrivial fixed point:

$$\bm{V}^{-1} = \tilde{\beta}\bm{I} + \left[\frac{1}{\|\Delta\bm{b}\|_2^2} - \tilde{\beta}\right]\frac{(\Delta\bm{b})(\Delta\bm{b})^T}{\|\Delta\bm{b}\|_2^2}$$

This fixed point satisfies the exact same variance-matching condition $(\Delta\bm{b})^T\bm{V}^{-1}(\Delta\bm{b}) = 1$ as the explicit optimal curriculum. Through winner-take-all eigenbasis dynamics, weights transiently grow away from $\bm{W}^f$ along the bias-error direction while shrinking orthogonally, driving polynomial-time bias convergence before eventually relaxing back toward $\bm{W}^f$.

### Loss & Training
No auxiliary loss or explicit regularization is used; all results follow from standard episodic REINFORCE policy gradient ascent on the task return:

$$G(\bm{u}_{0:T}, \bm{z}) = \sum_{t=0}^{M-1} -\frac{\alpha}{2}\|\bm{u}_t\|_2^2 \Delta t + g\left(\frac{\kappa}{2\pi}\right)^{D/2} e^{-\frac{\kappa}{2}\|\bm{x}_T - \bm{f}_T(\bm{z})\|_2^2}$$

In the deterministic small-learning-rate ODE limit, value-function baselines (as in actor-critic methods) leave average updates unchanged and are omitted. To keep initial endpoint variance invariant to horizon discretization $M$, per-step biases are initialized as $b_{ti}^0 \sim \mathcal{N}(0, \xi^2 (T/\Delta t))$. Analytical tractability for the implicit curriculum relies on isotropic state covariance $\bm{\Sigma} = s\bm{I}$, timescale separation (large $s$), and small effort cost $\alpha/T$, all verified numerically against full ODE simulations.

## Key Experimental Results

### Main Results
As a theory-first paper supported by numerical ODE and Monte Carlo simulations, the primary results establish quantitative convergence-time scaling laws across sparsity regimes and curriculum mechanisms (Figs. 1–4, Eqs. 8–29):

| Setting / Regime | Governing Quantity | Convergence Time / Rate Scaling | Dependence on Spatial Dim $D$ | Dependence on Steps $M$ |
|---|---|---|---|---|
| Dense reward ($E \lesssim 1$) | Initial error $d_0$ | Logarithmic in $d_0$ (exponentially fast) | Set by linear spectrum | Independent |
| Spatial sparsity, no curriculum ($E \gtrsim 1$) | Effective precision $\tilde{\beta}$, $d_0$ | Exponential $t_* \propto e^{\frac{1}{2}\tilde{\beta} D d_0^2} / d_0^2$ | Exponential $\propto (\frac{2\pi}{\tilde{\beta}}e^{\tilde{\beta}d_0^2})^{D/2}/D$ | Independent (Fig. 1d, $N=500$ seeds) |
| Temporal sparsity refinement ($M=10, D=2$) | Spectral gap $\lambda_* - \lambda_{\text{bulk}} = g_i$ | Exponential at $\lambda_* = \frac{\alpha}{T}+g_i$ (endpoint) then $\lambda_{\text{bulk}} = \frac{\alpha}{T}$ (path) | Decoupled across coordinates | Rate independent of $M$ |
| Explicit optimal curriculum ($\bm{B}_*^{-1}$) | Error-aligned rank-one exploration | Cubic polynomial $t_* \propto \kappa^{3/2}\|\Delta\bm{b}^0\|_2^3$ | Retains $(2\pi/\kappa)^{D/2}$ prefactor; orders-of-magnitude faster | Independent |
| Feature-driven implicit curriculum ($F \ge 1$, large $s$) | Transient inflation of $\bm{V}$ | Polynomial (matches explicit curriculum in $s \to \infty$ limit) | Eliminates exponential distance term | Independent |

### Ablation Study
The table below summarizes the controlled mechanism comparisons and simulation ablations reported across Sections 3–6:

| Config | Observed Behavior | Note |
|---|---|---|
| Pure bias, fixed isotropic exploration (baseline) | $t_*$ departs from logarithmic scaling at $d_0=1$ and grows exponentially | Hitting probability $p_{\text{hit}}$ vanishes exponentially far from target (Fig. 1a–b) |
| Increasing time steps $M$ ($D=1, 2$, $N=500$ seeds) | Flat convergence time with minimal standard error | Variance-preserving initialization prevents $M$-dependent slowdown (Fig. 1d) |
| Decomposing $E_{\text{tot}} = E_{\text{end}} + E_{\text{var}}$ | $E_{\text{end}}$ drops sharply before $E_{\text{var}}$ decays | Agent learns to hit the target before straightening its trajectory (Fig. 2a–e) |
| Optimal exploration matrix $\bm{B}_*^{-1}$ | Holds $(\Delta\bm{b})^T\tilde{\bm{B}}(\Delta\bm{b}) = 1$ until $E \le 1$ | Cuts convergence time by orders of magnitude for any fixed $D$ (Fig. 3a–d) |
| Adding high-variance state features ($F \ge 1$) | Weight error transiently increases then decays while driving bias down | Extra $D \cdot F$ parameters make learning easier via implicit curriculum (Fig. 4a–c) |

### Key Findings
- Spatial sparsity is the decisive driver of slow policy learning in this setting: once initial endpoint error exceeds the effective target width, convergence time blows up exponentially with squared distance and spatial dimensionality $D$, whereas increasing the number of time steps $M$ leaves the hitting-time scaling unchanged.
- Temporal sparsity separates learning into two exponentially fast phases—reaching the target first, then straightening the trajectory to minimize effort—whose separation is governed by the eigenvalue gap between $\lambda_* = \alpha/T + g_i$ and $\lambda_{\text{bulk}} = \alpha/T$.
- Optimal explicit exploration is anisotropic and low-rank: rather than inflating isotropic noise, the optimal covariance injects variance strictly along the current bias-error vector to maintain $(\Delta\bm{b})^T\tilde{\bm{B}}(\Delta\bm{b}) = 1$, then turns off inside the dense regime.
- Remarkably, pure gradient ascent with a linear policy exhibits an implicit curriculum when state-feature variance is high, as weights transiently move away from their true optimum to supply directional exploration before converging back once the bias is near the target.

## Highlights & Insights
- **Clean analytical disentanglement of two sparsity types**: Combining open-loop velocity integration with a localized Gaussian terminal reward yields exact ODEs where spatial precision ($\kappa$, $D$) and temporal horizon ($M$, $\alpha/T$) can be independently probed, sharpening intuition far beyond loose worst-case bounds.
- **Exact equivalence between explicit and implicit curricula**: Both the optimal exploration covariance (Sec. 5) and the stable nontrivial fixed point of the feature-weight Riccati dynamics (Sec. 6) satisfy the identical variance-matching condition $(\Delta\bm{b})^T\bm{V}^{-1}(\Delta\bm{b})=1$. This provides a crisp dynamical explanation for why state diversity and domain randomization often accelerate sparse-reward RL.
- **Actionable intuition for exploration design**: The rank-one structure of $\bm{B}_*^{-1}$ suggests that directional, error-aligned exploration coupled with decay near the goal is far more effective against spatial sparsity than uniform isotropic noise schedules.

## Limitations & Future Work
- **Open-loop dynamics and no cross-time parameter sharing**: Actions do not influence future target states, and each time step has separate parameters. In realistic closed-loop MDPs, early actions alter state visitation distributions and create coupled gradients where temporal credit assignment can become far more severe.
- **Linear policies and zero-variance ODE limit**: Restricting policies to linear functions and working in the infinite-batch ODE limit removes finite-sample gradient variance (rendering value baselines inactive) and excludes deep-network regimes such as rich vs. lazy feature learning.
- **No empirical deep RL benchmark validation**: All numerical checks are simulations of the minimal pursuit model rather than standard continuous-control benchmarks (e.g., MuJoCo or robotic manipulation), leaving open how strongly the implicit curriculum effect survives in nonlinear closed-loop settings.
- **Promising extensions**: Extending the model to linear recurrent policies (introducing shared temporal parameters) or simple closed-loop linear-quadratic-like dynamics is a natural next step highlighted by the authors.

## Related Work & Insights
- **vs Hindsight Experience Replay & Explicit Curricula (Andrychowicz et al., 2017; Bengio et al., 2009)**: Those methods overcome sparse rewards via goal relabeling or engineered difficulty schedules; this work shows that even without an external curriculum, high-variance state features induce an analogous variance-matching curriculum purely from policy gradient dynamics.
- **vs Prior Sparse-Reward Theory (Saglietti et al., 2022; Lee et al., 2024; Patel et al., 2025)**: Earlier theoretical studies typically treat reward sparsity monolithically; this paper isolates spatial vs. temporal sparsity within a single solvable model and proves their qualitatively different scaling laws.
- **vs Inductive Biases in Supervised Learning (Smith et al., 2020; Bietti & Mairal, 2019)**: While implicit biases in supervised learning are usually attributed to SGD noise or overparameterized architectures, this paper demonstrates an implicit curriculum arising solely from deterministic gradient ascent on a non-quadratic sparse return with a linear model.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First analytically solvable model to cleanly separate spatial and temporal reward sparsity while uncovering a Riccati-driven implicit curriculum from state-feature variance.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Thoroughly verified against simulations of the minimal model, though lacking empirical validation on closed-loop nonlinear RL benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition with well-paced intuition in the main text and complete, rigorous derivations in the appendices.
- Value: ⭐⭐⭐⭐☆ Provides sharp quantitative intuition for sparse-reward RL, exploration curricula, and domain randomization, forming a strong theoretical stepping stone toward closed-loop and recurrent policy dynamics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)
- [\[NeurIPS 2026\] Predictive but Not Plannable: RC-aux for Latent World Models](../../NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models.md)
- [\[ICLR 2027\] Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning](using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)

</div>

<!-- RELATED:END -->
