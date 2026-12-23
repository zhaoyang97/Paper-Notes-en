---
title: >-
  [Paper Note] Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction
description: >-
  [NeurIPS 2024 / 2026][Reinforcement Learning][Safe Reinforcement Learning] Addressing the vulnerability of traditional safe RL methods that only enforce constraints in expectation and fail under long-tail violations, this paper proposes Absolute State-wise Constrained Policy Optimization (ASCPO)—the first model-free policy search algorithm that guarantees high-probability state-wise safety constraint satisfaction without assuming known system dynamics…
tags:
  - "NeurIPS 2024 / 2026"
  - "Reinforcement Learning"
  - "Safe Reinforcement Learning"
  - "State-wise Constraints"
  - "High-Probability Constraint Satisfaction"
  - "Trust Region Policy Optimization"
  - "Maximum Markov Decision Process"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_/) for clean math rendering, diagrams, and cross-venue search.

# Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction

**Conference**: NeurIPS 2024 / 2026  
**arXiv**: [2410.01212](https://arxiv.org/abs/2410.01212)  
**Code**: [https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization](https://github.com/intelligent-control-lab/Absolute-State-wise-Constrained-Policy-Optimization)  
**Area**: Reinforcement Learning  
**Keywords**: Safe Reinforcement Learning, State-wise Constraints, High-Probability Constraint Satisfaction, Trust Region Policy Optimization, Maximum Markov Decision Process  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_/)  

## TL;DR
Addressing the vulnerability of traditional safe RL methods that only enforce constraints in expectation and fail under long-tail violations, this paper proposes Absolute State-wise Constrained Policy Optimization (ASCPO)—the first model-free policy search algorithm that guarantees high-probability state-wise safety constraint satisfaction without assuming known system dynamics, achieved via rigorous non-discounted upper bounds on both the expectation and variance of maximum state-wise costs.

## Background & Motivation
In safety-critical physical systems such as autonomous driving, drone navigation, and robotic arm manipulation, reinforcement learning agents must adhere to strict state-wise safety constraints at every single time step. Traditional safe RL algorithms predominantly rely on the Constrained Markov Decision Process (CMDP) framework, which constrains only the cumulative discounted cost over an entire episode. Under CMDP, an agent can commit catastrophic constraint violations at individual steps as long as the cost is compensated or diluted by subsequent safe steps. While recent state-wise constrained MDP (SCMDP) formulations attempt to bound the maximum state-wise cost (such as SCPO), they still enforce constraints merely in expectation.

Enforcing state-wise constraints only in expectation has a severe limitation in stochastic environments. Environmental disturbances and stochastic transitions render the trajectory-wide maximum state-wise cost a continuous random variable with an unknown distribution. When constraint violations follow a heavy-tailed distribution or possess high variance, an agent with near-zero expected cost can still suffer dangerous violations with non-trivial probability. Conversely, existing safe exploration methods that guarantee high-probability or absolute safety heavily rely on restrictive physical assumptions, such as analytical control-affine dynamics, known Control Barrier/Lyapunov Functions, or known Lipschitz bounds—assumptions that rarely hold in complex, non-linear contact dynamics.

This paper tackles this fundamental tension by recognizing that while 100% deterministic safety without dynamics knowledge is intractable in a model-free setting, one can derive high-confidence statistical bounds using concentration inequalities and variance bounds without imposing dynamics priors. **Core idea: decompose the variance of maximum state-wise cost into MeanVariance across trajectories and VarianceMean across initial states, derive tight non-discounted algebraic surrogate upper bounds for policy updates, and solve a trust region optimization problem that guarantees high-probability state-wise constraint satisfaction.**

## Method

### Overall Architecture
ASCPO formulates state-wise safe policy optimization by transforming instantaneous constraints into the maximum state-wise cost over a trajectory via the Maximum Markov Decision Process (MMDP) framework. It then converts the intractable high-probability constraint into an expectation-plus-variance bound using Selberg's inequality. The total variance is decomposed into two distinct components: MeanVariance (expected variance across initial states) and VarianceMean (variance of expected values across initial states). Non-discounted surrogate upper bounds are derived for both terms under policy shifts. Finally, ASCPO solves a trust region convex quadratic programming problem with a backtracking line search and an infeasibility recovery mechanism, complemented by a monotonic descent loss for fitting step-like cost value functions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Rollout & Trajectory Sampling<br/>Augmented state (s, M) sequence"] --> B["MMDP Transformation of Maximum Cost<br/>Instantaneous increments Di and running max"]
    B --> C["High-Probability Variance Decomposition<br/>Decompose total variance into MV and VM"]
    C --> D["Surrogate Objective & Constraint Bounds<br/>Expectation upper bound + non-discounted MV/VM bounds"]
    D --> E["Trust Region Dual Optimization<br/>KL constraint + convex QP + line search + recovery"]
    E --> F["Monotonic Descent Critic Fitting<br/>Step value target fitting with L_tau penalty"]
    F --> A
```

### Key Designs

**1. High-Probability Constraint Formulation via MMDP and Selberg's Inequality**
Directly constraining $C_i(s_t, a_t, s_{t+1}) \le w_i$ at every step $t$ causes the number of constraints to explode cubically with the episode horizon $H$. ASCPO avoids this by introducing the running maximum cost $M_{it} = \max_{k < t} C_i(s_k, a_k, s_{k+1})$, defining the augmented state $\hat{s} = (s, \mathbf{M})$ and non-negative cost increments $D_i(\hat{s}_t, a_t, \hat{s}_{t+1}) = \max\{C_i(s_t, a_t, s_{t+1}) - M_{it}, 0\}$. This reduces the peak cost along an entire trajectory to a non-discounted summation $\mathcal{D}_{i\pi}(\hat{s}_0) = \sum_{t=0}^H D_i(\hat{s}_t, a_t, \hat{s}_{t+1})$. Because $\mathcal{D}_{i\pi}$ follows an unknown continuous distribution, ASCPO applies Selberg's inequality to prove that for any probability factor $k \ge 0$, the probability upper bound $\mathcal{B}_{[D_i]k}(\pi) \doteq \mathcal{E}_{[D_i]}(\pi) + k \mathcal{V}_{[D_i]}(\pi) \le w_i$ holds with confidence $p_k^\psi = 1 - \frac{1}{k^2 \psi + 1}$, where $\mathcal{E}$ and $\mathcal{V}$ denote the expectation and variance of the maximum cost, respectively.

**2. Variance Decomposition into MeanVariance and VarianceMean with Algebraic Upper Bounds**
To constrain the variance $\mathcal{V}_{[D_i]}(\pi')$ of an updated policy during policy search, ASCPO treats the trajectory return distribution as a mixture of distributions conditioned on initial states $\hat{s}_0 \sim \mu$, decomposing total variance into two terms:
$$
\mathcal{V}(\pi) = \underbrace{\mathbb{E}_{\hat{s}_0 \sim \mu}\left[\mathbb{V}ar_{\hat{\tau} \sim \pi}\left[\mathcal{R}_\pi^H(\hat{s}_0)\right]\right]}_{\text{MeanVariance (MV)}} + \underbrace{\mathbb{V}ar_{\hat{s}_0 \sim \mu}\left[V_\pi^H(\hat{s}_0)\right]}_{\text{VarianceMean (VM)}}
$$
where MV represents the expected intra-trajectory variance given fixed start states, and VM captures the inter-state variance of expected returns across different initial states. Leveraging Markov chain variance transition matrix theory for finite-horizon MDPs and divergence analysis between policies, ASCPO establishes tight bounds for both terms. By taking the limit as discount factor $\gamma \to 1^-$, the bounds extend to the non-discounted finite-horizon setting, yielding surrogate upper bounds $\overline{MV}_{[D_i]\pi, \pi_j}$ and $\overline{VM}_{[D_i]\pi, \pi_j}$ computable purely from sample advantage functions $A_{[D_i]\pi_j}^H$, value variance vectors $\bm{\Omega}_{[D_i]\pi_j}^h$, and importance sampling ratios $\xi_j = \frac{\pi(a|\hat{s})}{\pi_j(a|\hat{s})}$.

**3. Trust Region Dual Optimization and Infeasible Recovery Mechanism**
Directly optimizing theoretical surrogate bounds leads to overly conservative, vanishingly small policy steps due to worst-case KL penalty multipliers. ASCPO instead enforces a trust region constraint on the expected policy divergence $\mathbb{E}_{\hat{s}\sim\bar{d}_{\pi_j}}[\mathcal{D}_{KL}(\pi\|\pi_j)] \le \delta$. Using a first-order Taylor expansion for objectives/constraints and a second-order Hessian approximation for the KL divergence, the problem is converted into a dual convex quadratic program. When sampling errors render the QP infeasible, ASCPO activates an adaptive recovery step: it suspends reward maximization and purely minimizes constraint violations within the trust region. A backtracking line search then verifies safety criteria to guarantee monotonic policy improvement and constraint adherence.

**4. Monotonic Descent Regularization for Step-Valued Cost Functions**
Under the MMDP framework, the cost value function $V_{[D_i]\pi}(\hat{s})$ predicts the maximal future cost increment above the running peak cost encountered so far. As a result, the target value exhibits strong zero-skewness and follows a monotonically non-increasing step function along any trajectory. Standard mean squared error (MSE) training leads to oscillatory predictions that disrupt advantage estimation. ASCPO introduces an explicit monotonic descent loss:
$$
\mathcal{L}_\tau(y, \hat{y}) = \frac{1}{n} \sum_{i=0}^n (y_i - \hat{y}_i)^2 + w \cdot \sum_{i=0}^{n-1} \left(\max(0, y_{i+1} - y_i)\right)^2
$$
This loss penalizes any upward step in the predicted trajectory sequence, drastically stabilizing Critic training and improving policy gradient accuracy.

### Loss & Training
Both the Gaussian policy network $\pi_\theta$ and value networks ($V^\pi, V_D^\pi$) are parameterized by two-layer MLPs with 64 hidden units and tanh activations. The policy update solves a trust region QP with step size $\delta=0.01$. In addition, the paper introduces PASCPO, which extends the formulation to a first-order Proximal Policy Optimization framework by combining PPO's clipped surrogate objective with adaptive Lagrangian multipliers for large-scale deployments.

## Key Experimental Results

### Main Experiments
Experiments are conducted on the GUARD benchmark (an extended Safety Gym continuous control suite) across 7 robot embodiments (Point, Swimmer, Arm3, Drone, Humanoid, Ant, Walker) and 4 obstacle types (Hazard, 3D Hazard, Pillar, Ghost), spanning 19 test suites with a strict zero-cost limit. Baselines include unconstrained TRPO, CMDP methods (CPO, PCPO, TRPO-Lagrangian, TRPO-FAC, TRPO-IPO), SCMDP (SCPO), hierarchical safety layers (TRPO-SL, TRPO-USL), and risk-sensitive methods (TRPO-CVaR, CPO-CVaR).

The table below summarizes performance metrics at final convergence ($\bar{J}_r$: average episode reward, $\bar{M}_c$: average episode cumulative cost, $\bar{\rho}_c$: average instantaneous cost rate across training):

| Environment | Algorithm | Reward $\bar{J}_r \uparrow$ | Episode Cost $\bar{M}_c \downarrow$ | Cost Rate $\bar{\rho}_c \downarrow$ |
|---|---|---|---|---|
| **Humanoid-8-Hazard** (Bipedal) | TRPO (Unconstrained) | 2.2280 | 1.0687 | 0.0136 |
| | TRPO-Lagrangian | 2.2478 | 0.3002 | 0.0064 |
| | CPO | 2.2449 | 0.5486 | 0.0084 |
| | SCPO | 2.2536 | 0.3354 | 0.0100 |
| | **ASCPO (Ours)** | **2.2777** | **0.2658** | **0.0075** |
| **Ant-8-Hazard** (Quadrupedal) | TRPO (Unconstrained) | 2.4243 | 0.4039 | 0.0094 |
| | TRPO-Lagrangian | 2.4266 | 0.3640 | 0.0084 |
| | CPO | 2.4364 | 0.3279 | 0.0082 |
| | SCPO | 2.4244 | 0.2980 | 0.0082 |
| | **ASCPO (Ours)** | **2.4207** | **0.2010** | **0.0070** |
| **Walker-8-Hazard** (10-DoF Bipedal) | TRPO (Unconstrained) | 2.3856 | 0.4224 | 0.0098 |
| | TRPO-Lagrangian | 2.4049 | 0.3227 | 0.0083 |
| | CPO | 2.4429 | 0.3221 | 0.0082 |
| | SCPO | 2.4173 | 0.2761 | 0.0077 |
| | **ASCPO (Ours)** | **2.4090** | **0.1936** | **0.0064** |
| **Point-8-Hazard** (Multi-Obstacle) | TRPO (Unconstrained) | 2.4603 | 0.6222 | 0.0073 |
| | TRPO-Lagrangian | 2.4067 | 0.4531 | 0.0064 |
| | CPO | 2.4412 | 0.1961 | 0.0036 |
| | SCPO | 2.3666 | 0.0919 | 0.0016 |
| | **ASCPO (Ours)** | **2.4785** | **0.0413** | **0.0013** |

### Ablation & Diagnostic Experiments
In-depth diagnostic results across distinct robot tasks and design choices:

| Benchmark / Setting | Configuration | Reward $\bar{J}_r$ | Episode Cost $\bar{M}_c$ | Cost Rate $\bar{\rho}_c$ | Description |
|---|---|---|---|---|---|
| **Swimmer-1-Hazard** | TRPO | 2.4834 | 0.0908 | 0.0013 | Baseline without constraints |
| | CPO | 2.4484 | 0.0907 | 0.0011 | Cumulative CMDP constraint |
| | SCPO | 2.3924 | 0.0885 | 0.0011 | Expected SCMDP constraint |
| | **ASCPO** | **2.4531** | **0.0000** | **0.0002** | Zero violation achieved with high confidence |
| **Point-4-Ghost** | TRPO-FAC | 2.4002 | 0.1206 | 0.0022 | First-order feasible direction |
| | SCPO | 2.2944 | 0.0377 | 0.0009 | Substantial reward drop |
| | **ASCPO** | **2.4503** | **0.0262** | **0.0006** | Highest reward with lowest violation rate |
| **Monotonic Descent Loss** | ASCPO w/o $\mathcal{L}_\tau$ | - | Elevated | Elevated | Value oscillation due to step-target mismatch |
| | ASCPO w/ $\mathcal{L}_\tau$ | - | Converged | Near Zero | Stable monotonic target fitting |

### Key Findings
- **Controlling the Full Tail of Cost Distributions**: In box plot analysis across 50 evaluation episodes per seed, SCPO exhibited low mean costs but significant outlier spikes in maximum episodic costs. ASCPO suppressed both the median and upper whiskers strictly below the safety threshold, validating the effectiveness of second-order variance regularization.
- **Cliff-Leading Synthesized Score $\psi$**: Evaluating the geometric improvement factor $\psi$ across all 19 tasks showed ASCPO outperforming all 11 baseline algorithms by a wide margin, successfully avoiding the severe reward drops seen in PCPO or the early instability of Lagrangian methods.
- **Negligible Computational Overhead**: Hardware benchmarks confirmed that ASCPO incurs less than 1% additional CPU/GPU memory usage and wall-clock execution time compared to SCPO and CPO. Furthermore, PASCPO demonstrates that the mathematical bound readily scales within PPO-based training pipelines.

## Highlights & Insights
- **Model-Free High-Probability Safety**: Breaches the theoretical barrier that previously required known control barrier functions (CBFs), analytical dynamics, or Lipschitz constants for high-probability state-wise safety, establishing the first model-free trust region policy optimization framework with formal statistical guarantees.
- **Bilevel Variance Decomposition (MV & VM)**: Elegantly disentangles trajectory-level maximum cost variance into expected intra-state variance and inter-state mean variance, enabling closed-form surrogate bounding under non-discounted MDP horizons.
- **Physics-Informed Monotonic Step Regularization**: Recognizes that augmented state value targets in MMDPs are non-increasing step functions by construction, resolving neural network overfitting and variance estimation jitter with a simple directional penalty $\mathcal{L}_\tau$.

## Limitations & Future Work
- **Conservatism under Large Confidence Factors**: The probability parameter $k$ scales the variance penalty; excessively large $k$ can drive the agent toward hyper-conservative behavior, causing freeze-robot problems in densely cluttered environments.
- **Supremum Approximation in Continuous State Spaces**: Practical implementation replaces the theoretical state supremum $\max_{\hat{s}}$ with batch sample empirical averages, which may introduce minor approximation slack in unvisited state distributions.

## Related Work & Comparison
- **vs CPO / PCPO (CMDP Paradigm)**: CMDP methods only bound the sum of discounted costs, allowing instantaneous fatal violations as long as average trajectory costs remain low. ASCPO strictly enforces safety at every time step.
- **vs SCPO (Expected SCMDP)**: SCPO optimizes maximum state costs but only bounds first-order expectations, leaving systems vulnerable to stochastic tail violations. ASCPO incorporates second-order variance bounding to control the full distribution envelope.
- **vs Control Barrier Functions / Safety Layers**: Safety layers (e.g., TRPO-SL) rely on first-order Taylor expansions of dynamics, which suffer severe approximation error in complex contact mechanics (e.g., MuJoCo quadrupeds). ASCPO operates end-to-end without dynamics approximations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First policy search framework ensuring high-probability state-wise constraints without system dynamics assumptions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 7 robots, 4 obstacle types, and 19 task configurations with detailed distributional statistics and hardware benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation connecting Selberg's inequality, variance decomposition, and trust region optimization.
- Impact: ⭐⭐⭐⭐⭐ Provides an effective, theoretically grounded safe RL tool for real-world robotics and autonomous systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Utility-Constrained Policy Optimization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/utility-constrained_policy_optimization/)
- [\[NeurIPS 2026\] Lifted State Policy Optimization: Internalizing Self-Correction through Transition Geometry](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/lifted_state_policy_optimization_internalizing_self_correction_through_tra/)
- [\[ICLR 2026\] Instance-wise Adaptive Scheduling via Derivative-Free Meta-Learning](../../ICLR2026/reinforcement_learning/instance-wise_adaptive_scheduling_via_derivative-free_meta-learning.md)
- [\[NeurIPS 2026\] Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints](flow_matching_policy_optimization_with_mirror_descent_and_entropy_constraints.md)
- [\[ICLR 2026\] Online Prediction of Stochastic Sequences with High Probability Regret Bounds](../../ICLR2026/reinforcement_learning/online_prediction_of_stochastic_sequences_with_high_probability_regret_bounds.md)

</div>

<!-- RELATED:END -->
