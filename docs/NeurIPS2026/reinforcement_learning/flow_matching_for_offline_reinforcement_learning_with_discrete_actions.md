---
title: >-
  [Paper Note] Flow Matching for Offline Reinforcement Learning with Discrete Actions
description: >-
  [NeurIPS 2026][Reinforcement Learning][Discrete Flow Matching] Proposes QDFM, extending flow matching to discrete offline RL via continuous-time Markov chains and Q-weighted regression to recover the optimal policy without auxiliary classifiers.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Discrete Flow Matching
  - Continuous-Time Markov Chains
  - Offline RL
  - Multi-Objective RL
  - Multi-Agent RL
date: 2026-12-01
content_hash: 2602061380000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/) for clean math rendering, diagrams, and cross-venue search.

# Flow Matching for Offline Reinforcement Learning with Discrete Actions

**Conference**: NeurIPS 2026  
**arXiv**: [2602.06138](https://arxiv.org/abs/2602.06138)  
**OpenReview**: [https://openreview.net/forum?id=ImlV9V1zY1](https://openreview.net/forum?id=ImlV9V1zY1)  
**Area**: Reinforcement Learning  
**Keywords**: Offline Reinforcement Learning, Discrete Flow Matching, Continuous-Time Markov Chains, Multi-Objective RL, Multi-Agent RL  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flow_matching_for_offline_reinforcement_learning_with_discrete_actions/)  

## TL;DR
This paper introduces QDFM, an energy-guided discrete flow matching framework for offline reinforcement learning that models policy dynamics via Continuous-Time Markov Chains and Q-weighted regression, theoretically recovering the exact KL-regularized optimal policy without auxiliary classifiers.

## Background & Motivation
Offline reinforcement learning (RL) seeks to learn high-performing decision policies entirely from pre-collected static datasets, bypassing the severe risks and prohibitive costs associated with online trial-and-error exploration. Recently, generative policies—predominantly powered by diffusion models and continuous flow matching—have established state-of-the-art results across continuous control benchmarks. By utilizing energy guidance or Q-value weighting, these generative frameworks demonstrate remarkable capability in capturing complex multimodal action distributions and preventing out-of-distribution extrapolation errors.

However, existing generative offline RL paradigms fundamentally rely on continuous dynamical formulations in Euclidean spaces, such as stochastic or ordinary differential equations (SDEs/ODEs), whose policy improvement guarantees depend strictly on action-space gradients and continuous probability transport via the continuity equation. When confronted with inherently discrete or combinatorial decision spaces—such as games, scheduling, or discrete robotic actuation—continuous flow matching breaks down completely: discrete spaces admit neither continuous vector fields nor spatial derivatives. Forcing continuous generative relaxations or regression interpolation across discrete modes inevitably induces collapse toward the mean and generates invalid out-of-distribution actions that lead directly to catastrophic failures.

To resolve this limitation, this paper extends flow matching to discrete offline RL by replacing continuous velocity fields with Continuous-Time Markov Chains (CTMCs) and incorporating value-based policy improvement. **Core idea: replace continuous ODE flows with jump transition rates of continuous-time Markov chains, design a jump-to-endpoint conditional probability path trained via Q-weighted regression, and establish a gradient equivalence theorem proving that optimizing this conditional loss recovers the exact KL-regularized optimal discrete policy without auxiliary classifiers.**

## Method

### Overall Architecture
QDFM aims to learn a discrete action generation policy $\pi_\theta(a \mid s, \omega)$ from static offline datasets, where $s \in \mathcal{S}$ denotes the state and $\omega \in \Delta^{K-1}$ represents a user preference vector across $K$ distinct objectives. At the foundation of the architecture lies a Continuous-Time Markov Chain (CTMC) over the discrete action space $\mathcal{A}$, where time $t \in [0, 1]$ indexes the evolution of the discrete action random variable $A_t \in \mathcal{A}$, governed by the Kolmogorov forward equation.

The offline training pipeline is structured into three modular and decoupled phases: Phase 1 executes an unweighted generative warm-up via discrete flow matching to map a prior base distribution onto the dataset-supported empirical behavior distribution $\hat{\mu}(\cdot \mid s)$; Phase 2 learns a preference-conditioned vector Critic $\mathbf{Q}_\psi$ via standard Bellman regression on scalarized rewards; Phase 3 conducts iterative policy improvement by generating support actions from the current rate model and refining the generator using a Q-weighted conditional DFM loss. At inference time, the model samples an initial action from the learned behavior distribution and simulates the CTMC forward in time via Euler discretization to output the final discrete action.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: State s and Preference Vector ω"] --> B["Generative Warm-up & Support Calibration<br/>Fit Empirical Behavior Policy"]
    A --> C["Vector Critic Learning & Scalarization<br/>Fit Multi-Objective Q-Values"]
    B --> D["Q-Weighted Conditional Flow Matching<br/>Jump-to-Endpoint Rate Field + Energy Weights"]
    C --> D
    D --> E["CTMC Jump Dynamics Simulation<br/>Euler Discretization to t=1"]
    E --> F["Output: Discrete Action A₁"]
```

### Key Designs

**1. Jump-to-Endpoint Conditional Rate Field: Preserving Exact Probability Conservation**
In discrete action spaces, the continuous velocity field is replaced by a time-dependent transition rate matrix $u_t(a', a \mid Z)$, which dictates the instantaneous jumping rate from action $a$ to $a'$, subject to the Kolmogorov generator constraints: non-negativity of off-diagonal elements ($u_t(a', a) \ge 0, \forall a' \ne a$) and zero column sum ($\sum_{a'} u_t(a', a) = 0$). To avoid the intractable $O(|\mathcal{A}|^2)$ complexity of modeling all arbitrary pairwise transitions, the authors define a linear mixture conditional path $p_{t \mid Z}(a) = (1-t)\delta(a, A_0) + t\delta(a, A_1)$ conditioned on $Z = (s, \omega, A_0, A_1)$, and construct a piecewise jump-to-endpoint conditional generator:

$$u_t(a', a \mid Z) = \begin{cases} \frac{1}{1-t}, & a \neq A_1, a' = A_1 \\ -\frac{1}{1-t}, & a \neq A_1, a' = a \\ 0, & \text{otherwise} \end{cases}$$

Under this construction, from any non-target action $a \ne A_1$, the only permitted transition is a direct jump toward the target endpoint $A_1$ with rate $1/(1-t)$, while $A_1$ is absorbing. This yields an analytical survival probability of remaining at the source state equal to $\exp(-\int_0^t \frac{1}{1-\tau} d\tau) = 1-t$, ensuring that the process reaches $A_1$ almost surely as $t \to 1$ and compressing the target complexity from $O(|\mathcal{A}|^2)$ down to $O(|\mathcal{A}|)$.

**2. Q-Weighted Flow Matching Loss & Gradient Equivalence: Classifier-Free Policy Recovery**
In offline reinforcement learning, maximizing expected returns while penalizing deviation from the behavior policy $\mu(\cdot \mid s)$ yields the closed-form Boltzmann optimal policy $\pi^\star_\omega(a \mid s) \propto \mu(a \mid s) \exp(\beta Q_\omega(s, a))$. Rather than relying on separate classifier networks or complex score approximations, QDFM directly weights the conditional discrete flow matching loss with normalized Q-values:

$$\mathcal{L}_t^w(\theta) = \mathbb{E}_{t, Z, A_t} \left[ w(s, \omega, A_1) \cdot \left\| u_t(\cdot, A_t \mid Z) - u_{\theta,t}(\cdot, A_t \mid s, \omega) \right\|_2^2 \right]$$

where the guidance weight $w(s, \omega, a) = \frac{\exp(\hat{\beta} Q_\omega(s, a))}{\sum_{j=1}^M \exp(\hat{\beta} Q_\omega(s, a'_j))}$ is computed via self-normalized Monte Carlo estimation over $M$ support actions generated by the current rate model. The authors prove a fundamental theoretical result (Theorem 4.1): assuming the weights are independent of $\theta$ during each gradient step, the gradient of the weighted conditional DFM objective is strictly identical to the gradient of the guided marginal objective targeting $\tilde{u}_t$ ($\nabla_\theta \mathcal{L}_t^w(\theta) = \nabla_\theta \mathcal{L}_{t,\text{Marg}}^w(\theta)$). Consequently, Corollary 4.2 guarantees that optimizing this objective recovers the exact KL-regularized Boltzmann optimal policy.

**3. CTMC Discrete-Time Euler Inference: Adaptive Jump Simulation Without Re-sampling**
Once trained, the rate network $u_{\theta,t}$ parameterizes a continuous-time Markov jump process over actions. For action generation at inference time, QDFM implements a discrete-time forward Euler discretization with step size $h = 1/N$ across $N$ steps. At each time step $t_n = nh$, the model evaluates the total leaving rate $\lambda_n = \sum_{a' \ne A_{t_n}} u_{\theta,t_n}(a', A_{t_n} \mid s, \omega)$, and simulates state transitions according to:

$$\mathbb{P}(A_{t_{n+1}} = a' \mid A_{t_n}) = \begin{cases} 1 - h \lambda_n, & a' = A_{t_n} \\ h \, u_{\theta,t_n}(a', A_{t_n} \mid s, \omega), & a' \neq A_{t_n} \end{cases}$$

When a jump occurs, the next action is selected with probability proportional to $u_{\theta,t_n}(a', A_{t_n} \mid s, \omega) / \lambda_n$. Because the neural network parameterization enforces non-negative off-diagonal rates via Softplus activations and balances diagonal entries to guarantee zero column sum by construction, this simulation preserves valid transition probabilities and enables smooth navigation toward high-reward action clusters without collapsing to single-mode averages.

**4. Factorized Multi-Agent Extension: Mitigating Combinatorial Action Explosion**
In multi-agent reinforcement learning (MARL) involving $G$ agents, the joint discrete action space $\prod_{i=1}^G |\mathcal{A}_i|$ scales exponentially with $G$. QDFM overcomes this curse of dimensionality by incorporating an asynchronous single-agent update factorization Campbell et al. (2022, 2024), where the joint transition rate matrix decomposes into:

$$u_{\theta,t}(a', a \mid s, \omega) = \sum_{i=1}^G \delta(a'^{(-i)}, a^{(-i)}) u_{\theta,t}^{(i)}(a'^{(i)}, a \mid s, \omega)$$

accompanied by a factorized conditional probability path $p_{t \mid Z}(a) = \prod_{i=1}^G [(1-t)\delta(a^{(i)}, a_0^{(i)}) + t\delta(a^{(i)}, a_1^{(i)})]$. Under this formulation, only one agent updates its action during an infinitesimal time interval, reducing the number of predicted transition rates from an exponential $\prod_i |\mathcal{A}_i|$ to a linear sum $\sum_i |\mathcal{A}_i|$. Coupled with a centralized monotonic value factorization network (QMIX), QDFM achieves scalable multi-agent policy improvement while maintaining fully decentralized execution.

### Loss & Training
The neural rate network is parameterized as a compact MLP with two hidden layers of 256 units. The network outputs unconstrained real-valued scores $g_{\theta,t}(a', a \mid s, \omega)$; off-diagonal transition rates are obtained via $u_{\theta,t}(a', a) = \text{softplus}(g_{\theta,t})$, and diagonal entries are set to $-\sum_{a' \ne a} u_{\theta,t}(a', a)$ to satisfy generator constraints by construction. Training proceeds in three stages: unweighted MSE regression for warm-up, vector Critic Bellman updates for multi-objective value estimation, and Q-weighted conditional MSE minimization for policy improvement. Standard hyperparameter settings use $M \in [32, 128]$ candidate actions and $N \in [10, 20]$ Euler integration steps.

## Key Experimental Results

### Main Results
To evaluate whether this discrete generative policy can effectively control continuous systems, the authors discretized the action space of standard MuJoCo continuous control benchmarks ($K_{\text{act}} = 256$ bins per dimension) and compared QDFM against seven baseline offline algorithms over 5 random seeds (normalized scores per D4RL conventions):

| Dataset | Environment | AWAC | BCQ | CQL | BoltzQ | QDFM (Ours) |
|---|---|---|---|---|---|---|
| Expert | HalfCheetah | 2.49 ± 2.47 | 10.33 ± 5.49 | -1.19 ± 0.01 | 4.84 ± 2.15 | 1.32 ± 1.09 |
| Medium | HalfCheetah | 19.69 ± 16.28 | 20.23 ± 8.21 | -0.58 ± 0.81 | 4.62 ± 0.58 | 6.02 ± 2.00 |
| Expert | Hopper | 0.95 ± 0.00 | 4.95 ± 4.75 | 0.90 ± 0.00 | 0.69 ± 0.01 | **17.74 ± 7.61** |
| Medium | Hopper | 1.54 ± 0.03 | 36.18 ± 26.22 | 1.13 ± 0.02 | 1.84 ± 0.03 | **37.79 ± 16.11** |
| Expert | Walker2d | 1.53 ± 0.70 | 3.26 ± 2.92 | -0.31 ± 0.02 | 0.06 ± 0.20 | **4.85 ± 2.34** |
| Medium | Walker2d | -0.18 ± 0.02 | 9.30 ± 5.93 | 6.65 ± 0.25 | -0.09 ± 0.01 | **14.01 ± 9.88** |

QDFM outperformed all baselines in 4 out of 6 discretized continuous tasks, demonstrating dramatic improvements in contact-rich environments like Hopper and Walker2d where categorical Boltzmann baselines and standard value-based algorithms collapse.

In multi-objective offline benchmarks (Deep Sea Treasure with 2 objectives and Resource Gathering with 3 objectives), QDFM was evaluated against scalarized CQL using hypervolume ratio (HV Ratio), spacing (SP), and the number of non-dominated solutions (ND):

| Environment | Algorithm | HV Ratio (↑) | SP (↓) | ND (↑) |
|---|---|---|---|---|
| Deep Sea Treasure | CQL (Scalarized) | 0.92 ± 0.11 | – | 1 |
| Deep Sea Treasure | **QDFM (Ours)** | 0.90 ± 0.03 | **0.18 ± 0.03** | **15** |
| Resource Gathering | CQL (Scalarized) | 0.67 ± 0.10 | – | 1 |
| Resource Gathering | **QDFM (Ours)** | **0.82 ± 0.05** | **0.07 ± 0.02** | **4** |

While scalarized CQL consistently collapsed to a single solution ($ND = 1$), QDFM successfully mapped out diverse and dense Pareto frontiers ($ND = 15$ and $4$) under a single conditioned policy.

### Ablation Study
The ablation on the initialization distribution $\hat{\mu}$ highlights the necessity of anchoring the CTMC sampling process to the dataset support (evaluated on MuJoCo with 256 action bins):

| Config | Hopper-Medium Return | Walker2d-Medium Return | Note |
|---|---|---|---|
| Full model (QDFM, initialized from $\hat{\mu}$) | **35.81 ± 18.80** | **7.90 ± 5.65** | Preserves in-support diversity and behavioral priors |
| Alternative A (single dataset action single-a) | 0.75 ± 0.01 | 0.94 ± 0.81 | Support collapse limits generative exploration |
| Alternative B (uniform action distribution) | 1.82 ± 0.03 | 3.90 ± 2.98 | Sampling invalid actions outside data support |

Comparing rate-field parameterizations on Hopper-Medium reveals substantial efficiency benefits: the jump-to-endpoint rate field requires only **7.27 ms** for action generation and 52.41s for training; an energy-based Boltzmann rate field requires **14.87 ms** generation time; a fully unconstrained diffuse rate field incurs a staggering **6913.83s** training time due to all-pairs transition calculations.

### Key Findings
- **Dramatic inference acceleration over continuous diffusion**: QDFM achieves an action generation latency of only 5.87ms, outperforming continuous flow matching (27.26ms) by ~5× and continuous diffusion policies (75.05ms) by over 12×.
- **Multimodal mode coverage**: In a 4-goal gridworld environment containing multiple distinct optimal strategies, deterministic baselines collapse to a single mode (mode coverage = 0.25), whereas QDFM achieves 100% mode coverage (coverage = 1.00).
- **Scalable multi-agent coordination**: In StarCraft Multi-Agent Challenge (SMAC) maps including 2s3z and 5m_vs_6m, factorized QDFM achieves returns matching or exceeding competitive offline MARL algorithms (such as CFCQL, OMIGA, and OMAR).

## Highlights & Insights
- **Exact Kolmogorov-consistent piecewise generator**: The jump-to-endpoint rate field leverages a $1/(1-t)$ singularity to construct an absorbing CTMC that guarantees strict probability conservation and deterministic arrival at the target action as $t \to 1$.
- **Classifier-free discrete policy improvement theory**: Provides a rigorous proof showing that Q-weighted conditional discrete flow matching is gradient-equivalent to guided marginal flow matching, formally guaranteeing the recovery of the KL-regularized optimal policy in discrete spaces.
- **Zero-shot preference adaptation**: Integrating preference vectors directly into the CTMC rate network enables real-time generation of optimal actions across changing user preferences without retraining or fine-tuning.

## Limitations & Future Work
- **Inference requires iterative Euler steps**: While substantially faster than continuous diffusion models, iterative CTMC simulation is still computationally slower than single-pass deterministic policy forward passes.
- **Quantization dimensionality scaling**: When continuous control tasks require fine discretization across multiple actuators, the combinatorial action size may grow large, requiring hierarchical or autoregressive factorizations.
- **Future directions**: Integrating one-step discrete generation techniques (such as Discrete Meanflow) to achieve single-step optimal discrete action generation without iterative simulation.

## Related Work & Insights
- **vs Energy-Weighted Flow Matching (Zhang et al., 2025)**: Extends energy guidance to continuous flow matching via ODEs; in contrast, QDFM reformulates flow matching through CTMCs and Kolmogorov equations to accommodate discrete and combinatorial spaces.
- **vs Discrete Flow Matching (Campbell et al., 2024; Gat et al., 2024)**: Previous DFM models targeted sequence and biological structure generation; this work is the first to integrate DFM with reinforcement learning value guidance.
- **vs MODULI (Yuan et al., 2025)**: MODULI uses continuous diffusion for multi-objective offline RL, which tends to interpolate across distinct modes and enter invalid trap regions; QDFM operates directly in discrete action spaces, reaching 98.88% of the dataset Pareto upper bound on MO-Hopper.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first theoretically sound discrete flow matching framework for offline RL with exact policy recovery guarantees.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluations across discretized MuJoCo control, multi-objective benchmarks, multimodal gridworlds, and multi-agent SMAC tasks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, elegant mathematical formulations, and thorough conceptual illustrations.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational generative modeling paradigm for discrete decision-making, multi-agent systems, and combinatorial control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Quantile-Coupled Flow Matching for Distributional Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/quantile-coupled_flow_matching_for_distributional_reinforcement_learning/)
- [\[ICML 2026\] MoMa QL: Accelerating Diffusion/Flow Matching Policies for Offline and Offline-to-Online RL via Moment Matching](../../ICML2026/reinforcement_learning/moment_matching_q-learning.md)
- [\[ICLR 2026\] Guided Flow Policy: Learning from High-Value Actions in Offline Reinforcement Learning](../../ICLR2026/reinforcement_learning/guided_flow_policy_learning_from_high-value_actions_in_offline_reinforcement_lea.md)
- [\[NeurIPS 2026\] Value-Rectified Distillation for Flow-based Offline Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/value-rectified_distillation_for_flow-based_offline_reinforcement_learning/)
- [\[NeurIPS 2026\] Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning](test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
