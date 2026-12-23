---
title: >-
  [Paper Note] Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions
description: >-
  [NeurIPS 2026][Reinforcement Learning][Mean-Field Games] MF-MAPPO enables scalable learning for zero-sum team games via minimally-informed critics and shared actors trained directly in finite-population simulators.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Mean-Field Games
  - Multi-Agent RL
  - Decentralized Consensus
date: 2026-10-25
content_hash: 5d67d2ea909b7f5d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_large-scale_competitive_team_behaviors_with_mean-field_interactions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_large-scale_competitive_team_behaviors_with_mean-field_interactions/) for clean math rendering, diagrams, and cross-venue search.

# Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions

**Conference**: NeurIPS 2026  
**arXiv**: [2504.21164](https://arxiv.org/abs/2504.21164)  
**Code**: [https://github.com/bhavini-jeloka/mf-env](https://github.com/bhavini-jeloka/mf-env)  
**Area**: Reinforcement Learning  
**Keywords**: Mean-Field Games, Multi-Agent Reinforcement Learning, Zero-Sum Team Games, Partial Observability, Decentralized Consensus  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_large-scale_competitive_team_behaviors_with_mean-field_interactions/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_large-scale_competitive_team_behaviors_with_mean-field_interactions/)  

## TL;DR
To overcome the exponential scalability bottleneck in large-scale team competitions, this paper introduces MF-MAPPO, combining a minimally informed critic with shared team actors trained directly in finite-population simulators, and extends it to partially observable domains via gradient regularization and dynamic-projected consensus.

## Background & Motivation
Large-scale multi-agent reinforcement learning (MARL) faces an inherent scalability bottleneck: the joint state-action space grows exponentially with the population size, rendering conventional centralized training paradigms such as MADDPG and MAPPO intractable when scaling to hundreds or thousands of agents. Mean-field (MF) approximations provide a principled theoretical remedy by replacing pairwise agent interactions with surrogate interactions between a representative agent and the population empirical distribution. However, prior mean-field reinforcement learning methods have almost exclusively focused on either fully cooperative regimes (mean-field control, MFC) or purely non-cooperative settings (mean-field games, MFG). They fail to model the mixed cooperative-competitive dynamics pervasive in real-world scenarios such as team sports and adversarial swarm robotics, where agents must cooperate tightly within their team while competing zero-sum against an opposing team.

Introducing inter-team competition fundamentally reshapes the interaction structure. Game-theoretic optimality is no longer characterized by single-agent unilateral deviations, but requires reasoning about team-level deviations, which makes optimal policies intrinsically dependent on dynamic feedback from the opponent's population distribution. Existing zero-sum mean-field team game (ZS-MFTG) approaches either rely on restrictive linear-quadratic assumptions or discretization methods that explode computationally in complex environments, or depend on hypothetical mean-field oracles providing exact infinite-population distribution trajectories that do not exist in practice. Furthermore, requiring agents to possess complete global knowledge of the opponent's distribution is unrealistic in adversarial settings, while estimating opponent distributions under partial observability and communication constraints easily accumulates noise and destabilizes policies.

This paper addresses these challenges by proving that zero-sum team games admit near-optimal decentralized policies in finite-population settings and directly bridging finite-population simulator sampling with mean-field policy gradients. **The core idea is to introduce MF-MAPPO, featuring a shared team actor and a minimally informed critic conditioned solely on population empirical distributions, trained end-to-end directly in finite-population simulators, and augmented with policy gradient regularization and dynamic-projected consensus (D-PC) for robust decentralized execution under partial observability.**

## Method

### Overall Architecture
MF-MAPPO formalizes two-team adversarial interactions as a zero-sum mean-field team game (ZS-MFTG) between Blue and Red teams. Instead of maintaining an intractable high-dimensional centralized critic over all agents' joint states, MF-MAPPO leverages permutation invariance and identical team policy approximations to compress the critic's input strictly to the two teams' empirical distributions $(\mu, \nu)$, decoupling network complexity from the number of agents. Agents in each team collect transition experiences in a finite-population simulator and update a shared actor network via proximal policy optimization. Under partial observability, the actor integrates a gradient regularization penalty with respect to mean-field inputs to enforce Lipschitz continuity, while agents communicate locally via dynamic-projected consensus (D-PC) to reconstruct the unobserved opponent distribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment State: Finite Population States X and Y"] --> B["Empirical Distribution Computation<br/>Empμ(X) and Empν(Y)"]
    B --> C["Minimally-Informed Critic: Evaluates V(μ, ν)"]
    B --> D["Shared Team Actor: Policies φ(u | x, μ, ν)"]
    D --> E["Finite-Population Policy Gradient Update<br/>PPO Clipped Objective with Decaying Entropy"]
    E -->|Partial Observability Extension| F["Actor Gradient Regularization for Lipschitz Continuity"]
    F --> G["Dynamic-Projected Consensus D-PC for Opponent Estimation"]
```

### Key Designs

**1. Minimally-Informed Critic: Population-size decoupled value estimation**
Conventional centralized critics (such as MAPPO-CC) concatenate the individual states and actions of all agents across both teams $(x_1, \dots, x_N, y_1, \dots, y_N)$, suffering from catastrophic parameter scaling as the population grows. The authors establish that under identical team policies and weakly-coupled symmetric rewards, the value function is fully characterized by the empirical distributions $(\mu_t, \nu_t)$. Accordingly, MF-MAPPO employs a minimally-informed critic $V_\zeta(\mu_t, \nu_t)$ for each team. This compresses the critic input dimension from $O(N_1 |\mathcal{X}| + N_2 |\mathcal{Y}|)$ to a constant $|\mathcal{X}| + |\mathcal{Y}|$ dictated solely by the discrete state space cardinality, enabling compact networks to track macroscopic battlefield states with high sample efficiency and rapid convergence.

**2. Shared Team Actor and Finite-Population Training Guarantees**
To retain tactical expressiveness while shrinking the joint policy search space, MF-MAPPO employs a single shared stochastic policy network $\phi_\theta(u \mid x, \mu, \nu)$ per team. Theorem 3.1 establishes that optimizing over identical team policies in a finite population incurs an exploitability gap bounded by $O(1/\sqrt{\min(N_1, N_2)})$, vanishing as the population approaches infinity. Crucially, Theorem 3.2 proves that policy gradients estimated from finite-population rollouts asymptotically converge to their infinite-population counterparts, while Theorem 3.3 establishes transferability: an $\epsilon$-optimal policy learned in smaller population games remains $\epsilon$-optimal when scaled to larger populations without retraining. Utilizing a single replay buffer per team further dramatically cuts memory footprints.

**3. Gradient Regularization: Lipschitz robustness against distribution estimation errors**
In partially observable environments, agents must act on decentralized estimates $\hat{\nu}$ of the opponent distribution. However, estimation noise can trigger drastic shifts in action distributions and collapse team coordination. To address this, the actor objective is augmented with an explicit gradient penalty:

$$L^{\text{GR}}_{\text{actor}}(\theta_{\text{Blue}}) = L_{\text{actor}}(\theta_{\text{Blue}}) + \frac{\lambda^{\text{GR}}}{|B|}\sum_{k=1}^{|B|} \left\| \nabla_{\eta} \log \phi(u_k \mid x_k, \eta) \big|_{\eta=(\mu_k, \nu_k)} \right\|_2^2$$

Proposition 1 and Proposition 2 prove that penalizing the sensitivity of log-probabilities with respect to mean-field inputs bounds the policy's Lipschitz constant $L_\phi$. When deployed alongside an $\epsilon$-accurate estimator, the cumulative performance regret is strictly bounded by $\Delta J \leq K\epsilon + O(1/\sqrt{\underline{N}})$, guaranteeing graceful degradation under imperfect observations.

**4. Dynamic-Projected Consensus (D-PC): Geometry-preserving decentralized estimation**
Standard consensus protocols that average raw count observations suffer from error accumulation and produce distorted probabilities for unobserved states. D-PC overcomes this by incorporating geometric constraints. Each agent defines a closed, convex constraint set $\mathcal{R}(x) \subseteq \mathcal{P}(\mathcal{Y})$ of distributions consistent with its local field-of-view observations. In each communication round, agents compute a Metropolis-weighted average with local communication neighbors followed by an orthogonal projection onto $\mathcal{R}(x)$:

$$\hat{\nu}^{(\tau)}_{x,t} = \Omega_{\mathcal{R}(x)}\left( \sum_{x' \in \mathcal{N}^{\text{com}}(x) \cup \{x\}} w_{(x,x')}^{\text{Blue}} \hat{\nu}^{(\tau-1)}_{x',t} \right)$$

Theorem B.1 establishes that D-PC achieves exponential error convergence $O(e^{-c R_{\text{com}}})$ with respect to communication rounds $R_{\text{com}}$, while the projection operator $\Omega$ actively discards communication noise and guarantees valid probability distributions.

### Loss & Training
Training proceeds via simultaneous two-team optimization over finite-population rollout data. Each team's critic minimizes the mean squared error against empirical returns:

$$L_{\text{critic}}(\zeta_{\text{Blue}}) = \frac{1}{|B|}\sum_{k=1}^{|B|}\left(V_{\zeta_{\text{Blue}}}(\mu_k, \nu_k) - \hat{R}_{\text{Blue},k}\right)^2$$

The actor optimizes the clipped PPO objective with decaying entropy regularization and the optional gradient penalty:

$$L_{\text{actor}}(\theta_{\text{Blue}}) = \frac{1}{|B|}\sum_{k=1}^{|B|}\left[ \min\left(g_k A_k, \operatorname{clip}_{[1-\epsilon, 1+\epsilon]}(g_k) A_k\right) + \omega S(\phi_\theta) \right]$$

where probability ratio $g_k = \frac{\phi_\theta(u_k \mid x_k, \mu_k, \nu_k)}{\phi_{\theta^{\text{old}}}(u_k \mid x_k, \mu_k, \nu_k)}$, advantages $A_k$ are computed using Generalized Advantage Estimation (GAE), and entropy weight $\omega$ decays schedule-wise to stabilize convergence to equilibrium.

## Key Experimental Results

### Main Results
On the proposed **MFEnv** benchmark platform, MF-MAPPO is evaluated across Constrained Rock-Paper-Scissors (cRPS), Battlefield, and Epidemiology tasks against independent learning (MF-IPPO), parameter sharing (MAPPO-PS), centralized critic (MAPPO-CC), and DDPG-MFTG.

The table below summarizes performance on the analytically tractable cRPS benchmark (analytical Nash equilibrium game value is $-0.333$):

| Algorithm | Critic Input | Average Reward | NE Attained | Training Time |
|---|---|---|---|---|
| MF-IPPO | $\{(x_{i,t}^{N_1}, \mu_t)\}_{i=1}^{N_1}$ | -0.340 | ✓ | 2:45:11 |
| MAPPO-PS | $\{(x_{i,t}^{N_1}, \mu_t, \nu_t)\}_{i=1}^{N_1}$ | -0.313 | ✓ | 2:47:54 |
| MAPPO-CC | $(\mathbf{x}_t^{N_1}, \mathbf{y}_t^{N_2}, \mu_t, \nu_t)$ | -0.342 | ✓ | 3:20:46 |
| DDPG-MFTG | $(\phi_t, \mu_t, \nu_t)$ | 3.774 | ✗ | 60:49:35 |
| **MF-MAPPO (Ours)** | $(\mu_t, \nu_t)$ | **-0.331** | **✓** | **2:17:15** |

The table below presents head-to-head tournament evaluation scores in the 100 vs 100 Battlefield environment averaged across 10 random seeds (Blue aims to maximize score, Red aims to minimize score; rows correspond to Red policies, columns to Blue policies):

| Red \ Blue | MF-IPPO | MAPPO-PS | MAPPO-CC | DDPG-MFTG | **MF-MAPPO (Ours)** |
|---|---|---|---|---|---|
| MF-IPPO | 61.54 | 73.85 | 70.60 | 0.00 | **86.26** |
| MAPPO-PS | 55.82 | 72.78 | 71.64 | 0.00 | **86.22** |
| MAPPO-CC | 51.60 | 68.81 | 65.58 | 0.00 | **82.58** |
| DDPG-MFTG | 65.26 | 75.14 | 77.21 | 0.00 | **85.95** |
| **MF-MAPPO (Ours)** | **36.10** | **54.43** | **62.00** | **0.00** | **76.26** |

### Ablation Study
Under partial observability in the Battlefield environment, cumulative regret is evaluated across varying communication rounds $R_{\text{com}}$ using D-PC:

| Communication Rounds ($R_{\text{com}}$) | Average Regret | 95% Confidence Interval | CI Width |
|---|---|---|---|
| 3 | 4.563 ± 0.621 | [3.021, 6.105] | 3.084 |
| 5 | 4.967 ± 0.517 | [3.682, 6.252] | 2.570 |
| 10 | 4.687 ± 0.408 | [3.674, 5.699] | 2.026 |
| **12** | **4.530 ± 0.333** | **[3.703, 5.357]** | **1.654** |

### Key Findings
- **High fidelity of minimally-informed critics**: On cRPS, MF-MAPPO achieves the closest reward to the true Nash value (-0.331 vs -0.333) despite using only $(\mu_t, \nu_t)$, while training 31% faster than MAPPO-CC and almost 30x faster than DDPG-MFTG.
- **Superiority in head-to-head competitive games**: Across all rows in the Battlefield matrix, the MF-MAPPO Blue team achieves the highest score against every Red opponent (76.26 - 86.26). Simultaneously, the MF-MAPPO Red team restricts all Blue opponents to their lowest returns, showcasing rich emergent tactics including feinting attacks and dynamic reinforcement.
- **Noise robustness of D-PC**: Increasing communication rounds from 3 to 12 tightens the confidence interval width from 3.084 to 1.654. Under noisy communication, the projection onto the constraint simplex $\mathcal{R}(x)$ prevents noise compounding, keeping performance degradation under 5%.

## Highlights & Insights
- **Sufficient statistics for team game values**: Rigorously shows that empirical population distributions are sufficient state representations for value estimation in symmetric zero-sum team games, eliminating the curse of dimensionality inherent in standard joint-observation critics.
- **Bridging theory and finite simulators**: Replaces impractical infinite-population distribution oracles with direct finite-population simulation, backed by theoretical guarantees that allow training on 100 agents and zero-shot deploying to 1,000 agents.
- **Lipschitz-constrained policy robustness**: Instead of training complex neural belief estimators for partially observed opponents, the method enforces smoothness in the policy network via gradient regularization, enabling it to absorb decentralized estimation noise effortlessly.

## Limitations & Future Work
- **Discrete state space dependence**: The formulation currently represents distributions explicitly over finite state spaces $\mathcal{X}, \mathcal{Y}$. Extending this to high-dimensional continuous state spaces (e.g., continuous control or visual representations) remains challenging.
- **Communication graph connectivity assumption**: The exponential convergence of D-PC requires the communication graph to remain connected at all time steps; performance guarantees degrade under severe network partitioning or intermittent dropout.
- **Future directions**: Integrating implicit density representations (e.g., neural fields or continuous normalizing flows) and exploring robust consensus under disconnected or dynamic ad-hoc communication topologies.

## Related Work & Insights
- **vs DDPG-MFTG (Shao et al., 2024b)**: DDPG-MFTG relies on an infinite-population oracle and conditions only on ego-team policies, leading to severe instability in competitive settings; MF-MAPPO trains stably in finite simulators and conditions on both population distributions.
- **vs MAPPO-CC (Yu et al., 2022)**: MAPPO-CC concatenates individual states and actions into a centralized critic, failing completely when populations grow to hundreds of agents; MF-MAPPO compresses the input into macroscopic distributions.
- **vs Networked-MOMD (Benjamin and Abate, 2025b)**: Networked-MOMD handles only single-population MFGs and assigns uniform distributions to unobserved states; D-PC uses dynamic convex projections to ensure distribution validity in two-team zero-sum games.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified framework for zero-sum mean-field team games trained directly in finite-population simulators, introducing dynamic-projected consensus.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning analytical games, head-to-head tournaments on 100-agent battlefields, and partial observability ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly structured mathematical exposition seamlessly connected with algorithmic designs and empirical insights.
- Value: ⭐⭐⭐⭐⭐ Offers an impactful theoretical and practical paradigm for scaling multi-agent reinforcement learning to massive competitive swarms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Modelling Opinion Dynamics at Scale with Deep MARL](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/modelling_opinion_dynamics_at_scale_with_deep_marl/)
- [\[NeurIPS 2026\] DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation](drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker.md)
- [\[NeurIPS 2026\] ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)
- [\[NeurIPS 2026\] Monotone Inclusion Approach to Weakly Monotone Discrete-Time Finite-Horizon Mean-Field Games](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/monotone_inclusion_approach_to_weakly_monotone_discrete_time_finite_horizon/)
- [\[ICML 2025\] Learning Mean Field Control on Sparse Graphs](../../ICML2025/reinforcement_learning/learning_mean_field_control_on_sparse_graphs.md)

</div>

<!-- RELATED:END -->
