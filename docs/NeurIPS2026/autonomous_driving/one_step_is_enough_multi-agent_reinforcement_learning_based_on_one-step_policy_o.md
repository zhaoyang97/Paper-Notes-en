---
title: >-
  [Paper Note] One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms
description: >-
  [NeurIPS 2026][autonomous_driving][MARL] Proves value homogeneity in homogeneous AV fleets under rapid mixing and introduces critic-free ST-GRPO and single-step OSPO for scalable ride-sharing order dispatch with SOTA service rates and minimal GPU overhead.
tags:
  - NeurIPS 2026
  - autonomous_driving
  - Multi-Agent Reinforcement Learning
  - Order Dispatch
  - Policy Optimization
date: 2026-10-26
content_hash: 2288904ef8b88b93
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/) for clean math rendering, diagrams, and cross-venue search.

# One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms

**Conference**: NeurIPS 2026  
**arXiv**: [2507.15351](https://arxiv.org/abs/2507.15351)  
**Code**: [https://github.com/RS2002/OSPO](https://github.com/RS2002/OSPO)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Vehicle Fleet, Order Dispatch, Multi-Agent Reinforcement Learning, Policy Optimization, One-Step Reward  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/)  

## TL;DR
Addressing the severe bias and instability of neural critic networks in autonomous vehicle order dispatch, this paper establishes the value homogeneity of homogeneous fleets under rapid transportation network mixing and proposes critic-free Single-Trajectory GRPO (ST-GRPO) along with One-Step Policy Optimization (OSPO), achieving SOTA service rates and pickup efficiency with minimal GPU footprint.

## Background & Motivation
On-demand ride-sharing platforms powered by autonomous vehicles (AVs / Robotaxis) offer immense societal benefits, including substantial operational cost reductions, mitigated urban congestion, and minimized carbon emissions. However, managing such autonomous mobility systems presents intricate real-time combinatorial optimization hurdles: passenger ride requests arrive stochastically across urban road networks, requiring the central platform to bundle orders and dispatch them to suitable vehicles within seconds. These assignments must respect each vehicle's scheduled trajectory, current passenger tolerance for detours, and tight delivery windows, all while navigating highly uncertain future demand-supply dynamics. Traditional centralized single-agent reinforcement learning suffers from the curse of dimensionality over astronomical state-action spaces, while conventional multi-agent reinforcement learning (MARL) approaches rely on decentralized training (DTDE) or complex value-decomposition networks.

The fatal bottleneck of existing MARL dispatching frameworks lies in their fundamental reliance on accurate value function estimation (i.e., neural critic networks estimating state-action Q-values or state V-values). In large-scale, non-stationary urban environments, environmental partial observability and multi-agent non-stationarity compound neural approximation errors, yielding biased and high-variance value estimates. This estimation bias triggers unstable training oscillations, poor fleet coordination, and exorbitant GPU memory footprints. Furthermore, directly applying post-training policy optimization techniques from large language models—such as Group Relative Policy Optimization (GRPO) which eliminates critics—fails because urban simulators cannot feasibly reset and repeatedly sample multiple trajectories from identical city-wide fleet states.

The angle of attack in this paper is to leverage structural domain priors intrinsic to AV ride-sharing: vehicle fleets are physically homogeneous, and urban transportation networks exhibit a rapid mixing (short-memory) property wherein stochastic passenger trips swiftly wash away initial vehicle conditions. **Core idea: by establishing a formal value homogeneity theorem under fleet symmetry and rapid beta-mixing, the authors introduce ST-GRPO using single-trajectory fleet-wide averages to eliminate neural critics, and further derive OSPO where the long-term advantage collapses to immediate group-normalized rewards, achieving critic-free, long-horizon-free policy optimization.**

## Method

### Overall Architecture
The order dispatch problem is formulated as a fully cooperative Multi-Agent Markov Decision Process (MAMDP) comprising $n$ homogeneous AV agents (each with capacity $c=3$). At time step $t$, $w_t$ candidate ride requests arrive. A shared lightweight actor network $\pi_\theta$ takes each vehicle-order pair representation as input to predict matching probability scores. A global bipartite matching problem is then solved to obtain discrete, conflict-free assignments satisfying mutually exclusive constraints. During policy optimization, the framework discards critic networks entirely, computing advantage baselines directly from fleet statistics within a single trajectory (ST-GRPO) or a single time step (OSPO), regulated by historical variance penalties and dynamic best-policy KL constraints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment State<br/>Unassigned Order Pool + Fleet Status"] --> B["Shared Policy Network Scoring<br/>4-layer MLP Computes Vehicle-Order Probabilities"]
    B --> C["Constrained Bipartite Matching<br/>Solves Global Mutual Exclusion Assignment"]
    C --> D["Single-Trajectory Group Advantage ST-GRPO<br/>Fleet Mean Return-to-Go Replaces Critic Baseline"]
    C --> E["One-Step Bellman Advantage Collapse OSPO<br/>Immediate Group-Normalized Reward Replaces Bootstrapping"]
    D --> F["Historical Variance Penalty & KL Regulation<br/>Variance Delta Penalty + Best Checkpoint KL Divergence"]
    E --> F
    F --> G["Policy Gradient Update<br/>Asymmetric PPO-Clip Optimizes Shared Actor"]
```

### Key Designs

**1. Single-Trajectory Group Relative Advantage (ST-GRPO): Replacing Multi-Trajectory Sampling with Fleet-Wide Averages to Eliminate Critics**
Standard GRPO requires sampling multiple trajectories from identical initial prompts—an intractable prerequisite for city-scale simulators with hundreds of thousands of dynamic states. ST-GRPO overcomes this by substituting cross-trajectory averages with cross-agent statistics along a single system trajectory. For a trajectory $\mathcal{T}^\pi$, each agent's empirical return-to-go $G(\mathcal{T}_{i,t}^\pi) = \sum_{\tau=t}^T \gamma^{\tau-t} r_{i,\tau}$ serves as an unbiased estimate of $Q_\pi(s_{i,t}, u_{i,t})$. Leveraging fleet value homogeneity, the fleet sample mean $\hat{V}_t = \frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} G_{i,t}$ acts as a shared, time-varying state-value baseline:
$$\hat{A}_{\pi}^{\text{GRPO}}(s_{i,t}, u_{i,t}) = \frac{G_{i,t} - \hat{V}_t}{\sigma_{t:}}, \quad \sigma_{t:} = \sqrt{\frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} (G_{i,t} - \hat{V}_t)^2}$$
This design completely circumvents training a biased neural critic while restricting environment rollout to a single trajectory pass.

**2. One-Step Bellman Advantage Collapse (OSPO): Exploiting Mixing Time-Scale Separation for Immediate Reward Optimization**
Advancing beyond ST-GRPO, OSPO dismantles the conventional necessity of long-horizon temporal bootstrapping in reinforcement learning. Under uniform $\beta$-mixing (where vehicle locations decorrelate within minutes while macroscopic travel demand shifts over hours), the residual deviation between any vehicle's value function and the fleet baseline satisfies $|\epsilon_{i,t}| \le 2\delta \bar{V}_t$. By choosing $\gamma \to 1$ and mixing lag $\kappa \ll T$, the future expected value terms in the one-step Bellman expansion cancel out with the baseline, driving the residual to zero. The advantage function simplifies cleanly into the immediate, group-normalized reward:
$$\hat{A}_{\pi}^{\text{OSPO}}(s_{i,t}, u_{i,t}) = \frac{r(s_{i,t}, u_{i,t}) - \mu_t}{\sigma_t}, \quad \mu_t = \frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} r(s_{i,t}, u_{i,t}), \quad \sigma_t = \sqrt{\frac{1}{|\mathcal{I}|}\sum_{i \in \mathcal{I}} (r(s_{i,t}, u_{i,t}) - \mu_t)^2}$$
Crucially, OSPO is fundamentally distinct from myopic greedy dispatching: it is derived rigorously from long-term discounted return maximization and coordinates agents through fleet-wide relative centering, while eliminating horizon-truncation variance near episode boundaries.

**3. Historical Variance Regulation & Dynamic Best Reference Policy: Stabilizing Homogeneity During Exploratory Regimes**
During early training phases, exploratory policy noise can temporarily perturb empirical returns across vehicles, violating the value homogeneity assumption. To enforce alignment without sacrificing OSPO's one-step sample efficiency, the authors inject a heuristic penalty proportional to the step-wise change in fleet-wide cumulative reward standard deviation:
$$\hat{A}_{\pi}'(s_{i,t}, u_{i,t}) = \hat{A}_{\pi}(s_{i,t}, u_{i,t}) - \alpha (\zeta_t - \zeta_{t-1}), \quad \zeta_t = \operatorname{Std}\left(\left\{\sum_{\tau=0}^t r(s_{i,\tau}, u_{i,\tau}) \;\middle|\; i \in \mathcal{I}\right\}\right)$$
Furthermore, because MARL lacks a static pre-trained reference model, the framework maintains a running best-checkpoint tracker: the top-performing policy is retained as $\pi_{\text{ref}}$, imposing an adaptive KL divergence penalty in the optimization objective to prevent policy collapse.

### A Worked Example
Consider a real-world dispatch interval in Manhattan evening peak involving 1,000 AVs:
1. **Feature Input & Scoring**: 120 unassigned ride requests emerge in the order pool. For each available vehicle (onboard passengers $< 3$), a feature vector encoding current route detour, remaining drop-off travel times, and candidate trip origins/destinations is processed by the 4-layer shared MLP, generating assignment score logits.
2. **Constrained Bipartite Matching**: The assignment problem is solved via maximum-weight bipartite matching, allocating 115 requests to optimal vehicles while routing unassigned vehicles along current paths and deferring excess orders.
3. **Immediate Reward Computation**: Following execution, immediate agent rewards $r(s_{i,t}, u_{i,t}) = \eta_1 + \eta_2 p_i^{in} - \eta_3 p_i^{out} - \eta_4 \chi_i - \eta_5 \rho_i$ penalize operational costs and detours while rewarding passenger fares.
4. **Group Normalization & Step Update**: Under OSPO, the platform computes the mean $\mu_t$ and standard deviation $\sigma_t$ of immediate rewards across all 1,000 vehicles. Matches that outperform the fleet average receive positive advantage, updating the shared actor via clipped policy gradients without rolling back multi-step trajectories or evaluating a critic network.

### Loss & Training
The overall objective optimizes the shared policy $\pi_\theta$ using asymmetric clipped PPO loss, KL regularization, and the variance penalty:
$$J(\theta) = \mathbb{E}\left[\min\left(\frac{\pi_\theta(u|s)}{\pi_{\theta^-}(u|s)} \hat{A}'(s,u), \text{CLIP}\left(\frac{\pi_\theta(u|s)}{\pi_{\theta^-}(u|s)}, 1-\epsilon, 1+\epsilon'\right) \hat{A}'(s,u)\right)\right] - \iota \text{KL}(\pi_\theta \parallel \pi_{\text{ref}})$$
Hyperparameters: asymmetric clip thresholds $\epsilon = 0.2, \epsilon' = 0.28$ to encourage exploration; KL weight $\iota = 0.5$; variance penalty weight $\alpha = 1$. The policy backbone is a 4-layer MLP (128 hidden units, LeakyReLU), totaling only 20K parameters. Trained via Adam with initial learning rate $10^{-4}$, decay rate 0.99, batch size 256, and discount factor $\gamma = 0.99$ across 1,000 episodes (evaluated every 10 episodes to refresh $\pi_{\text{ref}}$).

## Key Experimental Results

### Main Results
Evaluated on the NYC Manhattan TLC dataset (1,000 vehicles, 3,726 training requests, and 24 independent test episodes across the full day of July 18, 2024), ST-GRPO and OSPO are benchmarked against competitive DTDE, CTDE, and CTCE methods:

| Method | RL Algorithm | Parameters | GPU Mem (GB) | Time / Ep (s) | Reward ($\times 10^3$) | Service Rate | Delivery Time (min) | Detour Time (min) | Pickup Time (min) | Confirmation Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| **OSPO (Ours)** | **OSPO** | **20K** | **3.82** | **30.22** | **11.00 ± 2.63** | **1.00 ± 0.00** | 12.32 ± 0.71 | 1.26 ± 0.41 | **6.71 ± 0.64** | **0.00 ± 0.00** |
| **ST-GRPO (Ours)** | **ST-GRPO** | **20K** | 5.17 | 33.75 | 10.90 ± 2.61 | **1.00 ± 0.00** | 12.40 ± 0.73 | 1.42 ± 0.52 | 7.33 ± 0.60 | **0.00 ± 0.00** |
| DeepPool | IDDQN | 20K | 3.97 | 35.36 | 10.41 ± 2.34 | 0.99 ± 0.02 | 12.20 ± 1.43 | 1.24 ± 0.90 | 8.67 ± 1.23 | 0.01 ± 0.03 |
| BMG-Q | IDDQN+GAT | 117K | 4.28 | 62.76 | 10.88 ± 2.35 | 1.00 ± 0.01 | 10.61 ± 0.70 | 0.59 ± 0.59 | 7.62 ± 0.23 | 0.00 ± 0.02 |
| HIVES | QMIX+GRU | 16M | 6.01 | 69.17 | 10.70 ± 2.32 | 0.99 ± 0.02 | 10.81 ± 0.51 | 0.84 ± 0.79 | 8.13 ± 0.31 | 0.00 ± 0.01 |
| Enders et al. | MASAC | 118K | 8.19 | 91.82 | 9.77 ± 2.41 | 0.99 ± 0.02 | 12.65 ± 0.52 | 2.72 ± 0.33 | 8.05 ± 0.18 | 0.06 ± 0.20 |
| CEVD | VD (CTCE) | 23K | 21.45 | 80.44 | 10.71 ± 2.36 | 1.00 ± 0.01 | 11.95 ± 0.79 | 1.12 ± 0.85 | 8.02 ± 0.88 | 0.00 ± 0.01 |
| Hoppe et al. | COMA | 167K | 9.78 | 192.70 | 9.93 ± 2.43 | 0.99 ± 0.02 | 12.54 ± 0.61 | 2.54 ± 0.43 | 8.10 ± 0.58 | 0.02 ± 0.08 |

### Generalization Study (Queens, New York City)
To evaluate scalability across lower request densities and wider geographical boundaries (500 vehicles, 2,024 orders), the methods were tested in Queens, NYC:

| Method | Reward | Service Rate | Delivery Time (min) | Detour Time (min) | Pickup Time (min) | Confirmation Time (min) |
|---|---|---|---|---|---|---|
| DeepPool | 5222.85 | 0.64 | 11.24 | 1.84 | 12.30 | 0.21 |
| BMG-Q | 5362.00 | 0.66 | 9.63 | 1.08 | 12.98 | 0.27 |
| HIVES | 3560.80 | 0.60 | 8.30 | 0.36 | 14.67 | 0.41 |
| Enders et al. | 4543.68 | 0.61 | 10.41 | 0.85 | 13.39 | 2.25 |
| CEVD | 4388.83 | 0.62 | 11.61 | 1.33 | 13.74 | 0.29 |
| Hoppe et al. | 4728.93 | 0.63 | 9.78 | 0.53 | 13.45 | 2.18 |
| **ST-GRPO (Ours)** | 5365.89 | 0.64 | 10.56 | 1.86 | 12.21 | **0.12** |
| **OSPO (Ours)** | **5521.74** | **0.67** | 11.37 | 2.21 | **11.88** | 0.21 |

### Key Findings
- **Drastic Reduction in Passenger Wait Times**: In Manhattan, OSPO reduced pickup time to 6.71 minutes (a 22.6% reduction compared to DeepPool's 8.67 min and 11.9% lower than BMG-Q's 7.62 min), maintaining a near-zero confirmation delay and achieving a 100% service rate during peak evening hours.
- **Superior Training Efficiency and Minimal Resource Footprint**: With only a 20K-parameter MLP, OSPO requires 3.82 GB GPU memory and 30.22 seconds per episode, saving 82% memory over CEVD (21.45 GB) and training 6.3x faster than COMA (192.70 s).
- **OSPO Outperforms ST-GRPO Under Finite Horizons**: In Queens, OSPO attained higher cumulative rewards (5521.74 vs. 5365.89) and service rates (0.67 vs. 0.64). ST-GRPO experiences trajectory truncation artifacts when orders arrive near the end of a 30-minute episode, whereas OSPO relies strictly on immediate relative rewards and is robust to finite-horizon boundary variance.
- **Ablation Validates Theoretical Mechanisms**: Removing reward normalization causes OSPO to collapse into an uncoordinated myopic policy; removing historical variance regulation and KL divergence leads to training instability and policy divergence.

## Highlights & Insights
- **Adapting LLM Policy Optimization to Physical Systems**: The paper elegantly connects the mathematical symmetry between multi-token generation and homogeneous Robotaxi fleets, eliminating multi-trajectory sampling via cross-agent fleet statistics.
- **Provably Collapsing Multi-Step Bootstrapping**: By establishing uniform $\beta$-mixing and value homogeneity, the authors rigorously prove that "one step is enough," uncovering a fundamental complexity lower bound for this class of cooperative MARL.
- **High Deployment Readiness**: Demanding only a 4-layer MLP and 3.8 GB VRAM, the algorithm can be effortlessly deployed and fine-tuned on commercial edge computing hardware.

## Limitations & Future Work
- **Reliance on Fleet Homogeneity**: The theoretical derivation assumes identical vehicle specifications, capacities, and driverless behavior, making direct application to human-driven ridesharing or heterogeneous fleets (mixed electric/gas, varying vehicle sizes) challenging.
- **Assumed Rapid Network Mixing**: In metropolitan layouts with severe physical bottlenecks (e.g., heavily congested bridge crossings or isolated satellite suburbs), mixing times can expand significantly, causing non-negligible residual errors $\epsilon_{i,t}$.
- **Future Directions**: Extending group relative policy optimization to heterogeneous fleets via clustering, and exploring applications in autonomous delivery robot routing.

## Related Work & Insights
- **vs DeepPool / BMG-Q (DTDE)**: DeepPool and BMG-Q suffer from non-stationarity and critic overestimation in value estimation; ST-GRPO and OSPO eliminate value estimation entirely, achieving implicit coordination through fleet-wide baselines.
- **vs HIVES / CEVD (CTDE / CTCE)**: Value decomposition frameworks suffer from combinatorial dimension explosion and immense GPU overhead (up to 21 GB); this work circumvents value mixing networks by proving value homogeneity.
- **vs MAPPO**: Centralized critics in MAPPO fail to converge due to input dimension explosion over 1,000 agents, whereas OSPO trains reliably and stably.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rigorous proof of value homogeneity and clean theoretical derivation of single-step relative policy optimization.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive real-world validation across Manhattan and Queens with complete ablation and efficiency metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant mathematical proofs, and seamless bridge from LLM literature to transportation engineering.
- Value: ⭐⭐⭐⭐⭐ A groundbreaking lightweight paradigm for large-scale multi-agent coordination without neural critics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] MeanFuser: Fast One-Step Multi-Modal Trajectory Generation and Adaptive Reconstruction via MeanFlow for End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/meanfuser_fast_one-step_multi-modal_trajectory_generation_and_adaptive_reconstru.md)
- [\[NeurIPS 2026\] Beyond Chamfer Distance: Granular Order-aware Evaluation Metric For Online Mapping](https://en.papernotes.org/NeurIPS2026/autonomous_driving/beyond_chamfer_distance_granular_order-aware_evaluation_metric_for_online_mappin/)
- [\[NeurIPS 2026\] One World, Dual Timeline: Decoupled Spatio-Temporal Gaussian Scene Graph for 4D Cooperative Driving Reconstruction](https://en.papernotes.org/NeurIPS2026/autonomous_driving/one_world_dual_timeline_decoupled_spatio-temporal_gaussian_scene_graph_for_4d_co/)
- [\[NeurIPS 2026\] Scaling Curriculum Learning For Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/scaling_curriculum_learning_for_autonomous_driving/)
- [\[NeurIPS 2026\] ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving](reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio.md)

</div>

<!-- RELATED:END -->
