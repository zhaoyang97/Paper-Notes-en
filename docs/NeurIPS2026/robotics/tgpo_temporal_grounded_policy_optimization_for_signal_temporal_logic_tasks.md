---
title: >-
  [Paper Note] TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks
description: >-
  [NeurIPS 2026][Robotics][Signal Temporal Logic] TGPO proposes a hierarchical reinforcement learning framework that decomposes Signal Temporal Logic (STL) specifications into sequenced subgoals with invariant constraints, grounds temporal variables via critic-guided Metropolis-Hastings Bayesian sampling, and trains low-level time-conditioned policies with dense stage-wise rewards, outperforming existing RL baselines by an average of 31.6% in success rate across diverse high-di…
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Signal Temporal Logic"
  - "Reinforcement Learning"
  - "Temporal Grounding"
  - "Hierarchical Policy Optimization"
  - "Markov Decision Process"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/) for clean math rendering, diagrams, and cross-venue search.

# TGPO: Temporal Grounded Policy Optimization for Signal Temporal Logic Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2510.00225](https://arxiv.org/abs/2510.00225)  
**Code**: [https://github.com/mengyuest/TGPO](https://github.com/mengyuest/TGPO)  
**Area**: Robotics  
**Keywords**: Signal Temporal Logic, Reinforcement Learning, Temporal Grounding, Hierarchical Policy Optimization, Markov Decision Process  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/](https://en.papernotes.org/NeurIPS2026/robotics/tgpo_temporal_grounded_policy_optimization_for_signal_temporal_logic_tasks/)  

## TL;DR
TGPO proposes a hierarchical reinforcement learning framework that decomposes Signal Temporal Logic (STL) specifications into sequenced subgoals with invariant constraints, grounds temporal variables via critic-guided Metropolis-Hastings Bayesian sampling, and trains low-level time-conditioned policies with dense stage-wise rewards, outperforming existing RL baselines by an average of 31.6% in success rate across diverse high-dimensional robotic tasks.

## Background & Motivation
Signal Temporal Logic (STL) provides a rigorous and expressive formal language to specify complex spatio-temporal tasks in autonomous robotics, such as reaching designated target regions within bounded time windows while enforcing continuous safety constraints. However, applying reinforcement learning (RL) to solve continuous-time STL tasks over long horizons presents two fundamental obstacles: first, the satisfaction of an STL specification depends on the entire trajectory history, breaking the Markovian assumption foundational to standard RL algorithms; second, evaluating performance purely via terminal STL robustness scores yields an inherently sparse feedback signal, leaving exploration unguided across long execution trajectories.

Prior model-free RL methods commonly rely on heuristic state augmentations and reward shaping. For instance, $\tau$-MDP appends trajectory history segments to the state space, whereas F-MDP introduces Boolean flags to track satisfaction of subformulas. Nonetheless, these techniques remain confined to restricted STL fragments with at most two layers of temporal nesting. On the other hand, model-based RL approaches theoretically accommodate broader temporal specifications, but they suffer from accumulating dynamics simulation errors in high-dimensional and non-smooth physical systems such as quadrupeds and quadrotors, while planning via Monte Carlo Tree Search (MCTS) or action sampling quickly becomes computationally intractable.

The core tension underlying these difficulties is that temporal operators in STL (e.g., $F_{[0, T]}$) specify only a continuous feasible time interval for reaching targets rather than discrete, grounded time instances, preventing the specification from being decomposed into sequential subgoals equipped with stage-wise dense rewards. **The core idea of this paper is to ground unresolved temporal variables into concrete timestamps, transforming complex nested STL tasks into a sequence of ordered reach-and-stay subgoals subject to invariant safety constraints, and simultaneously optimizing high-level critic-guided Bayesian time sampling and low-level time-conditioned policies.**

## Method

### Overall Architecture
The TGPO framework operates as a two-level hierarchical loop comprising high-level Temporal Grounding and low-level Policy Optimization. At the high level, an STL formula is first flattened in a top-down manner into a sequence of reachability/invariance subgoals and safety invariant constraints governed by temporal variables. A Metropolis-Hastings sampler guided by the learned PPO value network (Critic) proposes promising time variable allocations. At the low level, a goal-conditioned policy network receives the augmented state and time allocation, navigating sequentially through subgoals while maintaining safety constraints under the guidance of dense stage-wise rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Complex Nested STL Specification ϕ<br/>Continuous intervals and predicates"] --> B["Top-Down STL Subgoal Decomposition<br/>Flattened subgoals and invariant constraints"]
    B --> C["High-Level Critic-Guided Bayesian Time Allocation<br/>Uniform + M-H sampling + Elite replay buffer"]
    C --> D["Temporal Grounded State Augmentation & Certificates<br/>Discrete progression (x, τ, p_prev, p, r, χ)"]
    D --> E["Low-Level Time-Conditioned PPO Policy & Rewards<br/>Stage-wise dense rewards + Terminal robustness"]
    E -->|Feedback V_ψ(s0, t)| C
```

### Key Designs

**1. Top-Down STL Subgoal and Invariant Decomposition: Flattening Abstract Logic into Parametric Temporal Primitives**
To bypass the intractability of directly optimizing policies over deeply nested logical operators, TGPO introduces a recursive decomposition procedure that decomposes any STL specification (without disjunctions or infinite-horizon $G(F)$ structures) into two primitive subtask types: reachability tasks $\operatorname{Reach}(\mu, \tau)$ requiring predicate satisfaction $\mu(\sigma(\tau)) \ge 0$ at time instant $\tau$, and invariance tasks $\operatorname{Inv}(\mu, W)$ enforcing $\mu$ across an interval $W$. Starting from the root task $\operatorname{Reach}(\phi, 0)$, the algorithm flattens nested temporal operators by propagating time variables down the syntax tree until all leaf tasks consist of atomic propositions $\mu$ or their negations $\neg\mu$. Positive atomic propositions are converted into $N_g$ subgoals $\phi_i^g$ (reach or stay) sorted by starting time, while negated propositions form $N_c$ safety invariant constraints $\phi_j^c$. This explicit decomposition converts arbitrary continuous-time logic into a structured task sequence parameterized by a discrete temporal vector $\mathbf{t}$.

**2. State Augmentation and Two-Stage Progression Certificate: Preserving Markovian Dynamics with Exact Subgoal Transitions**
To restore the Markov property compromised by history-dependent temporal evaluations, TGPO constructs an augmented state tuple $s = (x, \tau, p_{prev}, p, r, \chi)$. Here, $x$ represents the robot state, $\tau$ denotes the simulation time step, $p \in \{0, \dots, N_g\}$ tracks the index of the currently active subgoal, $p_{prev}$ records the previous step's progress, and $\chi \in \{0, 1\}^{N_c}$ records the satisfaction status of all invariant constraints. Crucially, a discrete certificate variable $r \in \{0, 1, 2\}$ is designed to handle both instantaneous reaching and interval-holding ($F G$) conditions:
$$
h(r, x', \tau', p') = \begin{cases}
0, & \text{if } r = 2 \\
1, & \text{if } \underline{t}_{p'}^g \neq \bar{t}_{p'}^g \land \tau' = \underline{t}_{p'}^g \land \mu_{p'}^g(x') \ge 0 \\
2, & \text{if } (r = 1 \lor \underline{t}_{p'}^g = \bar{t}_{p'}^g) \land (\tau' = \bar{t}_{p'}^g \land \mu_{p'}^g(x') \ge 0) \\
r, & \text{otherwise}
\end{cases}
$$
For instantaneous goals where $\underline{t}^g = \bar{t}^g$, reaching the predicate directly triggers $r'=2$, incrementing progress $p'=p+1$. For interval-staying tasks over $[\underline{t}^g, \bar{t}^g]$, the agent must satisfy the predicate at entry $\tau' = \underline{t}^g$ to set $r=1$, and maintain it until exit $\tau' = \bar{t}^g$ to obtain $r=2$, ensuring sound temporal transitions without unbounded historical tracking.

**3. Stage-Wise Dense Reward Formulation: Guiding Multi-Stage Convergence with Invariant Penalties**
Once subgoals are anchored to concrete temporal intervals, the agent no longer relies on sparse terminal robustness. Instead, TGPO provides informative, dense per-step feedback throughout execution:
$$
R(s) = \lambda_1 R_{dist} + \lambda_2 R_{progress} + \lambda_3 R_{success} + \lambda_4 R_{inv}
$$
where $R_{dist} = \mu_p^g(x)$ supplies local geometric shaping toward the current active subgoal (and bounds the agent within the region during holding windows); $R_{progress} = \mathbb{1}(p_{prev} \ne p)$ delivers a positive step reward whenever a subgoal certificate is fulfilled; $R_{success} = \mathbb{1}(p = N_g \land \chi = \mathbf{1})$ grants a task-completion reward if all subgoals are satisfied without any safety violations; and $R_{inv} = \mathbb{1}(\chi_k = 0)$ penalizes collisions with invariant constraints. Terminal STL robustness $\rho(\sigma, 0, \phi)$ is appended at the final step to align policy optimization strictly with formal semantics.

**4. Critic-Guided Bayesian Metropolis-Hastings Temporal Allocation: Navigating Feasible Temporal Manifolds**
Uniform random sampling over high-dimensional temporal combinations wastes excessive training effort on dynamically infeasible plans (e.g., demanding excessive speed between distant targets). TGPO leverages the value network $V_\psi(s_0, \mathbf{t})$ learned during PPO updates as an energy proxy for temporal validity. Using $\exp(V_\psi(s_0, \mathbf{t}))$ as the unnormalized target distribution, a discrete Metropolis-Hastings random walk perturbs individual temporal dimensions along discrete grids, accepting proposals with probability $\alpha = \min(1, \exp(Q_{new} - Q_{current}))$. To mitigate early-stage value inaccuracies and avoid premature convergence to local modes, TGPO balances exploration and exploitation with a tripartite batch composition: $\eta_{uniform} = 0.4$ uniformly sampled time vectors, $\eta_{mcmc} = 0.5$ M-H generated samples, and $\eta_{elite} = 0.1$ elite samples retained in a replay buffer based on historical STL robustness.

### A Worked Example
Consider the compound specification $\phi = F_{[a, b]}(\mu_1 \land G_{[a_2, b_2]}\mu_2 \land F_{[a_3, b_3]}\mu_3) \land G_{[c, d]}\neg\mu_0$:
1. **Decomposition**: The outer temporal operator introduces variable $\tau \in [a, b]$, yielding $\operatorname{Reach}(\phi_0, \tau)$ and invariant $\operatorname{Inv}(\neg\mu_0, [c, d])$. Recursively expanding $\phi_0$ introduces inner variable $\tau' \in [a_3, b_3]$, yielding three sequenced subgoals: reach $\mu_1$ at $\tau$, stay in $\mu_2$ throughout $[\tau+a_2, \tau+b_2]$, and reach $\mu_3$ at $\tau+\tau'$, alongside an obstacle avoidance constraint over $[c, d]$.
2. **Temporal Grounding**: Suppose high-level M-H sampling produces grounded timestamps $\mathbf{t} = (\tau=35, \tau'=40)$ with intervals $[a_2, b_2] = [10, 25]$. The subgoals instantiate into concrete milestones: reach $\mu_1$ at $t=35$; remain inside $\mu_2$ during $t \in [45, 60]$; and hit $\mu_3$ at $t=75$.
3. **Execution**: The low-level policy starts with $p=0$, driven by distance reward to $\mu_1$. At $t=35$, touching $\mu_1$ sets certificate $r=2$, advancing progress to $p=1$. The reward immediately redirects the agent toward $\mu_2$. Reaching $\mu_2$ at $t=45$ sets $r=1$; staying until $t=60$ sets $r=2$, advancing progress to $p=2$, which then steers the agent to $\mu_3$ while incurring penalties if $\mu_0$ is violated.

### Loss & Training
The low-level policy is trained using Proximal Policy Optimization (PPO). The policy network $\pi_\theta(a|s, \mathbf{t})$ and value network $V_\psi(s, \mathbf{t})$ are parameterized by 3-layer MLPs with 512 hidden units, ingesting concatenated state and temporal vectors. We employ the Adam optimizer with a learning rate of $3 \times 10^{-4}$, weight decay of 0.1, and gradient norm clipping of 0.5. Environments are simulated in parallel (512 environments) in JAX/Brax across 1000 to 4000 epochs. During inference, candidate time allocations are ranked by evaluating the Critic at the initial state $V_\psi(s_0, \mathbf{t})$, selecting the single best allocation for policy rollout without requiring trajectory rollouts or terminal robustness score queries.

## Key Experimental Results

### Main Results
Experiments were conducted across five benchmark environments: 2D Linear point-mass, 4D Unicycle, 7-DoF Franka Panda manipulator, 12D Quadrotor, and 29D Ant quadruped locomotion. For each benchmark, 10 distinct STL specifications were evaluated across 7 random seeds (512 initial states per seed), comparing against RNN, CEM, Grad, $\tau$-MDP, and F-MDP.

Quantitative comparison of task success rates (%):

| Environment | State / Action Dim | Best Baseline | Best Baseline Rate (%) | TGPO (Base) | TGPO* (Bayesian) | TGPO* Improvement over Best Baseline |
|---|---|---|---|---|---|---|
| Linear | 2D / 2D | $\tau$-MDP | 84.11 | 80.33 | **87.53** | +3.42% |
| Unicycle | 4D / 2D | $\tau$-MDP | ~52.3 | ~78.0 | **84.20** | +31.9% |
| Franka Panda | 7D / 7D | Grad | ~62.5 | ~71.4 | **79.80** | +17.3% |
| Quadrotor | 12D / 4D | Grad | < 10.0 | ~75.2 | **86.46** | +76.5% |
| Ant | 29D / 8D | CEM | < 10.0 | ~48.6 | **61.57** | +51.6% |
| **Average** | - | - | - | - | - | **+31.6% (Relative Lead)** |

In high-dimensional and non-differentiable settings (Quadrotor and Ant), all prior baselines collapse below 10% success rate due to gradient instabilities and dimensional exploration bottlenecks. In contrast, TGPO* achieves 86.46% on Quadrotor and 61.57% on Ant.

### Ablation Study
Extensive ablations were performed in the Linear environment across all 10 STL tasks (mean ± std over 7 random seeds):

1. **Sampling Strategy Ablation (Table 1a)**:

| Variant | Random Sampling | Bayesian M-H | Elite Buffer | Test Success Rate (%) | Findings |
|---|---|---|---|---|---|
| Ours (Random) | ✓ | - | - | 80.33 ± 8.84 | Broad exploration but slow convergence |
| OursBay | - | ✓ | - | 53.79 ± 7.99 | Trapped in local minima due to early critic bias |
| OursElite | - | - | ✓ | 61.49 ± 10.02 | Lacks diversity when elite pool is underpopulated |
| OursmixBay | ✓ | ✓ | - | 81.18 ± 9.72 | Combining uniform exploration stabilizes M-H |
| OursmixElite | ✓ | - | ✓ | 86.62 ± 8.67 | Retaining best historical solutions boosts success |
| OursBayElite | - | ✓ | ✓ | 81.04 ± 11.00 | Vulnerable without uniform exploratory backbone |
| **Ours\* (Hybrid)** | **✓** | **✓** | **✓** | **88.99 ± 9.60** | **Optimal synergy of exploration, hill-climbing, and replay** |

2. **State Augmentation and Reward Shaping Ablation (Table 1b)**:

| State Input | Reward Terms | Test Success Rate (%) | Performance Delta | Analysis |
|---|---|---|---|---|
| $t + \text{flags}$ | STL robustness only | 11.73 ± 2.67 | -77.26% | Sparse reward severely hinders exploration |
| $t + \text{flags}$ | STL + Invariant (Inv) | 46.85 ± 10.53 | -42.14% | Safety penalties alone lack goal-directed drive |
| $t + \text{flags}$ | STL + Inv + Progress (Prog) | 49.80 ± 7.72 | -39.19% | Marginal gain without continuous geometric guidance |
| $t + \text{flags}$ | STL + Inv + Distance (Dist) | 84.59 ± 7.88 | -4.40% | Distance shaping provides the primary driving signal |
| $\emptyset$ (No aug) | STL + Inv + Dist | 11.43 ± 3.48 | -77.56% | Broken Markov property causes catastrophic failure |
| $t$ (Time only) | STL + Inv + Dist | 47.51 ± 7.86 | -41.48% | Missing subgoal flags causes phase confusion |
| **Ours\* (Full)** | **All 4 reward terms** | **88.99 ± 9.60** | **Baseline** | **Complete state augmentation matches dense rewards** |

### Key Findings
- **Distance shaping is the primary performance driver**: Transitioning from sparse STL feedback to stage-wise distance rewards yields a dramatic +72.86% jump (11.73% to 84.59%), confirming that spatial blindness is the primary bottleneck in long-horizon STL tasks.
- **Robustness across expanding task horizons**: When horizon length scales from $T=50$ to $T=1000$, conventional RL baselines ($\tau$-MDP, F-MDP, RNN) experience severe degradation towards near-zero success, whereas TGPO maintains consistently high success rates.
- **Competitive training overhead**: Leveraged by vectorized JAX execution, TGPO* trains 1.96× to 6.11× faster than RNN and reduces training runtime by 20.8% to 35.8% compared to evolutionary CEM search.

## Highlights & Insights
- **Dual-purpose Critic as a search prior**: Utilizing the standard PPO Critic as an energy distribution proxy for Metropolis-Hastings sampling avoids learning a separate surrogate optimizer, creating an elegant zero-overhead high-level planner.
- **Emergence of multi-modal execution**: As evidenced by Ant navigation heatmaps, the Critic network reveals two disjoint high-value modes representing alternative topological paths (visiting region A1 then A2 vs. A2 then A1), allowing a single policy network to execute diverse behaviors under different temporal conditionings.
- **Decoupled formal temporal representation**: The concept of grounding temporal intervals into conditioning parameters provides a general blueprint that can be seamlessly extended to flow matching or diffusion-based motion planners.

## Limitations & Future Work
- **Logic operator coverage**: The present formulation handles conjunctions and bounded temporal operators but does not natively support disjunctive branching ($\lor$) or unbounded liveness properties such as $G(F\dots)$.
- **Temporal dimensionality scaling**: The empirical validation scales up to 5 temporal variables; higher-order nested specifications may challenge the mixing time of MCMC sampling.
- **Formal safety guarantees**: While empirical satisfaction is exceptionally high, the framework does not provide mathematical reachability verification or control barrier guarantees in the event of out-of-distribution temporal proposals.

## Related Work & Insights
- **vs $\tau$-MDP / F-MDP**: Prior RL methods augment states with raw history or static propositional flags, restricting them to at most two temporal layers under sparse rewards. TGPO decomposes general nested formulas into sequenced subgoals with stage-wise dense feedback.
- **vs Model-Based RL (He et al.)**: Model-based methods rely on neural dynamics rollouts and tree search, accumulating compounding modeling errors on contact-rich robotics (Ant). TGPO's model-free time-conditioned formulation handles complex nonlinear dynamics seamlessly.
- **vs Differentiable STL Optimization (Grad / Leung et al.)**: Gradient-based methods backpropagate smooth robustness through physics simulators, failing on non-smooth contact mechanics. TGPO relies purely on PPO trial-and-error interactions, delivering superior generalizability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a principled hierarchical temporal grounding paradigm for general nested STL tasks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous benchmark evaluation across 5 robot dynamics, 10 specifications each, with detailed sampling and reward ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically crisp problem formulation and transparent algorithmic details.
- Value: ⭐⭐⭐⭐⭐ Provides a practical and scalable foundation for integrating formal logic specifications into deep reinforcement learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SAGAS: Semantic-Aware Graph-Assisted Stitching for Offline Temporal Logic Planning](https://en.papernotes.org/NeurIPS2026/robotics/sagas_semantic-aware_graph-assisted_stitching_for_offline_temporal_logic_plannin/)
- [\[NeurIPS 2026\] TGPO: Trace-Guided Policy Optimization for Robot Task Planning via Verifiable Subgoal Generation](https://en.papernotes.org/NeurIPS2026/robotics/tgpo_trace-guided_policy_optimization_for_robot_task_planning_via_verifiable_sub/)
- [\[NeurIPS 2026\] Doob-Based Generative Policy Optimization](https://en.papernotes.org/NeurIPS2026/robotics/doob-based_generative_policy_optimization/)
- [\[NeurIPS 2026\] Reverse to Advance: Teleoperation-Cost Effective Hard Policy Learning from Reversed Easy Tasks](https://en.papernotes.org/NeurIPS2026/robotics/reverse_to_advance_teleoperation-cost_effective_hard_policy_learning_from_revers/)
- [\[ICCV 2025\] Spatial-Temporal Aware Visuomotor Diffusion Policy Learning](https://en.papernotes.org/ICCV2025/robotics/spatial-temporal_aware_visuomotor_diffusion_policy_learning/)

</div>

<!-- RELATED:END -->
