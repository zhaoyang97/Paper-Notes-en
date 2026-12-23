---
title: >-
  [Paper Note] PlatoLTL: Scaling LTL-Guided Multi-Task RL
description: >-
  [ICLR 2027][Reinforcement Learning][Linear Temporal Logic] PlatoLTL augments LTL-guided multi-task RL backbones with per-predicate parameter embeddings and adaptive, persistence-gated potential-based reward shaping, lifting robotic manipulation success from near zero to 75.7%–97.1%.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Linear Temporal Logic
  - Multi-Task RL
  - Reward Shaping
date: 2026-12-19
content_hash: 7b753b41d1bb21b7
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/platoltl_scaling_ltl-guided_multi-task_rl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/platoltl_scaling_ltl-guided_multi-task_rl/) for clean math rendering, diagrams, and cross-venue search.

# PlatoLTL: Scaling LTL-Guided Multi-Task RL

**Conference**: ICLR 2027  
**arXiv**: [2601.22891](https://arxiv.org/abs/2601.22891)  
**OpenReview**: [https://openreview.net/forum?id=9TMSyfAu2T](https://openreview.net/forum?id=9TMSyfAu2T)  
**Area**: Reinforcement Learning  
**Keywords**: Linear Temporal Logic, Multi-Task RL, Potential-Based Reward Shaping, Parameterized Predicates, Robotic Control  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/platoltl_scaling_ltl-guided_multi-task_rl/](https://en.papernotes.org/ICLR2027/reinforcement_learning/platoltl_scaling_ltl-guided_multi-task_rl/)  

## TL;DR
PlatoLTL is a backbone-agnostic framework that equips LTL-guided multi-task RL methods with per-predicate parameter embeddings and unbiased, persistence-gated potential-based reward shaping (P2BRS), scaling zero-shot LTL policies to high-dimensional robotics tasks and raising Franka manipulation success rates from near zero to 75.7%–97.1%.

## Background & Motivation
Linear temporal logic (LTL) offers a precise, verifiable formal language for expressing long-horizon, non-Markovian objectives—including safety, reachability, recurrence, and persistence—making it especially attractive for safety-critical control settings without massive pretraining datasets. Recent multi-task LTL backbones such as LTL2Action, DeepLTL, and StructLTL encode LTL specifications into a shared task representation space to achieve zero-shot generalization across unseen formula structures. However, these methods are mostly validated in low-dimensional, discrete abstractions with a small fixed set of atomic propositions; once moved to high-dimensional continuous robotics domains such as manipulation or multi-drone navigation, propositions naturally carry continuous parameters (e.g., object colors, 3D target coordinates, or end-effector orientations), exposing two major bottlenecks.

The first bottleneck is representation learning. Existing backbones assume a discrete vocabulary of proposition tokens. Handling continuous parameters by binning scales polynomially in resolution and exponentially in dimension while forcing each bin embedding to be learned from scratch; conversely, concatenating parameters to environment observations or modulating state features via FiLM (as in SIAMS) forces the policy to learn brittle cross-associations between symbolic propositions in the goal embedding and continuous parameters in the state embedding. The second bottleneck is exploration efficiency: LTL rewards are typically sparse, firing only upon full task satisfaction or violation. In high-dimensional tasks involving conjunctive subgoals—such as two drones reaching distinct 3D positions simultaneously or a robot arm grasping a cube before carrying it—unguided exploration almost never discovers valid subgoal transitions, while automaton-level potential shaping remains constant in the environment state and provides zero gradient inside each subgoal.

Rather than replacing existing LTL backbones, this work injects parametric structure directly into the goal representation and coarse domain priors into an unbiased shaping potential. **Core idea: model LTL atomic propositions as parameterized instances of shared atomic predicates embedded directly into the goal space via lightweight per-predicate MLPs, and construct an unbiased sequence-conditioned potential function (P2BRS) with adaptive robustness calibration and persistence gating to guide exploration in high-dimensional multi-task RL.**

## Method

### Overall Architecture
PlatoLTL is a backbone-agnostic augmentation framework (evaluated primarily with StructLTL and additionally validated with LTL2Action) that takes environment observations and a parameterized LTL specification as input and produces a multi-task policy generalizing zero-shot across both formula structures and predicate parameters. Given a specification, the system constructs its limit-deterministic Büchi automaton (LDBA) and extracts a reach-avoid sequence of Boolean subgoals via depth-first search (DFS). On the representation side, the Plato embedding module replaces the backbone's discrete token lookup with lightweight per-predicate MLPs that map continuous parameters directly into the proposition embedding space. On the training-reward side, P2BRS normalizes coarse per-predicate robustness priors into $[-1, 1]$ via online adaptive scale calibration, composes them into DNF Boolean formula robustness with persistence gating, and forms a sequence-conditioned potential function to densify the backbone's sparse reward without biasing the optimal policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["Parameterized LTL Spec + Env State"] --> LDBA["LDBA Construction & DFS<br/>Reach-Avoid Sequence β±"]
    LDBA --> EMB["Plato Embedding Module<br/>Per-Predicate Lightweight MLPs"]
    EMB --> POL["Backbone Sequence Encoder & Policy<br/>StructLTL / LTL2Action"]
    subgraph P2BRS["P2BRS Unbiased Shaping (Training Only)"]
        direction TB
        CAL["Bounded Robustness & Adaptive Calibration<br/>Online Quantile Scale Tracking"] --> GATE["Persistence Gating<br/>Two-Stage Conjunctive Aggregation"]
        GATE --> POT["Sequence-Conditioned Potential<br/>Reach/Avoid Difference + Zero Terminal"]
    end
    LDBA --> CAL
    POT -->|Shaped Reward r_aug| POL
    POL --> OUT["Zero-Shot Multi-Task Policy π"]
```

### Key Designs

**1. Plato Embedding Module: Injecting Predicate Parameters Directly into Goal Embeddings**

Existing LTL backbones rely on a learned lookup table mapping discrete proposition IDs to $n_\phi$-dimensional vectors, which breaks down under continuous task parameters because discretization destroys smoothness and state-side concatenation decouples parameters from their symbolic roles. PlatoLTL instead assumes every proposition is instantiated from a shared set of known atomic predicates $\mathit{Pred}$, written $\mathsf{p} = \mathsf{f}(x_{\mathsf{f}})$ with fixed parameters $x_{\mathsf{f}} \in \mathbb{R}^{n_{\mathsf{f}}}$ (naturally subsuming unparameterized propositions as singleton spaces).

The Plato embedding module replaces the discrete lookup table with one tiny MLP per predicate, $\phi_{\mathsf{f}} : \mathbb{R}^{n_{\mathsf{f}}} \to \mathbb{R}^{n_\phi}$ (a single 32-unit ReLU hidden layer outputting 32-dimensional embeddings). This inductive bias encourages the network to organize each predicate's instances into a smooth, low-dimensional geometry inside the goal embedding space, enabling zero-shot generalization to unseen parameter values. Because each MLP has only 1,120–1,184 parameters, the entire module accounts for less than 0.4% of the full policy network across all tested environments.

**2. Bounded Robustness & Adaptive Calibration: Turning Coarse Priors into an Automatic Curriculum**

To accelerate exploration without offline demonstrations, P2BRS associates each predicate with a coarse robustness prior $\hat{g}_{\mathsf{f}}(s, x_{\mathsf{f}})$ indicating closeness to satisfaction (for example, negated distance between the gripper and the target cube for $\mathsf{has}(obj)$), and enforces sign consistency with the true labeling function $L_{\mathsf{f}}$ by clamping satisfied states above $+\delta$ and unsatisfied states below $-\delta$. Unlike quantitative semantics such as STL—which require exact boundary-aligned robustness metrics and bias optimization toward expected robustness—taking the sign from $L_{\mathsf{f}}$ allows rough domain priors to work safely, and predicates lacking priors can simply use $\pm\infty$.

To keep potential-based reward shaping (PBRS) bounded and make heterogeneous predicates commensurable across physical units, raw robustness values are compressed into $[-1, 1]$ via:

$$
\rho_{\mathsf{f}}(s, x_{\mathsf{f}}) = \frac{g_{\mathsf{f}}(s, x_{\mathsf{f}})}{\kappa_{\mathsf{f}}\tilde{g}_{\mathsf{f}} + |g_{\mathsf{f}}(s, x_{\mathsf{f}})|}
$$

Here the initial scale $\tilde{g}_{\mathsf{f}}$ is set to the $q_g$-quantile of the first $n_g$ active samples, while the scale factor $\kappa_{\mathsf{f}}$ is updated online via a log-space exponential moving average (rate $\lambda_\kappa$, clipped to $[\kappa_{\min}, \kappa_{\max}]$) over a sliding window of the $n_\kappa$ most recent normalized magnitudes, frozen within each episode to preserve potential telescoping. Early in training, distant trajectories produce a large $\kappa_{\mathsf{f}}$ for broad global guidance; as the policy approaches the decision boundary, $\kappa_{\mathsf{f}}$ automatically shrinks to provide sharper local gradients, acting as a self-tuning curriculum.

**3. Persistence Gating: Resolving Dynamics-Induced Ordering in Heterogeneous Conjunctions**

Subgoals extracted from an LDBA are Boolean formulae in disjunctive normal form (DNF). Standard quantitative aggregation applies $\min$ over literals in a conjunction and $\max$ over clauses. While adequate for homogeneous conjunctions (e.g., two drones flying to separate targets), plain $\min$ fails on heterogeneous conjunctions with implicit temporal ordering imposed by dynamics: for $\mathsf{has}(obj) \land \mathsf{pos}(x,y,z)$, the arm must first grasp the cube and then carry it to $(x,y,z)$, whereas plain $\min$ pulls the gripper toward the midpoint between the cube and the target, leaving grasping to chance.

PlatoLTL annotates each predicate with a binary prior indicating whether it is persistent—meaning its satisfaction naturally carries over while pursuing other literals (e.g., $\mathsf{has}$ is persistent, whereas $\mathsf{pos}$ and $\mathsf{rot}$ are not). Persistence gating splits the unsatisfied interval $[-1, 0)$ at $-\sigma$ ($\sigma \in (0, 1)$): letting $h_k(s)$ and $t_k(s)$ denote the minimum robustness over persistent and non-persistent literals in clause $c_k$, the first stage occupies $[-1, -\sigma)$ and tracks only $h_k$, the second stage occupies $[-\sigma, 0)$ and tracks only $t_k$, and satisfied clauses revert to plain $\min$:

$$
a \wedge_\sigma b = \begin{cases} -\sigma + (1-\sigma)a & \text{if } a < 0, \\ \sigma b & \text{if } a \ge 0 > b, \\ \min(a,b) & \text{otherwise}, \end{cases} \qquad \rho_\beta(s) = \max_k \big(h_k(s) \wedge_\sigma t_k(s)\big)
$$

Because every second-stage state scores strictly higher than every first-stage state, the shaping signal guides the agent to satisfy persistent literals first and maintain them while solving the rest—without altering the optimal policy of the underlying LTL task.

**4. Sequence-Conditioned Potential Function: Unbiased Reach-Avoid and Persistence Guidance**

Viewing PBRS as an a priori value-function initialization, P2BRS defines the potential over an extracted $n$-step reach-avoid sequence $\boldsymbol{\beta}_{\pm} = ((\beta_i^+, \beta_i^-))_{i=0}^{n-1}$ using the current reach and avoid formulae:

$$
\Phi_\beta(s, \boldsymbol{\beta}_{\pm}) = r_{\mathrm{rch}}\,\rho_{\beta_0^+}(s) - r_{\mathrm{avd}}\,\rho_{\beta_0^-}(s)
$$

and forms the augmented reward $r_{\mathrm{aug}}^\varphi = r^\varphi + \gamma \Phi(s', q'^\varphi) - \Phi(s, q^\varphi)$ (directly reusing the training sequence for sequence-conditioned backbones like StructLTL). To prevent finite-horizon early terminations (task completion, violation, or collisions) from introducing a bias term $\gamma^T \Phi(s_T)$, P2BRS overrides $\Phi = 0$ at all terminal states regardless of outcome. For persistence ($\mathsf{F}\mathsf{G}$) specifications containing an $\varepsilon$-transition ($\beta_0^+ = \varepsilon$), which has no geometric robustness of its own, P2BRS sets $\rho_{\beta_0^+}(s) = \rho_{\beta_1^+}(s)$ so the agent is guided into the property that must hold persistently after the jump.

### A Worked Example
Consider the manipulation task $\mathsf{F}(\mathsf{has}(\text{red}) \land \mathsf{pos}(x_0, y_0, z_0))$. The LDBA yields a one-step reach subgoal $\beta_0^+ = \mathsf{has}(\text{red}) \land \mathsf{pos}(x_0, y_0, z_0)$. On the policy side, the Plato embedding module maps the red RGB vector through $\phi_{\mathsf{has}}$ and the 3D coordinates through $\phi_{\mathsf{pos}}$ into 32-dimensional embeddings consumed by StructLTL. During training, before the cube is grasped ($h_k < 0$), persistence gating confines $\rho_{\beta_0^+}$ to $[-1, -0.5)$ and tracks only the negated gripper-to-cube distance, while adaptive calibration tightens the $\mathsf{has}$ scale toward $\sim 0.1$ for fine grasping guidance. Once the gripper secures the red cube ($h_k \ge 0$), the potential enters $[-0.5, 0)$ and switches to tracking the $\mathsf{pos}$ distance, smoothly steering the arm to carry the cube to $(x_0, y_0, z_0)$.

### Loss & Training
All policies are trained in JAX and MuJoCo XLA (MJX) using PPO with Adam (learning rate $5\times 10^{-4}$, discount $\gamma = 0.995$ for continuous environments and $0.99$ for discrete, 2,048 parallel environments, $1\times 10^8$ interactions for Go1/X2Drones/FalloutWorld and $5\times 10^8$ for FrankaCubesEnv). StructLTL follows a shared 7-stage curriculum progressing from single-proposition reach tasks to conjunctions, narrow/wide avoidance, multi-step sequences, and reach-stay tasks (advancing once the 512-episode moving success rate reaches $\ge 0.95$). P2BRS uses identical hyperparameters across all environments: $r_{\mathrm{rch}}=0.4$, $r_{\mathrm{avd}}=0.1$, $\sigma=0.5$, $q_g=q_\kappa=0.1$, $n_g=n_\kappa=131{,}072$, $\lambda_\kappa=0.03$, and $\kappa \in [0.1, 10.0]$.

## Key Experimental Results

### Main Results
Evaluations span four newly introduced parameterized-predicate benchmarks (StructLTL backbone, 10 seeds, 512 episodes per specification, 2,000-step horizon): quadruped color-zone navigation (`Go1RGBZoneEnv`), dual-quadcopter 3D navigation (`X2DronesEnv`, featuring homogeneous conjunctions $\mathsf{pos}_i \land \mathsf{pos}_j$), 7-DOF manipulator pick-and-place (`FrankaCubesEnv`, featuring heterogeneous conjunctions $\mathsf{has}_i \land \mathsf{pos}_j \land \mathsf{rot}_k$), and a discrete radiation grid (`FalloutWorld`). The table below summarizes finite-horizon success-rate ranges and hardest-task metrics (Table 1) alongside infinite-horizon accepting-state visits (Table 3):

| Environment / Task | Metric | Discretize | Concatenate | SIAMS | Plato | Plato + P2BRS |
|---|---|---|---|---|---|---|
| Go1RGBZoneEnv ($\varphi_1$–$\varphi_8$) | Success Rate Range (%) ↑ | 3.1–97.9 | 83.0–99.2 | 64.1–98.8 | 94.9–99.7 | **95.5–99.6** |
| Go1RGBZoneEnv ($\varphi_8$ hardest) | Success (%) / Steps ↓ | 3.1 / N/A | 83.0 / 649.6 | 64.1 / 912.7 | 94.9 / 352.6 | **95.5 / 343.4** |
| X2DronesEnv ($\varphi_9$–$\varphi_{16}$) | Success Rate Range (%) ↑ | 0.0–26.8 | 0.0–22.9 | 0.0–37.4 | 37.5–94.3 | **84.4–96.2** |
| X2DronesEnv ($\varphi_{12}$ conjunction) | Success (%) / Steps ↓ | 0.0 / N/A | 0.0 / N/A | 0.0 / N/A | 37.5 / 828.1 | **85.9 / 571.4** |
| FrankaCubesEnv ($\varphi_{17}$–$\varphi_{24}$) | Success Rate Range (%) ↑ | 0.0–0.0 | 0.0–0.0 | 0.0–0.0 | 0.0–14.4 | **75.7–97.1** |
| FrankaCubesEnv ($\varphi_{17}$ / $\varphi_{22}$) | Success Rate (%) ↑ | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 14.4 / 0.1 | **97.1 / 75.7** |
| FalloutWorld ($\varphi_{25}$–$\varphi_{32}$) | Success Rate Range (%) ↑ | 71.2–99.7 | 46.2–98.5 | 1.0–70.1 | **85.5–99.9** | 85.4–99.8 |
| FrankaCubesEnv Infinite ($\psi_{16}$ cycle) | Avg. Visits ↑ | 0.0 | 0.0 | 0.0 | 0.0 | **39.4** |

### Ablation Study
Appendix N systematically ablates embedding geometry, backbone generality, and P2BRS components:

| Config / Ablation | Environment | Key Metric / Behavior | Note |
|---|---|---|---|
| Full: Plato + P2BRS | FrankaCubesEnv | **75.7%–97.1%** success; $\mathsf{pos}$/$\mathsf{has}$ $\mathrm{PR}=2.6/2.5$ | Full model learns smooth low-dim predicate manifolds and converges cleanly |
| w/o P2BRS (Plato only) | FrankaCubesEnv | Drops to **0.0%–14.4%**; $\mathsf{has}$ $\mathrm{PR}$ collapses to 1.1 | Representation bias alone cannot overcome sparse grasping exploration |
| w/o Persistence Gating (plain min/max) | FrankaCubesEnv | Flatlines at ~**10%** success | Solves position/rotation $\varphi_{17}$ only; fails all pick-and-place tasks |
| w/o Adaptive Calibration ($\kappa\tilde{g}=1$) | FrankaCubesEnv | Markedly slower convergence, lower plateau, longer episodes | True $\mathsf{has}$ scale is ~0.1; freezing at 1 flattens grasping gradients |
| Automaton-Based PBRS (Icarte et al.) | X2Drones / Franka | 10M-step early lag on X2Drones; flatlines on Franka | Terminal spikes incentivize early crashes; zero state gradient inside subgoals |
| Smooth min/max Combinators | X2Drones / Franka | Negligible difference vs. hard min/max | Multi-step GAE advantage estimation already smooths alternating minimizers |
| Alternate Backbone: LTL2Action | Go1 / X2Drones | Plato beats baselines; P2BRS speeds up both | Confirms backbone-agnostic design, though Franka still requires StructLTL |
| Discretize Embedding Geometry (PCA) | Franka / Fallout | $\mathrm{PR}=29.1\text{–}30.1$ (Franka) / $28.9$ (Fallout $\mathsf{loc}$) | Spans nearly all 32 dims; memorizes independent bins rather than geometry |

### Key Findings
- **Representation and exploration are complementary**: In simpler exploration regimes (`Go1RGBZoneEnv`, `FalloutWorld`), the Plato embedding module alone reaches 94.9%–99.9% success (with P2BRS giving only a mild lift on persistence tasks $\psi_1$–$\psi_4$). In high-dimensional conjunctive robotics tasks (`X2DronesEnv`, `FrankaCubesEnv`), P2BRS is indispensable, lifting Franka success rates from 0.0%–14.4% to 75.7%–97.1%.
- **Persistence gating and adaptive calibration are both critical**: Removing persistence gating collapses Franka performance to ~10% because the arm cannot discover grasping under plain $\min$. Removing adaptive calibration happens to look benign on `X2DronesEnv` only because the calibrated $\mathsf{pos}$ scale (~0.8) sits near unity, whereas in `FrankaCubesEnv` the scales span 0.1 ($\mathsf{has}$), 0.9 ($\mathsf{pos}$), and 1.8 ($\mathsf{rot}$), making calibration vital for weighting and curriculum tightening.
- **Analytical smooth combinators are redundant under multi-step RL**: Although hard $\min/\max$ instantaneously routes gradient to a single literal, stochastic exploration and state transitions cause the active minimizer to alternate along a trajectory; GAE aggregates TD residuals over many steps, naturally producing temporal smoothing equivalent to analytical smooth t-norms.

## Highlights & Insights
- **Minimal-parameter inductive bias with large payoff**: Swapping discrete proposition lookups for tiny per-predicate MLPs (<0.4% of policy parameters) induces smooth, low-dimensional predicate manifolds (PCA participation ratio 1.0–4.8 vs. ~30 for discretization) and avoids the cross-modal binding burden of state-side concatenation or FiLM.
- **Decoupling coarse priors from policy optimality**: By anchoring robustness signs to the labeling function $L_{\mathsf{f}}$ and shaping via bounded PBRS, P2BRS eliminates STL's requirement for exact boundary metrics—allowing simple geometric proxies like gripper-to-object distance to guide complex manipulation without biasing the optimal policy.
- **Transferable shaping primitives**: The two-stage interval split for persistence gating ($[-1,-\sigma)$ vs. $[-\sigma,0)$) and log-space quantile scale calibration can be reused directly in general multi-subgoal RL and hierarchical control whenever heterogeneous sub-rewards differ in scale or obey implicit ordering.

## Limitations & Future Work
- **Known predicate vocabulary and specification granularity**: PlatoLTL generalizes across parameters of known predicates but not to unseen predicates, and its gains rely on labeling functions varying structurally with parameters; overly coarse specifications (e.g., $\mathsf{F}\mathsf{done}$) degenerate back to sparse-reward RL.
- **Manual robustness priors and persistence labels**: While bad priors cannot bias the optimal policy, crafting informative robustness surrogates for semantically complex tasks (such as deformable-object folding or tight assembly) remains non-trivial, and predicate persistence may be context-dependent in general domains.
- **Ground-truth labeling and centralized control**: The current setup assumes noiseless labeling functions, known object poses, and a centralized policy (which the authors note struggles to scale to three drones without permutation-equivariant multi-agent architectures). Promising next steps include belief-state handling for noisy perception, learning robustness metrics and labels jointly from demonstrations, automatic predicate discovery, and natural-language-to-LTL frontends.

## Related Work & Insights
- **vs StructLTL / DeepLTL / LTL2Action**: These multi-task LTL backbones generalize across formula structures via LDBA sequence or syntax-tree encoders, but assume discrete proposition vocabularies and sparse rewards; PlatoLTL plugs directly into them to unlock continuous parameter generalization and dense subgoal exploration.
- **vs SIAMS / Parameter Concatenation**: SIAMS injects parameters into observation embeddings via FiLM, which struggles in multi-task conjunctive settings to bind multiple goal propositions to their respective parameters; PlatoLTL keeps parameters inside the goal structure where they belong.
- **vs STL Quantitative Semantics / GCR / Automaton PBRS**: STL requires exact robustness metrics and shifts the objective toward expected robustness rather than satisfaction probability; GCR requires offline labeled trajectories, trains single-task policies, and uses plain $\min/\max$ without persistence gating; automaton-level PBRS (e.g., Reward Machines) has zero gradient within each environment state and suffers early crash-inducing termination spikes.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly combines per-predicate MLP goal embeddings with persistence-gated, adaptively calibrated PBRS to solve the two core scaling bottlenecks of LTL multi-task RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Introduces four diverse parameterized benchmarks, evaluates across 10 seeds with confidence intervals, and backs every claim with PCA geometry checks, dual-backbone tests, and targeted P2BRS ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, well-structured, and mathematically clear, with particularly sharp mechanistic analyses of smooth combinators and automaton PBRS termination spikes.
- Value: ⭐⭐⭐⭐⭐ Moves LTL-guided multi-task RL decisively from toy gridworlds to continuous manipulation and multi-drone control with reusable benchmarks and drop-in modules.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Empowered Agents](scaling_empowered_agents.md)
- [\[ICLR 2026\] Mixture-of-World Models: Scaling Multi-Task Reinforcement Learning with Modular Latent Dynamics](../../ICLR2026/reinforcement_learning/mixture-of-world_models_scaling_multi-task_reinforcement_learning_with_modular_l.md)
- [\[ICLR 2027\] Outperforming 1000 Euclidean Layers With Hyperbolic Contrastive RL](outperforming_1000_euclidean_layers_with_hyperbolic_contrastive_rl.md)
- [\[ICLR 2027\] Taylor Representations for Model-Free RL in Networked MDPs](taylor_representations_for_model-free_rl_in_networked_mdps.md)
- [\[ICLR 2026\] Multi-Agent Guided Policy Optimization](../../ICLR2026/reinforcement_learning/multi-agent_guided_policy_optimization.md)

</div>

<!-- RELATED:END -->
