---
title: >-
  [Paper Note] Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies
description: >-
  [ICLR 2027][Reinforcement Learning][Recurrent Policies] Interprets recurrent policy hidden states as Pontryagin co-states (value gradients), defines co-state policies encompassing modern SSMs, and introduces a critic-gradient auxiliary loss that improves co-state alignment and humanoid locomotion return.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Recurrent Policies
  - Pontryagin Minimum Principle
  - Partial Observability
date: 2026-12-19
content_hash: 12196de8f876c3e6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/) for clean math rendering, diagrams, and cross-venue search.

# Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies

**Conference**: ICLR 2027  
**arXiv**: [2605.05373](https://arxiv.org/abs/2605.05373)  
**OpenReview**: [https://openreview.net/forum?id=LZRD6K72HI](https://openreview.net/forum?id=LZRD6K72HI)  
**Code**: [https://github.com/DavidLeeftink/anonymousfornow](https://github.com/DavidLeeftink/anonymousfornow)  
**Area**: Reinforcement Learning  
**Keywords**: recurrent policies, Pontryagin minimum principle, co-state, value gradient, partially observable RL  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/](https://en.papernotes.org/ICLR2027/reinforcement_learning/hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies/)  

## TL;DR
This paper interprets the hidden state of a recurrent policy as the co-state (optimal value function gradient) in Pontryagin's minimum principle, formalizes a class of co-state policies that encompasses modern state space models and linear RNNs, and introduces an actor-critic co-state supervision loss that boosts both co-state decodability and return on nonlinear stabilization and humanoid locomotion tasks.

## Background & Motivation
In continuous control domains such as robotics and physical systems, sensor noise, delays, and missing measurements prevent any single observation from determining the underlying state. Deep reinforcement learning (RL) commonly tackles this partial observability with recurrent policies (such as LSTMs, GRUs, or structured state space models) whose hidden states compress histories of observations and actions. The standard interpretation of this hidden state is belief-state approximation: rooted in the sufficiency of the posterior belief over unobserved states, estimation and control are treated as two separable stages.

From an optimal control perspective, however, an optimal action does not require tracking the full state posterior—only the sensitivity of the optimal value function to the state, namely the value gradient. While the Hamilton-Jacobi-Bellman (HJB) equation characterizes optimality globally over the state space and underpins value-based RL, its trajectory-local counterpart—Pontryagin's minimum principle (PMP)—naturally matches a recurrent hidden state evolving forward along a controlled trajectory, yet has rarely been used to explain recurrent memory in model-free RL. Moreover, even when a recurrent architecture can theoretically realize optimal control dynamics, standard reward maximization alone may fail to induce that representation.

This paper bridges the gap by linking recurrent memory directly to the PMP co-state and exploiting the fact that the co-state coincides with the optimal value gradient along optimal trajectories. **Core idea: formalize recurrent policies whose affine hidden-state updates mirror Pontryagin co-state dynamics and whose readouts minimize the control-Hamiltonian as co-state policies, and supervise the actor's hidden state directly with the critic's observation gradient in actor-critic training.**

## Method

### Overall Architecture
The framework pairs a control-theoretic characterization of recurrent architectures with an auxiliary training objective. On the architectural side, the authors define **co-state policies (CPs)**—recurrent policies with affine hidden-state dynamics and Hamiltonian-minimizing readouts—and show in partially observable LQG and locally linearized nonlinear settings that observer filtering and adjoint control dynamics enter the same affine recurrence additively. On the algorithmic side, because the optimal co-state equals the value gradient along optimal trajectories, the method augments recurrent actor-critic (PPO) with a **co-state supervision loss** that aligns a learned linear projection of the actor's hidden state with the critic's gradient with respect to the current observation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Obs["Partial observation y_t and history"] --> CP["Co-State Policy Dynamics<br/>Affine recurrence tracks co-state h_t"]
    CP --> Readout["Hamiltonian-Minimizing Readout<br/>Maps switching function to action u_t"]
    Obs --> Critic["Recurrent Critic V_psi<br/>Computes observation gradient proxy"]
    Critic -->|stop-gradient target| Loss["Co-State Value-Gradient Loss<br/>Linear probe aligns W h_t with gradient"]
    CP --> Loss
    Readout --> Env["Environment rollout and PPO update"]
    Loss --> Env
```

### Key Designs

**1. Co-State Policy Dynamics: Aligning Affine Recurrences with Pontryagin Adjoint Equations**

For control-affine continuous dynamics $\dot{x} = f(x) + g(x)u$ and running cost $\mathcal{L}(x, u) = q(x) + c(u)$, the PMP adjoint equation $\dot{\lambda}^{\star} = -\nabla_{x}q - (\nabla_{x}\dot{x}^{\star})\lambda^{\star}$ is **affine** in the co-state $\lambda^{\star}$—nonlinearity in the environment does not require nonlinearity in the co-state update. Motivated by this structure, the authors define a co-state policy (CP) as a recurrent policy governed by:

$$\dot{h} = -b_{\theta}(y) - F_{\theta}(y, u)h, \qquad u = \arg\min_{u \in \mathcal{U}} \{c(u) + u^{\top}G_{\theta}(y)h\}$$

where $b_{\theta}, F_{\theta}, G_{\theta}$ may depend arbitrarily on the observation and action, but not on $h$. Proposition 3.3 proves that under full observability, if a full-column-rank embedding $T \in \mathbb{R}^{d_h \times d_x}$ matches the policy operators to the Hamiltonian terms and $h(t_0) = T\lambda^{\star}(t_0)$, the hidden state remains on the exact linear image $h(t) = T\lambda^{\star}(t)$ and emits optimal actions for all $t$. Under partial observability in the LQG setting, setting $h = P\hat{x}$ (with Riccati solution $P$ and Kalman estimate $\hat{x}$) yields $\dot{h} = PLy + P(A - LC - BR^{-1}B^{\top}P)P^{-1}h$, and local linearization extends this affine form to nonlinear systems. Estimation and control therefore merge additively in co-state coordinates rather than forming two separate stages.

Mapping discrete-time recurrent cells $h_t = \bar{A}_t h_{t-1} + \bar{b}_t$ onto this definition separates modern cells cleanly: standard LSTMs and GRUs fall outside the CP class because their gates depend nonlinearly on $h_{t-1}$, whereas minGRU, minLSTM, S4D, S5, LRU, S6, Mamba-2, and DeltaNet all belong to the CP class. Notably, the exact affine associativity that enables parallel scans in these modern sequence models is also the condition that makes them valid co-state dynamics.

**2. Hamiltonian-Minimizing Readout: Matching the Policy Head to the Control Cost**

Rather than choosing the actor readout layer heuristically, the CP framework treats the readout as minimizing the control-Hamiltonian $\mathcal{H}(x, \lambda, u)$ over $u \in \mathcal{U}$. Because actions enter control-affine dynamics linearly, optimal control depends on the hidden state solely through the switching function $\sigma(t) = -G_{\theta}(y)h(t)$ (equal to $-g(x, t)^{\top}\lambda(t)$ on the optimal manifold), and the control cost $c(u)$ dictates the readout architecture. Quadratic control costs $c(u) = \frac{1}{2}u^{\top}Ru$ yield an unbounded linear readout $u = -R^{-1}G_{\theta}(y)h$ (or a selective readout $C_t(y)h$ when control influence varies with state); state-only time-optimal costs yield a discontinuous bang-bang readout with a $\text{sign}(\cdot)$ activation; and $L_1$ fuel-optimal costs yield a bang-off-bang readout with a deadzone. The recurrent co-state dynamics remain unchanged across all three regimes.

**3. Co-State Value-Gradient Loss: Supervising Actor Memory with Critic Gradients**

Architectural membership in the CP class does not by itself guarantee that reward maximization discovers co-state representations. Because $\lambda^{\star}(t) = \nabla_{x}V^{\star}(x^{\star}(t))$ wherever the optimal value function is differentiable, an actor-critic agent already has a value estimator in its recurrent critic $V_{\psi}(y_t, h^c_{t-1})$. Detaching the critic hidden state $h^c_{t-1}$, the authors compute the critic's observation gradient $\hat{\lambda}_t = \nabla_{y_t}V_{\psi}(y_t, h^c_{t-1})$ as an observable proxy for the value gradient and align the actor hidden state through a learned linear projection $W \in \mathbb{R}^{d_y \times d_h}$:

$$\mathcal{L}_{\text{co-state}}(\theta, W) = \mathbb{E}_{t}\left[\,\big\|W h_t - \texttt{sg}\big[\hat{\lambda}_t\big]\big\|^2\,\right]$$

Here $\texttt{sg}[\cdot]$ is a stop-gradient operator so the auxiliary loss shapes the actor memory without distorting critic learning. Unlike an earlier cosine-similarity variant that required adding a nonlinear observation encoder into the forward path, this linear-probe loss leaves the forward architecture untouched, directly mirrors the linear embedding $h = T\lambda^{\star}$ of Proposition 3.3, and applies equally to non-CP policies such as LSTMs and GRUs.

### Loss & Training
Policies are trained with separate recurrent actor and recurrent critic networks using recurrent PPO with GAE and BPTT (extending RSL-RL). The total objective combines the clipped PPO surrogate loss, clipped value loss (coefficient 1.0), entropy bonus (coefficient 0.01), and the weighted co-state loss $c_{\text{co-state}}\mathcal{L}_{\text{co-state}}$. Training uses Adam, max gradient norm 1.0, GAE $\lambda = 0.95$, and $\epsilon_{\text{clip}} = 0.2$. The co-state weight $c_{\text{co-state}}$ is set to 0.2 on FitzHugh-Nagumo (full 500-step untruncated BPTT, $d_h = 64$, $\gamma = 1$), 0.1 on CheetahRun-V ($d_h = 256$, $\gamma = 0.99$), and 0.05 on both humanoid locomotion tasks ($d_h = 256$, $\gamma = 0.99$).

## Key Experimental Results

### Main Results
On the partially observable nonlinear FitzHugh-Nagumo stabilization task (observing only scaled voltage $v_t / 2$, with 500 ground-truth optimal trajectories solved via indirect single shooting across 10 seeds), ridge regression measures linear decodability ($R^2$) of optimal co-states $\lambda^{\star}$ and true states $x^{\star}$ from $h_t$, compared against the linear ceiling of predicting $\lambda^{\star}$ from the true state $x^{\star}$ (0.870 on optimal trajectories; $\Delta_{\text{ceil}}$ recomputed per seed on visited states):

| Cell | In CP | PPO (reward only): $h \to \lambda^{\star}$ | PPO (reward only): $\Delta_{\text{ceil}}$ | PPO (reward only): $h \to x^{\star}$ | PPO + $\mathcal{L}_{\text{co-state}}$: $h \to \lambda^{\star}$ | PPO + $\mathcal{L}_{\text{co-state}}$: $\Delta_{\text{ceil}}$ | PPO + $\mathcal{L}_{\text{co-state}}$: $h \to x^{\star}$ |
|---|---|---|---|---|---|---|---|
| LSTM | No | 0.727 ± 0.025 | -0.140 | 0.810 ± 0.018 | 0.932 ± 0.024 | **+0.066** | 0.971 ± 0.018 |
| GRU | No | 0.870 ± 0.025 | +0.003 | 0.929 ± 0.018 | **0.950 ± 0.004** | **+0.088** | **0.985 ± 0.003** |
| minGRU | Yes | 0.885 ± 0.014 | +0.024 | 0.960 ± 0.010 | 0.915 ± 0.012 | **+0.055** | 0.971 ± 0.007 |
| minLSTM | Yes | 0.864 ± 0.020 | +0.003 | 0.953 ± 0.012 | 0.920 ± 0.010 | **+0.060** | 0.974 ± 0.004 |
| LRU | Yes | 0.865 ± 0.024 | +0.008 | 0.947 ± 0.016 | 0.867 ± 0.025 | +0.033 | 0.932 ± 0.031 |
| S6 | Yes | **0.909 ± 0.003** | **+0.049** | 0.959 ± 0.006 | 0.920 ± 0.004 | **+0.060** | 0.974 ± 0.003 |

On two high-dimensional partially observable humanoid locomotion benchmarks with contact discontinuities—Berkeley Humanoid joystick velocity tracking on rough terrain ($d_y = 52, d_u = 12$) and Unitree H1 joystick velocity and gait tracking ($d_y = 113, d_u = 19$), evaluated across 10 seeds with $c_{\text{co-state}} = 0.05$—the paper compares frame-stacked MLP baselines ($m = 8$) against GRU (linear readout), LSTM (MLP readout), and S6 with and without the co-state loss (final recurrent returns are shown as learning curves in Fig. 4; quantitative baseline numbers and observed outcomes are summarized below):

| Task & Policy Configuration | Env Steps | Quantitative Baseline / Relative Outcome vs. Reward-Only |
|---|---|---|
| Berkeley Humanoid — Frame-stacked MLP ($m=8$, lr=$5\times 10^{-4}$) | $4\times 10^{8}$ | Final return **24.1 ± 0.6** (exceeding prior single-frame MLP $\approx 17$) |
| Berkeley Humanoid — GRU / LSTM / S6 + $\mathcal{L}_{\text{co-state}}$ | $4\times 10^{8}$ | All three recurrent cells improve mean return; GRU improves substantially and resolves its long-term training instability; LSTM gains strongly; S6 has the strongest baseline and improves marginally |
| Unitree H1 — Frame-stacked MLP ($m=8$, lr=$5\times 10^{-4}$) | $8\times 10^{8}$ | Final return **99.1 ± 17.2** (single-frame MLP: 77.9 ± 7.9, above prior $\approx 30$), below the recurrent plotting range |
| Unitree H1 — GRU / LSTM / S6 + $\mathcal{L}_{\text{co-state}}$ | $8\times 10^{8}$ | All three recurrent cells improve mean return; LSTM gains the most and reaches the highest reward overall; S6 is strongest without the loss and improves marginally |

### Ablation Study
Ablations over the co-state coefficient and readout head on velocity-removed CheetahRun-V (10 seeds, GRU with linear readout) and Berkeley Humanoid (GRU with linear readout) are reported as learning curves in Fig. 3 and Fig. 7:

| Ablation Axis | Tested Configurations | Key Finding |
|---|---|---|
| Co-state coefficient $c_{\text{co-state}}$ (CheetahRun-V) | $\{0, 0.025, 0.05, 0.1, 0.2\}$ | Every non-zero coefficient improves episode return over reward-only PPO while monotonically lowering co-state loss; $c_{\text{co-state}} = 0.1$ performs best |
| Readout layer type (CheetahRun-V, $c_{\text{co-state}} = 0.1$) | Linear / MLP / Selective $C_t(y)h$ | All three readouts perform similarly without the loss, and all three improve when $\mathcal{L}_{\text{co-state}}$ is added—including the non-CP MLP readout |
| Co-state coefficient $c_{\text{co-state}}$ (Berkeley Humanoid) | $\{0, 0.02, 0.05, 0.1\}$ | All non-zero values outperform $c = 0$; $c_{\text{co-state}} = 0.05$ yields the highest final return and transfers directly to Unitree H1 without retuning |

### Key Findings
- **Training objective outweighs architectural membership**: Under reward maximization alone on FitzHugh-Nagumo, only S6 surpasses the linear state-to-co-state ceiling ($\Delta_{\text{ceil}} = +0.049$), while minGRU, minLSTM, GRU, and LRU sit near it and LSTM falls far below ($-0.140$). Adding $\mathcal{L}_{\text{co-state}}$ lifts every cell except LRU above the ceiling, with non-CP GRU achieving the highest co-state decodability overall ($R^2 = 0.950, \Delta_{\text{ceil}} = +0.088$).
- **Co-state alignment predicts downstream return gains**: The architectures whose co-state alignment improves most on FitzHugh-Nagumo (LSTM and GRU) also realize the largest return gains on Berkeley Humanoid and Unitree H1, whereas S6—already well aligned under reward maximization—starts highest and gains only modestly.
- **Better co-state tracking strengthens state tracking**: Across cells, adding $\mathcal{L}_{\text{co-state}}$ simultaneously boosts linear decodability of the unobserved true state $x^{\star}$ (e.g., LSTM from 0.810 to 0.971; GRU from 0.929 to 0.985), confirming that state estimation is embedded within co-state tracking while positive $\Delta_{\text{ceil}}$ proves state estimation alone is insufficient.

## Highlights & Insights
- **Control-theoretic rationale for parallel sequence models**: The paper shows that the affine associativity enabling parallel scans in SSMs, linear RNNs, minGRU/minLSTM, and DeltaNet is the exact structural property required by Pontryagin's adjoint equation. This gives a principled control-theoretic reason—beyond training throughput—to adopt linear recurrent backbones in RL and VLA policies.
- **Reconciling belief states and co-states**: Rather than discarding belief-state sufficiency, the LQG and local-linearization derivations show that Kalman observer corrections and optimal adjoint dynamics enter the same affine recurrence additively, clarifying that the co-state captures precisely the statistic of the belief needed for optimal control.
- **Zero-inference-overhead auxiliary supervision**: Because $\mathcal{L}_{\text{co-state}}$ relies solely on the existing critic's observation gradient and a linear probe during training, it adds no inference cost and transfers cleanly across both CP and non-CP recurrent actors, making it easy to drop into existing actor-critic locomotion or SSM-based policy pipelines.

## Limitations & Future Work
- **Differentiability assumption vs. contact-rich dynamics**: The core identity $\lambda^{\star} = \nabla_x V^{\star}(x^{\star})$ requires $V^{\star}$ to be differentiable. Although the co-state loss empirically helps on contact-rich humanoid locomotion, the theoretical impact of non-smooth value landscapes remains open.
- **Global nonlinear partial observability**: Analytical results under partial observability are exact only in the LQG regime and extended via local linearization; global nonlinear POMDPs are supported only empirically.
- **Hidden-state initialization and observation-gradient proxy**: Proposition 3.3 prescribes initializing $h(t_0) = T\nabla_x V^{\star}(x_0)$, which is unavailable at runtime, so standard zero initialization introduces early-trajectory mismatch. Using $\nabla_{y_t}V_{\psi}$ as a proxy for $\nabla_x V^{\star}$ can also miss gradient components along unobservable state directions when observations are low-dimensional or noisy.
- **Future directions**: The authors outline extending the correspondence to stochastic hidden states via the stochastic maximum principle, using critic ensembles for Bayesian mean-Hamiltonian minimization under epistemic uncertainty (Appendix D), and encoding state-constraint multipliers in the same hidden state for safe RL under partial observability.

## Related Work & Insights
- **vs Belief-State Recurrent RL (Wierstra et al., 2010; Ni et al., 2021)**: Prior work interprets recurrent hidden states as posterior beliefs over unobserved states; this paper frames them as Pontryagin co-states. The views are nested: belief sufficiency defines what information memory may use, while PMP specifies the value-gradient statistic that the action actually requires.
- **vs Dual Heuristic Programming (Werbos, 1992) & Pontryagin Differentiable Programming (Jin et al., 2020)**: DHP and PDP are model-based approaches using value gradients or differentiated PMP conditions for memoryless actors or trajectory optimization, whereas the CP framework is model-free and characterizes recurrent memory itself.
- **vs Modern Parallel Sequence Models (S4/S5/Mamba-2/minGRU/DeltaNet)**: While these architectures were motivated by long-horizon sequence modeling and parallel scans, this paper unifies them as co-state policies and demonstrates that pairing them with value-gradient supervision is still needed to realize co-state representations in RL.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a clean, rigorous correspondence between recurrent RL hidden states, Pontryagin co-states, and modern parallel SSMs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Bridges exact ground-truth co-state probing on FitzHugh-Nagumo, CheetahRun ablations, and H1/Berkeley humanoid control, though humanoid recurrent results are reported only as curves without a summary table of final numbers.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition, tight alignment between theory and experiments, and well-motivated design choices.
- Value: ⭐⭐⭐⭐⭐ Deepens theoretical understanding of recurrent memory in RL while offering a simple, broadly effective auxiliary objective for continuous control and robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Distributional value gradients for stochastic environments](../../ICLR2026/reinforcement_learning/distributional_value_gradients_for_stochastic_environments.md)
- [\[ICLR 2027\] FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies](foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol.md)
- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[AAAI 2026\] DiffOP: Reinforcement Learning of Optimization-Based Control Policies via Implicit Policy Gradients](../../AAAI2026/reinforcement_learning/diffop_reinforcement_learning_of_optimization-based_control_policies_via_implici.md)
- [\[NeurIPS 2026\] Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States](../../NeurIPS2026/reinforcement_learning/your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati.md)

</div>

<!-- RELATED:END -->
