---
date: 2026-10-29
content_hash: 647d2aedfbb49d4f
description: '[NeurIPS 2026][Reinforcement Learning][Offline-to-Online RL] This paper
  introduces flow map policies and theoretically derives an analytically optimal closed-form
  learning target (FMQ) for online adaptation under critic trust-region guidance,
  alongside an inference-time search algorithm (QGBS), achieving state-of-the-art
  offline-to-online control with one-step action generation.'
tags:
- NeurIPS 2026
- Reinforcement Learning
- Offline-to-Online RL
- Flow Map Policies
- Trust-Region Optimization
- Q-Guided Sampling
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/aligning_flow_map_policies_with_optimal_q-guidance/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/aligning_flow_map_policies_with_optimal_q-guidance/) for clean math rendering, diagrams, and cross-venue search.

# Aligning Flow Map Policies with Optimal $Q$-Guidance

**Conference**: NeurIPS 2026  
**arXiv**: [2605.12416](https://arxiv.org/abs/2605.12416)  
**Paper**: [https://arxiv.org/abs/2605.12416](https://arxiv.org/abs/2605.12416)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning, Offline-to-Online RL, Flow Map Policies, Trust-Region Optimization, Q-Guided Sampling  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/aligning_flow_map_policies_with_optimal_q-guidance/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/aligning_flow_map_policies_with_optimal_q-guidance/)  

## TL;DR
This paper introduces flow map policies and theoretically derives an analytically optimal closed-form learning target (FMQ) for online adaptation under critic trust-region guidance, alongside an inference-time search algorithm (QGBS), achieving state-of-the-art offline-to-online control with one-step action generation.

## Background & Motivation
Generative policies formulated upon dynamic mass transport—such as diffusion models and flow matching—have emerged as a compelling paradigm for continuous robot control and decision-making due to their capacity to represent highly expressive, multimodal action distributions. In offline-to-online reinforcement learning (RL), this expressivity is especially advantageous: policies are initialized from static, diverse behavioral datasets to avoid risky exploratory failures, and subsequently fine-tuned via real-world interactions. However, the expressivity of continuous flow and diffusion policies comes at an unsustainable inference cost: generating an action requires numerically integrating a continuous probability flow ODE across dozens of steps at every single control step. This iterative latency compounds across sequential rollouts, preventing agile real-time deployment.

To circumvent the computational bottleneck of numerical ODE integration, recent efforts have designed one-step generative policies, such as mean velocity policies (MVP). However, for offline-to-online adaptation, merely retaining one-step generative capabilities from the offline dataset is insufficient, as the policy must improve beyond the offline data support without falling prey to out-of-distribution value overestimation. Existing one-step methods address online adaptation almost exclusively through crude "generate-and-select" heuristics such as best-of-$N$ sampling, evaluating $N$ sampled candidates through a critic and imitating the highest-scoring action. This heuristic approach incurs severe drawbacks: drawing and scoring $N$ actions offsets the latency advantages of one-step generation by requiring $N$ neural evaluations per step, while for any finite $N$ offering no theoretical guarantee of optimal local improvement along the critic's value manifold.

This tension motivates a principled approach that bypasses multi-step simulations as well as trial-and-error candidate selection. The authors formulate online policy adaptation directly as a constrained trust-region optimization problem over two-time flow map operators. **The core idea is to frame online adaptation of flow map policies as an anchor-constrained trust-region problem, deriving an analytically optimal closed-form target (FMQ) via first-order Taylor expansion of the critic, paired with an inference-time SNR-renoising beam search algorithm (QGBS) to achieve rapid one-step alignment and superior control performance.**

## Method

### Overall Architecture
The framework establishes a complete pipeline for offline pre-training, online adaptation, and inference-time refinement using flow map policies:
1. **Offline Pre-training Phase**: The actor is parameterized as an average velocity network $u_{r,t}(a_r \mid s)$ over arbitrary time intervals $[r, t] \subseteq [0, 1]^2$. It is trained on static offline trajectories using diagonal flow matching on $r=t$ combined with self-distillation objectives (such as Eulerian Policy Distillation) on off-diagonal pairs $r < t$. A pair of twin critics $Q_{\phi_1}, Q_{\phi_2}$ is simultaneously trained via clipped double $Q$-learning. This yields a base one-step generator $X_{0,1}(a_0 \mid s) = a_0 + u_{0,1}(a_0 \mid s)$.
2. **Online Adaptation Phase (FMQ)**: During online interaction, the offline flow map policy is frozen as an anchor $u_{r,1}^{\text{off}}$. A closed-form optimal target displacement is derived from the normalized action-gradient of the critic. An ensemble disagreement metric dynamically scales the trust-region radius $\eta_{\text{eff}}$, and the online actor $u_{r,1}^\theta$ is fine-tuned via a self-bootstrapped regression loss without requiring policy gradients through time or distillation networks.
3. **Inference-Time Scaling (QGBS)**: At deployment time, an inference-time refinement procedure couples signal-to-noise ratio (SNR) stochastic renoising with beam search. Promising action candidates are renoised to an intermediate flow time $t'$, completed via the flow map, filtered using critic evaluations, and shifted along the closed-form trust-region gradient.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["State s and Prior Base Noise a0 ~ N(0, I)"] --> M1["Two-Time Flow Map Policy<br/>Offline diagonal matching + Eulerian self-distillation"]
    M1 --> M2["Optimal Q-Guided Trust-Region Adaptation (FMQ)<br/>First-order Taylor expansion + KKT closed-form solution"]
    M2 --> M3["Uncertainty-Aware Adaptive Trust Region<br/>Twin-critic ensemble disagreement scaling"]
    M3 --> OutTrain["Online Adaptation Target<br/>Self-bootstrapped regression update"]
    M1 -.->|Inference-time search| M4["Q-Guided Beam Search (QGBS)<br/>SNR-based renoising corruption + flow map completion"]
    M4 --> M5["Critic Evaluation & Trust-Region Refinement<br/>Top-M beam selection + closed-form displacement"]
    M5 --> OutEval["Refined Executable Action a*"]
```

### Key Designs

**1. Two-Time Flow Map Policy: Jump Operators over Continuous Flows**
Standard flow matching policies parameterize an instantaneous velocity field $v_t(a_t \mid s)$ governed by $\frac{d}{dt}\psi_t(a_t \mid s) = v_t(\psi_t(a_t \mid s))$, which mandates numerical ODE integrators at test time. In contrast, this paper defines a continuous flow map operator $X_{r,t}(a_r \mid s): [0,1]^2 \times \mathcal{S} \times \mathbb{R}^d \to \mathbb{R}^d$ satisfying the jump condition $X_{r,t}(a_r \mid s) = a_t$ between any two flow times $r \le t$. Utilizing the average velocity vector $u_{r,t}(a_r \mid s) = \frac{1}{t-r}\int_r^t v_\tau(a_\tau \mid s)d\tau$, the flow map is expressed as:
$$X_{r,t}(a_r \mid s) = a_r + (t-r) u_{r,t}(a_r \mid s)$$
Evaluating at endpoints $r=0$ and $t=1$ gives the one-step policy $a_1 = a_0 + u_{0,1}(a_0 \mid s)$. To train the network over off-diagonal entries $r < t$, the authors establish consistency conditions reflecting ODE semi-group properties, defining Lagrangian (LPD), Eulerian (EPD), and Progressive (PPD) distillation losses. Notably, the authors prove in Appendix A.2 that existing Mean Flow Policies are a special case of Eulerian Policy Distillation, formally unifying mean flows within the broader flow map operator framework.

**2. Optimal Q-Guided Trust-Region Adaptation (FMQ): Closed-Form Alignment**
During online fine-tuning, computing $\arg\max_a Q(s,a)$ in continuous action spaces is intractable and prone to out-of-distribution failure. The authors formulate online policy improvement as an optimization problem: finding an average velocity $u_{r,1}$ that maximizes the critic's value within an $L_2$ trust region of radius $\eta$ centered at the offline anchor $u_{r,1}^{\text{off}}$. Linearizing $Q_\phi(s, \bar{a}_1)$ around the reference generation $a_1$ via a first-order Taylor expansion yields the objective $\max_{u_{r,1}} \langle \nabla_a Q_\phi(s, a_1), (1-r)(u_{r,1} - u_{r,1}^{\text{off}}) \rangle$ subject to $\|u_{r,1} - u_{r,1}^{\text{off}}\|_2 \le \eta$. Under Slater's condition, the KKT stationarity equations admit an exact analytical solution (Theorem 3.2):
$$u_{r,1}^*(a_r \mid s) = u_{r,1}^{\text{off}}(a_r \mid s) + \eta \frac{\nabla_a Q_\phi(s, a_1)}{\|\nabla_a Q_\phi(s, a_1)\|_2}$$
This establishes that the optimal average velocity shifts the offline prior along the normalized critic gradient by exactly the trust-region budget $\eta$. Online fine-tuning constructs the interpolant $a_r = (1-r)a_0 + r a_{\text{data}}$ and minimizes the regression loss against this target with stop-gradients, eliminating the instability of backpropagating through ODE flows.

**3. Uncertainty-Aware Adaptive Trust Region: Mitigating Extrapolation Errors**
A static radius $\eta$ treats all state-action regions uniformly, risking catastrophic overstepping in regions where the critic is unreliable. To safeguard online adaptation, the authors introduce an epistemic uncertainty heuristic leveraging a twin-critic ensemble. The absolute value difference $\delta_{\text{critic}}(s,a) = \frac{1}{\sqrt{2}}|Q_{\phi_1}(s,a) - Q_{\phi_2}(s,a)|$ is normalized across the mini-batch to yield $\tilde{\delta}_{\text{critic}}(s,a)$, producing a data-dependent adaptive radius:
$$\eta_{\text{eff}}(s,a) = \frac{\eta}{1 + \beta \tilde{\delta}_{\text{critic}}(s,a)}$$
When critic variance is minimal, $\eta_{\text{eff}} \approx \eta$, enabling aggressive policy improvement along high-confidence gradients. Conversely, when critics disagree, $\eta_{\text{eff}} \to 0$, forcing the policy to anchor tightly to the reliable offline behavioral distribution.

**4. Q-Guided Beam Search (QGBS): Inference-Time Stochastic Refinement**
Because flow map policies map a standard Gaussian prior to action marginals deterministically, single-shot sampling from $a_0$ cannot sample from the conditional posterior that maximizes $Q$. Rather than training separate stochastic flow networks, QGBS introduces an inference-time search mechanism. For $M$ candidate actions, an intermediate time $t' = \text{SNR} / (1 + \text{SNR})$ corrupts each action with noise:
$$a_{t'} = t' \cdot a_1 + (1 - t') \cdot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$
The flow map then denoises each intermediate state back to $t=1$, generating $M \times B$ branch candidates. The critic evaluates all candidates, selects the top $M$ particles, and perturbs them along the closed-form trust-region gradient. Repeating this process for $K$ steps scales test-time compute flexibly with only $M(1+KB)$ forward evaluations, outperforming naive best-of-$N$ generation while exploring broader action modes.

### Loss & Training
The offline training objective combines diagonal velocity matching and off-diagonal self-distillation:
$$\mathcal{L}_{\text{actor}}^{\text{off}} = \mathcal{L}_{\text{Diag}} + \lambda \mathcal{L}_{\text{SD}}$$
During online fine-tuning, the actor minimizes the FMQ regression loss:
$$\mathcal{L}_{\text{FMQ}}(\theta) = \mathbb{E}_{r, a_0, a_{\text{data}}} \left[ \left\| u_{r,1}^\theta(a_r \mid s) - \text{sg}\left( u_{r,1}^{\text{off}}(a_r \mid s) + \eta_{\text{eff}} \frac{\nabla_a Q_{\phi_1}(s, a_1)}{\|\nabla_a Q_{\phi_1}(s, a_1)\|_2 + \kappa_1} \right) \right\|_2^2 \right]$$
where $\kappa_1 > 0$ is a numerical stabilizer and $\text{sg}(\cdot)$ denotes the stop-gradient operator. The critics are updated using standard TD loss with EMA Polyak targets.

## Key Experimental Results

### Main Results
Experiments were conducted across 12 continuous control tasks spanning Robomimic and OGBench (manipulation, drawer scenes, and quadruped/humanoid maze navigation). Baselines include multi-step flow matching policy QC (10 Euler steps, 320 NFE) and the previous state-of-the-art one-step policy MVP (32 NFE). Results report mean success rates $\pm$ standard deviation over 5 seeds (50 test episodes each) alongside Interquartile Mean (IQM) scores with 95% bootstrap confidence intervals.

| Environment | QC (10-step, 320 NFE) | MVP (1-step, 32 NFE) | MVP + QGBS (Ours) | FMQ (Ours, 32 NFE) | FMQ + QGBS (Ours, Full) |
|---|---|---|---|---|---|
| Robomimic can | $0.88 \pm 0.06$ | $0.83 \pm 0.07$ | $0.87 \pm 0.07$ | $0.96 \pm 0.04$ | $\mathbf{0.97 \pm 0.03}$ |
| Robomimic square | $0.89 \pm 0.04$ | $0.82 \pm 0.04$ | $0.83 \pm 0.05$ | $0.94 \pm 0.02$ | $\mathbf{0.95 \pm 0.04}$ |
| OGBench cube-dbl-t3 | $\mathbf{1.00 \pm 0.00}$ | $\mathbf{1.00 \pm 0.00}$ | $\mathbf{1.00 \pm 0.00}$ | $\mathbf{1.00 \pm 0.00}$ | $\mathbf{1.00 \pm 0.00}$ |
| OGBench cube-dbl-t4 | $0.92 \pm 0.05$ | $0.98 \pm 0.02$ | $0.98 \pm 0.02$ | $0.98 \pm 0.02$ | $\mathbf{1.00 \pm 0.00}$ |
| OGBench cube-trl-t3 | $0.83 \pm 0.08$ | $0.64 \pm 0.12$ | $0.78 \pm 0.12$ | $0.78 \pm 0.10$ | $\mathbf{0.84 \pm 0.04}$ |
| OGBench cube-trl-t4 | $0.37 \pm 0.26$ | $0.32 \pm 0.07$ | $0.37 \pm 0.09$ | $\mathbf{0.88 \pm 0.07}$ | $0.87 \pm 0.05$ |
| OGBench scene-t4 | $0.99 \pm 0.01$ | $0.92 \pm 0.02$ | $0.98 \pm 0.02$ | $\mathbf{1.00 \pm 0.00}$ | $0.99 \pm 0.01$ |
| OGBench scene-t5 | $0.96 \pm 0.02$ | $0.90 \pm 0.06$ | $0.95 \pm 0.05$ | $0.98 \pm 0.02$ | $\mathbf{1.00 \pm 0.00}$ |
| OGBench hmaze-med-t3 | $0.65 \pm 0.11$ | $0.47 \pm 0.10$ | $0.53 \pm 0.03$ | $\mathbf{0.69 \pm 0.04}$ | $0.58 \pm 0.07$ |
| OGBench hmaze-med-t4 | $0.04 \pm 0.03$ | $0.00 \pm 0.00$ | $0.02 \pm 0.02$ | $\mathbf{0.06 \pm 0.03}$ | $\mathbf{0.06 \pm 0.03}$ |
| OGBench amaze-gnt-t4 | $0.64 \pm 0.12$ | $0.42 \pm 0.06$ | $0.43 \pm 0.04$ | $\mathbf{0.80 \pm 0.06}$ | $0.77 \pm 0.03$ |
| OGBench amaze-gnt-t5 | $0.91 \pm 0.05$ | $0.82 \pm 0.08$ | $0.90 \pm 0.06$ | $\mathbf{0.92 \pm 0.04}$ | $\mathbf{0.92 \pm 0.05}$ |
| **Aggregate IQM** | $0.86 \; [0.84, 0.87]$ | $0.75 \; [0.73, 0.77]$ | $0.81 \; [0.78, 0.83]$ | $0.91 \; [0.89, 0.93]$ | $\mathbf{0.93 \; [0.91, 0.94]}$ |

### Ablation Study

**1. QGBS Inference-Time Compute Scaling**
Ablating iteration steps $K$, branch expansions $B$, and particle count $M$ against total NFE and aggregate IQM:

| Steps $K$ | Configuration $\{B, M\}$ | NFE per Action | Aggregate IQM [95% CI] | Note |
|---|---|---|---|---|
| 0 | $\{1, 32\}$ (Standard Best-of-32) | 32 | $0.91 \; [0.89, 0.93]$ | Baseline single-shot selection |
| 1 | $\{4, 4\}$ | 20 | $\mathbf{0.93 \; [0.91, 0.94]}$ | Peak IQM with 37.5% lower computational budget |
| 1 | $\{2, 8\}$ | 24 | $\mathbf{0.93 \; [0.91, 0.95]}$ | Robust performance with tight confidence intervals |
| 1 | $\{1, 16\}$ | 32 | $0.92 \; [0.90, 0.93]$ | Moderate improvement from candidate diversity |
| 1 | $\{4, 16\}$ | 80 | $0.92 \; [0.90, 0.93]$ | Diminishing returns from excessive candidates |
| 2 | $\{4, 4\}$ | 36 | $0.91 \; [0.90, 0.93]$ | Multistep error accumulation in critic estimation |
| 2 | $\{4, 16\}$ | 144 | $0.90 \; [0.89, 0.91]$ | Heavy compute degradation due to localized overfitting |

**2. Flow Map Self-Distillation Objectives**

| Objective | cube-trl-t4 | hmaze-med-t3 | amaze-gnt-t4 | amaze-gnt-t5 | Aggregate IQM [95% CI] |
|---|---|---|---|---|---|
| Eulerian Distillation (ESD/EPD) | $\mathbf{0.90 \pm 0.05}$ | $\mathbf{0.64 \pm 0.02}$ | $0.82 \pm 0.02$ | $\mathbf{0.92 \pm 0.01}$ | $\mathbf{0.79 \; [0.77, 0.81]}$ |
| Lagrangian Distillation (LSD/LPD) | $0.88 \pm 0.06$ | $0.62 \pm 0.09$ | $0.78 \pm 0.06$ | $0.91 \pm 0.03$ | $\mathbf{0.79 \; [0.75, 0.82]}$ |
| Progressive Distillation (PSD/PPD) | $0.87 \pm 0.09$ | $0.48 \pm 0.29$ | $\mathbf{0.86 \pm 0.04}$ | $0.87 \pm 0.05$ | $0.77 \; [0.70, 0.81]$ |

### Key Findings
- **Superiority in High-Dimensional Contact-Rich Tasks**: On the difficult 3-block manipulation task `cube-trl-t4`, FMQ attains an 88% success rate, dramatically surpassing QC (37%) and MVP (32%). On the sparse-reward `amaze-gnt-t4` locomotion task, FMQ almost doubles MVP (80% vs. 42%), demonstrating that normalized gradient guidance provides vastly superior direction compared to undirected candidate filtering in bottleneck environments.
- **Substantial Sample Efficiency Gains**: Online convergence analysis indicates that FMQ reaches the highest success rate threshold of MVP $2.77\times$ faster on average across all tasks, and up to $6.14\times$ faster on `hmaze-med-t3`.
- **Inference Compute Scaling via Renoising**: The ablation demonstrates that stochastic renoising to intermediate time $t'$ followed by single-step completion and beam search achieves a top IQM of 0.93 with only 20 NFE, compared to 32 NFE for best-of-32 (0.91 IQM). This confirms that exploring local neighborhoods via renoising is more sample-efficient than drawing raw unguided samples from $t=0$.

## Highlights & Insights
- **Exact Analytical Trust-Region Target**: By exploiting the affine structure of average velocity jump operators under first-order critic Taylor expansions, the optimal target admits an exact, elegant closed-form solution via KKT conditions without resorting to backpropagation through time.
- **Dynamic Epistemic Trust Scaling**: Using twin-critic absolute disagreement as an epistemic uncertainty proxy effectively automates the exploration-exploitation balance during online adaptation, preventing catastrophic drift when out-of-distribution.
- **Unification of Mean Flow Formulations**: The theoretical proof in Appendix A.2 establishes that Mean Flow Policies represent an exact instance of Eulerian Policy Distillation, consolidating disparate generative policy frameworks under continuous flow map theory.

## Limitations & Future Work
- **First-Order Linearity Assumption**: The trust-region derivation relies on a first-order Taylor expansion of the critic. In regions with severe curvature or steep value cliffs, the linear approximation may degrade, motivating future exploration of curvature-aware Hessian approximations.
- **Vulnerability to Correlated Ensemble Errors**: The uncertainty-aware scaling depends on ensemble divergence; if both critics suffer identical out-of-distribution bias, the gating mechanism will overestimate confidence and admit erroneous gradient steps.
- **Simulation-Only Benchmark Evaluation**: All empirical validations are currently situated within simulated environments (OGBench and Robomimic); transferring FMQ to physical robot manipulators with noisy sensor streams remains an open direction.

## Related Work & Insights
- **vs MVP (Zhan et al., 2026)**: MVP introduced mean flow policies for one-step generation but relies on best-of-$N$ generate-and-select heuristics for online updates; FMQ establishes an exact analytical trust-region learning target, delivering $2.77\times$ faster convergence and a 21.3% relative IQM improvement.
- **vs QC (Li et al., 2025)**: QC executes 10 Euler integration steps (320 NFE) per action; FMQ bypasses numerical integration entirely, outperforming QC across 10 of 12 environments while running over $10\times$ faster in forward evaluations.
- **vs FQL (Park et al., 2025)**: FQL utilizes a multi-step teacher with a distinct one-step student distillation model; FMQ natively trains the flow map operator through self-distillation, avoiding two-stage network training complexities.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates flow map policies within an optimal trust-region framework and derives an elegant closed-form update target.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 12 challenging continuous control tasks, accompanied by sample efficiency metrics, compute-scaling ablations, and convergence analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, comprehensive theoretical proofs in appendices, and well-structured empirical discussions.
- Value: ⭐⭐⭐⭐⭐ Solves the longstanding trade-off between generative expressivity and inference latency in offline-to-online RL, offering strong practical and theoretical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning](test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning.md)
- [\[NeurIPS 2026\] Fisher Decorator: Refining Flow Policy via a Local Transport Map](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/fisher_decorator_refining_flow_policy_via_a_local_transport_map/)
- [\[NeurIPS 2026\] FLAG: Flow Policy MaxEnt-RL by Latent Augmented Guidance](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flag_flow_policy_maxent_rl_by_latent_augmented_guidance/)
- [\[NeurIPS 2026\] Learning Multimodal One-step Flow Policy via Value-weighted Optimal Transport](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_multimodal_one_step_flow_policy_via_value_weighted_optimal_transpo/)
- [\[ICML 2026\] Reverse Flow Matching: A Unified Framework for Online Reinforcement Learning with Diffusion and Flow Policies](../../ICML2026/reinforcement_learning/reverse_flow_matching_a_unified_framework_for_online_reinforcement_learning_with.md)

</div>

<!-- RELATED:END -->
