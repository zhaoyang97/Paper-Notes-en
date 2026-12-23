---
title: >-
  [Paper Note] Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning
description: >-
  [NeurIPS 2026][Reinforcement Learning][flow matching policies] Proposes Q-Guided Flow (QGF), an RL algorithm that guides flow policy denoising at test time using low-variance critic gradients on single-step Euler-approximated clean actions with the Jacobian truncated to the identity, completely sidestepping the training instability of actor-critic co-optimization and backpropagation through time.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "flow matching policies"
  - "test-time compute"
  - "critic gradient guidance"
  - "offline RL"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11087](https://arxiv.org/abs/2606.11087)  
**OpenReview**: [https://openreview.net/forum?id=NYzL9idgNU](https://openreview.net/forum?id=NYzL9idgNU)  
**Code**: [https://github.com/zhouzypaul/qgf](https://github.com/zhouzypaul/qgf)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, flow matching policies, test-time compute, critic gradient guidance, offline RL  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning/)  

## TL;DR
Proposes Q-Guided Flow (QGF), an RL algorithm that guides flow policy denoising at test time using low-variance critic gradients on single-step Euler-approximated clean actions with the Jacobian truncated to the identity, completely sidestepping the training instability of actor-critic co-optimization and backpropagation through time.

## Background & Motivation
Expressive continuous control policies based on diffusion and flow matching models capture complex, multimodal action distributions and scale reliably under supervised imitation learning via behavioral cloning (BC). However, incorporating iterative denoising policies into reinforcement learning (RL) pipelines remains notoriously difficult. Standard actor-critic frameworks alternate between updating the value function and adjusting policy parameters against the changing critic. Computing policy gradients through iterative sampling requires either expensive and high-variance backpropagation through time (BPTT), distilling into single-step models at the cost of expressivity, or naively differentiating at intermediate noisy actions that lie outside the critic's trained support, triggering severe out-of-distribution (OOD) gradient bias.

The core tension is that jointly optimizing flow policies and critics during training destroys the numerical stability and simplicity of supervised learning. Conversely, existing test-time RL schemes rely almost exclusively on Best-of-N (BFN) rejection sampling. In high-dimensional action spaces such as action chunking, BFN requires generating an excessive number of full action trajectories to hit high-reward regions, resulting in an unsustainable computational footprint during inference without providing directional gradient cues.

This paper addresses the bottleneck from a fresh angle: pre-train a reference flow policy purely via standard behavior cloning, learn a critic independently on in-distribution offline data via temporal-difference learning (such as IQL), and relocate policy optimization entirely to inference time. **Core idea: at each denoising step at test time, project intermediate noisy actions to clean actions via a single large Euler step and drop the ill-conditioned Jacobian to construct a low-variance critic gradient that directly steers the flow velocity towards reward-maximizing regions.**

## Method

### Overall Architecture
QGF completely decouples actor policy learning from critic estimation during offline pre-training. The reference policy is parameterized as a state-conditioned velocity field $v_\theta(s, a_t, t)$ trained via standard conditional flow matching on dataset action trajectories. The critic $Q(s, a)$ is trained independently on dataset transitions using Implicit Q-Learning (IQL), ensuring that value estimation is strictly constrained to the in-sample distribution. At inference time, action generation begins from standard Gaussian noise $a_0 \sim \mathcal{N}(0, I)$ and integrates over $T$ time steps. At each denoising step $t$, the algorithm first performs a first-order forward Euler step to predict an approximated clean action $\hat{a}_1$, queries the critic gradient at $\hat{a}_1$, and adds the gradient vector directly into the velocity field with a guidance weight, steering the integration toward high-value action spaces.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Initial noise a0 ~ N(0, I) and state s"] --> B["Denoising step t<br/>Evaluate flow velocity v_theta(s, at, t)"]
    B --> C["Single-step Euler clean action prediction<br/>a_hat1 = at + (1-t) * v_theta"]
    C --> D["Compute clean action critic gradient<br/>g = grad_{a_hat1} Q(s, a_hat1)"]
    D --> E["Identity Jacobian truncation & velocity guidance<br/>v_guided = v_theta + (1/beta) * g"]
    E --> F["Euler integration update<br/>at+delta = at + delta * v_guided"]
    F -->|t < 1| B
    F -->|Integration complete| G["Output high-value continuous action chunk a1"]
```

### Key Designs

**1. Single-Step Euler Clean Action Projection: Eliminating OOD Critic Gradients and BPTT**
Computing critic gradients directly on intermediate noisy actions $a_t$ (as done in prior work) yields unreliable OOD gradients because the critic is trained strictly on uncorrupted clean actions, causing spurious exploitation of unseen action regions. Conversely, differentiating through the entire ODE denoising chain $\nabla_{a_t} Q(s, \text{ODE}(a_t))$ entails full BPTT, which incurs prohibitive computational overhead and exhibits extreme sensitivity to action perturbations. QGF resolves this dilemma by approximating the terminal denoised action with a single large Euler integration step:
$$\hat{a}_1 = a_t + (1 - t) v_\theta(s, a_t, t)$$
This formulation projects the action back onto the support of the critic without running additional integration steps. Furthermore, on multimodal action distributions, this first-order approximation avoids strictly adhering to the exact dataset manifold, granting the policy flexibility to pick optimal modes over suboptimal ones.

**2. Identity Jacobian Truncation: Banishing High Variance and Second-Order Instability**
Applying the multivariate chain rule to the single-step projection yields $\nabla_{a_t} Q(s, \hat{a}_1) = (\partial \hat{a}_1 / \partial a_t)^\top \nabla_{\hat{a}_1} Q(s, \hat{a}_1)$. However, computing the Jacobian $J = \partial \hat{a}_1 / \partial a_t$ requires differentiating through the velocity network $v_\theta(s, a_t, t)$, which becomes severely ill-behaved and noisy during early denoising stages when the linear approximation is coarse. QGF completely truncates the Jacobian to the identity matrix $\hat{J} = I$:
$$\nabla_{a_t} Q(s, a_1) \approx \nabla_{\hat{a}_1} Q(s, \hat{a}_1)$$
This design choice eliminates second-order backpropagation through the policy network and yields a gradient estimator with substantially lower variance and higher cosine stability under perturbation, acting as a much more effective optimizer for Q-values.

**3. Test-Time Dynamic Guidance Weighting: Flexible Reward-Behavior Trade-off**
Standard offline RL algorithms (such as EDP or FQL) require fixing a behavioral regularizer weight (e.g., $w_{\text{BC}}$) during training, necessitating full model retraining whenever the trade-off between conservatism and reward maximization needs adjustment. Derived from the closed-form KL-regularized RL solution $\pi(a \mid s) \propto \hat{\pi}(a \mid s) \exp(Q(s, a))^{1/\beta}$, QGF incorporates the temperature factor $1/\beta$ purely at inference time:
$$v_{\text{guided}}(s, a_t, t) = v_\theta(s, a_t, t) + \frac{1}{\beta} \nabla_{\hat{a}_1} Q(s, \hat{a}_1)$$
This enables seamless hyperparameter tuning at test time without altering any underlying neural network weights, preventing generated trajectories from collapsing into out-of-distribution manifolds.

### Loss & Training
The offline training pipeline is split into two independent, non-adversarial supervised objectives:
1. **Reference Flow Policy Training**: Conditioned on state $s$, the velocity field $v_\theta$ is trained on offline action chunks $a \in \mathbb{R}^{h \times \dim(\mathcal{A})}$ using standard flow matching:
   $$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0, 1], a_0 \sim \mathcal{N}(0, I), a_1 \sim \mathcal{D}} \left[ \left\| v_\theta(s, (1-t)a_0 + t a_1, t) - (a_1 - a_0) \right\|_2^2 \right]$$
2. **Offline Value Function Training**: Following Implicit Q-Learning (IQL) with action chunking ($h=5$), two independent critic networks $Q_\phi$ are trained to minimize TD error using a clipped double-Q target:
   $$\mathcal{L}_Q(\phi) = \mathbb{E}_{(s_t, a_{t:t+h}, r_{t:t+h}, s_{t+h}) \sim \mathcal{D}} \left[ \left( Q_\phi(s_t, a_{t:t+h}) - \sum_{t'=t}^{t+h-1} \gamma^{t'-t} r_{t'} - \gamma^h V_\psi(s_{t+h}) \right)^2 \right]$$
   The state value function $V_\psi$ is updated via expectile regression $L_2^\tau(u) = |\tau - \mathbf{1}(u < 0)| u^2$ ($\tau = 0.9$). For goal-conditioned long-horizon tasks, Decoupled Q-Chunking (DQC) decouples the critic chunk horizon ($h_c=25$) from the actor chunk horizon ($h_a=5$) through value distillation.

## Key Experimental Results

### Main Results
Evaluation is conducted on OGBench continuous control benchmarks with high-dimensional action chunking ($h=5$, 100M transition datasets), covering 20 tasks across 4 manipulation environments with 10 random seeds at 500k training steps:

| Category | Method | OGBench Aggregate Score (20 tasks) | Inference FLOPs / Overhead | Core Mechanism & Failure Mode / Strength |
|---|---|---|---|---|
| **Test-Time Methods** | GradStep [41] | ~41.2 | Low | Post-hoc gradient ascent on clean action; gets trapped in local optima |
| Test-Time Methods | RobustQ | ~45.0 | Medium | Trains noise-conditioned critic; difficult to fit noisy support |
| Test-Time Methods | CFGRL [14] | ~46.5 | Low | Advantage-conditioned guidance without gradient directional signals |
| Test-Time Methods | QFQL [24] | ~47.0 | Low | Evaluates gradients on noisy actions; exploits false OOD Q peaks |
| Test-Time Methods | BPTT [63] | ~52.1 | Very High | Full chain backprop; prone to gradient explosion and noise sensitivity |
| Test-Time Methods | BFN ($N=4$) [35] | ~51.8 | Very High | Multi-sample rollouts; scales poorly in high-dimensional action spaces |
| **Test-Time Methods (Ours)** | **QGF (Ours)** | **~57.5** | **Very Low (≈1 rollout)** | **Euler projection + identity Jacobian; low variance and high stability** |
| Test-Time Methods (Ours)** | **QGF + BFN ($N=4$)** | **~62.0** | **Medium-High** | **Combines gradient steering with small-budget ranking; surpasses BFN-16** |
| **Train-Time Methods** | QSM+BC [53] | ~38.0 | High | Differentiates at noisy actions during training; unstable offline fit |
| Train-Time Methods | DAC [13] | ~48.2 | High | Noise regression with behavior regularization; hyperparameter-sensitive |
| Train-Time Methods | FQL [50] | ~53.0 | High | Distills into single-step policy; degrades multimodal expressivity |
| Train-Time Methods | QAM [33] | ~56.0 | Medium-High | Adjoint matching circumvents BPTT but requires joint actor-critic updates |
| Train-Time Methods | EDP [25] | ~56.8 | High | Euler approximation for actor parameter updates; complex hyperparameter tuning |

### Ablation Study
Ablations across gradient estimator formulations, Jacobian handling, and action projection mechanisms on OGBench (500k training steps, 10 seeds, average normalized score):

| Configuration / Variant | Jacobian Handling | Clean Action Approximation | Normalized Score | Observation & Analysis |
|---|---|---|---|---|
| **QGF (Full Model)** | Truncated ($\hat{J} = I$) | Single-step Euler $\hat{a}_1$ | **57.5** | Lowest variance, strong mode selection, no second-order gradients |
| QGF-Jacobian Regularized | Identity regularized ($I + \epsilon J$) | Single-step Euler $\hat{a}_1$ | 56.9 | Suppresses Jacobian noise; approaches the performance of identity truncation |
| QGF-Jacobian Ortho | SVD orthogonalization ($U V^\top$) | Single-step Euler $\hat{a}_1$ | 56.4 | Preserves directional rotation while discarding ill-behaved scale values |
| QGF-Jacobian | Full Jacobian $J = \partial \hat{a}_1 / \partial a_t$ | Single-step Euler $\hat{a}_1$ | 53.2 | Noisy second-order derivatives in early steps degrade gradient quality |
| QGF-Jacobian Smooth | MC smoothing over Gaussian noise | Single-step Euler $\hat{a}_1$ | 52.8 | Reduces local variance but adds compute; still inferior to identity truncation |
| QGF-Distill | Truncated ($\hat{J} = I$) | Distilled velocity model $v_d$ | 51.5 | Requires training extra distilled network; suffers from expressivity limits |
| QGF-chain | Truncated ($\hat{J} = I$) | Full ODE denoising chain $a_1$ | 50.8 | Overly constrained to dataset manifold; fails to isolate optimal modes |

### Key Findings
- **Dropping the Jacobian yields a 4.3 point gain over full Jacobian computation**: Cosine similarity sensitivity tests demonstrate that QGF without the Jacobian achieves nearly 1.0 directional stability under action perturbations, verifying that the identity truncation avoids the high variance and ill-conditioned singular values of early velocity fields.
- **Single-step Euler approximation outperforms the full ODE chain (57.5 vs 50.8)**: Full ODE rollouts strictly preserve the entire data distribution, whereas a single Euler step provides enough slack for the critic gradient to break free from suboptimal local modes and bias generation toward higher-value trajectories.
- **Favorable scaling with parameter count**: Scaling network parameters from 800k to 3.2M yields a nearly 4x performance jump for QGF, while the training-time baseline QAM saturates. Decoupling policy training from the changing critic shields the model from actor-critic co-adaptation instability at scale.

## Highlights & Insights
- **Decoupling RL optimization from training into inference**: Eliminates the fragile co-dependency between policy gradients and dynamic value functions, retaining the pristine scalability of supervised flow matching while enjoying reward-driven guidance.
- **"Crude" approximations serving as superior optimizers**: Replacing multi-step integration with a single Euler step and setting the Jacobian to the identity matrix appear as coarse engineering shortcuts, but empirically act as lower-variance estimators that avoid gradient explosion and BPTT noise.
- **Natural synergy with action chunking**: High-dimensional action chunks make rejection sampling prohibitively expensive, whereas QGF leverages analytical critic gradients to provide constant-overhead, sample-efficient trajectory refinement.

## Limitations & Future Work
- **Author-acknowledged limitations**: Each inference denoising step requires backpropagating through the critic network to compute $\nabla_a Q$; when paired with massive vision or transformer value models, inference latency increases. Moreover, QGF relies on a reasonably pre-trained reference flow; if base behavior cloning coverage is poor, test-time guidance cannot compensate.
- **Identified limitations**: The guidance weight $1/\beta$ remains sensitive across disparate task domains; on certain simple goal-conditioned tasks (e.g., puzzle-4x5), conservative guidance momentarily lags specialized baselines.
- **Future directions**: Integrating adaptive test-time step-size schedules and exploring lightweight distilled critics to accelerate inference.

## Related Work & Insights
- **vs QFQL [24]**: QFQL also applies critic gradients during inference but queries the critic directly on intermediate noisy actions $a_t$, leading to out-of-distribution value exploitation; QGF projects noisy actions back to clean approximations $\hat{a}_1$, grounding guidance in valid action distributions.
- **vs EDP [25]**: EDP leverages first-order Euler approximations during training to compute parameter updates $\nabla_\theta Q$; QGF maintains standard supervised policy training and applies action-space gradients $\nabla_a Q$ purely at inference time.
- **vs BFN [35, 19]**: BFN relies on unguided sampling followed by scalar value ranking, which scales poorly in high-dimensional chunks; QGF directs continuous trajectory evolution via vector gradients, achieving superior performance with 1/4 the sample budget.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an elegant, low-variance test-time flow guidance algorithm that eliminates training-time actor-critic instability.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 20 high-dimensional OGBench tasks, goal-conditioned environments, model scale comparisons, and gradient noise analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear motivation, insightful mathematical breakdowns of BPTT and Jacobian failure modes, and well-designed visualizations.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, highly scalable, and stable paradigm for continuous robotic control and generative policy improvement.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Tool Verification for Test-Time Reinforcement Learning](tool_verification_for_test-time_reinforcement_learning.md)
- [\[NeurIPS 2026\] Aligning Flow Map Policies with Optimal $Q$-Guidance](aligning_flow_map_policies_with_optimal_q-guidance.md)
- [\[NeurIPS 2026\] FLAG: Flow Policy MaxEnt-RL by Latent Augmented Guidance](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/flag_flow_policy_maxent_rl_by_latent_augmented_guidance/)
- [\[NeurIPS 2026\] Hitting Time Isomorphism for Multi-Stage Planning with Foundation Policies](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/hitting_time_isomorphism_for_multi_stage_planning_with_foundation_policies/)
- [\[NeurIPS 2026\] Flow Matching for Offline Reinforcement Learning with Discrete Actions](flow_matching_for_offline_reinforcement_learning_with_discrete_actions.md)

</div>

<!-- RELATED:END -->
