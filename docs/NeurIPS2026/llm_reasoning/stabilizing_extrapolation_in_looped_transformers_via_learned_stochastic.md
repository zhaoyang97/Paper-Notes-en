---
title: >-
  [Paper Note] Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping
description: >-
  [NeurIPS 2026][Looped Transformers] The paper traces the high out-of-distribution extrapolation variance of Looped Transformers to spurious correlations between sequence length and loop count, and proposes randomized loop training and learned stochastic stopping (RL-Halting) to stabilize trajectory selection and improve the accuracy-stability frontier.
date: 2026-11-01
tags:
  - "NeurIPS 2026"
  - "Looped Transformers"
  - "Length Generalization"
  - "Stochastic Stopping"
  - "RL-Halting"
  - "Algorithmic Reasoning"
content_hash: d8cadbe48d0d0679
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic/) for clean math rendering, diagrams, and cross-venue search.

# Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping

**Conference**: NeurIPS 2026  
**arXiv**: [2606.29983](https://arxiv.org/abs/2606.29983)  
**Code**: [https://github.com/Hsun-Yu/looped_stopping](https://github.com/Hsun-Yu/looped_stopping)  
**Area**: Reasoning  
**Keywords**: Looped Transformers, length generalization, stochastic stopping, reinforcement learning halting, extrapolation stability  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic/)  

## TL;DR

The paper identifies that the high out-of-distribution variance in Looped Transformer length extrapolation stems from spurious correlations between sequence length and loop iterations, and demonstrates that injecting training-time stochasticity via local depth randomization and learned RL-Halting regularizes computation trajectories, sharply shrinking prediction variance and expanding the accuracy–stability frontier.

## Background & Motivation

Looped Transformers repeatedly apply a shared Transformer block across recurrence depth, keeping the total parameter count strictly bounded while enabling dynamic computational budgets that naturally suit variable-length algorithmic tasks such as multi-digit addition, Dyck parenthesized languages, and maze planning. Conceptually, if longer or more complex instances require additional iterative computation, running the shared block for additional iterations at test time should enable seamless length extrapolation. However, in practice, this extrapolation capability is exceedingly brittle. Across identical model architectures and training setups, runs with near-perfect in-distribution (ID) accuracy exhibit radically divergent out-of-distribution (OOD) behaviors: certain training seeds discover extrapolating solutions that solve inputs far beyond the training length regime, while other seeds with identical training loss collapse immediately past the training boundary.

This acute fragility stems from a fundamental computation trajectory selection problem created by deterministic stopping schedules. Standard looped models are supervised either at a fixed prescribed depth (e.g., $K=20$) or via a deterministic length-matched schedule (e.g., $K=n$). Under deterministic single-depth supervision, the optimization process ties loss minimization to an isolated recurrence slice, learning gradient residuals and representation geometries that depend rigidly on that specific depth. Furthermore, length-matched schedules forge a spurious coupling between token sequence length and loop depth, preventing the network from forming a consistent, stable computation trajectory across adjacent iterations. Consequently, looping does not simply provide an unmitigated algorithmic inductive bias; instead, it expands the space of viable computational paths, and standard gradient descent frequently converges to fragile trajectories that overfit the training depth slice while oscillating chaotically outside it.

To resolve this selection challenge, the authors argue that the decision of "when to stop" should be treated as a foundational training-time regularizer rather than solely an inference-time compute allocation mechanism. Exposing the architecture to a local neighborhood of loop depths during optimization breaks the pathological dependence on single-depth supervision, and dynamically parameterizing this distribution via task-loss-driven reinforcement learning enables adaptive depth allocation. **Core Idea: reformulate loop stopping as a training-time stochastic regularizer, utilizing single-sampled-depth training (and task-reward-driven RL-Halting policy gradients) to average depth-specific gradient residuals and enforce representation consistency across loop iterations, thereby suppressing OOD variance and stabilizing inference across test-time loop counts.**

## Method

### Overall Architecture

The model processes an input sequence $x$ of length $m$, projecting tokens into initial hidden states $H^{(0)} = E(x) \in \mathbb{R}^{m \times d}$. Computation proceeds through a shared 3-layer Transformer block $\mathrm{Block}_{\theta}$ across discrete loop iterations $t = 1, \dots, K$ equipped with persistent input injection:
$$H^{(t)} = \mathrm{Block}_{\theta}(H^{(t-1)} + H^{(0)})$$
During training, rather than fixing $K$ to a rigid scalar or deterministic length function, a stopping policy $\pi_{\mathrm{stop}}(K \mid x)$ samples an individual stopping depth $\tau$ for each training instance. The batch is unrolled through the shared block up to the maximum required depth in the batch, and standard cross-entropy task supervision $\ell(\theta; x, y, \tau) = \mathrm{CE}(\hat{y}_{\tau}(x), y)$ is applied strictly at each example's sampled depth $\tau$. The stopping schedule can either follow a heuristic uniform window or be learned end-to-end via an auxiliary linear halting head optimized by policy gradients (RL-Halting).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Sequence x & Token Embeddings H(0)"] --> Loop["Looped Transformer Recurrent Forward<br/>Input Injection: H(t) = Block(H(t-1) + H(0))"]
    Loop --> StopCond{"Training Stopping Schedule"}
    StopCond -->|Hand-designed Stochastic| RandWin["Local Window Sampling<br/>K = clip(n + Δ, 1, Tmax)"]
    StopCond -->|Adaptive Learned| RLHead["RL-Halting Hazard Network<br/>rt = σ(q_ϕ(ht)), ht = Pool(H(t))"]
    RLHead --> SampleTau["Sample Single Realized Depth τ ~ π_stop,ϕ"]
    RandWin --> SingleSup["Sampled-Depth Task Supervision<br/>ℓ(θ) = CE(y_hat_τ, y)"]
    SampleTau --> SingleSup
    SingleSup --> DualOpt["Decoupled Optimization<br/>Backprop ∇_θ ℓ to Trunk + REINFORCE ∇_ϕ J to Halting Head"]
```

### Key Designs

**1. Sampled-Depth Stochastic Scheduling: Gradient Residual Averaging via Neighborhood Sampling**

Deterministic schedules ($K=c$ or $K=n$) enforce supervision at an isolated loop depth, causing gradient updates to overfit depth-specific gradient artifacts. To break this single-depth reliance, the method introduces local-window depth randomization: for an input of problem length $n$, the training loop count is sampled as $K = \mathrm{clip}(n + \Delta, 1, T_{\max})$ with $\Delta \sim \mathrm{Unif}\{-w, \dots, w\}$. Although each gradient step updates the model parameters using loss evaluated at only a single sampled depth $\tau$, the expected gradient corresponds exactly to the gradient of the schedule-averaged objective $J_w(\theta; z) = \frac{1}{|S_w(x)|} \sum_{k \in S_w(x)} L_k(\theta; z)$.

Decomposing the depth-$k$ gradient into a common direction $\bar{G}$ shared across adjacent depths and a depth-specific residual $\xi_k$ (satisfying $\|\xi_k\|^2 \le B^2$ and mutual correlation bound $\langle \xi_i, \xi_j \rangle \le \rho B^2$), the expected gradient error relative to the shared direction satisfies:
$$\|G_\pi(\theta; z) - \bar{G}(\theta; z)\|^2 \le B^2 \left( \rho + \frac{1-\rho}{m} \right)$$
where $m = |S_w(x)|$ denotes the window size. When depth-specific residuals are weakly aligned ($\rho < 1$), increasing the randomization window systematically cancels out unaligned residual components, filtering out trajectory noise and guiding optimization toward robust shared parameter directions.

**2. RL-Halting Adaptive Schedule: Policy Gradient Optimization with Task-Loss Rewards**

Heuristic uniform randomization regularizes variance but imposes an arbitrary static window that cannot adapt to input complexity. RL-Halting resolves this by learning an input-dependent stopping distribution while strictly preserving the single-sampled-depth training protocol. At each iteration $t$, hidden states are average-pooled to $h_t = \mathrm{Pool}(H^{(t)})$, and a lightweight linear head $q_\phi$ computes the conditional stopping hazard $r_t = \sigma(q_\phi(h_t))$. Over training horizon $1 \le t < T_{\max}$, this parameterizes the stopping distribution:
$$\pi_{\mathrm{stop}, \phi}(\tau = t \mid x) = r_t \prod_{i=1}^{t-1} (1 - r_i)$$
with any residual probability assigned to $T_{\max}$. For each example, depth $\tau \sim \pi_{\mathrm{stop}, \phi}(\cdot \mid x)$ is sampled, and the negative task loss acts as the reinforcement learning reward $R(x, y, \tau) = -\ell(\theta; x, y, \tau)$. The halting parameters $\phi$ are optimized using REINFORCE with a moving-average baseline $b$ and entropy regularizer $\mathcal{H}$:
$$\mathcal{L}_{\mathrm{halt}}(\phi) = -\mathrm{sg}(R - b) \log \pi_{\mathrm{stop}, \phi}(\tau \mid x) - \lambda_{\mathrm{ent}} \mathcal{H}(\pi_{\mathrm{stop}, \phi}(\cdot \mid x))$$
Crucially, pooled representations $h_t$ are detached before feeding into $q_\phi$, isolating halting head updates from the Transformer backbone $\theta$ to prevent representation collapse or gradient interference.

**3. Loop-Trajectory Consistency: Suppressing Prediction Flip Rates and Shrinking the Policy Gap**

At test time, the optimal loop count for unseen input lengths is unknown. If predictions fluctuate erratically across adjacent loop counts, practical policy accuracy will lag far behind the theoretical oracle accuracy. Training across multiple loop depths provides a strong consistency regularizer: assuming a shared optimal latent representation $Z^\star(x)$ exists such that $L_k(\theta; x, y) \ge \frac{\mu}{2} \|H_k^\theta(x) - Z^\star(x)\|_F^2$, achieving schedule-averaged loss $J_S(\theta) \le \varepsilon$ guarantees that hidden states across different loop depths remain tightly bounded:
$$\mathbb{E}_{(x, y) \sim \mathcal{D}} \left[ \frac{1}{|S|^2} \sum_{i, j \in S} \|H_i^\theta(x) - H_j^\theta(x)\|_F^2 \right] \le \frac{8\varepsilon}{\mu}$$
This constraint encourages the recurrent dynamics to form stable attractors, dramatically lowering the prediction flip rate $\Pr_x[\hat{y}_{K+1}(x) \neq \hat{y}_K(x)]$ across consecutive depths. Consequently, the performance plateau broadens across loop budgets, shrinking the gap between the oracle upper bound and deterministic policy execution to near zero.

### Loss & Training

The joint training objective minimizes:
$$\mathcal{L}(\theta, \phi) = \mathrm{CE}(\hat{y}_\tau(x), y) - \mathrm{sg}(R - b) \log \pi_{\mathrm{stop}, \phi}(\tau \mid x) - \lambda_{\mathrm{ent}} \mathcal{H}(\pi_{\mathrm{stop}, \phi}(\cdot \mid x))$$
Optimization details and hyperparameters:
- **Optimizer & Schedule**: AdamW with batch size 64 for 100k training steps; initial learning rate of $10^{-4}$ decayed to 0 via a cosine schedule.
- **Baseline Tracking**: Moving-average reward baseline updated as $b \leftarrow 0.9 b + 0.1 \bar{R}$, where $\bar{R}$ is the minibatch mean reward.
- **Entropy Regularization**: Entropy coefficient $\lambda_{\mathrm{ent}} = 0.001$ ensures continuous exploration across depths without washing out task-dependent stopping preferences.
- **Budgets & Inference**: Training truncation horizon $T_{\mathrm{train}} = 20$; test-time evaluation horizon $T_{\mathrm{test}} = 30$. At test time, policy evaluation selects the maximum-probability depth $K_\pi(x) = \arg\max_{1 \le t \le T_{\mathrm{test}}} \pi_{\mathrm{stop}, \phi}^{(T_{\mathrm{test}})}(t \mid x)$.

## Key Experimental Results

### Main Results

All models are trained in-distribution on input lengths $n < 20$ and evaluated out-of-distribution across lengths $n \in \{20, 25, 30, \dots, 60\}$. Evaluations are aggregated over 32 independent seeds for Binary Addition and 18 seeds for Dyck-1, Unique Set, and Copy. Metrics include average OOD Oracle accuracy (Oracle OOD, %), length frontier achieving $\ge 90\%$ accuracy (Front.@90), across-run standard deviation (Std., percentage points), and the difference between oracle and policy accuracy (Gap, percentage points).

| Task | Stopping Schedule | Oracle OOD (%) ↑ | Front.@90 ↑ | Std. (pp) ↓ | Gap (pp) ↓ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Binary Addition** | Fixed $K=20$ | 34.2 | 25 | 7.4 | 16.4 |
| | Length-matched $K=n$ | 22.1 | 20 | 9.9 | 7.8 |
| | Randomized $K=n \pm 5$ | 30.9 | 25 | 5.9 | **1.3** |
| | **RL-Halting** | **45.0** | **30** | **2.7** | 5.8 |
| **Dyck-1** | Fixed $K=20$ | 84.6 | 30 | 23.8 | 32.8 |
| | Length-matched $K=n$ | 66.6 | 25 | 33.3 | 32.4 |
| | Randomized $K=n \pm 5$ | 88.2 | 35 | 18.7 | **2.8** |
| | **RL-Halting** | **97.5** | **60** | **3.6** | 4.3 |
| **Unique Set** | Fixed $K=20$ | 66.1 | 20 | 34.0 | 41.7 |
| | Length-matched $K=n$ | 78.5 | 35 | 17.5 | 14.0 |
| | Randomized $K=n \pm 5$ | 73.2 | 40 | 9.3 | **4.4** |
| | **RL-Halting** | **82.8** | **40** | **3.3** | 5.3 |
| **Copy** | Fixed $K=20$ | 62.3 | 25 | 27.7 | 29.3 |
| | Length-matched $K=n$ | **68.7** | **35** | 13.2 | 24.9 |
| | Randomized $K=n \pm 5$ | 55.9 | 30 | 8.5 | **1.5** |
| | **RL-Halting** | 43.2 | 25 | **2.7** | 1.9 |

### Ablation Study

Diagnostic ablations on Binary Addition isolate the causal factors of stability, including fixed-budget randomization, loss weighting schemes, deterministic multi-depth averaging, and hyperparameters.

| Configuration / Intervention | Oracle OOD (%) ↑ | Policy OOD (%) ↑ | Std. (pp) ↓ | Mechanistic Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline: Fixed $K=20$** | 34.2 | 17.8 | 7.4 | High run-to-run variance, severe 16.4 pp Oracle-Policy Gap |
| **Fixed Randomized $K=20 \pm 5$** | 34.2 | - | 4.7 | Preserves mean accuracy while reducing Std from 7.4 to 4.7 |
| **PonderNet-style Halting** | 29.4 | - | 15.1 | Self-reinforcing loss weighting causes rapid collapse to shallow depths |
| **Deterministic Multi-depth Supervision** | 27.6 | 26.2 | **3.9** | Confirms gradient averaging directly drives stability without random sampling |
| **Stochastic Single-depth ($K=n \pm 5$)** | 30.9 | 29.6 | 5.9 | Yields +3.3% higher accuracy than deterministic averaging via implicit noise |
| **RL-Halt ($\lambda_{\mathrm{ent}}=0$)** | 12.51 | - | - | Zero entropy collapses policy onto premature deterministic stop |
| **RL-Halt ($\lambda_{\mathrm{ent}}=0.001$, Default)** | **45.00** | **39.2** | **2.7** | Optimal trade-off between policy exploration and adaptive depth allocation |
| **RL-Halt ($\lambda_{\mathrm{ent}}=0.1$)** | 31.35 | - | - | Over-regularization washes out length-specific stopping preferences |
| **RL-Halt ($T_{\max}=5$)** | 26.26 | - | - | Insufficient training budget fails to learn multi-step carry mechanics |
| **RL-Halt ($T_{\max}=10$)** | 48.70 | - | - | Compact training budget achieves peak extrapolation efficiency |

### Key Findings

- **Stability is distinct from extrapolation capability**: In Binary Addition, Dyck-1, and Unique Set, stochastic schedules (both $K=n \pm 5$ and RL-Halting) boost both accuracy and stability. However, on Copy, while RL-Halting reduces across-run variance from 13.2 to 2.7, oracle accuracy drops from 68.7% to 43.2%. This proves that stabilizing trajectory selection does not guarantee selecting the globally optimal extrapolating computation; models can stably lock onto a suboptimal path.
- **PonderNet loss weighting suffers from positive feedback collapse**: In PonderNet, depths receiving slightly higher stopping probability early in training receive greater effective task loss weight, triggering a feedback loop that collapses the policy into an overly deterministic shallow depth (Std. rises to 15.1). RL-Halting avoids this by decoupling task loss evaluation from policy weighting via single-sampled-depth REINFORCE updates.
- **Minimal computational overhead during training**: Forward computation is bounded by the maximum sampled depth in a batch $\max_i K_i$. With batch size 64, RL-Halting requires 20.00 average block evaluations per step, merely 5.4% higher than deterministic $K=n$ (18.97) and matching $K=n \pm 5$ (19.99). Wall-clock training duration for 50k steps across all schedules remains within 2.5 hours ($\pm 10$ minutes).

## Highlights & Insights

- **Reframing stopping schedules as training-time inductive biases**: Prevailing literature treats halting mechanisms (ACT, PonderNet) as test-time compute savers. This paper reveals that training-time depth allocation actively governs gradient geometry and trajectory selection, establishing stopping as an architectural training design choice.
- **Decoupled single-slice sampled-depth supervision**: Avoiding expensive multi-depth loss accumulation, the method supervises only one sampled slice per instance and detaches representations before policy evaluation, achieving adaptive stopping with virtually zero compute overhead.
- **Unified geometric and dynamical theoretical lenses**: The authors provide dual formal toy arguments: an optimization perspective (suppressing unaligned gradient residuals) and a dynamical systems perspective (enforcing contractive attractors to lower prediction flip rates).

## Limitations & Future Work

- **Scope restricted to synthetic algorithmic benchmarks**: Evaluations focus on arithmetic, formal languages, and sequence manipulation; validation on large-scale pretrained language models executing complex natural language reasoning (e.g., GSM8k, MATH, code generation) remains unaddressed.
- **The Stability-Optimality Mismatch**: As observed on the Copy task, regularizing variance can inadvertently cement suboptimal computation trajectories. Designing stopping objectives that explicitly favor scalable, extrapolating computations over mere consistency remains an open problem.
- **Future Directions**: Integrating learned stochastic stopping with architectural equilibrium constraints (such as spectral radius bounds in Deep Equilibrium Models) and extending stochastic depth allocation to latent reasoning loops in reasoning-oriented LLMs.

## Related Work & Insights

- **vs Looped Transformers (Fan et al., 2024)**: Fan et al. proved that Looped Transformers possess the expressive capacity for arithmetic length extrapolation but relied on brittle deterministic length-matched schedules ($K=n$). This paper exposes the severe OOD variance of that setup and establishes stochastic stopping as the missing stabilization mechanism.
- **vs PonderNet (Banino et al., 2021) & ACT (Graves, 2017)**: PonderNet optimizes a distribution-weighted loss across all depths, which frequently triggers deterministic collapse in looped extrapolation; RL-Halting replaces weighted accumulation with single-sampled-depth policy gradients, maintaining exploratory entropy and robust OOD stability.
- **vs Stochastic Depth & LayerDrop**: While traditional stochastic depth drops feedforward residual layers to prevent overfitting, this work randomly samples the unrolling depth of shared recurrent blocks, acting as a trajectory regularizer along the depth dimension.

## Rating

- Novelty: ⭐⭐⭐⭐ [Reframes stopping from test-time compute allocation to training-time trajectory regularization]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated over up to 32 independent seeds across multiple tasks, with controlled variance interventions and gradient residual ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear problem formulation, compelling empirical motivation, and rigorous theoretical toy justifications]
- Value: ⭐⭐⭐⭐ [Provides crucial design principles for stabilizing recurrent depth architectures and latent reasoning models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Stop the Sampler! Classifier-Based Adaptive Stopping for Sampling Kernels](https://en.papernotes.org/NeurIPS2026/generative_models/stop_the_sampler_classifier-based_adaptive_stopping_for_sampling_kernels/)
- [\[NeurIPS 2026\] Strong Stochastic Flow Maps](../generative_models/strong_stochastic_flow_maps.md)
- [\[NeurIPS 2026\] RigidFormer: Learning Rigid Dynamics using Transformers](../physics/rigidformer_learning_rigid_dynamics_using_transformers.md)
- [\[NeurIPS 2026\] Predictive Geometry of Hidden Trajectories in Transformers](https://en.papernotes.org/NeurIPS2026/interpretability/predictive_geometry_of_hidden_trajectories_in_transformers/)
- [\[NeurIPS 2026\] PRIM: Meta-Learned Bayesian Root Cause Analysis](https://en.papernotes.org/NeurIPS2026/causal_inference/prim_meta-learned_bayesian_root_cause_analysis/)

</div>

<!-- RELATED:END -->
