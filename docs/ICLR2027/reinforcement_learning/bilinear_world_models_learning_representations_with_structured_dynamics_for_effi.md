---
title: >-
  [Paper Note] Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control
description: >-
  [ICLR 2027][Reinforcement Learning][World Models] Constrains JEPA latent dynamics to a Cholesky-QR normalized bilinear form with closed-form action recovery, matching or beating SOTA control accuracy while cutting planning time by nearly three orders of magnitude.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - World Models
  - JEPA
  - Bilinear Dynamics
date: 2026-12-19
content_hash: bf33ffcffd6c7d78
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/) for clean math rendering, diagrams, and cross-venue search.

# Bilinear World Models: Learning Representations with Structured Dynamics for Efficient Control

**Conference**: ICLR 2027  
**arXiv**: [2609.36305](https://arxiv.org/abs/2609.36305)  
**OpenReview**: [https://openreview.net/forum?id=EKdVFcc2Vm](https://openreview.net/forum?id=EKdVFcc2Vm)  
**Area**: Reinforcement Learning  
**Keywords**: World Models, JEPA, Bilinear Dynamics, Koopman Embeddings, Gauss–Newton Planning  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/](https://en.papernotes.org/ICLR2027/reinforcement_learning/bilinear_world_models_learning_representations_with_structured_dynamics_for_effi/)  

## TL;DR
Bilinear World Models restrict JEPA latent dynamics to a Cholesky-QR normalized bilinear parameterization that enforces action recoverability by construction, enabling a reduced-subspace Gauss–Newton planner that matches or exceeds SOTA control success while cutting planning time by nearly three orders of magnitude and unlocking long-horizon and 20 Hz real-time control.

## Background & Motivation
Latent world models jointly learn an observation encoder and a latent transition model so that planning from high-dimensional images can happen in a compact latent space. While earlier methods such as PlaNet and Dreamer relied on pixel reconstruction decoders, recent Joint-Embedding Predictive Architectures (JEPAs) such as LeWorldModel (LeWM) and Sensorimotor World Models (SMWM) train entirely in latent space without reconstruction. Across both paradigms, however, latent dynamics are still parameterized by unconstrained neural networks, which invites representation collapse during joint training and forces test-time planning to rely on zeroth-order sampling methods like the Cross-Entropy Method (CEM).

This creates a sharp tension between predictor flexibility and downstream utility. On the representation side, an expressive black-box predictor can absorb complex nonlinearities on its own, leaving the encoder little incentive to organize latent coordinates around controllable physical degrees of freedom and requiring auxiliary distribution regularizers (LeWM) or separate inverse-dynamics networks (SMWM) to avert collapse. On the control side, unconstrained neural transitions rarely expose well-conditioned sensitivities, causing CEM to spend 7 to 32 minutes per 25-step episode and making longer-horizon or real-time closed-loop replanning impractical.

This paper flips the division of labor by shifting expressivity from the dynamics predictor onto the encoder, backed by a Koopman-theoretic result showing that any Lipschitz control-affine nonlinear system with pointwise independent action directions admits an injective embedding with bilinear dynamics and a full-rank action map. **Core idea: replace black-box neural latent dynamics with a Cholesky-QR normalized bilinear parameterization whose closed-form pseudoinverse enforces action recoverability to prevent collapse by construction, and exploit this differentiable structure with a reduced-subspace Gauss–Newton planner for thousand-fold faster control.**

## Method

### Overall Architecture
Bilinear World Models follow a decoder-free JEPA design operating entirely in latent space. Raw image observations are mapped by a ViT-Tiny encoder (5M parameters, identical to LeWM) into 192-dimensional latent states, where transitions are governed solely by four learned matrices defining a normalized bilinear predictor. During training, a closed-form pseudoinverse recovers actions from latent transitions to prevent collapse; after freezing the encoder and structured dynamics, an orthogonally projected residual model is fitted a posteriori to absorb contact-rich prediction errors for planning, and a Gauss–Newton planner optimizes control sequences in a coherent reduced action subspace.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image Observations & Actions<br/>(s_t, a_t, s_{t+1})"] --> B["ViT-Tiny Encoder<br/>192-D Latent State z_t"]
    B --> C["Normalized Bilinear Latent Dynamics<br/>Q(z_t)=CholQR(B+Cz_t), M=Q(z_t)R"]
    C --> D["Closed-Form Action Recovery & Anti-Collapse Training<br/>Forward Prediction + λ·Pseudoinverse Action Loss"]
    D -->|Freeze Encoder & A,B,C,R| E["Orthogonally Projected Planning Residual<br/>Fit Residual in Orthogonal Complement of Control Directions"]
    E --> F["Reduced-Subspace Gauss–Newton Planner<br/>Batched Finite-Diff Jacobian + Damped Update + Line Search"]
    F --> G["Smooth Control Sequence<br/>Long-Horizon & 20 Hz Real-Time Replanning"]
```

### Key Designs

**1. Normalized Bilinear Latent Dynamics: replacing black-box predictors with globally well-conditioned structured transitions**

Unconstrained neural predictors allow the encoder to retain tangled latent coordinates and complicate second-order trajectory optimization. Starting from the bilinear form $z_{t+1} = Az_t + (B+Cz_t)a_t$, a raw state-dependent action map $B+Cz_t$ can still become rank-deficient or ill-conditioned at certain states. The authors therefore apply a differentiable Cholesky–QR normalization that factors the action map into an orthonormal state-dependent basis and a learned state-independent scaling matrix:

$$z_{t+1} = A z_t + M(z_t) a_t, \qquad M(z_t) = Q(z_t) R, \qquad Q(z_t) = \mathrm{CholQR}(B + C z_t)$$

Although normalization introduces a nonlinear dependence on the state so the transition is no longer strictly bilinear, $Q(z_t)$ preserves the exact column subspace of $B+Cz_t$ while yielding a clean algebraic invariance: $M(z)^\top M(z) = R^\top Q(z)^\top Q(z) R = R^\top R$. Consequently, the singular values of the action map are identical to those of $R$ at every latent state, meaning $\sigma_{\min}(M(z)) = \sigma_{\min}(R)$ uniformly across $\mathcal{Z}$. Parameterizing the entire predictor with just $(A, B, C, R)$ forces the ViT-Tiny encoder to discover latent manifolds aligned with physical controllable degrees of freedom such as Cartesian coordinates and joint angles.

**2. Closed-Form Action Recovery & Anti-Collapse Training: preventing collapse structurally via analytic pseudoinverse**

Jointly optimizing an encoder and predictor without pixel reconstruction risks collapsing all observations to a constant embedding; prior work like SMWM counters this by training an auxiliary unconstrained inverse-dynamics network. Under the normalized bilinear parameterization, whenever $M(z_t)$ has full column rank (equivalently $\sigma_{\min}(R) > 0$), the action driving a latent transition can be recovered in closed form as $a_t = M(z_t)^\dagger (z_{t+1} - A z_t)$, where $M(z)^\dagger = (M(z)^\top M(z))^{-1} M(z)^\top$.

Instead of imposing a hard spectral constraint $R^\top R \succeq \varepsilon I$ during stochastic optimization, the training objective directly penalizes the discrepancy between the ground-truth action and this analytic inverse alongside forward latent prediction. Because Cholesky–QR is differentiable, gradients flow end-to-end through the normalization into the encoder and $(A, B, C, R)$. No separate inverse network or heuristic latent-distribution regularizer is needed, and tracking $\sigma_{\min}(R)$ throughout training (Appendix C.1) confirms that the action map remains bounded away from singularity across all four environments.

**3. Orthogonally Projected Planning Residual: correcting contact-rich errors without distorting representations**

Intentionally restricting the predictor during representation learning can leave systematic transition errors in contact-rich environments such as PushT and Cube. Relaxing the predictor during joint training would undermine the structural pressure placed on the encoder.

To resolve this, the authors train an auxiliary residual network $r_\psi(z, a)$ a posteriori—strictly after the encoder and $(A, B, C, R)$ are learned and frozen—and use it exclusively during planning. Crucially, the residual output is projected onto the orthogonal complement of the coherent control directions $P(z)$:

$$f_{\mathrm{plan}}(z, a) = A z + M(z) a + \bigl(I - P(z)P(z)^\top\bigr) r_\psi(z, a)$$

This projection prevents the residual from altering the learned control directions while still capturing unmodeled contact and interaction effects.

**4. Reduced-Subspace Gauss–Newton Planner: exploiting endpoint sensitivities for fast, smooth control**

To minimize the goal-reaching objective $\mathcal{L}(\mathbf{a}) = \frac{1}{2}\|z_H(\mathbf{a}) - z^\star\|^2 + \frac{c}{2}\|\mathbf{a}\|^2$, sampling-based planners like CEM treat the dynamics as a black box and roll out thousands of candidate sequences. The Gauss–Newton (GN) planner instead exploits the endpoint Jacobian $\mathcal{J}(\mathbf{a}) = \partial z_H(\mathbf{a}) / \partial \mathbf{a}$ to form a local quadratic model and update the action sequence iteratively.

Three practical design choices make GN fast and reliable in receding-horizon control: first, because each model action bundles $k=5$ low-level environment actions, optimizing every raw coordinate yields poorly conditioned systems, so updates are restricted via a lifting matrix $E$ to a coherent reduced subspace (cutting variables from 50 to 6–10 in 2D tasks and from 125 to 15 in Cube); second, directional finite differences ($\varepsilon = 10^{-3}$) estimate the reduced Jacobian $\widehat{\mathcal{J}E}$ through the full residual-augmented model in a single batched rollout; third, damped GN steps ($\mu = 10^{-4}$) are paired with parallel backtracking line search over $\{1, \frac{1}{2}, \frac{1}{4}, \frac{1}{8}\}$ and multi-candidate initialization for nonconvex tasks (16 candidates for PushT, 64 for Reacher). The quadratic action penalty ($c = 0.01$) also yields markedly smoother, lower-jerk trajectories than CEM.

### Loss & Training
Given a dataset of transitions $\Omega = \{(s_t, a_t, s_{t+1})_i\}_{i=1}^N$, the surrogate problem $\hat{\mathrm{P}}$ jointly minimizes forward latent dynamics error and closed-form action-recovery error:

$$\min_{\phi_\theta, A, B, C, R} \frac{1}{N}\sum_{t}\Big\|\phi_\theta(s_{t+1}) - A\phi_\theta(s_t) - M\big(\phi_\theta(s_t)\big)a_t\Big\|^2 + \lambda \frac{1}{N}\sum_{t}\Big\|a_t - \big[M(\phi_\theta(s_t))\big]^\dagger \big(\phi_\theta(s_{t+1}) - A\phi_\theta(s_t)\big)\Big\|^2$$

with $M(z) = \mathrm{CholQR}(B + C z) R$ and $\lambda = 30$ across all experiments. Every model uses a 5M-parameter ViT-Tiny encoder (192-D latent space) trained end-to-end in `bf16` on a single NVIDIA RTX 3090 (24 GB). Shared planner settings across tasks are $c = 0.01$, damping $\mu = 10^{-4}$, finite-difference step $\varepsilon = 10^{-3}$, and tolerance $10^{-6}$.

## Key Experimental Results
Evaluation is conducted on the four image-based control tasks in the LeWM benchmark suite—TwoRoom (2D navigation), PushT (2D contact-rich manipulation), Reacher (2D continuous control), and Cube / OG-Cube (3D manipulation)—measured over 100 start–goal episodes against the strongest JEPA world-model baselines, LeWM (LeWorld) and Sensorimotor World Models (SMWM).

### Main Results
The table below summarizes the exact metrics reported in the paper for standard 25-step planning (@25) and 20 Hz real-time moving-goal control (where the target follows a random walk and controller latency induces a delay of $L = \lceil \tau / \Delta \rceil$ steps with $\Delta = 50\text{ ms}$). Baselines use CEM on standard benchmarks and switch to iCEM for real-time control, whereas Bilinear World Models use the same Gauss–Newton planner throughout.

| Task | Protocol | Ours (Bilinear + GN) | Strongest Baseline (LeWorld / SMWM) | Gain |
|------|----------|----------------------|-------------------------------------|------|
| TwoRoom | Standard @25 Success | **100%** | Matched or lower (Fig. 1) | 100% solved |
| PushT | Standard @25 Success | **90%** | Matched or lower (Fig. 1) | Matches/beats SOTA |
| Reacher | Standard @25 Success | **75%** | Matched or lower (Fig. 1) | Matches/beats SOTA |
| Cube (3D) | Standard @25 Success | **99%** | 82% (17 pp behind) | **+17 pp** |
| All 4 Tasks | Standard @25 Wall-Clock Planning Time | **0.7–3.1 s** | 7–32 min (CEM) | ~2–3 orders of magnitude faster |
| M-TwoRoom | 20 Hz Moving-Goal Success | **68%** | 46% (iCEM) | **+22 pp** |
| M-PushT | 20 Hz Moving-Goal Success | **77%** | 47% (iCEM) | **+30 pp** |
| M-Reacher | 20 Hz Moving-Goal Success | **71%** | 45% (iCEM) | **+26 pp** |
| M-Cube | 20 Hz Moving-Goal Success | **93%** | 63% (iCEM) | **+30 pp** |

### Ablation Study
To disentangle the role of structured dynamics from the choice of planner, Appendix C.2 cross-evaluates CEM, iCEM, and GN across all three world models, while Section 6.2 tests horizon scaling up to @50 and @75 steps:

| Regime / Model–Planner Pairing | Observed Outcome | Note |
|--------------------------------|------------------|------|
| Long-Horizon TwoRoom @75 | **>75%** success vs **~40%** for LeWorld / SMWM | Much gentler degradation as horizon triples |
| Long-Horizon @75 Planning Time | **6.5 s** vs **~22 min** (SMWM) and **~1.4 h** (LeWorld) | Speedup widens at longer horizons |
| Bilinear + GN (Ours) | High success + seconds-level planning ($K_c$: 6–15, 20–40 iters) | Structured dynamics and GN reinforce each other |
| SMWM / LeWorld + GN | Inferior accuracy–speed trade-off vs Bilinear + GN (Fig. 8) | Unconstrained neural dynamics lack well-conditioned structure for GN |
| Bilinear + CEM | Competitive success rate, much higher planning cost | Confirms latent representation quality, but CEM cannot exploit structure |
| SMWM / LeWorld + iCEM | Faster than CEM, noticeable accuracy drop on harder tasks (Cube) | Real-time sampling trades accuracy for speed |

### Key Findings
- **Speedups stem from model–planner synergy, not the optimizer alone**: Applying Gauss–Newton to SMWM or LeWorld fails to replicate the accuracy–efficiency combination because unconstrained neural dynamics lack structured sensitivities, whereas pairing Bilinear World Models with CEM retains accuracy but forfeits the thousand-fold speedup.
- **Latent geometry aligns with controllable degrees of freedom**: PCA reveals that most latent variance concentrates in roughly as many principal components as action dimensions—PC1 and PC2 recover horizontal and vertical coordinates in TwoRoom, while dominant components in PushT, Reacher, and Cube trace sine–cosine circles matching physical joint or object angles.
- **Smoother trajectories and major real-time gains**: Incorporating quadratic action regularization directly into GN produces straight, low-jerk paths in TwoRoom, and low replanning latency yields an average ~27 percentage-point gain across the four 20 Hz moving-goal tasks.

## Highlights & Insights
- **Decoupling state-dependent rank conditioning via Cholesky–QR**: Factoring $M(z) = Q(z)R$ makes $M(z)^\top M(z) = R^\top R$ independent of $z$, preserving state-dependent control directions while collapsing global full-column-rank verification into a single scalar $\sigma_{\min}(R) > 0$.
- **Elevating anti-collapse from an auxiliary network to a structural property**: Rather than training a separate inverse-dynamics MLP as in SMWM, closed-form pseudoinverse recovery ties action identifiability directly to the same four dynamics matrices $(A, B, C, R)$, keeping the architecture remarkably compact.
- **Transferable a posteriori orthogonal residual**: Freezing the structured representation and fitting a planning-only residual strictly in the orthogonal complement $(I - P(z)P(z)^\top)$ is a clean blueprint for any physics-guided or Koopman-based controller that must handle contact nonlinearities without corrupting learned control geometry.

## Limitations & Future Work
- **Gap between theoretical expressiveness and finite approximation**: Proposition 1 guarantees an exact bilinear embedding only in continuous time and potentially infinite-dimensional Koopman spaces under control-affine dynamics, whereas the learned model is finite-dimensional (192-D), discrete-time, and nonlinearly normalized via Cholesky–QR; approximation bounds under non-affine actuation or hybrid contact remain open.
- **Missing quantitative ablation for the planning residual**: Appendix B.2.3 introduces the orthogonally projected residual $r_\psi(z, a)$ specifically to mitigate prediction errors in contact-rich tasks, yet the paper does not report a controlled ablation with vs. without this residual, leaving its exact contribution on PushT and Cube unquantified.
- **Limited benchmark scale and local-planner dependence**: Experiments cover four simulated visual tasks with at most 5-D actions (Cube) and full single-frame observability; scaling to high-DoF robotics, partial observability with recurrent state, or real-world hardware remains untested, and strongly nonconvex tasks like Reacher still require 64 candidate initializations for local GN.

## Related Work & Insights
- **vs LeWorldModel (LeWM, Maes et al., 2026)**: Both use a 5M ViT-Tiny encoder to train pixel-based JEPA world models without decoders, but LeWM relies on latent distribution regularization, neural dynamics, and CEM; Bilinear World Models replace the predictor with four matrices and GN planning, gaining +17 pp on Cube and cutting @75 planning time from ~1.4 hours to 6.5 seconds.
- **vs Sensorimotor World Models (SMWM, Ivashkov et al., 2026)**: SMWM prevents collapse by adding an unconstrained inverse-dynamics network alongside a black-box forward predictor; this paper achieves action recoverability analytically through the structured pseudoinverse, eliminating the auxiliary inverse network and enabling fast gradient-based control that outperforms SMWM+iCEM by ~27 pp on average in real-time moving-goal tasks.
- **vs Deep Koopman Control (e.g., DeepKoCo)**: Prior deep Koopman approaches typically operate on low-dimensional state measurements or rely on autoencoder pixel reconstruction; combining normalized bilinear Koopman-inspired dynamics with a decoder-free JEPA objective extends structured latent control directly to high-dimensional visual observations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clean synthesis of Koopman-inspired bilinear dynamics, Cholesky–QR global conditioning, and structural JEPA anti-collapse via closed-form action recovery.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers standard, long-horizon, 20 Hz real-time moving-goal, and model×planner cross-evaluations, though it lacks a quantitative ablation of the planning residual and $\lambda$ sensitivity, and reports several main baseline numbers only graphically.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from motivation and theory to control and empirical geometry analysis, with compelling PCA and trajectory-smoothness visualizations.
- Value: ⭐⭐⭐⭐⭐ Bridges a major practical gap for visual JEPA world models—moving from multi-minute offline planning to seconds-level, real-time closed-loop control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning Commute-Time-Preserving World Models for Planning](learning_commute-time-preserving_world_models_for_planning.md)
- [\[ICLR 2026\] Learning Massively Multitask World Models for Continuous Control](../../ICLR2026/reinforcement_learning/learning_massively_multitask_world_models_for_continuous_control.md)
- [\[ICLR 2027\] Latent World Models Should Plan with Distances Along the Latent Manifold](latent_world_models_should_plan_with_distances_along_the_latent_manifold.md)
- [\[ICLR 2026\] WIMLE: Uncertainty-Aware World Models with IMLE for Sample-Efficient Continuous Control](../../ICLR2026/reinforcement_learning/wimle_uncertainty-aware_world_models_with_imle_for_sample-efficient_continuous_c.md)
- [\[AAAI 2027\] Zero-Shot Control from Latent World Models via Compiled Transition Memory](../../AAAI2027/reinforcement_learning/zero-shot_control_from_latent_world_models_via_compiled_transition_memory.md)

</div>

<!-- RELATED:END -->
