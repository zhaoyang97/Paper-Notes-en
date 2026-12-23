---
date: 2026-10-29
content_hash: 67111fac74ffe089
description: '[NeurIPS 2026][Image Generation][Flow Matching] Addressing the reliance
  of traditional flow matching on time-conditioned networks and multi-step ODE integration,
  this paper proves that when the target distribution is supported on a lower-dimensional
  manifold with codimension at least two, a time-independent autonomous flow achieves
  exact pushforward measure transport via divergence balance, and introduces a kernel-free
  stop-gradient objective to learn one-step generative maps…'
tags:
- NeurIPS 2026
- Image Generation
- Flow Matching
- Autonomous Flows
- Beckmann Transportation
- One-Step Generation
- Conservation Laws along Characteristics
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps/) for clean math rendering, diagrams, and cross-venue search.

# Beckmann Transport Models: From Autonomous Flows to One-Step Maps

**Conference**: NeurIPS 2026  
**arXiv**: [2608.01692](https://arxiv.org/abs/2608.01692)  
**Paper**: [https://arxiv.org/abs/2608.01692](https://arxiv.org/abs/2608.01692)  
**Area**: Image Generation  
**Keywords**: Flow Matching, Autonomous Flows, Beckmann Transportation, One-Step Generation, Conservation Laws along Characteristics  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps/](https://en.papernotes.org/NeurIPS2026/image_generation/beckmann_transport_models_from_autonomous_flows_to_one-step_maps/)  

## TL;DR
Addressing the reliance of traditional flow matching on time-conditioned networks and multi-step ODE integration, this paper proves that when the target distribution is supported on a lower-dimensional manifold with codimension at least two, a time-independent autonomous flow achieves exact pushforward measure transport via divergence balance, and introduces a kernel-free stop-gradient objective to learn one-step generative maps directly from samples.

## Background & Motivation
Standard flow matching and continuous-time diffusion models generate samples by transporting probability mass from a base prior $\mu_0$ to a target data distribution $\mu_1$ through a time-dependent velocity field $b_t(x)$ integrated via ordinary differential equations (ODEs). Modeling time-dependent vector fields forces neural architectures to incorporate complex time embeddings (such as sinusoidal positional encodings or adaptive normalization layers), while generation at inference time incurs substantial computational overhead due to multi-step numerical integration. Equilibrium Matching (EqM) recently proposed discarding time conditioning entirely, directly minimizing a regression loss over time-independent velocity fields $b(x)$ to perform generation via an autonomous dynamical system $\dot{X}_t = b(X_t)$.

However, stripping away time conditioning introduces a profound theoretical and practical dilemma: does an autonomous velocity field genuinely guarantee exact transport from the base distribution to the target distribution? Can the streamlines avoid trapping, circulating, or distorting probability mass allocation? Theoretical analysis reveals that EqM's original loss artificially scales the regression target by a decaying schedule function, violating the source-sink continuity balance inherent to probability transport. This leads to catastrophic mass allocation errors—up to 20-fold discrepancies in basin weights across multimodal targets. Furthermore, without rigorous mathematical guarantees on manifold codimension and trajectory endpoint behavior, the theoretical convergence and measure-preserving properties of autonomous flows remained an open question.

This paper tackles the challenge by linking autonomous flows to Beckmann's classical transportation problem in optimal transport theory. Grounded in the divergence equation $\nabla \cdot j = \mu_0 - \mu_1$ for time-averaged probability fluxes, the work systematically establishes the decisive roles of flux balance and characteristic conservation in measure transport. **Core idea: prove that when the target distribution is supported on a lower-dimensional manifold with codimension at least two, a time-independent flow matching drift field constitutes a mathematically rigorous autonomous transport flow; furthermore, show that its endpoint map remains constant along characteristics satisfying the conservation law $b \cdot \nabla T = 0$, deriving a kernel-free stop-gradient objective to train one-step generative maps directly from samples.**

## Method

### Overall Architecture
Beckmann Transport Models (BTM) construct a cohesive theoretical and algorithmic pipeline bridging time-averaged probability fluxes, autonomous dynamical flows, and one-step generative maps. The framework begins by formulating a time-independent flow matching regression objective whose population minimizer $b(x)$ satisfies Beckmann's divergence constraint $\nabla \cdot (\nu b) = \mu_0 - \mu_1$. Driven by this autonomous field, particles evolve along characteristic streamlines toward the lower-dimensional target manifold, reaching their final state upon first arrival via a trajectory freezing convention. Finally, utilizing the Eulerian evolution equation of the flow map and its stationary conservation law along characteristics, BTM introduces a direct one-step mapping network objective that bypasses multi-step ODE integration entirely.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Base and Target Distribution Sampling<br/>x0 ~ μ0, x1 ~ μ1"] --> B["Self-Stopping Straight Interpolant<br/>Is = αs x0 + (1-αs) x1"]
    B --> C["Time-Independent Drift Learning<br/>min ||b(Is) - d/ds Is||^2"]
    C --> D["Characteristic Endpoint Map Analysis<br/>b(x) · ∇T(x) = 0"]
    D --> E["Kernel-Free Stop-Gradient Map Learning<br/>Stop-gradient Euler residual update"]
    E --> F["One-Step Forward Inference & Iteration<br/>x1 = T(x0)"]
```

### Key Designs

**1. Autonomous Flow Matching & Divergence Balance: Rectifying EqM Mass Allocation Bias**
In standard flow matching, the probability density path $\mu_s$ generated by an interpolant $I_s = \alpha_s x_0 + \beta_s x_1$ satisfies the continuity equation $\partial_s \mu_s + \nabla \cdot (b_s \mu_s) = 0$. Integrating $s$ from 0 to 1 yields the time-averaged probability flux $j = \int_0^1 b_s \mu_s \, ds$, which inherently obeys Beckmann's divergence equation $\nabla \cdot j = \mu_0 - \mu_1$. Restricting optimization to time-independent vector fields $b(x)$ reveals that the population minimizer satisfies $j = \nu b$, where $\nu = \int_0^1 \mu_s \, ds$ is the occupation density. Under this formulation, $\mu_0$ acts strictly as the source and $\mu_1$ as the sole sink of the vector field.

Geometrically, when the target distribution is supported on a compact, smooth, boundaryless $k$-dimensional submanifold $\mathcal{M}_1 \subset \mathbb{R}^d$ with codimension $q = d - k \ge 2$, the velocity field points uniformly toward the target manifold without passing through it. Consequently, almost every initial condition reaches $\mathcal{M}_1$ at a finite hitting time $\tau(x_0) < \infty$. In contrast, EqM artificially introduces an ad-hoc schedule $c_s(x_1 - x_0)$ into its regression target, severing the alignment with the interpolant velocity $\dot{I}_s$. This breaks the divergence balance and induces severe basin mass distortion (up to 20× MAE). BTM restores consistency by incorporating the schedule directly into a self-stopping straight interpolant with $\dot{\alpha}_1 = 0$, ensuring the drift vanishes smoothly at the data support while preserving exact, unbiased pushforward transport.

**2. Finite-Mass Weighted Beckmann Currents & Coulomb Transport: Optimal Transport Foundations**
Classical Beckmann transportation characterizes the Wasserstein-1 distance $W_1(\mu_0, \mu_1)$ by minimizing the $L^1$ norm $\int |j(x)| \, dx$ subject to $\nabla \cdot j = \mu_0 - \mu_1$. BTM demonstrates that for any strictly positive weight $\nu$ of finite mass, the unique minimizer of the weighted Beckmann quadratic energy:
$$j_\nu := \arg\min_{j \in \mathcal{J}_\nu} \frac{1}{2}\int_{\mathbb{R}^d} \frac{|j(x)|^2}{\nu(x)} \, dx, \quad \mathcal{J}_\nu := \left\{ j \in L^2(\nu^{-1}dx; \mathbb{R}^d) : \nabla \cdot j = \mu_0 - \mu_1 \right\}$$
defines a valid autonomous transport provided it points uniformly toward $\mathcal{M}_1$ near the boundary. Furthermore, the standard flow matching current provides an explicit upper bound on Beckmann's functional: $W_1^2(\mu_0, \mu_1) \le (\int |j_{\mathrm{FM}}| \, dx)^2 \le \int \nu |b_{\mathrm{FM}}|^2 \, dx \le \int_0^1 \int |b_s|^2 \, d\mu_s \, ds$.

Additionally, setting $\nu \equiv 1$ recovers the canonical Coulomb field governed by Poisson's equation $\Delta \phi = \mu_0 - \mu_1$:
$$b(x) = \frac{1}{\omega_d}\int_{\mathbb{R}^d} \frac{x-y}{|x-y|^d} \, (\mu_0 - \mu_1)(dy)$$
This closed-form formulation delivers a training-free transport mechanism directly computable from empirical sample batches, uncovering an intrinsic connection between Poisson Flow Generative Models (PFGM) and autonomous flow matching from a potential-theoretic perspective.

**3. Characteristic Conservation Laws & Kernel-Free Stop-Gradient Map Learning**
To eliminate numerical ODE integration at test time, BTM examines the Eulerian evolution of the flow map. Letting $X_t(x)$ denote the autonomous trajectory under the freezing convention $X_t(x) = T(x)$ for $t \ge \tau(x)$, the flow map satisfies the Eulerian equation $\partial_t X_t(x) = b(x) \cdot \nabla X_t(x)$. As $t \to \infty$, the trajectory reaches its terminal endpoint $T(x) := \lim_{t\to\infty} X_t(x)$. Because the destination $T(X_t(x)) = T(x)$ remains invariant along any characteristic streamline, differentiating with respect to $t$ establishes the stationary conservation law:
$$b(x) \cdot \nabla T(x) = 0 \quad (x \notin \mathcal{M}_1), \qquad T(x) = x \quad (x \in \mathcal{M}_1)$$

This conservation law motivates training a one-step map network directly from data samples. Exploiting the conditional expectation identity $b(x) = \mathbb{E}[\dot{I}_s \mid I_s = x]$, BTM proposes a stop-gradient objective augmented with a boundary penalty:
$$\mathcal{L}(T) = \mathbb{E}_{s, x_0, x_1} \left[ \left| T(I_s) - \mathrm{sg}\left(T(I_s) + \dot{I}_s \cdot \nabla T(I_s)\right) \right|^2 \right] + \lambda \mathbb{E}_{x_1} \left[ |T(x_1) - x_1|^2 \right]$$
The paper proves that the population-level stop-gradient update vanishes identically at the true transport map $T$. Unlike kernel-based approaches such as Drifting that require tuning sensitive MMD hyperparameters, BTM avoids pairwise kernel evaluations, enables direct one-step generation, and allows iterated evaluations $T(T(x))$ to sharpen samples and suppress residual artifacts along characteristic manifolds.

### Loss & Training
The BTM methodology provides two practical learning tracks:
1. **Autonomous Drift Learning**: Sample $s \sim U[0, 1], x_0 \sim \mu_0, x_1 \sim \mu_1$, compute interpolant state $I = \alpha_s x_0 + (1-\alpha_s) x_1$ and time derivative $\dot{I} = \dot{\alpha}_s (x_0 - x_1)$, and optimize the unconditioned network $b_\theta$ using MSE regression $\frac{1}{|\mathcal{B}|} \sum |b_\theta(I) - \dot{I}|^2$.
2. **One-Step Map Learning**: The map network $T_\theta$ directly predicts target coordinates. During backward passes, Vector-Jacobian Products (VJPs) efficiently evaluate $\dot{I} \cdot \nabla T_\theta(I)$, adding it to $T_\theta(I)$ under a `stop_gradient` operator. For latent ImageNet 256×256 experiments, stabilization techniques include an adaptive sample weighting factor $w = (\lVert\Delta\rVert_2^2 + c)^{-p}$, last-layer gradient-norm balancing for $\lambda$, and an endpoint noisy boundary anchor restricted to $s > 0.8$.

## Key Experimental Results

### Main Results
The framework is rigorously validated on 2D atomic distributions with unequal weights, 6D embedded spiral manifolds, and class-conditional ImageNet 256×256 generation.

| Task / Model | Inference Steps (NFE) | Guidance (CFG) | Primary Metric (FID / MAE) | Baseline Metric | Gain / Improvement |
|---|---|---|---|---|---|
| 2D 5-Atom Mass Allocation | ODE | None | **MAE = 0.005** | MAE = 0.102 (EqM) | 20× reduction in allocation error |
| ImageNet 256×256 (EqM-XL/2) | ODE | None | **FID = 1.87** | FID = 1.90 (EqM Original) | Improved FID at zero additional cost |
| ImageNet 256×256 One-Step (BTM) | 1 | None | **FID = 17.58** | FID = 30.10 (iCT) | Substantial leap over unguided 1-step SOTA |
| ImageNet 256×256 Baseline (MeanFlow) | 1 | CFG | FID = 3.43 | - | Heavily reliant on strong CFG guidance |

### Ablation Study
Ablations examine model scaling, iterated composition passes, and the sensitivity of mass allocation bias to EqM's schedule exponent $\kappa$.

| Config / Variant | Metric | Note |
|---|---|---|
| BTM B/2 (80 epochs, 1-NFE) | FID = 62.14 | Small model baseline (131M parameters) |
| BTM XL/2 (80 epochs, 1-NFE) | FID = 47.58 | Scaling up to 637M parameters cuts FID by 14.56 |
| BTM XL/2 (1280 epochs, 1-NFE) | FID = 17.58 | Fully converged one-step generation |
| BTM XL/2 (1280 epochs, 2-NFE) | FID = 17.04 | Self-composition iteration sharpens output |
| BTM XL/2 (1280 epochs, 5-NFE) | FID = 16.53 | 5 composition passes deliver consistent gains |
| EqM Bias Ablation ($\kappa = 0$) | MAE = 0.007 | Algebraically identical to BTM; unbiased |
| EqM Bias Ablation ($\kappa = 0.8$) | MAE = 0.102 | Vanishing schedule breaks divergence balance |
| EqM Bias Ablation ($\kappa = 0.9$) | MAE = 0.175 | Allocation error deteriorates by up to 25× |

### Key Findings
- **Divergence balance is essential for unbiased probability transport**: On the 2D unequal 5-atom benchmark, EqM's artificial damping schedule $c_s$ causes dominant basins to expand while shrinking minor modes toward extinction (MAE = 0.102). In contrast, BTM's consistent regression target $\dot{I}_s$ preserves source-sink divergence balance, maintaining precise basin proportions (MAE = 0.005).
- **Semigroup properties facilitate effective iterated composition**: Repeatedly applying the learned map network $T_\theta(T_\theta(x))$ without adding noise or schedule re-weighting iteratively projects representations closer to the true data manifold, visibly sharpening digit contours on MNIST and steadily improving latent ImageNet FID from 17.58 (1-NFE) to 16.53 (5-NFE).
- **Physical validity of training-free Coulomb transport**: On a 5D embedded Swiss-roll target, a neural-network-free Coulomb field computed purely via batch Monte Carlo integration successfully draws and collapses a standard Gaussian cloud onto the underlying manifold.

## Highlights & Insights
- **Grounding autonomous generative modeling in Beckmann transportation and continuum mechanics**: Provides the first rigorous proof of measure preservation for autonomous flow matching, highlighting that a manifold codimension of $q \ge 2$ is mathematically necessary to prevent streamlines from leaking across the target support.
- **Bypassing explicit velocity integration via characteristic conservation**: Leveraging $b(x) \cdot \nabla T(x) = 0$ alongside flow matching conditional expectations enables training one-step generators without two-stage distillation or kernel tuning.
- **Unified single-step and iterative inference**: Offers flexible inference trade-offs where practitioners can execute single forward evaluations for maximum throughput or run small numbers of iterative compositions for enhanced visual fidelity.

## Limitations & Future Work
- **Absence of Classifier-Free Guidance (CFG)**: The current one-step formulation does not incorporate CFG, leaving a gap between its unguided FID (17.58) and heavily guided distillation baselines (e.g., MeanFlow at 3.43). Adapting CFG to autonomous characteristic maps is a promising open direction.
- **Codimension requirement constraints**: The theoretical proof requires $q = d - k \ge 2$, necessitating zero-padding in full-dimensional spaces and raising theoretical questions regarding real-world image manifolds with varying local intrinsic dimensions.
- **Potential for discrete generative modeling**: Since discrete text tokens naturally occupy vertices of the probability simplex (satisfying the atomic singular target condition), BTM's conservation laws offer a compelling foundation for discrete sequence generation.

## Related Work & Insights
- **vs Equilibrium Matching (EqM)**: EqM pioneered autonomous flow modeling heuristically, but its regression target creates severe density distortion. BTM provides theoretical justification, fixes the bias via consistent velocity matching, and achieves superior FID at identical training cost.
- **vs Consistency Models & Rectified Flow**: Consistency and flow distillation models depend on multi-step teacher trajectories or iterative self-distillation phases. BTM directly formulates a one-step objective from static conservation laws, avoiding teacher ODE integration.
- **vs Drifting**: While Drifting also targets one-step mappings, it relies on MMD kernel forces that are sensitive to kernel choices and bandwidth hyperparameters. BTM leverages localized characteristic conservation and stop-gradient updates, eliminating all kernel dependencies.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Provides the first rigorous measure-preservation proof for autonomous flows and derives an innovative characteristic-conservation one-step mapping objective]
- Experimental Thoroughness: ⭐⭐⭐⭐☆ [Encompasses 2D atomic targets, 6D manifold flows, training-free Coulomb models, and latent ImageNet 256×256; would benefit from exploring CFG integration]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally rigorous and clear, seamlessly bridging continuum transport mechanics with deep generative model algorithms]
- Value: ⭐⭐⭐⭐⭐ [Establishes foundational mathematical principles for autonomous, time-unconditioned generative flows and kernel-free one-step generation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Generate in Reconstruction Space, Match in Semantic Space: Transport Geometry for One-Step Generation](https://en.papernotes.org/NeurIPS2026/image_generation/generate_in_reconstruction_space_match_in_semantic_space_transport_geometry_for/)
- [\[CVPR 2026\] ChordEdit: One-Step Low-Energy Transport for Image Editing](../../CVPR2026/image_generation/chordedit_one-step_low-energy_transport_for_image_editing.md)
- [\[ICLR 2026\] TwinFlow: Realizing One-step Generation on Large Models with Self-adversarial Flows](../../ICLR2026/image_generation/twinflow_realizing_one-step_generation_on_large_models_with_self-adversarial_flo.md)
- [\[ECCV 2026\] DuoFlow: JVP-Free Finite-Difference Mean Flows for One-Step Image Generation](https://en.papernotes.org/ECCV2026/image_generation/duoflow_jvp-free_finite-difference_mean_flows_for_one-step_image_generation/)
- [\[NeurIPS 2026\] DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision](diffratio_training_one-step_diffusion_models_without_teacher_supervision.md)

</div>

<!-- RELATED:END -->
