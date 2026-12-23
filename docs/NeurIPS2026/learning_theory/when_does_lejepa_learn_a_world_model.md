---
title: >-
  [Paper Note] When Does LeJEPA Learn a World Model?
description: >-
  [NeurIPS 2026][Joint-Embedding Predictive Architecture (JEPA)] This paper theoretically proves that LeJEPA (alignment loss combined with isotropic Gaussian regularization) linearly recovers the ground-truth latent variables from nonlinear observations, and rigorously establishes that the Gaussian is the unique latent distribution that guarantees linear identifiability.
tags:
  - "NeurIPS 2026"
  - "Joint-Embedding Predictive Architecture (JEPA)"
  - "World Models"
  - "Linear Identifiability"
  - "Hermite Polynomials"
  - "Sturm-Liouville Theory"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/when_does_lejepa_learn_a_world_model/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/when_does_lejepa_learn_a_world_model/) for clean math rendering, diagrams, and cross-venue search.

# When Does LeJEPA Learn a World Model?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26379](https://arxiv.org/abs/2605.26379)  
**OpenReview**: [https://openreview.net/forum?id=UmYyYHEj9P](https://openreview.net/forum?id=UmYyYHEj9P)  
**Area**: Learning Theory  
**Keywords**: Joint-Embedding Predictive Architecture (JEPA), World Models, Linear Identifiability, Hermite Polynomials, Sturm-Liouville Theory  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/when_does_lejepa_learn_a_world_model/](https://en.papernotes.org/NeurIPS2026/learning_theory/when_does_lejepa_learn_a_world_model/)  

## TL;DR
This paper theoretically proves that LeJEPA (alignment loss combined with isotropic Gaussian regularization) linearly recovers the ground-truth latent variables from nonlinear observations, and rigorously establishes that the Gaussian is the unique latent distribution that guarantees linear identifiability.

## Background & Motivation
Joint-Embedding Predictive Architectures (JEPAs) have emerged as a premier paradigm in self-supervised learning for training world models. Unlike generative autoencoders or pixel-level reconstruction frameworks, JEPAs predict representations in embedding space rather than pixel space, preventing models from wasting capacity on irrelevant high-frequency textures or unpredictable sensor noise. However, when a self-supervised representation is treated as a foundational world model, a fundamental question remains open: under what mathematical conditions does the learned latent space become a faithful coordinate map of the physical world's underlying degrees of freedom? If a learned representation entangles distinct causal factors—scrambling object positions with colors, or velocities with textures—it may excel at narrow benchmark tasks yet catastrophically fail under environmental distribution shifts or compositional generalization requirements.

Practitioners routinely evaluate representation quality via linear probing, an evaluation protocol whose underlying mathematical premise is linear identifiability—the guarantee that the learned latent representations recover the true latent factors up to simple orthogonal transformations. Classical nonlinear Independent Component Analysis (Nonlinear ICA) has established that recovering true latents from nonlinear mixtures without auxiliary structure is mathematically ill-posed. Existing self-supervised learning and JEPA architectures have relied heavily on heuristics—such as momentum teacher networks, stop-gradients, or empirical clustering—without explicit distribution specifications, leaving any formal identifiability guarantees completely out of reach. While recent work on LeJEPA introduced Sketched Isotropic Gaussian Regularization (SIGReg) to prevent representation collapse and stabilize pixel-level training, whether its learned embeddings provably invert nonlinear mixing to recover the true world states remained unproven.

This work provides the first rigorous mathematical foundation to resolve this gap. The authors formulate a broad class of stationary worlds whose latents evolve via additive-noise diffusion, proving that LeJEPA's dual objectives of alignment and Gaussian regularization force the global optimum to linearly recover the underlying latents. **Core idea: by leveraging the Hermite polynomial spectral decomposition of the Ornstein-Uhlenbeck transition operator, any degree of nonlinear distortion is strictly penalized by the temporal alignment loss, forcing the optimal encoder to be a linear orthogonal map; Sturm-Liouville theory further establishes that the Gaussian is the unique latent distribution that enables this linear recovery guarantee.**

## Method

### Overall Architecture
The theoretical framework bridges the data-generating process of the world and the learning objective of LeJEPA. The world generates latent variables $z \in \mathbb{R}^n$ drawn from an isotropic standard Gaussian $z \sim \mathcal{N}(0, I_n)$, which undergo an unknown nonlinear mixing map $g: \mathbb{R}^n \to \mathcal{X}$ to produce observations $x = g(z)$. Correlated positive pairs $(x, x')$ are generated by a continuous-time stationary Ornstein-Uhlenbeck (OU) additive-noise diffusion process. The learner trains a parameterized encoder $f: \mathcal{X} \to \mathbb{R}^n$, defining the composed map $h = f \circ g: \mathbb{R}^n \to \mathbb{R}^n$. LeJEPA trains $h$ to minimize the alignment distance between positive pairs while constraining the embedding distribution to match an isotropic standard Gaussian via SIGReg.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Ground-Truth Latent Generation & OU Transition<br/>z ~ N(0, I_n) stationarily evolves to z'"] --> B["Nonlinear Physical Mixing & Observations<br/>x = g(z), x' = g(z')"]
    B --> C["Gaussian Regularization Constraint (SIGReg)<br/>Constrains embedding covariance and marginal distribution"]
    C --> D["Positive Alignment Loss Maximizing Correlation<br/>Hermite spectral decay strictly penalizes nonlinearities"]
    D --> E["Sturm-Liouville First Eigenfunction Linearity<br/>Uniquely excludes all non-Gaussian latent distributions"]
    E --> F["Linear Orthogonal World Model & Optimal Planning<br/>Recovers true degrees of freedom h(z) = Qz, Q ∈ O(n)"]
```

### Key Designs

**1. Hermite polynomial spectral decomposition and forward linear identifiability: suppressing nonlinear distortion via spectral contraction**
Analyzing arbitrary nonlinear neural network mappings directly is intractable. The authors employ the probabilist Hermite polynomial family $\{H_\alpha\}_{\alpha \in \mathbb{N}^n}$, which forms an orthonormal basis for $L^2(\mathbb{R}^n, \gamma_n)$ under Gaussian measure. Any zero-mean, unit-variance component $h_i(z)$ is decomposed into orthogonal Hermite modes grouped by total degree $d = |\alpha|$, with variance fractions satisfying $\sum_{d \ge 1} w_d^{(i)} = 1$. By Mehler's formula, the Ornstein-Uhlenbeck transition operator diagonalizes across Hermite modes: each degree-$d$ component attenuates across time steps by exactly $\rho^d$, where $\rho \in (0, 1)$ is the autocorrelation coefficient. Because $\rho^d < \rho$ for all $d \ge 2$, any nonlinear distortion spills variance into higher-order modes that decay strictly faster, reducing cross-view correlation:

$$\mathbb{E}[h_i(z') h_i(z)] = w_1^{(i)} \rho + w_2^{(i)} \rho^2 + w_3^{(i)} \rho^3 + \cdots \le \rho$$

Equality holds if and only if $w_1^{(i)} = 1$ and $w_{d \ge 2}^{(i)} = 0$ for all $d \ge 2$, requiring every component $h_i(z)$ to be purely linear. Combined with the whitening constraint $\mathrm{Cov}(h(z)) = I_n$ enforced by SIGReg, this proves that $h(z) = Qz$ for some global orthogonal matrix $Q \in O(n)$.

**2. Sturm-Liouville generator and converse proof of Gaussian uniqueness: non-Gaussian priors break linear identifiability**
After establishing that Gaussian latents yield linear identifiability, the authors address whether other distributions share this property. Under continuous constant diffusion $K > 0$, the infinitesimal generator $\mathcal{D}$ of the transition operator defines an eigenvalue problem in self-adjoint Sturm-Liouville form:

$$\mathcal{D}\varphi = \frac{1}{p(z_i)} \frac{d}{dz_i} \left[ K p(z_i) \varphi'(z_i) \right] = -\lambda \varphi(z_i)$$

Classical Sturm-Liouville oscillation theory dictates that the slowest non-constant eigenfunction $\varphi_1(z_i)$ has zero interior roots and is strictly monotonic. For the encoder's optimal feature to be linear, $\varphi_1(z_i) = a z_i + b$ must be affine, forcing its derivative $\varphi_1' = a$ to be constant. Substituting into the generator equation collapses it to a linear ODE for the score function: $(\log p)'(z_i) = -\frac{\lambda}{K}(z_i + b/a)$. Integrating both sides reveals that the only normalizable probability density satisfying this condition is a Gaussian density $\log p(z_i) \propto -(z_i - \mu)^2$. Thus, any non-Gaussian latent distribution (such as Laplace or uniform) yields a nonlinear first eigenfunction, fundamentally breaking linear identifiability.

**3. Approximate identifiability bound and optimal latent planning guarantees: bridging theory and practical control**
In practical training, empirical loss objectives cannot reach absolute zero. Theorem 5.3 establishes a perturbation stability bound: if the encoder exhibits a whitening error $\|\mathrm{Cov}(h(z)) - I_n\|_F \le \varepsilon$ and an alignment gap $\delta$, the mean squared recovery error from the best orthogonal matrix $Q \in O(n)$ is bounded by the nonlinear residual energy $W_{\mathrm{nl}}$:

$$\min_{Q \in O(n)} \mathbb{E}[\|h(z) - Qz\|^2] \le W_{\mathrm{nl}} + (\varepsilon + W_{\mathrm{nl}})^2 \le \frac{\delta}{2\rho(1-\rho)} + \left(\varepsilon + \frac{\delta}{2\rho(1-\rho)}\right)^2$$

where $2\rho(1-\rho)$ represents the spectral gap between degree-1 and degree-2 eigenvalues. Furthermore, Theorem 5.4 demonstrates the preservation of rotation-invariant control objectives: any task cost dependent only on Euclidean distances, inner products, or covariant quadratic forms (such as goal-reaching $\ell_T(z) = \|z - z^*\|^2$ or Linear-Quadratic Regulators) planned in the learned latent space yields control actions and values mathematically identical to those planned in the true physical state space.

### Loss & Training
The empirical training objective of LeJEPA balances invariance (alignment) loss $\mathcal{L}_{\mathrm{inv}}$ and the Gaussianity regularization term $\mathcal{L}_{\mathrm{SIG}}$:

$$\mathcal{L} = (1 - \lambda) \mathbb{E}_{(x, x')}\left[ \|f(x') - f(x)\|^2 \right] + \lambda \mathcal{L}_{\mathrm{SIG}}(f(x))$$

Here, $\mathcal{L}_{\mathrm{SIG}}$ leverages empirical characteristic functions over random 1D projections against analytic Gaussian characteristic functions to enforce an isotropic standard Gaussian distribution. The hyperparameter $\lambda$ is balanced around 0.05; excessive regularization collapses representations to pure random Gaussian noise, while insufficient regularization leads to dimensional collapse.

## Key Experimental Results

### Main Results
To evaluate the theory under complex nonlinear observation mixings, experiments were conducted using RealNVP coupling layers across latent dimensions scaling from $N = 2$ up to $N = 1024$. The linear determination coefficient $R^2(h \to z)$ was compared across three Gaussianity-enforcing regularizers: SIGReg, VICReg, and InfoNCE.

| Latent Dimension $N$ | Raw Baseline $R^2(x \to z)$ | LeJEPA (SIGReg) | VICReg | InfoNCE ($\sigma=1.0$) |
|---|---|---|---|---|
| 2 | $0.781 \pm 2.1 \times 10^{-3}$ | $\mathbf{0.999998 \pm 3.4 \times 10^{-7}}$ | $0.999996 \pm 8.4 \times 10^{-7}$ | $0.950961 \pm 1.6 \times 10^{-3}$ |
| 8 | $0.728 \pm 1.0 \times 10^{-2}$ | $\mathbf{0.999993 \pm 9.0 \times 10^{-7}}$ | $0.999988 \pm 4.8 \times 10^{-7}$ | $0.886818 \pm 4.2 \times 10^{-2}$ |
| 32 | $0.737 \pm 2.3 \times 10^{-3}$ | $\mathbf{0.999981 \pm 7.2 \times 10^{-7}}$ | $0.999981 \pm 9.4 \times 10^{-7}$ | $0.907809 \pm 2.6 \times 10^{-2}$ |
| 128 | $0.739 \pm 6.1 \times 10^{-4}$ | $0.999938 \pm 3.2 \times 10^{-7}$ | $\mathbf{0.999942 \pm 7.2 \times 10^{-7}}$ | $0.566955 \pm 6.6 \times 10^{-3}$ |
| 512 | $0.749 \pm 3.0 \times 10^{-4}$ | $0.999775 \pm 6.7 \times 10^{-7}$ | $\mathbf{0.999785 \pm 6.9 \times 10^{-7}}$ | $0.704393 \pm 2.6 \times 10^{-4}$ |
| 1024 | $0.763 \pm 1.7 \times 10^{-4}$ | $0.999561 \pm 1.2 \times 10^{-6}$ | $\mathbf{0.999582 \pm 1.1 \times 10^{-6}}$ | $0.720241 \pm 2.0 \times 10^{-4}$ |

### Ablation Study
On a pixel-based DeepMind Control Suite benchmark (Reacher, 2-DOF joint angles $z = (\theta_0, \theta_1)$), models were evaluated under isotropic Gaussian OU sampling versus real goal-directed RL policy trajectory data (non-Gaussian, anisotropic).

| Data Distribution | Transition Param / Frame Stride $\delta$ | Total Linear Identifiability $R^2(z \to h)$ | Joint 0 Recovery $R^2(h \to z_0)$ | Joint 1 Recovery $R^2(h \to z_1)$ |
|---|---|---|---|---|
| Gaussian OU | $\rho = 0.50$ | $0.86 \pm 0.01$ | $0.86 \pm 0.01$ | $0.86 \pm 0.01$ |
| Gaussian OU | $\rho = 0.80$ | $0.94 \pm 0.00$ | $0.94 \pm 0.00$ | $0.94 \pm 0.00$ |
| Gaussian OU | $\rho = 0.99$ | $\mathbf{0.95 \pm 0.00}$ | $\mathbf{0.95 \pm 0.00}$ | $\mathbf{0.95 \pm 0.00}$ |
| RL Trajectory | $\delta = 1$ | $-0.39 \pm 0.10$ | $0.71 \pm 0.03$ | $-0.03 \pm 0.04$ |
| RL Trajectory | $\delta = 4$ | $-0.05 \pm 0.30$ | $0.51 \pm 0.10$ | $0.43 \pm 0.09$ |
| RL Trajectory | $\delta = 16$ | $0.44 \pm 0.04$ | $0.63 \pm 0.02$ | $0.87 \pm 0.02$ |
| RL Trajectory | $\delta = 64$ | $0.44 \pm 0.04$ | $0.55 \pm 0.03$ | $0.77 \pm 0.02$ |

### Key Findings
- **High-Dimensional Scalability**: Batch-statistic regularizers (SIGReg and VICReg) demonstrate remarkable dimensionality scaling, maintaining linear recovery $R^2 > 0.9995$ up to $N = 1024$. In contrast, pair-based InfoNCE degrades substantially at scale due to fixed Gaussian kernel width hyperparameters and estimation variance in high dimensions.
- **Extreme Sensitivity to Gaussian Latents**: Sweeping across the generalized normal distribution family shows that linear recovery peaks sharply at the Gaussian parameter $\alpha = 2$, verifying Theorem 5.2's prediction that non-Gaussian distributions violate linear identifiability.
- **Violation of Assumptions in Policy Trajectories**: On the DMC Reacher benchmark, trajectories collected from goal-directed RL policies collapse onto low-entropy manifolds, introducing severe anisotropy ($\rho_0 \ne \rho_1$) and joint limits that restrict total linear recovery to $R^2 \le 0.50$.

## Highlights & Insights
- **Inversion of the Classical ICA Paradigm**: In classical linear ICA, the Gaussian distribution is the singular failure case where independent components cannot be separated; this paper reveals that in nonlinear self-supervised temporal prediction, the Gaussian is the unique distribution that enables linear identifiability.
- **Closed-Form Spectral Characterization**: By marrying the ergodic properties of additive-noise diffusion with Hermite generating functions, the paper explains the non-collapsing and coordinate-recovering nature of JEPAs in a closed analytic form without empirical hand-waving.
- **Guidance for Unsupervised RL Data Collection**: The findings offer actionable insight for world model pretraining: exploratory behaviors should approximate isotropic Gaussian random walks (OU processes) to keep state transitions within the identifiable regime.

## Limitations & Future Work
- **Equal Dimensionality Assumption**: The theorem assumes the encoder dimension matches the ground-truth latent dimension ($m = n$). When dimensions are mismatched ($m < n$ causing superposition, or $m > n$ creating redundant subspace collapse), the selection mechanisms require further investigation.
- **Encoder-Centric Guarantee**: While planning invariance is proven for the encoder under orthogonal transformations, proving the identifiability of action-conditioned transition dynamics $\hat{p}(\hat{z}' \mid \hat{z}, a)$ remains an open problem that requires persistent action excitation conditions.

## Related Work & Insights
- **vs VICReg / Barlow Twins**: While VICReg relies solely on second-moment decorrelation, LeJEPA enforces complete Gaussian measure matching via SIGReg; the paper shows that higher-order moment regularization provides greater resilience against heavy-tailed perturbations.
- **vs Slow Feature Analysis (SFA)**: SFA extracts temporally slow features that only guarantee identifiability up to monotonic nonlinear transformations; by coupling Gaussian marginal regularization with alignment, this work upgrades SFA's monotonic guarantee to exact linear orthogonal identifiability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First closed-form linear identifiability proof for JEPAs and uniqueness theorem for Gaussian latents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 2D toy simulations, 1024-dimensional scaling, prior distribution sweeps, and robot control planning.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivation, formal verification in Lean 4, and lucid geometric intuition.
- Value: ⭐⭐⭐⭐⭐ Establishes a fundamental theoretical foundation for non-reconstructive self-supervised world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Stealthy World Model Manipulation via Data Poisoning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/stealthy_world_model_manipulation_via_data_poisoning/)
- [\[NeurIPS 2026\] Negation Neglect: When Models Fail to Learn Negations in Training](../llm_nlp/negation_neglect_when_models_fail_to_learn_negations_in_training.md)
- [\[NeurIPS 2026\] World Models as Group Actions](../robotics/world_models_as_group_actions.md)
- [\[NeurIPS 2026\] Transformers Linearly Represent Highly Structured World Models](https://en.papernotes.org/NeurIPS2026/others/transformers_linearly_represent_highly_structured_world_models/)
- [\[NeurIPS 2026\] World Motion Models: Flexible Sequence Modeling of SE(3) Trajectories](https://en.papernotes.org/NeurIPS2026/robotics/world_motion_models_flexible_sequence_modeling_of_se3_trajectories/)

</div>

<!-- RELATED:END -->
