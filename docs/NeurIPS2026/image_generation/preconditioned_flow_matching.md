---
title: >-
  [Paper Note] Preconditioned Flow Matching
description: >-
  [NeurIPS 2026][Image Generation][Flow Matching] Identifies the geometric optimization bottleneck in flow matching caused by ill-conditioned intermediate covariances and introduces a precondition-then-match framework that reshapes path geometry to accelerate convergence and boost sample fidelity.
tags:
  - Image Generation
  - Image Generation
  - Flow Matching
  - Preconditioning
  - Generative Modeling
date: 2026-10-28
content_hash: 1a3b9b43e486a914
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/preconditioned_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/preconditioned_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# Preconditioned Flow Matching

**Conference**: NeurIPS 2026  
**arXiv**: [2603.02337](https://arxiv.org/abs/2603.02337)  
**OpenReview**: [https://openreview.net/forum?id=H9J2nlJCjx](https://openreview.net/forum?id=H9J2nlJCjx)  
**Area**: Image Generation  
**Keywords**: Flow Matching, Diffusion Models, Preconditioning, Optimization Geometry, Anisotropy  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/preconditioned_flow_matching/](https://en.papernotes.org/NeurIPS2026/image_generation/preconditioned_flow_matching/)  

## TL;DR
By identifying an optimization bottleneck where ill-conditioned intermediate covariances trap gradient descent on low-variance directions, this paper proposes a precondition-then-match framework that maps data into an isotropic representation before training the flow, substantially improving convergence and generation fidelity across multiple resolutions.

## Background & Motivation
Continuous-time generative models, such as flow matching and score-based diffusion models, construct dynamic probability paths from an isotropic Gaussian reference to complex real-world data distributions. In practice, however, practitioners have consistently observed a persistent optimization discrepancy: the training loss plateaus within early epochs, yet sample quality, perceptual clarity, and detail recovery continue to improve over hundreds of subsequent epochs. This gap implies that the optimization difficulty is neither an architectural capacity shortfall nor a data coverage limitation, but rather an intrinsic geometric mismatch between the regression objective and the dynamics most relevant to sample synthesis.

Existing remedies have predominantly explored noise schedule tuning, time-dependent loss reweighting, and probability flow distillation. While these strategies modify the progression of sampling or adjust the global importance of different time steps, they treat time slices as scalar entities and completely overlook the directional stiffness at any fixed time step. Flow matching fundamentally reduces to stochastic-target regression along time-dependent intermediate distributions $p_t$. When data distributions exhibit high anisotropy, the intermediate covariance $\Sigma_t$ along the transport path rapidly inherits this ill-conditioning. Consequently, first-order gradient optimizers fit the high-variance directions quickly while making sluggish, suppressed progress along low-variance directions.

Analytically tractable Gaussian and Gaussian-mixture settings prove that the excess risk is strictly weighted by $\Sigma_t$, with gradient descent and SGD convergence rates directly governed by the path condition number $\kappa(\Sigma_t)$. Crucially, a tiny aggregate flow matching loss can still mask enormous velocity errors in low-variance subspaces. The paper's **core idea is to introduce a precondition-then-match framework that uses an invertible or approximately invertible transformation to map data into an isotropic representation, training the primary flow matching generator along this well-conditioned intermediate path and recovering data via inverse mapping.**

## Method

### Overall Architecture
Flow matching learns a velocity field $v_\theta(x_t, t)$ that drives transport ODEs $\frac{dx_t}{dt} = v_\theta(x_t, t)$ between prior $x_0 \sim \mathcal{N}(0, I)$ and target $x_1 \sim p_1$ using interpolations $x_t = s(t)x_1 + c(t)x_0$. Preconditioned Flow Matching (PFM) decouples distribution learning into a two-stage geometric pipeline: First, an auxiliary preconditioning model (either a Normalizing Flow or a low-capacity Flow Matching model) is trained on data to construct an invertible mapping $\mathcal{P}_\phi$, transforming anisotropic data $x_1$ into an isotropic representation $\tilde{x}_1 = \mathcal{P}_\phi(x_1)$. Second, the primary generative flow $v_\theta$ is trained on the preconditioned path $\tilde{x}_t$ where intermediate covariances remain well-conditioned. At inference, standard Gaussian noise is sampled, integrated forward through the learned ODE in preconditioned space to produce $\hat{\tilde{x}}_1$, and finally inverted back into the data space via $\mathcal{P}_\phi^{-1}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Data Distribution x1 ~ p1"] --> B["Preconditioner Transformation<br/>Invertible map P constructs isotropic representation x~1"]
    C["Gaussian Reference x0 ~ N(0, I)"] --> D["Preconditioned Flow Matching<br/>Train primary vector field under well-conditioned Sigma~t"]
    B --> D
    D --> E["Preconditioned Space ODE Sampling<br/>Integrate learned vector field to obtain x~^1"]
    E --> F["Inverse Spatial Mapping<br/>Apply x^1 = P^-1(x~^1) to recover generated samples"]
```

### Key Designs

**1. Preconditioner Transformation: Path Reshaping via Isotropization**

Standard flow matching optimization is bottlenecked by the spectral decay of the intermediate covariance $\Sigma_t$. For linear interpolation $x_t = (1-t)x_0 + t x_1$ with target covariance $H$, the intermediate covariance transitions as $\Sigma_t = (1-t)^2 I + t^2 H$. As $t \to 1$, the condition number $\kappa(\Sigma_t) = \frac{(1-t)^2 + t^2 \lambda_{\max}(H)}{(1-t)^2 + t^2 \lambda_{\min}(H)}$ deteriorates rapidly, restricting gradient step sizes and severely dampening convergence along smaller eigendirections. To resolve this, this design learns an invertible transformation $\mathcal{P}$ such that the transformed target $\tilde{x}_1 = \mathcal{P} x_1$ exhibits approximately isotropic geometry. The transformed intermediate covariance satisfies:
$$\tilde{\Sigma}_t = (1-t)^2 I + t^2 \mathcal{P} H \mathcal{P}^\top$$
In the ideal linear setting where $\mathcal{P} = H^{-1/2}$, exact whitening is achieved and $\kappa(\tilde{\Sigma}_t) \equiv 1$ for all $t \in [0, 1]$. In practical non-Gaussian settings, employing a conditional Normalizing Flow (such as RealNVP with affine coupling layers) or a lightweight flow model bounds the transformed spectrum such that $m I \preceq \mathcal{P} H \mathcal{P}^\top \preceq M I$, ensuring that the intermediate condition number remains strictly bounded throughout the entire transport trajectory.

**2. Preconditioned Flow Matching: Eliminating Directional Stiffness Bottlenecks**

A critical theoretical finding is that scalar loss reweighting $\alpha(t) \mathcal{L}_t$ simply rescales the optimization step size along the time axis, leaving the directional condition number of the Hessian at any fixed $t$ identically equal to $\kappa(\Sigma_t)$. Furthermore, the fixed-time excess risk decomposes along the eigenvectors $u_i$ of $\Sigma_t$:
$$\mathcal{L}_t(A) - \mathcal{L}_t(A^\star(t)) = \sum_{i=1}^d \sigma_i(t) \|(A - A^\star(t)) u_i\|^2$$
When the overall excess risk is bounded by $\varepsilon$, the velocity error along eigendirection $u_i$ can reach $\varepsilon / \sigma_i(t)$. When $\sigma_i(t)$ is small, tiny loss values comfortably accommodate large directional velocity errors. By substituting the raw intermediate states with $\tilde{x}_t = (1-t)x_0 + t \tilde{x}_1$, preconditioned flow matching trains the primary vector field $v_\theta$ to minimize:
$$\mathbb{E}_{t, x_0, \tilde{x}_1} \left[ \|v_\theta(\tilde{x}_t, t) - (\tilde{x}_1 - x_0)\|^2 \right]$$
Because the spectrum of $\tilde{\Sigma}_t$ is balanced across all directions, gradient descent converges uniformly across all coordinate modes, preventing optimization from stagnating prematurely on subtle low-variance details.

**3. Inverse Spatial Mapping: Decoupled and Exact Distribution Pull-Back**

Unlike standard Latent Diffusion Models (LDM) where an autoencoder's latent space is optimized primarily for spatial compression without conditioning guarantees, the proposed framework enforces an explicit geometric preconditioner that guarantees invertibility. Once the downstream flow model $v_\theta$ is fully optimized, inference proceeds cleanly: starting from a standard Gaussian vector $z \sim \mathcal{N}(0, I)$, an off-the-shelf numerical ODE integrator (such as Euler or adaptive Runge-Kutta) solves $\frac{d\tilde{x}_\tau}{d\tau} = v_\theta(\tilde{x}_\tau, \tau)$ forward in time to arrive at the transformed sample $\hat{\tilde{x}}_1$. Subsequently, the final sample is obtained by computing the inverse mapping $\hat{x}_1 = \mathcal{P}_\phi^{-1}(\hat{\tilde{x}}_1)$. For normalizing flows, this is computed via exact analytical inverted coupling layers; for low-capacity flow preconditioners, it is computed by integrating the reverse-time ODE of the lightweight flow. This modular design requires zero architectural changes to the primary generative model.

### Loss & Training
The system is trained in two sequential stages:
1. **Preconditioner Optimization**:
    - For Normalizing Flows, the objective is negative log-likelihood with change-of-variables log-determinant penalization: $\mathcal{L}_{\mathrm{NF}}(\phi) = \mathbb{E}_{x_1} [ \frac{1}{2}\|\mathcal{P}_\phi(x_1)\|^2 - \log |\det J_{\mathcal{P}_\phi}(x_1)| ]$.
    - For lightweight Flow Matching preconditioners, a compact CNN or DiT vector field is trained with the standard CFM regression loss for modest epochs, achieving coarse geometric alignment.
2. **Main Generator Optimization**: The target dataset is transformed offline via $\tilde{x}_1 = \mathcal{P}_\phi(x_1)$. The main generator $v_\theta$ is trained using Adam/AdamW optimizers under standard CFM loss on the transformed path with learning rates between $5 \times 10^{-5}$ and $1 \times 10^{-3}$ and batch sizes from 32 to 4096.

## Key Experimental Results

### Main Results
The framework was evaluated across multiple standard image synthesis benchmarks spanning resolutions from 32×32 to 512×512 using flow-based preconditioning (FM preconditioner). The quantitative results demonstrate consistent improvements in fidelity and coverage:

| Dataset | Resolution | Method | FID ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|
| LSUN Churches | 256×256 | No preconditioner | 19.53 | 0.4540 | 0.3239 |
| LSUN Churches | 256×256 | FM preconditioner (Ours) | **14.47** | **0.5313** | **0.3255** |
| Oxford Flowers-102 | 256×256 | No preconditioner | 23.82 | 0.5213 | 0.2761 |
| Oxford Flowers-102 | 256×256 | FM preconditioner (Ours) | **22.64** | **0.5428** | **0.2854** |
| AFHQ Cats | 512×512 | No preconditioner | 7.11 | 0.7764 | **0.5396** |
| AFHQ Cats | 512×512 | FM preconditioner (Ours) | **4.86** | **0.8320** | 0.5297 |
| CIFAR-10 | 32×32 | No preconditioner | 4.15 | **0.8097** | 0.5878 |
| CIFAR-10 | 32×32 | FM preconditioner (Ours) | **4.02** | 0.7856 | **0.5892** |
| ImageNet-1k | 64×64 | No preconditioner | 8.66 | 0.7800 | 0.6339 |
| ImageNet-1k | 64×64 | FM preconditioner (Ours) | **4.98** | **0.8172** | **0.6432** |

### Ablation Study
On latent MNIST, the authors compared multiple preconditioning paradigms (linear ZCA whitening, Normalizing Flows, and lightweight Flow Matching) against compute-matched baselines where the unpreconditioned generator was enlarged to match the total parameter count of the preconditioned systems:

| Preconditioning Method | Compute Matched? | # Params | FID ↓ | MMD (×10⁻³) ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|---|
| No preconditioning | No | 2.32M | 5.97 | 77.10 | 0.5774 | 0.2856 |
| No preconditioning (Enlarged) | Yes | 3.37M | 5.42 | 75.46 | 0.5869 | 0.2618 |
| ZCA whitening (Ours) | No | 2.32M | 4.20 | 6.25 | 0.6022 | 0.3107 |
| ZCA whitening (Enlarged) | Yes | 3.37M | 4.02 | 7.02 | 0.6117 | 0.2885 |
| NF preconditioner (RealNVP) | No | 3.37M | **2.74** | **2.95** | 0.7271 | 0.3561 |
| FM preconditioner (Lightweight) | No | 3.37M | 3.98 | 3.02 | **0.8440** | **0.5486** |

### Key Findings
- **Gains Stem from Geometry Rather Than Parameter Scale**: Enlarging the unpreconditioned baseline generator from 2.32M to 3.37M parameters produced only a modest FID drop (5.97 to 5.42). In contrast, introducing a 1.05M-parameter RealNVP preconditioner (total 3.37M parameters) plummeted the FID to 2.74 and slashed MMD by over 95% (77.10 to 2.95).
- **Distinct Structural Trade-offs Between NF and FM Preconditioners**: Normalizing flows enforce strict log-determinant penalties that yield the most isotropic pushforwards, resulting in optimal distribution matching metrics (FID and MMD). Conversely, lightweight flow matching preconditioners yield superior sample precision (0.8440) and diversity recall (0.5486).
- **Suppression of Path Condition Numbers**: Empirical tracking of $\kappa(\Sigma_t)$ confirms that without preconditioning, path condition numbers explode near $t \to 1$. Preconditioning maintains the condition number at a low, flat trajectory across the entire transport interval, directly matching the theoretical prediction of Theorem 4.1.

## Highlights & Insights
- **Exact Theoretical Explanation for the Training Plateau Paradox**: The paper proves that the conditional flow matching loss weights velocity error by the intermediate covariance spectrum $\Sigma_t$. Hence, training loss reaches an apparent saturation while substantial errors remain hidden along low-variance directions.
- **Fundamental Inadequacy of Scalar Loss Reweighting**: The mathematical demonstration that time-dependent scalar weighting $\alpha(t)$ cannot fix directional stiffness at any fixed time step $t$ provides crucial clarity on why noise schedule tuning alone fails to resolve directional optimization bottlenecks.
- **Plug-and-Play Complementarity with Existing Latent Models**: The preconditioning stage operates orthogonally on top of existing latent representations (e.g., Stable Diffusion VAE), establishing that latent compression and geometric conditioning are complementary design dimensions.

## Limitations & Future Work
- **Assumptions in Exact Convergence Proofs**: The closed-form linear convergence theorems rely on Gaussian and Gaussian-mixture assumptions with linear predictors; while they accurately diagnose optimization bottlenecks, they do not constitute a global non-convex convergence proof for deep nonlinear networks.
- **Double-Stage Training Overhead**: Requires training an auxiliary model, tuning its capacity, and handling potential ODE numerical integration errors when employing flow-based preconditioners.
- **Future Directions**: Developing time-dependent and adaptive preconditioners that dynamically reshape intermediate distributions along the path, and scaling preconditioning to billion-parameter text-to-image and video generation models.

## Related Work & Insights
- **vs Flow Matching (Lipman et al., 2023)**: Standard FM operates directly on the anisotropic data distribution, suffering from severe convergence sluggishness along low-variance directions. PFM introduces an explicit preconditioning stage that directly straightens and conditions the intermediate probability path.
- **vs Latent Diffusion Models (Rombach et al., 2022)**: While LDMs map images into a lower-dimensional latent space, the resulting latent covariance remains highly anisotropic. PFM applies preconditioning within the latent space, achieving true geometric isotropization.
- **vs EDM Preconditioning (Karras et al., 2022)**: EDM applies scalar preconditioning to network inputs and outputs to balance noise-to-signal variance, whereas PFM applies spatial operator preconditioning to reshape the multi-dimensional covariance spectrum of the generative dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates flow matching convergence as an anisotropic regression problem and introduces a principled preconditioning framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 2D analytics, GMM diagnostics, condition number tracking, compute-matched ablations, and high-resolution synthesis up to 512×512.
- Writing Quality: ⭐⭐⭐⭐⭐ Masterful mathematical rigor paired with clear intuitive narrative and flawless theoretical-to-empirical consistency.
- Value: ⭐⭐⭐⭐⭐ Provides profound foundational insights into the optimization mechanics of continuous-time generative models with broad practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Flow Matching for Count Data](https://en.papernotes.org/NeurIPS2026/image_generation/flow_matching_for_count_data/)
- [\[NeurIPS 2026\] Learning Unbiased Permutations via Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/learning_unbiased_permutations_via_flow_matching/)
- [\[NeurIPS 2026\] Disentangled Representation Learning via Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/disentangled_representation_learning_via_flow_matching/)
- [\[NeurIPS 2026\] Follow the Mean: Reference-Guided Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/follow_the_mean_reference-guided_flow_matching/)
- [\[ECCV 2026\] Entropy-Controlled Flow Matching](https://en.papernotes.org/ECCV2026/image_generation/entropy-controlled_flow_matching/)

</div>

<!-- RELATED:END -->
