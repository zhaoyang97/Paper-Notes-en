---
title: >-
  [Paper Note] Drifting Fields are not Conservative
description: >-
  [NeurIPS 2026][Others][Drifting Models] Proves drift fields are non-conservative due to normalization mismatch and recovers a conservative score-difference flow via sharp-normalized log-KDE loss.
tags:
  - NeurIPS 2026
  - Others
  - Drifting Models
  - Generative Modeling
  - Score Matching
date: 2026-10-29
content_hash: 93064695fb335693
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/drifting_fields_are_not_conservative/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/drifting_fields_are_not_conservative/) for clean math rendering, diagrams, and cross-venue search.

# Drifting Fields are not Conservative

**Conference**: NeurIPS 2026  
**arXiv**: [2604.06333](https://arxiv.org/abs/2604.06333)  
**OpenReview**: [https://openreview.net/forum?id=8pC5fd3IzY](https://openreview.net/forum?id=8pC5fd3IzY)  
**Code**: [https://github.com/lambertae/drifting](https://github.com/lambertae/drifting)  
**Area**: Learning Theory  
**Keywords**: drifting models, generative modeling, conservative vector fields, sharp kernel density estimation, log-KDE loss  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/drifting_fields_are_not_conservative/](https://en.papernotes.org/NeurIPS2026/learning_theory/drifting_fields_are_not_conservative/)  

## TL;DR
This paper demonstrates that the vector-valued drift fields in drifting generative models are generally non-conservative due to an order mismatch in local density normalization, and shows that substituting the sharp kernel restores full conservatism as a score-difference flow optimized via a simple scalar log-KDE loss.

## Background & Motivation
Generative modeling via drifting has recently garnered substantial attention for producing high-fidelity samples in a single forward pass by iteratively steering synthetic particles along a data-directed vector field called the drift field. Unlike standard machine learning paradigms governed by gradient descent on a scalar objective, the original drifting framework (Deng et al.) relies on a stop-gradient fixed-point formulation. The authors of that framework argued that this explicit vector transport is strictly necessary because it enables position-dependent sample normalization, a property claimed to be inherently unreproducible by any scalar potential optimization such as Maximum Mean Discrepancy (MMD), where gradient signals collapse in regions distant from data support.

This design choice raises a fundamental theoretical question: is drifting implicitly optimizing an underlying scalar potential, or is the drift field inherently non-conservative? In differential geometry and vector calculus, an arbitrary vector field can exhibit nonzero curl and rotational vorticity, meaning particle trajectories become path-dependent. If drift fields are non-conservative, one must ask whether this additional rotational degree of freedom is genuinely essential for high-fidelity one-step generation, or whether it is merely an accidental artifact of an unprincipled normalization heuristic.

Investigating the differential properties of drifting fields reveals that, with the solitary exception of the Gaussian radial profile, drifting fields constructed from standard kernels (such as Laplacian, rational quadratic, and Matérn kernels) possess nonzero curl and cannot be derived from any scalar potential. Crucially, the non-conservatism does not stem from normalization per se, but from an order mismatch between the kernel displacement numerator and the kernel density estimator (KDE) denominator. **Core idea: by defining a sharp kernel $k^{\#}$ via radial antiderivatives, one can replace the normalization factor with a sharp KDE, strictly restoring vector field conservatism as a smoothed score-difference flow while collapsing the entire training procedure into a minimal scalar log-KDE loss.**

## Method

### Overall Architecture
The vanilla drifting field is formulated as the difference between an attractive field pulling toward empirical data $p$ and a repulsive field pushing away from generated samples $q$:
$$
\mathbf{V}_{p,q}^{\text{drift}}[k](\mathbf{x}) = \frac{1}{Z_p(\mathbf{x})}\mathbb{E}_{\mathbf{y}^+\sim p}[k(\mathbf{x},\mathbf{y}^+)(\mathbf{y}^+-\mathbf{x})] - \frac{1}{Z_q(\mathbf{x})}\mathbb{E}_{\mathbf{y}^-\sim q}[k(\mathbf{x},\mathbf{y}^-)(\mathbf{y}^--\mathbf{x})]
$$
where $Z_p(\mathbf{x}) = p_{\mathrm{KDE}}[k](\mathbf{x})$ and $Z_q(\mathbf{x}) = q_{\mathrm{KDE}}[k](\mathbf{x})$ denote the standard kernel density estimates under kernel $k$.

For general radial kernels, the numerator $\mathbb{E}[k(\mathbf{x},\mathbf{y})(\mathbf{y}-\mathbf{x})]$ is proportional to the gradient of a higher-order smoothed potential, but dividing by $Z(\mathbf{x})$ based on the unshifted kernel $k$ violates the symmetry of the Jacobian matrix ($\partial \mathbf{V}_j/\partial x_i \neq \partial \mathbf{V}_i/\partial x_j$), producing nonzero curl. The proposed sharp normalization resolves this by identifying the sharp companion kernel $k^{\#}$ whose spatial gradient satisfies $\nabla_{\mathbf{x}}k^{\#}(\mathbf{x},\mathbf{y}) = k(\mathbf{x},\mathbf{y})(\mathbf{y}-\mathbf{x})$. Normalizing by the sharp KDE $Z^{\#}(\mathbf{x}) = \mathbb{E}[k^{\#}(\mathbf{x},\mathbf{y})]$ transforms the transport field into a difference of log-KDE scores, which is exactly the negative gradient of a scalar potential.

The conceptual diagnosis and theoretical reformulation are illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Generated sample x with data y+<br/>and negative sample y-"] --> B["Diagnose Jacobian asymmetry<br/>and non-vanishing curl ∇×V≠0"]
    B --> C["Construct sharp & flat kernel operators<br/>via radial antiderivative calculus"]
    C --> D["Apply sharp KDE normalization<br/>matching numerator gradient orders"]
    D --> E["Derive scalar log-KDE objective<br/>bypassing explicit vector field tracking"]
    E --> F["Output: Direct parameter update via SGD<br/>guaranteeing unique equilibrium p=q"]
```

### Key Designs

**1. Sharp and Flat Kernel Calculus: Antiderivative Matching for Conservative Fields**
The numerator of the drifting field weights spatial displacements $(\mathbf{y}-\mathbf{x})$ by kernel weights $k(\mathbf{x},\mathbf{y})$. To determine when such a displacement field is conservative, the authors introduce the musical accidental notation of sharp $k^{\#}$ (raising order via antiderivatives) and flat $k^{\flat}$ (lowering order via derivatives):
$$
\nabla_{\mathbf{x}}k^{\#}(\mathbf{x},\mathbf{y}) = k(\mathbf{x},\mathbf{y})(\mathbf{y}-\mathbf{x}), \qquad \nabla_{\mathbf{x}}k(\mathbf{x},\mathbf{y}) = k^{\flat}(\mathbf{x},\mathbf{y})(\mathbf{y}-\mathbf{x})
$$
For any radial kernel $k(\mathbf{x},\mathbf{y})=\phi(\|\mathbf{x}-\mathbf{y}\|^2)$, the sharp counterpart admits the closed-form integral $k^{\#}(\mathbf{x},\mathbf{y}) = \frac{1}{2}\int_{\|\mathbf{x}-\mathbf{y}\|^2}^\infty \phi(r)\,\mathrm{d}r$. Consequently, the unnormalized drifting field is always conservative because it precisely matches the negative gradient of the squared MMD loss evaluated with the sharp kernel: $\mathbf{V}_{p,q}^{\text{unnorm.}}[k](\mathbf{x}) = -\nabla_{\mathbf{x}}\Phi_{p,\mathrm{sg}(q)}^{\text{MMD}}[k^{\#}](\mathbf{x})$. Non-conservatism enters solely when dividing by the KDE of $k$. The Gaussian kernel is the unique radial kernel satisfying $k^{\#} \propto k$ (as $\int_r^\infty e^{-s/2\sigma^2}\mathrm{d}s = 2\sigma^2 e^{-r/2\sigma^2}$), which is why Gaussian drifting accidentally preserves conservatism, while Laplacian and rational quadratic kernels exhibit severe rotational vorticity.

**2. Sharp-Normalized Drift Field: Smoothed Score-Difference Transport and Identifiability**
To maintain adaptive spatial normalization without destroying field conservatism, the authors replace the denominator with the sharp kernel density estimate $Z_p^{\#}(\mathbf{x}) := \mathbb{E}_{\mathbf{y}^+\sim p}[k^{\#}(\mathbf{x},\mathbf{y}^+)] = p_{\mathrm{KDE}}[k^{\#}](\mathbf{x})$. Because the numerator is $\nabla_{\mathbf{x}}p_{\mathrm{KDE}}[k^{\#}](\mathbf{x})$, dividing by the corresponding sharp density yields an exact logarithmic derivative:
$$
\mathbf{V}_{p,q}^{\#}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\mathrm{KDE}}[k^{\#}](\mathbf{x}) - \nabla_{\mathbf{x}}\log q_{\mathrm{KDE}}[k^{\#}](\mathbf{x}) = -\nabla_{\mathbf{x}}\log\left(\frac{q_{\mathrm{KDE}}[k^{\#}](\mathbf{x})}{p_{\mathrm{KDE}}[k^{\#}](\mathbf{x})}\right)
$$
This establishes that sharp drifting is a particle score-difference velocity for the smoothed densities, directly mirroring the velocity $\nabla\log p - \nabla\log q_t$ in the classical Jordan-Kinderlehrer-Otto (JKO) Wasserstein gradient flow of the KL divergence. Furthermore, assuming $k^{\#}$ is strictly positive and characteristic on a connected domain, vanishing field $\mathbf{V}_{p,q}^{\#}(\mathbf{x})=\mathbf{0}$ implies constant density ratio $q_{\mathrm{KDE}}[k^{\#}]/p_{\mathrm{KDE}}[k^{\#}] \equiv C$. Equal total mass integrals fix $C=1$, yielding exact pointwise agreement and ensuring unique equilibrium identifiability ($p=q$) through an elementary argument.

**3. Scalar Potential Optimization: The Minimal log-KDE Objective**
Because the sharp-normalized field is strictly conservative, optimizing a generator $f_\theta$ under the drifting stop-gradient loss simplifies cleanly. Through the multivariate chain rule and reverse reparameterization, the authors prove that:
$$
\nabla_\theta \mathbb{E}_\epsilon\left[\mathcal{L}^{\text{drift}}(\theta)\right] = 2\nabla_\theta \mathbb{E}_{\mathbf{x}\sim q_\theta}\left[\Phi_{p,\mathrm{sg}(q_\theta)}(\mathbf{x})\right]
$$
Up to a positive constant factor, generator training reduces to stochastic gradient descent on the scalar log-KDE potential:
$$
\mathcal{L}_{p,q}^{\text{log-KDE}}(\theta) = \mathbb{E}_{\mathbf{x}\sim q_\theta}\left[\log\left(\frac{q_{\mathrm{KDE}}[k^{\#}](\mathbf{x})}{p_{\mathrm{KDE}}[k^{\#}](\mathbf{x})}\right)\right]
$$
This eliminates the cumbersome engineering pipeline of assembling pairwise displacement matrices, computing explicit vector fields, and matching them via stop-gradient MSE. The entire loss can be written in a few lines of code via standard numerically stable `logsumexp` routines.

### Loss & Training
For exponential-type kernels, the log-KDE loss is implemented by passing negative squared distances through `logsumexp`. For conditional generation on ImageNet, classifier-free guidance (CFG) is seamlessly incorporated by modifying the negative sample mixture $\tilde{q}_\theta(\cdot|c) = (1-\gamma)q_\theta(\cdot|c) + \gamma p_{\text{data}}(\cdot|\varnothing)$ and computing the numerator score using a weighted `logsumexp`. To stabilize feature scales without noisy batch-wise distance normalization, the authors track an exponential moving average (EMA, $\beta=0.99$) of the mean 5-nearest-neighbor distance per class, dividing feature coordinates by this factor to obtain scale-invariant kernel bandwidths.

## Key Experimental Results

### Main Results
Experiments were conducted in pixel space on MNIST and Fashion-MNIST (DiT-S/2 architecture) and in latent space on ImageNet-256 (DiT-B/2 architecture using SD-VAE and latent-MAE-256 features). The authors compared the proposed log-KDE loss against the official Drifting implementation by Deng et al. (which contains an unannounced normalization discrepancy) and a corrected baseline (Naive Drifting) that faithfully implements Eq. 3.

The table below summarizes the best FID-50k (lower is better) and corresponding F1 scores across 3 seeds (ImageNet: single seed):

| Dataset | Kernel | Objective | Best Bandwidth $\sigma$ | FID-50k ↓ | F1 ↑ |
|---|---|---|---|---|---|
| MNIST | Gaussian | log-KDE-Gauss# (Ours) | 0.20 | **7.21 ± 0.42** | **0.56 ± 0.01** |
| MNIST | Gaussian | Drifting-Gauss [5] | 0.25 | 37.62 ± 14.97 | 0.11 ± 0.15 |
| MNIST | Laplacian | log-KDE-Laplace# (Ours) | 0.10 | **29.12 ± 10.57** | 0.18 ± 0.16 |
| MNIST | Laplacian | Naive-Laplace (Corrected) | 0.05 | 10.95 ± 1.97 | 0.51 ± 0.03 |
| MNIST | Laplacian | Drifting-Laplace [5] | 0.05 | 45.02 ± 14.75 | 0.05 ± 0.08 |
| Fashion-MNIST | Gaussian | log-KDE-Gauss# (Ours) | 0.25 | **30.57 ± 1.20** | **0.21 ± 0.01** |
| Fashion-MNIST | Gaussian | Drifting-Gauss [5] | 0.25 | 64.87 ± 3.03 | 0.05 ± 0.01 |
| Fashion-MNIST | Laplacian | log-KDE-Laplace# (Ours) | 0.10 | 54.57 ± 4.33 | 0.07 ± 0.02 |
| Fashion-MNIST | Laplacian | Naive-Laplace (Corrected) | 0.10 | **48.65 ± 4.00** | **0.12 ± 0.02** |
| Fashion-MNIST | Laplacian | Drifting-Laplace [5] | 0.10 | 75.69 ± 2.25 | 0.02 ± 0.00 |
| ImageNet (Ablation) | Gaussian | log-KDE-Gauss# (Ours) | 0.40 | 9.43 | 0.53 |
| ImageNet (Ablation) | Laplacian | log-KDE-Laplace# (Ours) | 0.40 | 9.35 | 0.50 |
| ImageNet (Ablation) | Laplacian | Drifting-Laplace [5] | 0.05 | 8.67 | n/a |

### Ablation Study
The authors thoroughly evaluated algorithmic discrepancies, bandwidth sensitivities, and tail behaviors:

| Configuration / Dimension | Finding & Quantitative Behavior | Note |
|---|---|---|
| Implementation Discrepancy in [5] | Code concatenates logits, producing $(Z_p+Z_q)^2$ denominator (Eq. 21) | Decoupled Naive evaluation substantially improves FID (45.02 → 10.95 on MNIST) |
| Bandwidth Sensitivity (ImageNet) | log-KDE functions stably in broader regimes ($\sigma \in [0.2, 0.4]$) | Vanilla drifting collapses outside narrow bandwidths ($\sigma \in [0.05, 0.2]$) |
| Far-from-Data Tail Behavior | MMD gradient vanishes; vanilla drifting diverges unboundedly; log-KDE stays bounded | Sharp normalization with Laplacian kernel yields well-behaved restorative forces |
| Class Sampling Buffer Overhead | Replacing 201GB sample queue with a dynamic BatchSampler | Eliminates 200GB+ VRAM footprint, requires no queue warm-up, perfectly preserves class balance |

### Key Findings
- Non-conservative flexibility is superfluous: across all benchmarks, the conservative scalar log-KDE objective matches or decisively outperforms the original non-conservative drift formulation (e.g., improving Gaussian MNIST FID from 37.62 to 7.21), proving that rotational curl does not aid generative quality.
- Explaining the Gaussian anomaly: Gaussian kernels conceal the non-conservatism bug because their sharp antiderivative is self-similar ($k^{\#} \propto k$). For non-Gaussian heavy-tailed kernels, the lack of sharp normalization severely impairs vector transport.
- Identifying code-level divergence: the paper uncovered that Deng et al.'s public codebase does not execute the paper's mathematical formulation due to an improper softmax concatenation, and correcting this bug alone yields sizable performance gains.

## Highlights & Insights
- Foundational theoretical demystification: refutes the prior assumption that drifting models transcend scalar optimization via inherently non-conservative vector fields, unifying drifting models with Wasserstein gradient flows and score matching.
- Drastic algorithmic simplification: converts a complex vector tracking routine into a 10-line PyTorch `logsumexp` loss, greatly lowering the barrier to adoption and reproducibility for one-step generative architectures.
- General mathematical tool: derives the half-integer Matérn smoothness ladder showing that sharp and flat operations act as index shifts $\nu \to \nu \pm 1$, providing a rigorous foundation for kernel selection in continuous flow modeling.

## Limitations & Future Work
- Population vs. finite-batch gap: the theoretical proofs operate at the population level with exact expectations; finite minibatch estimation, stop-gradient dynamics, and deep network parameterization warrant further non-asymptotic convergence analysis.
- Bandwidth shift at scale: log-KDE requires moderately larger kernel bandwidths on ImageNet than the original drifting codebase, the numerical origins of which remain partially open.
- Future cross-pollination: viewing drifting as smoothed score-difference transport invites importing advanced techniques from diffusion models, including multi-scale noise schedules and predictor-corrector samplers.

## Related Work & Insights
- **vs Deng et al. (Drifting Models)**: Deng et al. asserted that drifting relies on a stop-gradient vector field beyond any scalar loss. This work proves that this claim holds only due to a normalization flaw, and that sharp normalization recovers an equivalent, superior scalar log-KDE loss.
- **vs MMD Gradient Flows (Arbel et al.)**: MMD gradient flows correspond to unnormalized sharp fields whose signals exponentially vanish far from data support; sharp log-KDE normalizes by the sharp density, retaining strong learning signals across all Euclidean space.
- **vs Score-Based Generative Models (Vincent / Song et al.)**: Instead of training neural networks to parametrize Stein scores directly, sharp drifting realizes an empirical non-parametric score-difference flow between generation and data KDEs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Outstanding mathematical depth, rigorously proving the non-conservatism of drifting fields and deriving the exact sharp kernel antidote.
- Experimental Thoroughness: ⭐⭐⭐⭐ Spans synthetic validation, pixel-space benchmarks, and latent ImageNet generation with detailed implementation auditing.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, mathematically elegant, and transparent regarding previous code-level errors.
- Value: ⭐⭐⭐⭐⭐ Completely reframes how the field understands drifting generative models, simplifying implementation while restoring theoretical unity.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learn from your own latents and not from tokens: A sample-complexity theory](https://en.papernotes.org/NeurIPS2026/learning_theory/learn_from_your_own_latents_and_not_from_tokens_a_sample_complexity_theory/)
- [\[NeurIPS 2026\] Classification Fields: Arbitrarily Fine Recursive Hierarchical Clustering From Few Examples](https://en.papernotes.org/NeurIPS2026/learning_theory/classification_fields_arbitrarily_fine_recursive_hierarchical_clustering_from_fe/)
- [\[ICML 2026\] Efficiently Learning Drifting Halfspaces with Massart Noise](../../ICML2026/learning_theory/efficiently_learning_drifting_halfspaces_with_massart_noise.md)
- [\[NeurIPS 2026\] Neural Networks With Dense Weights Are Not Universal Approximators](https://en.papernotes.org/NeurIPS2026/learning_theory/neural_networks_with_dense_weights_are_not_universal_approximators/)
- [\[ICLR 2026\] Softmax is not Enough (for Adaptive Conformal Classification)](../../ICLR2026/learning_theory/softmax_is_not_enough_for_adaptive_conformal_classification.md)

</div>

<!-- RELATED:END -->
