---
title: >-
  [Paper Note] Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization
description: >-
  [NeurIPS 2026][Optimization][gradient orthogonalization] This paper establishes the theoretical equivalence between gradient orthogonalization (e.g., Muon) and non-Euclidean trust-region optimization under the matrix spectral norm, providing unified stochastic convergence guarantees with momentum, weight decay, and extrapolation across non-convex, star-convex, and second-order smooth settings.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "gradient orthogonalization"
  - "Muon optimizer"
  - "non-Euclidean trust-region"
  - "spectral norm"
  - "weight decay"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/understanding_gradient_orthogonalization_for_deep_learning_via_non-euclidean_tru/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/understanding_gradient_orthogonalization_for_deep_learning_via_non-euclidean_tru/) for clean math rendering, diagrams, and cross-venue search.

# Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2503.12645](https://arxiv.org/abs/2503.12645)  
**Area**: Optimization  
**Keywords**: gradient orthogonalization, Muon optimizer, non-Euclidean trust-region, spectral norm, weight decay  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/understanding_gradient_orthogonalization_for_deep_learning_via_non-euclidean_tru/](https://en.papernotes.org/NeurIPS2026/optimization/understanding_gradient_orthogonalization_for_deep_learning_via_non-euclidean_tru/)  

## TL;DR
This paper establishes the theoretical equivalence between gradient orthogonalization (e.g., Muon) and non-Euclidean trust-region optimization under the matrix spectral norm, providing unified stochastic convergence guarantees with momentum, weight decay, and extrapolation across non-convex, star-convex, and second-order smooth settings.

## Background & Motivation
In deep learning and large language model training, adaptive gradient optimizers such as AdamW have long served as the default choice. Recently, gradient orthogonalization methods—most prominently the Muon optimizer proposed by Jordan et al. and scaled by Liu et al.—have demonstrated substantial empirical advantages over AdamW. Despite these remarkable empirical gains, the theoretical foundation of gradient orthogonalization remains largely uncharted. Prior heuristic interpretations attempted to view orthogonalized updates as standard gradient descent under the matrix spectral norm within a Majorization-Minimization (MM) framework; however, this interpretation incorrectly introduces an extraneous nuclear norm factor into the step, failing to reproduce actual algorithm trajectories.

This theoretical gap leaves two critical empirical observations unexplained. First, Orthogonal-SGDM (which applies orthogonalization before momentum accumulation) fails to outperform well-tuned standard SGDM in practice and lags considerably behind Muon (which computes momentum before orthogonalization). Second, while weight decay appears largely negligible when training small-scale models with Muon, it proves indispensable when training large-scale language models, where omitting weight decay causes spectral norms of weight matrices to grow unchecked and degrades performance gains.

This paper addresses this foundational void by viewing the update from a first-order trust-region geometric perspective. The key insight is that gradient orthogonalization corresponds precisely to minimizing a first-order linear approximation constrained within a matrix spectral norm trust-region ball. **Core idea: formalize matrix gradient orthogonalization as a non-Euclidean trust-region gradient method under the spectral norm, establishing a unified stochastic algorithmic family with momentum, weight decay, and extrapolation that rigorously explains why Muon surpasses Orthogonal-SGDM via batching variance reduction and why weight decay guarantees sequence boundedness.**

## Method

### Overall Architecture
The paper investigates composite optimization problems of the form $\min_{x \in \mathcal{X}} [F(x) = f(x) + R(x)]$, where vector space $\mathcal{X}$ is equipped with an arbitrary non-Euclidean norm $\|\cdot\|$ with dual norm $\|\cdot\|_*$. Rather than constructing quadratic upper-bound surrogates via the Majorization-Minimization principle, the method minimizes a first-order Taylor approximation inside a local trust-region ball of radius $\eta$.

When instantiated on matrix spaces $\mathbb{R}^{m \times n}$ with the matrix spectral norm $\|X\| = \|X\|_{\mathrm{op}} = \|\bm{\sigma}(X)\|_\infty$ and zero regularization $R \equiv 0$, the trust-region subproblem exactly derives the matrix singular value orthogonalization operator $\text{orth}(G) = (GG^\top)^{\dagger/2}G = UV^\top$. The paper further develops a comprehensive algorithmic framework incorporating stochastic heavy-ball momentum, center-shifted weight decay, and Nesterov-style extrapolation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Stochastic mini-batch sample<br/>ξ_k ~ D"] --> B["Momentum tracking step<br/>m_{k+1} = (1-α)m_k + α g(x_k; ξ_k)"]
    B --> C["Spectral trust-region subproblem<br/>min ⟨m_{k+1}, x⟩ + R(x) s.t. ‖x - (1-β)x_k‖ ≤ η"]
    C --> D["Orthogonal momentum update<br/>X_{k+1} = (1-β)X_k - η orth(M_{k+1})"]
    D --> E["Curvature extrapolation step (optional)<br/>x̄_{k+1} = x_k + (1/α)(x_{k+1} - x_k)"]
```

### Key Designs

**1. Spectral Norm Trust-Region Mapping: Exact Equivalence to Gradient Orthogonalization**
Prior analyses often framed orthogonalization as gradient descent under a non-Euclidean spectral norm within the Majorization-Minimization (MM) framework. However, the MM minimizer produces an extraneous nuclear norm factor $\|G_k\|_{\mathrm{nuc}}$:
$$X_{k+1} = X_k - \theta \|G_k\|_{\mathrm{nuc}} \text{orth}(G_k)$$
In contrast, minimizing the first-order approximation inside the spectral norm ball $\min_{\|X - X_k\|_{\mathrm{op}} \leq \eta} \langle G_k, X - X_k \rangle$ yields the exact orthogonalized update without artifacts:
$$X_{k+1} = X_k - \eta \, \text{orth}(G_k), \quad \text{orth}(G) = (GG^\top)^{\frac{\dagger}{2}} G = U V^\top$$
This confirms that Muon operates as a true first-order trust-region optimizer, bounding updates directly in operator norm to enforce layer-wise spectral stability.

**2. Momentum Order and Batching Effect: Muon vs. Orthogonal-SGDM**
The framework clarifies the structural divergence between Muon and Orthogonal-SGDM. Muon applies momentum to raw unbiased stochastic gradients before feeding the result into the trust-region orthogonalizer, whereas Orthogonal-SGDM orthogonalizes noisy gradients first and tracks momentum over orthogonal matrices.
Because the unbiased stochastic noise $\zeta_k = \nabla f(x_k) - g(x_k, \xi_k)$ satisfies zero-mean independence, Muon's linear convex combination leverages the batching effect to suppress noise variance:
$$\mathbb{E}[\|m_{k+1} - \nabla f(x_k)\|_*] \leq (1-\alpha)^{k+1}\rho\sigma + \sqrt{\alpha}\rho\sigma + \frac{L\eta}{\alpha}$$
Conversely, because the matrix orthogonalization operator is highly non-linear, $O_{k+1} = \text{orth}(g(x_k, \xi_k))$ is biased and does not align in expectation with the true gradient, preventing Orthogonal-SGDM from benefiting from variance cancellation.

**3. Center-Shifted Trust-Region Weight Decay: Boundedness Under Star-Convexity**
Under non-convex or star-convex neural network landscapes lacking compactness or strong convexity, trust-region trajectories can diverge. The paper introduces weight decay by shifting the center of the trust-region ball toward the origin by $(1-\beta)$:
$$\min_{x \in \mathcal{X}} \left[\langle m_{k+1}, x \rangle + R(x)\right] \quad \text{s.t.} \quad \|x - (1-\beta)x_k\| \leq \eta$$
Under the geometric compatibility condition $\eta \geq \beta \max\{\|x_0\|, \|x^*\|\} = \beta D$, the sequence remains unconditionally bounded ($\|x_k\| \leq D$). This improves iteration complexity under star-convex objectives from $\mathcal{O}(1/\varepsilon^4)$ to $\tilde{\mathcal{O}}(1/\varepsilon^3)$, matching convex lower bounds up to log factors and explaining why weight decay is essential for stabilizing large-scale LLM pre-training.

**4. Curvature Extrapolation Step: Accelerated Convergence Under Second-Order Smoothness**
When the objective function possesses an $H$-Lipschitz continuous Hessian with respect to the non-Euclidean norm, the paper incorporates an extrapolation state $\bar{x}_{k+1} = x_k + \frac{1}{\alpha}(x_{k+1} - x_k)$ at which stochastic gradients are evaluated. Gradient evaluation at the extrapolated point cancels out first-order momentum lag, replacing the $L\eta/\alpha$ error term with the second-order term $\frac{H\eta^2}{2\alpha^2}$. This improves the iteration complexity for finding an $\varepsilon$-stationary point in non-convex composite problems to $\tilde{\mathcal{O}}(1/\varepsilon^{3.5})$, breaking past the standard $\mathcal{O}(1/\varepsilon^4)$ stochastic lower bound without requiring second-order oracle calls.

### Loss & Training
Hyperparameters and theoretical stepsizes are configured based on the dual norm Lipschitz constant $L$, Euclidean-to-dual norm equivalence ratio $\rho$ ($\|x\|_* \leq \rho \|x\|_2$), and variance bound $\sigma$:
- **Non-Convex Settings (Algorithm 1)**: Momentum rate $\alpha = \mathcal{O}\left(\min\{1, \frac{\varepsilon^2}{\rho^2\sigma^2}\}\right)$, stepsize $\eta = \mathcal{O}\left(\min\{\frac{\varepsilon}{L}, \frac{\varepsilon^3}{\rho^2\sigma^2 L}\}\right)$;
- **Star-Convex Settings with Weight Decay (Algorithm 2)**: Decay rate $\beta = \mathcal{O}\left(\min\{1, \frac{\varepsilon}{LD^2}, \frac{\varepsilon}{D\rho\sigma}, \frac{\varepsilon^3}{D^3\rho^3\sigma^3}, \frac{\varepsilon^3}{LD^3\rho^2\sigma^2}\}\right)$ with $\eta = \beta D$;
- **Second-Order Smooth Settings with Extrapolation (Algorithm 3)**: Extrapolation ratio $\gamma = 1/\alpha$, stepsize scaled adaptively with $\varepsilon^{1/2}/H^{1/2}$.

## Key Experimental Data

### Main Results: Convergence Complexity Comparison Across Settings
The paper establishes explicit non-asymptotic iteration complexity bounds across function classes, norms, and regularizers (all bounds represent the number of iterations $K$ required to achieve $\varepsilon$-accuracy):

| Algorithm / Instance | Norm & Regularizer | Function Class | Regularizer $R(x)$ | Optimality Criterion | Iteration Complexity $K$ |
|---|---|---|---|---|---|
| TR-GD (Theorem 1) | Arbitrary Non-Euclidean / Spectral | First-order Smooth ($L$) | Proper Closed Convex | $\|\nabla f + \hat{\nabla}R\|_* \leq \varepsilon$ | $\mathcal{O}(L\Delta_0 / \varepsilon^2)$ |
| Algorithm 1 (Muon Specialization) | Arbitrary Non-Euclidean / Spectral | First-order Smooth ($L$) | Proper Closed Convex | $\mathbb{E}[\|\nabla f + \hat{\nabla}R\|_*] \leq \varepsilon$ | $\mathcal{O}(L\Delta_0 \rho^2 \sigma^2 / \varepsilon^4)$ |
| Algorithm 2 (+Weight Decay) | Arbitrary Non-Euclidean / Spectral | Star-Convex ($L$, Star-Cvx) | Proper Closed Convex | $\mathbb{E}[F(x_K) - F(x^*)] \leq \varepsilon$ | $\tilde{\mathcal{O}}(LD^3 \rho^2 \sigma^2 / \varepsilon^3)$ |
| Algorithm 1 (+Weight Clip) | Arbitrary Non-Euclidean / Spectral | Star-Convex ($L$, Star-Cvx) | Bounded Domain Indicator | $\mathbb{E}[F(x_K) - F(x^*)] \leq \varepsilon$ | $\tilde{\mathcal{O}}(LD^4 \rho^2 \sigma^2 / \varepsilon^3)$ |
| Algorithm 3 (+Extrapolation) | Arbitrary Non-Euclidean / Spectral | Second-order Smooth ($L, H$) | Proper Closed Convex | $\mathbb{E}[\|\nabla f + \hat{\nabla}R\|_*] \leq \varepsilon$ | $\tilde{\mathcal{O}}(H^{1/2} \Delta_0 \rho^2 \sigma^2 / \varepsilon^{3.5})$ |
| Algorithm 3 (+Star-Cvx+Extr) | Arbitrary Non-Euclidean / Spectral | Star-Convex + Second-order | Proper Closed Convex | $\mathbb{E}[F(x_K) - F(x^*)] \leq \varepsilon$ | $\tilde{\mathcal{O}}(H^{1/2} D^{7/2} \rho^2 \sigma^2 / \varepsilon^{2.5})$ |

### Ablation & Mechanism Breakdown: Momentum Tracking Bounds
Theoretical lemmas (Lemmas 4, 5, 8) delineate how each algorithmic component impacts momentum tracking error and per-step function decrease:

| Configuration / Lemma | Momentum Error Bound $\mathbb{E}[\|m_{k+1} - \nabla f(x_k)\|_*]$ | Primary Descent Bound Terms | Mechanism & Role |
|---|---|---|---|
| Standard Momentum (Lemma 5) | $(1-\alpha)^{k+1}\rho\sigma + \sqrt{\alpha}\rho\sigma + \frac{L\eta}{\alpha}$ | $-\eta \|\nabla f + \hat{\nabla}R\|_* + \frac{3}{2}L\eta^2$ | Moving average suppresses noise variance; stepsize drift penalized |
| Center-Shifted Decay (Lemma 7) | $(1-\alpha)^{k+1}\rho\sigma + \sqrt{\alpha}\rho\sigma + \frac{2L\eta}{\alpha}$ | $(1-\beta)(F_k - F^*) + 4L\eta^2$ | Contraction factor $\beta$ bounds iterates within ball of radius $D$ |
| Curvature Extrapolation (Lemma 8) | $(1-\alpha)^{k+1}\rho\sigma + \sqrt{\alpha}\rho\sigma + \frac{H\eta^2}{2\alpha^2}$ | $-\eta \|\nabla f + \hat{\nabla}R\|_* + \frac{7}{2}L\eta^2$ | Extrapolation cancels linear drift, leaving second-order curvature term |

### Key Findings
- **Natural Alignment with Hidden Matrix Layers**: For neural network linear layers $F(X) = \frac{1}{N}\sum_i \mathcal{L}_i(Xa_i)$, operator norm bounds satisfy $\|Xa_i\|_2 \leq \|X\|_{\mathrm{op}}\|a_i\|_2$. The resulting spectral Lipschitz constant $L = \lambda \frac{1}{N}\sum_i \|a_i\|_2^2$ is significantly tighter than the corresponding Frobenius norm Lipschitz constant, justifying spectral norm optimization from a geometry-first perspective.
- **Equivalence of Weight Decay and Weight Clipping**: Under star-convexity, Algorithm 2 with weight decay and Algorithm 1 with weight clipping (via indicator regularizers) both achieve $\tilde{\mathcal{O}}(1/\varepsilon^3)$ complexity. In $\ell_\infty$ settings (signSGD), clipping is trivial; however, for spectral norms, projecting onto bounded spectral balls is computationally prohibitive, making center-shifted weight decay the most practical mechanism for Muon.

## Highlights & Insights
- **Corrects Theoretical Misconceptions of Gradient Orthogonalization**: Resolves the discrepancy in prior literature that treated orthogonalization as Majorization-Minimization gradient descent, demonstrating that first-order trust-region optimization natively eliminates spurious nuclear norm factors.
- **Pinpoints Why Muon Dominates Orthogonal-SGDM**: Clarifies that momentum averaging must be applied to unbiased stochastic gradients to exploit the batching effect; applying momentum after non-linear orthogonalization leads to biased, uncancelled variance accumulation.

## Limitations & Future Directions
- **Lack of Large-Scale Empirical Benchmarks**: The paper is purely theoretical and does not evaluate whether Muon with extrapolation (Algorithm 3) yields wall-clock training improvements on actual large language models.
- **Gap Between Star-Convexity and Real Loss Surfaces**: While star-convex paths have been observed in parts of deep learning optimization, the true loss geometry of modern transformer architectures remains non-convex and structurally intricate.

## Related Work & Comparison
- **vs. Bernstein & Newhouse (2024)**: Proposed non-Euclidean interpretations of optimizers, but framed orthogonalization as MM gradient descent, introducing an erroneous nuclear norm term; this work resolves this via trust-region minimization.
- **vs. Pethick et al. (2025)**: Concurrent work based on stochastic conditional gradient (Frank-Wolfe) analyses, which restricted regularizers to indicator sets and reported $\mathcal{O}(1/\varepsilon^4)$ rates across all regimes; this work accommodates arbitrary convex regularizers and proves faster $\tilde{\mathcal{O}}(1/\varepsilon^3)$ and $\tilde{\mathcal{O}}(1/\varepsilon^{3.5})$ rates.

## Ratings
- Novelty: ⭐⭐⭐⭐⭐ Establishes the exact equivalence between spectral trust regions and gradient orthogonalization while unifying momentum and extrapolation.
- Experimental/Theoretical Rigor: ⭐⭐⭐⭐ Complete, rigorous mathematical proofs across all settings, though lacking real-world empirical training runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean mathematical presentation, transparent intuitions, and sharp comparative clarity.
- Impact: ⭐⭐⭐⭐⭐ Delivers a cornerstone theoretical foundation for Muon and non-Euclidean geometric optimization in deep learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Bayesian Optimization with Fisher Information Geometry: Gradient Bounds and Trust-Region Methods](https://en.papernotes.org/NeurIPS2026/optimization/bayesian_optimization_with_fisher_information_geometry_gradient_bounds_and_trust/)
- [\[ICLR 2026\] Scalable and Adaptive Trust-Region Learning via Projection Convex Hull](../../ICLR2026/optimization/scalable_and_adaptive_trust-region_learning_via_projection_convex_hull.md)
- [\[NeurIPS 2026\] Signal-Adaptive Trust Regions for Gradient-Free Optimization of Recurrent Spiking Neural Networks](https://en.papernotes.org/NeurIPS2026/optimization/signal-adaptive_trust_regions_for_gradient-free_optimization_of_recurrent_spikin/)
- [\[NeurIPS 2026\] Position: Adopt Constraints Over Fixed Penalties in Deep Learning](position_adopt_constraints_over_fixed_penalties_in_deep_learning.md)
- [\[NeurIPS 2026\] Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective](https://en.papernotes.org/NeurIPS2026/optimization/towards_understanding_the_power_and_limits_of_the_muon_optimizer_a_river-valley_/)

</div>

<!-- RELATED:END -->
