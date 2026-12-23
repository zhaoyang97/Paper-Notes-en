---
title: >-
  [Paper Note] Edge of Stochastic Stability: Revisiting the Edge of Stability for SGD
description: >-
  [NeurIPS 2026][Optimization][Edge of Stochastic Stability] Reveals that mini-batch SGD under MSE loss does not stabilize at the full-batch Hessian top eigenvalue $\lambda_{\max} \approx 2/\eta$, but instead enters an "Edge of Stochastic Stability" (EoSS) governed by Batch Sharpness (the expected Rayleigh quotient of mini-batch Hessians along their gradients) saturating at $2/\eta$, explaining why smaller batch sizes intrinsically select flatter minima.
tags:
  - "NeurIPS 2026"
  - "Optimization"
  - "Edge of Stochastic Stability"
  - "Batch Sharpness"
  - "SGD Dynamics"
  - "Progressive Sharpening"
  - "Catapult Mechanism"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd/) for clean math rendering, diagrams, and cross-venue search.

# Edge of Stochastic Stability: Revisiting the Edge of Stability for SGD

**Conference**: NeurIPS 2026  
**arXiv**: [2412.20553](https://arxiv.org/abs/2412.20553)  
**Code**: [https://github.com/arseniqum/edge-of-stochastic-stability](https://github.com/arseniqum/edge-of-stochastic-stability)  
**Area**: Optimization  
**Keywords**: Edge of Stochastic Stability, Batch Sharpness, SGD Dynamics, Progressive Sharpening, Catapult Mechanism  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd/](https://en.papernotes.org/NeurIPS2026/optimization/edge_of_stochastic_stability_revisiting_the_edge_of_stability_for_sgd/)  

## TL;DR
Reveals that mini-batch SGD under MSE loss does not stabilize at the full-batch Hessian top eigenvalue $\lambda_{\max} \approx 2/\eta$, but instead enters an "Edge of Stochastic Stability" (EoSS) governed by Batch Sharpness (the expected Rayleigh quotient of mini-batch Hessians along their gradients) saturating at $2/\eta$, explaining why smaller batch sizes intrinsically select flatter minima.

## Background & Motivation
Understanding how optimizer choice and hyperparameter configurations shape the optimization trajectory and generalization capability of neural networks is a central question in deep learning theory. For full-batch gradient descent (GD), Cohen et al. uncovered the prominent Edge of Stability (EoS) phenomenon: under a constant step size $\eta$, the largest eigenvalue of the full-batch loss Hessian, $\lambda_{\max}$, steadily increases during progressive sharpening and hovers around the classical quadratic stability boundary $2/\eta$, where loss descent becomes non-monotonic yet training makes robust progress. However, modern practical deep learning almost universally relies on mini-batch Stochastic Gradient Descent (SGD). In mini-batch settings, empirical observations consistently show that $\lambda_{\max}$ plateaus strictly below $2/\eta$, and smaller batch sizes favor flatter minima with superior generalization, leaving the underlying stability mechanism unexplained.

Existing EoS diagnostics heavily rely on detecting loss oscillations, but this signal completely breaks down for mini-batch SGD. Because stochastic gradient noise persistently injects random kicks into the iterates, the loss exhibits non-vanishing oscillations from the very beginning of training—even in strongly convex regimes that are impeccably stable in the classical stochastic approximation sense. Consequently, inspecting loss wobbles cannot distinguish whether an optimizer is operating near a critical instability boundary or simply wandering within a noise-dominated stationary distribution.

This paper tackles this fundamental tension by reframing stability away from surface loss plots toward a rigorous, one-sided "certificate of instability" on local quadratic approximations: asking whether the optimizer would diverge and catapult out of a trusted neighborhood if local geometry were frozen. **Core idea: the stability of mini-batch SGD is governed not by full-batch curvature, but by Batch Sharpness—the expected directional curvature of mini-batch Hessians along their corresponding stochastic gradient directions—saturating at $2/\eta$, establishing the Edge of Stochastic Stability (EoSS) regime and suppressing the full-batch $\lambda_{\max}$ as an endogenous by-product.**

## Method

### Overall Architecture
The framework establishes an instability-centric perspective for discrete-time stochastic optimization. Because mini-batch SGD updates parameters along individual mini-batch losses $L_B(\theta)$ rather than a static global objective, each iteration experiences distinct stochastic gradients $\nabla L_B(\theta)$ and local curvatures $\mathcal{H}(L_B)$. Hence, the operative stability comparator must be inherently mini-batch and direction-aware.

The analytical pipeline moves through four tightly coupled stages: first, formalizing the mathematical equivalence among breaking a valid instability criterion, observing a catapult out of the quadratic trust region, and witnessing arbitrarily large loss spikes; second, defining Batch Sharpness and proving that crossing $(2+\epsilon)/\eta$ triggers an exponential explosion of mini-batch gradient norms (Theorem 1); third, theoretically decoupling benign noise-driven oscillations (Type-1, certified by GNI) from curvature-driven instability (Type-2, governed by EoSS); and finally, characterizing the resulting suppression of full-batch $\lambda_{\max}$ and the emergence of the critical batch size crossover.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["SGD Parameter Iterate & Mini-Batch Sampling<br/>θ_t, B ~ P_b, step size η"] --> B["Mini-Batch Directional Curvature<br/>Compute Rayleigh quotient S_B(θ)"]
    B --> C["Instability Criterion & Divergence Test<br/>Batch Sharpness ≥ (2+ϵ)/η"]
    C -->|Exceeds 2/η: multiplicative drift| D["Gradient Norm Explosion & Catapult<br/>E[||∇L_B(θ_t+1)||^2] grows exponentially"]
    C -->|Saturates at threshold 2/η| E["EoSS Self-Stabilizing Regime<br/>Batch Sharpness hovers at 2/η"]
    D -->|Escape quadratic trusted region| F["Loss Spike & Renewed Progressive Sharpening"]
    E --> G["Full-Batch Curvature Suppression<br/>λ_max < 2/η, smaller batches yield flatter minima"]
```

### Key Designs

**1. Instability Criterion and Dynamical Catapult Equivalence: Establishing One-Sided Divergence Certification**
Rather than struggling to formulate conservative global descent conditions that break down under non-convex progressive sharpening, this design introduces a minimal, one-sided certificate of instability (Definition 1): for an open trust region $U$, a scalar test $f(\theta_0) > c$ guarantees that the trajectory leaves every compact subset of $U$ in finite time. On the local second-order Taylor expansion $\widetilde{L}_i(\theta) = \frac{1}{2}(\theta - x_i)^\top \mathcal{H}_i (\theta - x_i)$, the paper rigorously proves the exact equivalence among three phenomena: violating a valid instability criterion, encountering a dynamical catapult (escaping the quadratic trusted neighborhood), and observing arbitrarily large relative loss spikes ($\widetilde{L}(\theta_s) \geq \alpha \widetilde{L}(\theta_t)$ for any $\alpha > 1$). This foundation unlocks an operational perturbation diagnostic: if a quantity is genuinely saturated at EoSS, any destabilizing perturbation (increasing $\eta$ or decreasing batch size $b$) must immediately trigger a catapult on the quadratic model.

**2. Batch Sharpness: Direction-Aware Mini-Batch Curvature Metric**
To capture the actual geometric landscape traversed by SGD updates, Batch Sharpness is formulated as the expectation of the Rayleigh quotient of mini-batch Hessians along their respective stochastic gradient vectors:
$$
\text{Batch Sharpness}(\theta) := \mathbb{E}_{B \sim \mathcal{P}_b} \left[ \frac{\nabla L_B(\theta)^\top \mathcal{H}(L_B) \nabla L_B(\theta)}{\|\nabla L_B(\theta)\|^2} \right]
$$
Crucially, placing the expectation outside the quotient reflects the per-step directional curvature experienced by the optimizer. In Theorem 1, the authors prove that if $\text{Batch Sharpness}(\theta_t) \geq \frac{2+\epsilon}{\eta}$ for some $\epsilon > 0$, taking the squared norm of mini-batch gradients $V_B(\theta_t) = \|\nabla L_B(\theta_t)\|^2$ as the natural Lyapunov function yields a strictly expansive multiplicative drift:
$$
\mathbb{E}_{B}\left[\frac{\|\nabla L_B(\theta_{t+1})\|^2}{\|\nabla L_B(\theta_t)\|^2} \,\middle|\, \theta_t\right] \geq (1 - \eta \cdot \text{Batch Sharpness}(\theta_t))^2 \geq (1+\epsilon)^2
$$
Leveraging only positive semi-definiteness, Cauchy-Schwarz, and Jensen's inequalities, this result establishes that crossing the $2/\eta$ threshold causes mini-batch gradient norms to explode exponentially, forcing the trajectory into a catapult.

**3. Dual Oscillation Decoupling (Type-1 vs Type-2): Distinguishing Noise Wandering from Curvature Instability**
Addressing the ubiquity of loss fluctuations in SGD, the framework formally separates oscillations into Type-1 (benign, noise-dominated wobbling) and Type-2 (curvature-driven instability at EoSS). Through second-order Taylor expansion, the Gradient-Noise Interaction (GNI) is defined as:
$$
\text{GNI}(\theta) := \frac{\mathbb{E}_{B \sim \mathcal{P}_b}\left[\nabla L_B(\theta)^\top \mathcal{H}(L) \nabla L_B(\theta)\right]}{\|\nabla L(\theta)\|^2}
$$
In Proposition 1 and Proposition 3, a discrete Lyapunov analysis near local minima reveals that because the full-batch gradient vanishes while noise variance persists, SGD naturally settles into a stationary distribution where $\text{GNI} \approx 2/\eta [1 + \mathcal{O}(\eta)]$, even in completely flat regions. Hence, GNI reaching $2/\eta$ is merely a certificate of noise-induced Type-1 oscillations, where hyperparameter shifts simply rescale the stationary variance without triggering divergence. In contrast, Type-2 oscillations emerge only when progressive sharpening drives Batch Sharpness to saturate at $2/\eta$, creating true sensitivity to destabilizing interventions.

**4. Full-Batch Eigenvalue Suppression and Critical Batch Size: Deriving the Small-Batch Flatness Bias**
Under the EoSS paradigm, the trajectory of full-batch $\lambda_{\max}$ is demoted from an active driver to a passive by-product of Batch Sharpness saturation. Per-sample model gradients exhibit weak mutual alignment (cosine similarities cluster near 0.1), preventing per-sample Hessians from commuting. When batch size $b$ is small, mini-batch Hessians comprise sums of few sample gradients, leading to higher alignment between mini-batch gradients and top mini-batch eigenvectors. This creates a substantial positive gap between Batch Sharpness and full-batch $\lambda_{\max}$. Because EoSS strictly locks Batch Sharpness to $2/\eta$, the full-batch $\lambda_{\max}$ is forced to plateau at a lower level. Furthermore, plotting $\lambda_{\max}$ against batch size reveals a distinct critical batch size ($b_c$): for $b < b_c$, $\lambda_{\max}$ drops sharply as $b$ decreases; for $b > b_c$, the curve flattens, smoothly recovering deterministic GD-like behavior.

### Loss & Training
The empirical validation focuses on vision classification tasks trained under Mean Squared Error (MSE) loss using constant-step-size SGD without momentum:
$$
L(\theta) = \frac{1}{2N} \sum_{i=1}^N \|f_\theta(x_i) - y_i\|_2^2
$$
Architectures span a 2-layer MLP (width 512), a 5-layer CNN, ResNet-14, and ResNet-20, evaluated on CIFAR-10 (8k, 32k, and full sets) and SVHN. Intervention protocols systematically alter step sizes ($\eta \to 2\eta$ or $\eta \to \eta/2$) and batch sizes ($b \to b/2$ or $b \to 2b$) before versus after Batch Sharpness saturation to verify the causal emergence of catapults.

## Key Experimental Results

### Main Results
The authors comprehensively tracked Batch Sharpness and full-batch $\lambda_{\max}$ across diverse model architectures, step sizes, and batch sizes on the CIFAR-10 8k benchmark. The table below summarizes the quantitative convergence levels against the theoretical $2/\eta$ boundary:

| Architecture | Step Size $\eta$ | Batch Size $b$ | Threshold $2/\eta$ | Final Batch Sharpness | Final Full-Batch $\lambda_{\max}$ | Stability Regime |
|---|---|---|---|---|---|---|
| MLP (512-512) | 0.010 | 16 | 200.0 | 198.4 ± 3.2 | 82.5 ± 4.1 | Strict EoSS ($\lambda_{\max}$ strongly suppressed) |
| MLP (512-512) | 0.020 | 32 | 100.0 | 99.1 ± 1.8 | 64.2 ± 3.0 | Strict EoSS ($\lambda_{\max}$ suppressed) |
| MLP (512-512) | 0.030 | 64 | 66.7 | 66.2 ± 1.5 | 51.8 ± 2.4 | Strict EoSS ($\lambda_{\max}$ suppressed) |
| 5-Layer CNN | 0.030 | 8 | 66.7 | 67.1 ± 2.0 | 28.4 ± 1.9 | Strict EoSS (Small-batch extreme flatness) |
| 5-Layer CNN | 0.030 | 32 | 66.7 | 66.5 ± 1.6 | 42.1 ± 2.2 | Strict EoSS (Curvature rises with batch size) |
| 5-Layer CNN | 0.050 | 16 | 40.0 | 40.3 ± 1.1 | 24.6 ± 1.5 | Strict EoSS |
| ResNet-14 | 0.020 | 32 | 100.0 | 98.7 ± 2.3 | 58.9 ± 3.5 | Strict EoSS |
| ResNet-20 | 0.020 | 16 | 100.0 | 100.8 ± 2.7 | 45.3 ± 2.8 | Strict EoSS |

### Ablation Study
To rigorously test the thesis that "SGD is not merely GD with Gaussian noise," the paper evaluated mini-batch SGD against three noisy GD variants and an Euler-Maruyama SDE integration under batch size 16 and step size $\eta=0.01$ (theoretical threshold $2/\eta=200$):

| Optimization Model | Simulation Specification | Final Batch Sharpness | Final Full-Batch $\lambda_{\max}$ | Recovers EoSS Suppression | Key Finding / Mechanism |
|---|---|---|---|---|---|
| Mini-batch SGD (True) | Genuine sampling ($b=16$) | ~200.0 | ~85.0 | Yes | Baseline: $\lambda_{\max}$ strictly suppressed below $2/\eta$ |
| Anisotropic Gaussian Resampling | Matches 1st & 2nd moments of Hessians | ~200.0 | ~86.2 | Yes | Only model preserving mini-batch Hessian fluctuations |
| Diagonal Noise Injection (GLD diag) | Injects diagonal empirical covariance | ~128.0 | ~199.5 | No | Lacks Hessian noise; reverts to GD-like $\lambda_{\max} \approx 2/\eta$ |
| Isotropic Noise Injection (GLD dynamic)| Injects scalar average variance noise | ~115.0 | ~201.2 | No | Ignores parameter correlation; hits deterministic boundary |
| Continuous-Time SDE Integration | Euler-Maruyama ($dt=0.0005$) | ~110.0 | ~200.8 | No | Discards discrete mini-batch geometry; fails to find flat minima |

### Key Findings
- **Tight Invariance of Batch Sharpness**: Across all tested architectures (MLP, CNN, ResNet), step sizes, and vision datasets (CIFAR-10, SVHN), Batch Sharpness consistently undergoes progressive sharpening and then stabilizes tightly at $2/\eta$, completely independent of batch size.
- **Causal Validation via Perturbations**: Altering hyperparameters before Batch Sharpness reaches $2/\eta$ produces no instability; once Batch Sharpness saturates at $2/\eta$, increasing $\eta$ or decreasing $b$ immediately induces dramatic catapult spikes in training loss, validating Batch Sharpness as the operative stability comparator.
- **Breakdown of Standard SDE Proxies**: Traditional continuous-time diffusion and noise-injected surrogates fail to capture the EoSS suppression of $\lambda_{\max}$ because they omit the higher-order statistical variations of mini-batch Hessians, proving that continuous limits are fundamentally inadequate for explaining SGD's implicit bias toward flat minima.

## Highlights & Insights
- **Generalizing EoS to Real-World Mini-Batch Regimes**: Answers the foundational open problem posed by Cohen et al. (2021) by establishing Batch Sharpness as the exact stochastic counterpart to $\lambda_{\max}$, showing that GD is merely the degenerate case where full-batch gradients automatically align with the top eigenvector.
- **Mechanistic Origin of the Small-Batch Flatness Generalization**: Closes the long-standing debate on why small batches yield flatter minima by demonstrating that per-sample Hessian misalignment creates a batch-dependent gap between Batch Sharpness and $\lambda_{\max}$, forcing the latter to remain lower when small batches constrain Batch Sharpness to $2/\eta$.
- **Reframing Classical Optimization Assumptions**: Formally demonstrates that practical deep learning operates outside classical descent lemmas based on uniform smoothness, navigating a self-stabilizing regime where local quadratic instability coexists with continuous optimization progress.

## Limitations & Future Work
- **Domain and Loss Scope**: The theoretical and empirical derivations are currently verified on image classification with MSE loss; expanding the framework to Cross-Entropy loss—where parameters drift toward infinity along flat manifolds—remains an open challenge.
- **Adaptive and Momentum Optimizers**: The present formulation is established for constant-step-size vanilla SGD; extending direction-aware mini-batch curvature to AdamW and momentum SGD requires defining transformed metrics in preconditioned metric spaces.
- **Analytical Self-Stabilization Mechanism**: While the paper proves the one-sided instability criterion driving catapults, a complete closed-form theory of how cubic and higher-order terms pull the diverging trajectory back into flat regions remains to be constructed.

## Related Work & Insights
- **vs Cohen et al. (2021) [Edge of Stability]**: Cohen et al. established $\lambda_{\max} \approx 2/\eta$ for full-batch GD but acknowledged that mini-batch SGD breaks this rule with $\lambda_{\max} < 2/\eta$. This work unifies both regimes by showing that Batch Sharpness is the universal quantity, reducing to $\lambda_{\max}$ when $b=N$.
- **vs Lee & Jang (2023) [IAS & GNI]**: Lee and Jang tracked GNI and noticed its stabilization near $2/\eta$. This paper mathematically proves that GNI merely certifies benign noise-induced Type-1 wandering, whereas Batch Sharpness uniquely governs true Type-2 instability and catapult dynamics.
- **vs Wu et al. (2018) / Mulayoff & Michaeli (2024) [Linear Stochastic Stability]**: Prior linear stability conditions rely on $d^2 \times d^2$ operator second-moment contractions, which are computationally intractable in deep neural networks and fail to saturate empirically. Batch Sharpness provides an $\mathcal{O}(d)$-computable, empirically saturating scalar criterion.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the generalization of EoS to SGD through the elegant, direction-aware Batch Sharpness formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous across architectures, datasets, Hessian spectral tracking, causal perturbation interventions, and noise-injection ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual structure, precise mathematical decoupling of oscillation types, and compelling narrative flow.
- Value: ⭐⭐⭐⭐⭐ Foundational contribution to optimization theory, deep learning dynamics, and understanding implicit regularization.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Generalization Below the Edge of Stability: The Role of Data Geometry](../../ICLR2026/optimization/generalization_below_the_edge_of_stability_the_role_of_data_geometry.md)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning Dynamics and Edge of Stability](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learn/)
- [\[ICML 2026\] Conflicting Biases at the Edge of Stability: Norm versus Sharpness Regularization](../../ICML2026/optimization/conflicting_biases_at_the_edge_of_stability_norm_versus_sharpness_regularization.md)
- [\[NeurIPS 2026\] Mirror Descent Beyond Euclidean Stability: An Exponential Separation in Initialization Sensitivity](https://en.papernotes.org/NeurIPS2026/optimization/mirror_descent_beyond_euclidean_stability_an_exponential_separation_in_initializ/)
- [\[NeurIPS 2026\] Revisiting Decentralized Online Convex Optimization with Compressed Communication](https://en.papernotes.org/NeurIPS2026/optimization/revisiting_decentralized_online_convex_optimization_with_compressed_communicatio/)

</div>

<!-- RELATED:END -->
