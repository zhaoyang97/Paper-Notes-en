---
title: >-
  [Paper Note] Implicit Bias of Mirror Flow in Homogeneous Neural Networks: Sparse and Dense Feature Learning
description: >-
  [NeurIPS 2026][Optimization & Theory][Mirror Flow] Characterizes the implicit bias and max-margin convergence of mirror flow in homogeneous neural networks via convex duality and conserved balance equations.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Mirror Flow
  - Implicit Bias
  - Feature Learning
date: 2026-10-30
content_hash: a9683f75610514f5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/) for clean math rendering, diagrams, and cross-venue search.

# Implicit Bias of Mirror Flow in Homogeneous Neural Networks: Sparse and Dense Feature Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19458](https://arxiv.org/abs/2605.19458)  
**Area**: Learning Theory  
**Keywords**: mirror flow, implicit bias, homogeneous neural networks, max-margin, feature learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/](https://en.papernotes.org/NeurIPS2026/learning_theory/implicit_bias_of_mirror_flow_in_homogeneous_neural_networks_sparse_and_dense_fea/)  

## TL;DR
This paper derives a conserved dual balance equation for mirror flow in homogeneous neural networks via convex duality, defines the induced Q-margin, and proves directional convergence to max-margin KKT points, unifying sparse and dense feature learning across different mirror potentials.

## Background & Motivation
Understanding why gradient-based optimization generalizes remarkably well in overparameterized regimes remains one of the central questions in deep learning theory. When empirical risk admits an abundance of zero-loss minimizers, the optimization dynamics implicitly steer the parameters toward specific solutions with favorable geometric properties. For homogeneous neural networks trained under exponential-tailed losses, foundational work by Lyu and Li (ICLR 2020) proved that Euclidean gradient flow approaches an $L_2$ max-margin classifier in direction. However, standard gradient flow is restricted to Euclidean geometry, whereas numerous modern structural paradigms—including weight reparameterizations, sparsity-promoting formulations, and non-negativity constraints—fundamentally evolve as non-Euclidean mirror flows.

While implicit bias for mirror flows has been analyzed in linear classification models or highly simplified single-layer architectures, extending these results to deep, non-linear homogeneous networks has remained open. In multi-layer networks, parameters across different layers are dynamically coupled. Under general non-homogeneous or higher-order mirror potentials, the classical Euclidean Frobenius norm balance between adjacent layers completely breaks down. This raises two formidable theoretical challenges: how to define a mathematically sound, non-Euclidean margin metric that aligns with mirror flow dynamics, and how to establish directional convergence to max-margin KKT points as parameters diverge to infinity when driving the training loss to zero.

To overcome these barriers, the authors attack the problem from the perspective of convex duality and the Fenchel-Young identity. **The core idea is to derive a conserved layer-wise balance equation governed by the convex conjugate of the mirror potential, introduce the dual-induced Q-margin, and prove that mirror flow asymptotically aligns with the KKT point of a horizon-function-governed max-margin problem, thereby unifying sparse and dense feature learning within a single theoretical framework.**

## Method

### Overall Architecture
The framework investigates deep neural network classifiers with $L$-homogeneous activation functions (such as ReLU or linear activations) formulated as $f(\theta, x) = W_1 \sigma(W_2 \cdots \sigma(W_L x))$ trained on binary classification data via exponential loss $\mathcal{L}(\theta) = \sum_{i=1}^K \exp(-y_i f(\theta, x_i))$. The continuous-time mirror flow associated with a strictly convex mirror potential $R(\theta)$ updates parameters in the dual space according to $\frac{d}{dt}\nabla R(\theta_t) \in -\partial^\circ \mathcal{L}(\theta_t)$.

The theoretical progression unfolds across four interconnected stages: first, exploiting network invariance under reciprocal scaling across adjacent layers together with Legendre duality to establish an exact layer-wise conserved balance equation; second, formulating the Q-margin and its smooth surrogate, the Q-soft margin, which is proven to grow monotonically along the mirror flow trajectory; third, characterizing the asymptotic geometry at unbounded parameter scales using the horizon function $\phi_\alpha(\theta)$ and proving directional convergence to a constrained optimization KKT point; and fourth, analyzing the non-homogeneous smoothing parameter $\lambda$ that causes an exponential damping wall, while revealing a sparsity-density phase transition in effective neuron representations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Homogeneous Network & Exponential Loss<br/>f(c*theta, x) = c^L * f(theta, x)"] --> B["Dual Balance Equation<br/>Fenchel-Young duality & conserved invariants"]
    B --> C["Q-margin & Q-soft Margin<br/>Monotonic alignment along flow trajectories"]
    C --> D["Horizon Function & KKT Convergence<br/>Asymptotic geometry governs max-margin"]
    D --> E["Feature Learning Phase Transition<br/>alpha=1 sparse vs alpha>=2 dense representations"]
```

### Key Designs

**1. Layer-wise Dual Balance Equation: Conserved Invariants via Convex Duality**

In standard Euclidean gradient flow, the difference between squared Frobenius norms of adjacent weight matrices remains constant throughout training. For mirror flows equipped with non-Euclidean potentials, however, this Euclidean balance fails. The authors resolve this by considering layer-wise separable mirror potentials $R(\theta) = \sum_{i=1}^L R_i(W_i)$ with convex conjugates $Q_i = R_i^*$. Because any layer rescaling $(W_i, W_{i+1}) \mapsto (e^s W_i, e^{-s} W_{i+1})$ leaves the network output $f(\theta, x)$ and loss $\mathcal{L}(\theta)$ invariant, differentiating at $s=0$ yields the inner product balance $\langle W_i, \nabla_i \mathcal{L}(\theta) \rangle_F = \langle W_{i+1}, \nabla_{i+1} \mathcal{L}(\theta) \rangle_F$. Combining this with the duality identity $\nabla Q_i(\nabla_i R_i(W_i)) = W_i$ and the mirror flow dynamics $d(\nabla_i R_i(W_i)) = -\nabla_i \mathcal{L}(\theta) dt$ exactly cancels the driving loss terms:

$$Q_i(\nabla_i R_i(W_{i,t})) - Q_{i+1}(\nabla_{i+1} R_{i+1}(W_{i+1,t})) = \lambda_{0,i} = \text{const}$$

This invariant proves that the dual potentials $Q_i(\nabla_i R_i(W_{i,t}))$ across all layers grow at an identical rate, establishing $Q(\nabla R(\theta))$ as the natural geometric baseline for measuring parameter scale across the network.

**2. Q-margin and Q-soft Margin: Driving Monotonic Margin Alignment**

To quantify classification margins under non-Euclidean geometry for an asymptotically $\alpha$-homogeneous mirror map, the authors formulate the Q-margin: $\gamma_Q := \min_i \frac{y_i f(\theta, x_i)}{(\alpha Q(\nabla R(\theta)))^{L/\alpha}}$. Because the non-smooth minimum cannot be directly controlled via differential calculus along the trajectory, they introduce a smooth surrogate, the Q-soft margin, utilizing a log-sum-exp formulation over the training loss:

$$\tilde{\gamma}_Q := \frac{\log(1 / \mathcal{L}(\theta))}{(\alpha Q(\nabla R(\theta)))^{L/\alpha}}$$

Under the regularity condition $\alpha Q(\nabla R(\theta)) \ge \|\theta\|_{\nabla^2 R}^2$ and Euler's homogeneous function identity $\langle \theta_t, \nabla \mathcal{L}(\theta_t) \rangle \le -L \mathcal{L}(\theta_t) \log(1/\mathcal{L}(\theta_t))$, the authors prove that for almost every $t > t_0$, $\frac{d}{dt}\tilde{\gamma}_Q(\theta_t) \ge 0$. As the empirical loss decays to zero and $Q \to \infty$, the additive gap $|\gamma_Q - \tilde{\gamma}_Q|$ vanishes at an $\mathcal{O}((\alpha Q)^{-L/\alpha})$ rate, confirming that the flow provably maximizes the generalized classification margin.

**3. Horizon Function and Late-Phase Max-Margin KKT Theorem**

Many practical mirror potentials are non-homogeneous (e.g., incorporating quadratic regularization to guarantee strict convexity). To capture the true asymptotic geometry as parameters diverge, the authors define the horizon function $\phi_\alpha(\theta) := \lim_{\eta \to 0} \eta (\alpha Q(\nabla R(\theta / \eta)))^{1/\alpha}$. For smoothed homogeneous potentials $R(\theta) = \frac{1}{p}\|\theta\|_p^p + \frac{\lambda}{2}\|\theta\|_2^2$ ($p \ge 2$), the horizon function simplifies to $\phi_p(\theta) = (p-1)^{1/p}\|\theta\|_p$; for the hyperbolic entropy, it reduces to the $L_1$ norm $\|\theta\|_1$.

For smoothed homogeneous potentials with $\alpha = p \ge 2$, the authors prove that the normalized parameter direction $\bar{\theta}_t = \theta_t / \|\theta_t\|_2$ converges to a stationary KKT point of the constrained optimization problem:

$$\min_{\theta \in \mathbb{R}^n} \frac{1}{2}\phi_\alpha^2(\theta) \quad \text{subject to} \quad y_i f(\theta, x_i) \ge 1, \; \forall i \in [K]$$

For the hyperbolic entropy ($\alpha = 1$), which violates the differentiability requirements of the primary KKT proof, the authors establish an exact equivalence with a 2-homogeneous reparameterization $u \odot v$ trained under gradient flow, proving that the parameter direction converges to the $L_1$ max-margin KKT solution $\min \|\theta\|_1$ subject to $y_i f(\theta, x_i) \ge 1$.

**4. Feature Learning Phase Transition: Sparse vs. Dense Feature Learning**

For a two-layer neural network $f((a, w), x) = \sum_{j=1}^N a_j \sigma(w_j^T x)$, the balance equation allows eliminating parameter redundancy to express the asymptotic problem over normalized neuron weights $\tilde{a}_j = a_j \|w_j\|_{L_\alpha}$:

$$\min_{\tilde{a}, \tilde{w}} \sum_{j=1}^N |\tilde{a}_j|^{\alpha/2} \quad \text{subject to} \quad \|\tilde{w}_j\|_{L_\alpha} = 1, \quad y_i f(\theta, x_i) \ge 1$$

This formulation rigorously reveals a fundamental feature learning phase transition:
- When $\alpha = 1$ (hyperbolic entropy), the objective minimizes $\sum_j |\tilde{a}_j|^{1/2}$, a concave quasi-norm that harshly penalizes non-zero neurons, driving the network to activate only a sparse, minimal subset of neurons aligned with the true data features.
- When $\alpha \ge 2$ (smoothed homogeneous potentials), the exponent $\alpha/2 \ge 1$ forms a convex penalty, encouraging uniform distribution of weight magnitudes across all hidden neurons, producing dense feature learning.

Crucially, the non-homogeneity parameter $\lambda$ introduces an alignment barrier: reaching within an $\mathcal{O}(1)$ relative error of the horizon margin requires training time exceeding $\Omega(\exp((\sqrt{\lambda}n)^L))$ for hyperbolic entropy and $\Omega(\exp((\frac{1}{2}p\lambda n)^{L/p}))$ for smoothed potentials. An excessively large $\lambda$ traps optimization in an exponential slowdown where learned representations stagnate in diffuse, Euclidean-like regimes.

### Loss & Training
The objective function is the exponential loss $\mathcal{L}(\theta) = \sum_{i=1}^K \exp(-y_i f(\theta, x_i))$, optimized via the continuous differential inclusion $\dot{\theta} = -(\nabla^2 R(\theta))^{-1} \nabla \mathcal{L}(\theta)$. In discrete implementations on deep networks, layer-width rescaled inverse metric tensors ensure numerical stability:
- Hyperbolic entropy: $(\nabla^2 R_{\text{hyp}})^{-1}(\theta) = \frac{\sqrt{\theta^2 \cdot \text{width} + \lambda}}{\sqrt{1+\lambda}}$
- Smoothed homogeneous: $(\nabla^2 R_{\text{hom}})^{-1}(\theta) = \frac{\lambda}{|\theta|^{p-2} \cdot \text{width}^{(2-p)/2} + \lambda}$

In synthetic experiments, adaptive time rescaling (setting learning rate to $\eta \cdot 0.1 / \mathcal{L}$ once $\mathcal{L} < 0.1$) accelerates entry into the asymptotic late-phase max-margin regime.

## Key Experimental Results

### Main Results
The theory was empirically validated across both synthetic student-teacher architectures (student hidden width 100, 3-neuron teacher) and full-scale image classification using VGG-16 on CIFAR-10. The table below reports the achieved margins across different norms for a 3-layer student network under time rescaling:

| Optimization / Mirror Potential | $L_1$ Margin ($\times 10^{-8}$) | $L_2$ Margin ($\times 10^{-4}$) | $L_3$ Margin ($\times 10^{-3}$) | Representation Geometry |
|---|---|---|---|---|
| Hyperbolic Entropy ($\alpha=1$) | **4.01 ± 0.34** | 0.621 ± 0.072 | 0.103 ± 0.026 | Extremely sparse (few active neurons) |
| Standard Gradient Descent ($\alpha=2$) | 0.113 ± 0.070 | **1.10 ± 0.00** | 1.73 ± 0.07 | Diffuse / intermediate |
| Smoothed Homogeneous ($p=3$) | 0.0239 ± 0.008 | 0.936 ± 0.040 | **3.42 ± 0.06** | Dense (all neurons active) |

On CIFAR-10 image classification with VGG-16 in standard parameterization (SP) without batch normalization, weight decay, or momentum, the hyperbolic mirror flow achieved the highest validation accuracy while learning sparse weight structures:

| Optimizer Configuration | Validation Accuracy (%) | Weight Distribution Characteristics | Post-Training Pruning Resilience |
|---|---|---|---|
| Gradient Descent (GD) | 81.26 ± 0.15 | Smooth, diffuse Gaussian-like | Moderate degradation |
| Smoothed Homogeneous ($p=10$) | 81.26 ± 0.12 | Tightly clustered, dense non-zero | Severe degradation under pruning |
| Hyperbolic Entropy | **81.96 ± 0.41** | Sharp peak at zero, sparse large weights | **Highly robust (minimal drop at high sparsity)** |

### Ablation Study
The table below highlights the ablation over the non-homogeneity parameter $\lambda$ in a 2-layer student network ($T = 10,000$ epochs), demonstrating how large $\lambda$ traps optimization in Euclidean geometry:

| Mirror Algorithm | Hyperparameter $\lambda$ | $L_1$ Margin ($\times 10^{-5}$) | $L_2$ Margin ($\times 10^{-4}$) | Behavior & Qualitative Outcome |
|---|---|---|---|---|
| Hyperbolic Entropy | $\lambda = 1.0$ | 0.937 ± 0.114 | **2.48 ± 0.15** | Large $\lambda$ induces GD-like diffuse weights |
| Hyperbolic Entropy | $\lambda = 0.1$ | 1.21 ± 0.075 | 2.29 ± 0.209 | Intermediate sparse transition |
| Hyperbolic Entropy | $\lambda = 0.01$ | **1.55 ± 0.123** | 2.20 ± 0.258 | Converges to true asymptotic $L_1$ horizon |
| Smoothed Hom. ($p=3$) | $\lambda = 10.0$ | - | **2.24 ± 0.035** ($L_2$) | Trapped in Euclidean basin ($10\times$ time fails to change) |
| Smoothed Hom. ($p=3$) | $\lambda = 1.0$ | - | 1.43 ± 0.0135 ($L_3$) | Transitioning toward dense $L_3$ geometry |
| Smoothed Hom. ($p=3$) | $\lambda = 0.1$ | - | **1.43 ± 0.0146** ($L_3$) | Fully realizes $L_3$ max-margin alignment |

### Key Findings
- **The Exponential Damping Wall of Non-Homogeneity**: When $\lambda$ is set too large (e.g., $\lambda = 10$), increasing the training duration by a full order of magnitude (from 10,000 to 100,000 epochs) yields virtually no change in the parameter representation. The weight vectors remain frozen in diffuse Euclidean configurations, confirming the theoretical $\Omega(\exp((\lambda n)^L))$ lower bound of Lemma 4.10.
- **Downstream Utility of Induced Geometries**: The sparse feature learning induced by hyperbolic entropy produces weight distributions characterized by high sparsity, offering remarkable resilience to magnitude-based unstructured pruning. Conversely, the dense, uniform weight magnitudes produced by smoothed homogeneous potentials ($p \ge 2$) offer an ideal substrate for post-training quantization (PTQ) where uniform weight bins minimize discretization error.
- **Parameterization Regime Dependency**: Under standard parameterization (SP), the final classification layer exhibits virtually identical weight magnitude distributions across all mirror maps due to vanishing gradient scaling, whereas intermediate representation layers undergo massive structural reorganization governed by mirror geometry.

## Highlights & Insights
- **Dual Balance Equations as Fundamental Invariants**: Rather than relying on Euclidean matrix norms, connecting Legendre transform duality with Euler homogeneity establishes that the Fenchel conjugate $Q(\nabla R(\theta))$ is the true conserved quantity governing multi-layer mirror flows.
- **Dispelling the "All Implicit Bias is $L_2$" Myth**: The paper rigorously demonstrates that explicit regularizers (such as $L_1$ Lasso or weight decay) are not required to induce structured representations; altering the metric geometry of the optimization flow alone is fully sufficient to steer deep networks toward sparse or dense feature regimes.
- **Practical Hyperparameter Scaling Guidelines**: Lemma 4.10 provides actionable scaling laws for practitioner design: to reach the asymptotic max-margin in sub-exponential time, smoothing parameters must scale inversely with dimension (e.g., $\lambda \le \mathcal{O}(1/n^2)$ for hyperbolic entropy).

## Limitations & Future Work
- **Theoretical Gap for $\alpha < 2$**: The primary KKT convergence proof relies on smooth, twice-differentiable approximations requiring $\alpha \ge 2$. While hyperbolic entropy ($\alpha = 1$) is addressed via 2-homogeneous reparameterization, a universal KKT convergence proof for general non-homogeneous potentials in the $\alpha < 2$ regime remains an open problem.
- **Continuous Flow vs. Discrete Stochastic Optimization**: The mathematical framework assumes continuous-time dynamics. In practical deep learning with finite learning rates and stochastic mini-batch noise, Edge of Stability (EoS) phenomena may perturb the theoretical balance equations.
- **Architectural Scope**: The theory currently applies to homogeneous activations under exponential-tailed binary classification losses. Extending the balance equations to architectures with LayerNorm, Softmax attention, or multi-class cross-entropy remains an important frontier.

## Related Work & Insights
- **vs Lyu & Li (ICLR 2020)**: Lyu and Li established the foundational $L_2$ max-margin characterization for Euclidean gradient flow; this paper generalizes their framework to non-Euclidean geometries induced by arbitrary strongly convex mirror potentials.
- **vs Sun et al. (2023) & Pesme et al. (NeurIPS 2024)**: Previous mirror flow implicit bias analyses were restricted to linear models; this work breaks through the linearity constraint, providing the first comprehensive max-margin proof for non-linear, multi-layer homogeneous networks.
- **vs Jacobs & Burkholz (ICLR 2025)**: While prior work empirically explored hyperbolic entropy for sparse training, this paper provides the rigorous first-principles proof that hyperbolic mirror flow maximizes the $L_1$ margin in homogeneous networks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First complete theoretical characterization of mirror flow implicit bias and max-margin convergence in deep homogeneous networks via convex duality.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Combines exhaustive analytical proofs and synthetic dynamical verification with practical vision experiments on VGG-16/CIFAR-10.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous mathematical exposition with lucid geometric intuitions and clear theorem progressions.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational theoretical pillar connecting non-Euclidean optimization, implicit regularization, and representation learning geometry.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Feature Learning Dynamics in Infinite-Depth Neural Networks](https://en.papernotes.org/NeurIPS2026/learning_theory/feature_learning_dynamics_in_infinite_depth_neural_networks/)
- [\[ICLR 2026\] Implicit bias produces neural scaling laws in learning curves, from perceptrons to deep networks](../../ICLR2026/learning_theory/implicit_bias_produces_neural_scaling_laws_in_learning_curves_from_perceptrons_t.md)
- [\[NeurIPS 2026\] Learning Sparse Compositional Functions with Norm-Constrained Neural Networks](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_sparse_compositional_functions_with_norm_constrained_neural_networ/)
- [\[NeurIPS 2026\] Expanding Flow Maps](https://en.papernotes.org/NeurIPS2026/learning_theory/expanding_flow_maps/)
- [\[NeurIPS 2026\] Does Your Neural Network Extrapolate? Feature Engineering as Identifiability Bias for OOD Generalization](https://en.papernotes.org/NeurIPS2026/learning_theory/does_your_neural_network_extrapolate_feature_engineering_as_identifiability_bias/)

</div>

<!-- RELATED:END -->
