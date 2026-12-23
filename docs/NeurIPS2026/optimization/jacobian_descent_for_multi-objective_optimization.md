---
title: >-
  [Paper Note] Jacobian Descent for Multi-Objective Optimization
description: >-
  [NeurIPS 2026][Optimization & Theory][Multi-Objective Optimization] The paper formalizes Jacobian descent (JD) for vector-valued objectives, introduces the non-conflicting aggregator UPGrad with provable Pareto front convergence in smooth convex settings, and develops a Gramian reverse accumulation algorithm reducing memory overhead from O(m*n) to O(n+m^2) while establishing instance-wise risk minimization (IWRM).
tags:
  - "NeurIPS 2026"
  - "Optimization & Theory"
  - "Multi-Objective Optimization"
  - "Jacobian Descent"
  - "Pareto Front"
  - "Instance-Wise Risk Minimization"
date: 2026-10-25
content_hash: 35d12747ff2557b8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/jacobian_descent_for_multi-objective_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/jacobian_descent_for_multi-objective_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Jacobian Descent for Multi-Objective Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2406.16232](https://arxiv.org/abs/2406.16232)  
**Code**: [https://github.com/SimplexLab/TorchJD](https://github.com/SimplexLab/TorchJD)  
**Area**: Optimization & Theory  
**Keywords**: Multi-Objective Optimization, Jacobian Descent, Gradient Projection, Pareto Front Convergence, Instance-Wise Risk Minimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/jacobian_descent_for_multi-objective_optimization/](https://en.papernotes.org/NeurIPS2026/optimization/jacobian_descent_for_multi-objective_optimization/)  

## TL;DR

The paper formalizes Jacobian descent (JD) for vector-valued objective optimization, introduces the non-conflicting projection aggregator $\mathcal{A}_{\text{UPGrad}}$ with provable convergence to the Pareto front under smooth convex objectives, and reduces memory complexity from $\mathcal{O}(m \times n)$ to $\mathcal{O}(n + m^2)$ via Gramian reverse accumulation, establishing the instance-wise risk minimization (IWRM) learning paradigm.

## Background & Motivation

In deep learning, multi-objective optimization is traditionally handled by scalarization, combining multiple potentially conflicting objectives into a single scalar loss and training via stochastic gradient descent (SGD). Without prior knowledge of relative task importance, this simple scalarization frequently degrades individual objectives, causing severe gradient conflicts where optimization progress stalls. While multi-objective optimization seeks Pareto optimal solutions without sacrificing any individual objective, existing gradient manipulation algorithms (such as MGDA, PCGrad, and CAGrad) struggle when gradients exhibit significant conflict and extreme norm imbalances.

The core tension is that existing gradient aggregators either settle for weak Pareto stationary points (which can be arbitrarily far from the true Pareto set even on simple convex quadratic functions, stalling along coordinate boundaries) or fail to preserve scale linearity (such as MGDA, where an update direction vanishes whenever any single gradient approaches zero). Furthermore, heuristic approaches like PCGrad cannot guarantee a conflict-free update when the number of objectives exceeds two and depend sensitively on stochastic permutation orders.

This paper unifies multi-gradient approaches under a formal Jacobian descent (JD) framework parameterized by an aggregator mapping the Jacobian matrix to a single parameter update vector. **Core idea: project individual gradients onto the dual cone of the Jacobian's row span and average the projections to form the unconflicting aggregator $\mathcal{A}_{\text{UPGrad}}$, providing the first proof of convergence to the true Pareto front in smooth convex optimization, while slashing memory consumption from $\mathcal{O}(m \times n)$ to $\mathcal{O}(n + m^2)$ through Gramian reverse accumulation.**

## Method

### Overall Architecture

For a continuously differentiable vector-valued objective $\bm{f}: \mathbb{R}^n \to \mathbb{R}^m$, Jacobian descent (JD) computes the Jacobian matrix $\mathcal{J}\bm{f}(\bm{x}) \in \mathbb{R}^{m \times n}$ (where each row represents the transposed gradient $\nabla f_i(\bm{x})^\top$) and computes the update direction via an aggregator $\mathcal{A}: \mathbb{R}^{m \times n} \to \mathbb{R}^n$:
$$\bm{x}_{t+1} = \bm{x}_t - \eta \mathcal{A}\big(\mathcal{J}\bm{f}(\bm{x}_t)\big)$$
When $m=1$ and $\mathcal{A}$ is the identity map, JD exactly reduces to standard gradient descent (GD).

For large-scale deep learning models, the framework provides stochastic variants: stochastically estimated Jacobian descent (SEJD, using batch-estimated gradients) and stochastic sub-Jacobian descent (SSJD, sampling random subsets of objective rows). In multi-layer neural networks, rather than materializing the full Jacobian, the execution pipeline leverages Gramian reverse accumulation to accumulate inner products layer-by-layer and backward propagates a scalarized weighted loss.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Network parameters x and vector objective f(x)"] --> B["Gramian Reverse Accumulation<br/>Backprop activation Jacobians and accumulate G = JJ^T"]
    B --> C["Dual Quadratic Programming<br/>Solve m QP instances to determine weights w"]
    C --> D["Unconflicting Projection Aggregation<br/>Backprop scalar weighted loss to obtain update"]
    D --> E["Instance-Wise Risk Minimization Step<br/>Execute parameter step x_{t+1} = x_t - η v"]
```

### Key Designs

**1. Desirable properties for aggregators: axiomatic foundations for non-conflicting descent**

To guarantee reliable descent under acute multi-objective conflicts, the paper defines three fundamental mathematical properties:
- **Non-conflicting**: For all $J \in \mathbb{R}^{m \times n}$, $\bm{0} \mathrel{≼} J \cdot \mathcal{A}(J)$. Geometrically, the aggregated update $\mathcal{A}(J)$ must reside strictly inside the dual cone of the rows of $J$. For a sufficiently small stepsize $\eta$, the first-order Taylor approximation guarantees that no individual objective increases.
- **Linear under scaling**: For any diagonal positive scaling matrix $\text{diag}(\bm{c})$ with $\bm{c} \succ \bm{0}$, the map $\bm{c} \mapsto \mathcal{A}(\text{diag}(\bm{c}) J)$ is linear in $\bm{c}$. This ensures that each gradient contributes proportionally to its magnitude, preventing vanishing updates when some gradients become small and avoiding domination by large gradients.
- **Weighted**: The update lies entirely in the row span of the Jacobian, i.e., there exists $\bm{w} \in \mathbb{R}^m$ such that $\mathcal{A}(J) = J^\top \bm{w}$. This guarantees that the algorithm does not waste update norm on directions along which all objectives are constant to first order.

The paper proves that prior aggregators (MGDA, DualProj, PCGrad, CAGrad, Aligned-MTL, etc.) fail to satisfy all three criteria, whereas the proposed method is the first to fulfill them simultaneously.

**2. Unconflicting projection of gradients $\mathcal{A}_{\text{UPGrad}}$: dual cone projection and its dual QP formulation**

The aggregator $\mathcal{A}_{\text{UPGrad}}$ projects each gradient vector onto the dual cone formed by the Jacobian's rows and averages the $m$ projections:
$$\mathcal{A}_{\text{UPGrad}}(J) = \frac{1}{m} \sum_{i \in [m]} \pi_J(J^\top \bm{e}_i)$$
where $\pi_J(\bm{x}) = \arg\min_{\bm{y} \in \mathbb{R}^n: \bm{0} \mathrel{≼} J\bm{y}} \|\bm{y} - \bm{x}\|^2$. Because a convex cone is closed under positive combinations, the average remains in the dual cone, naturally ensuring non-conflicting updates; the positive homogeneity of cone projections guarantees linearity under scaling.

In deep networks where the parameter dimension $n$ reaches millions, solving the projection directly in $\mathbb{R}^n$ is intractable. By analyzing the KKT optimality conditions, the authors establish a dual quadratic program (QP) that is completely independent of $n$:
$$\pi_J(J^\top \bm{u}) = J^\top \bm{w}, \quad \text{where } \bm{w} \in \arg\min_{\bm{v} \in \mathbb{R}^m: \bm{u} \mathrel{≼} \bm{v}} \bm{v}^\top (J J^\top) \bm{v}$$
By solving $m$ dual QP instances with $\bm{u} = \bm{e}_i$ ($i \in [m]$), the aggregation adopts an efficient closed-form weighting:
$$\mathcal{A}_{\text{UPGrad}}(J) = J^\top \left( \frac{1}{m} \sum_{i=1}^m \bm{w}_i \right)$$

**3. Theoretical convergence to the Pareto front: beyond weak stationarity**

For a $\beta$-smooth and $\mathrel{≼}$-convex vector function $\bm{f}$ with a compact Pareto front, assuming that every point is dominated by a Pareto optimal point and using stepsize $\eta = \frac{1}{\beta \sqrt{m}}$, Theorem 1 establishes that if the sequence of weights $\bm{w}_t$ is bounded, the iterate sequence $\bm{f}(\bm{x}_t)$ converges to some Pareto optimal point $\bm{f}(\bm{x}^*)$:
$$\lim_{t \to \infty} \bm{f}(\bm{x}_t) \in \bm{f}(X^*)$$
Unlike convergence to weakly Pareto stationary points (which allows algorithms to halt arbitrarily far from the true Pareto set), convergence to the Pareto front provides true optimality. The paper also establishes an $\mathcal{O}(1/T)$ average convergence rate bound:
$$\frac{1}{T} \sum_{t=1}^T \bm{w}_t^\top \big(\bm{f}(\bm{x}_t) - \bm{f}(\bm{x}^*)\big) \le \frac{\sqrt{m}}{T} \left( \|\bm{f}(\bm{x}_1) - \bm{f}(\bm{x}^*)\| + \frac{\beta}{2} \|\bm{x}_1 - \bm{x}^*\|^2 \right)$$

**4. Gramian reverse accumulation: breaking the $\mathcal{O}(m \times n)$ memory wall**

Storing the explicit Jacobian matrix imposes an $\mathcal{O}(m \times n)$ memory footprint. The authors show that for any weighted aggregator, the Taylor expansion and the weights $\bm{w} = \mathcal{W}(G)$ depend exclusively on the Gramian matrix $G = J J^\top \in \mathbb{R}^{m \times m}$:
$$\bm{f}(\bm{x} + \bm{y}) = \bm{f}(\bm{x}) - \eta \mathcal{G}\bm{f}(\bm{x}) \cdot \bm{w} + o\left(\eta \sqrt{\bm{w}^\top \mathcal{G}\bm{f}(\bm{x}) \bm{w}}\right)$$
and the parameter update simplifies to backpropagating a scalar objective: $\mathcal{A}(\mathcal{J}\bm{f}(\bm{x})) = \nabla \big( \bm{w}^\top \bm{f} \big)(\bm{x})$.

Leveraging the chain rule and additivity for Gramians:
$$\mathcal{G}(\bm{f} \circ \bm{g})(\bm{x}) = \mathcal{J}\bm{f}(\bm{g}(\bm{x})) \cdot \mathcal{G}\bm{g}(\bm{x}) \cdot \mathcal{J}\bm{f}(\bm{g}(\bm{x}))^\top, \quad \mathcal{G}\bm{f}(\bm{x}_1, \dots, \bm{x}_k) = \sum_{i=1}^k \mathcal{G}_{\bm{x}_i}\bm{f}$$
Algorithm 3 backpropagates the activation Jacobian $J_x \in \mathbb{R}^{m \times n_i}$ through the layers, computes the parameter Jacobian $J_p = J_x \cdot \mathcal{J}_{\bm{p}_i}\bm{f}_i$, accumulates its outer product in-place into $G \leftarrow G + J_p J_p^\top$, and immediately frees $J_p$. Peak memory usage drops from $\mathcal{O}(m \times n)$ to $\mathcal{O}(n + m^2)$.

### Loss & Training

In instance-wise risk minimization (IWRM), the cross-entropy loss of each training sample in the dataset is defined as an individual objective:
$$\bm{f}(\bm{\theta}) = [f_1(\bm{\theta}), f_2(\bm{\theta}), \dots, f_m(\bm{\theta})]^\top, \quad f_i(\bm{\theta}) = \mathcal{L}_{\text{CE}}(\bm{g}(\bm{x}_i; \bm{\theta}), \bm{y}_i)$$
During training, stochastic sub-Jacobian descent (SSJD) samples a mini-batch of size $B$ (e.g., $B=32$) to construct the sub-Jacobian. When paired with $\mathcal{A}_{\text{Mean}}$, IWRM exactly recovers standard empirical risk minimization (ERM) with SGD. Learning rates are tuned across comprehensive search ranges without schedulers, and experiments confirm compatibility with Adam.

## Key Experimental Results

### Main Results

The primary benchmark evaluates convolutional networks on 1024-image subsets across six vision datasets in the IWRM setting, reporting test accuracy averaged across 8 independent random runs:

| Aggregator | SVHN (%) | CIFAR-10 (%) | EuroSAT (%) | MNIST (%) | Fashion-MNIST (%) | Kuzushiji-MNIST (%) |
|---|---|---|---|---|---|---|
| $\mathcal{A}_{\text{Mean}}$ (SGD Baseline) | 69.6 | 47.7 | 68.5 | 96.3 | 80.7 | 76.9 |
| $\mathcal{A}_{\text{UPGrad}}$ (Ours) | **69.7** | **48.1** | **73.0** | 96.0 | 80.8 | **77.1** |
| $\mathcal{A}_{\text{DualProj}}$ | 69.3 | 47.2 | 72.7 | 96.1 | 80.8 | 76.4 |
| $\mathcal{A}_{\text{GradDrop}}$ | 68.9 | 46.8 | 71.9 | 96.3 | **80.9** | 76.9 |
| $\mathcal{A}_{\text{PCGrad}}$ | 49.1 | **48.1** | 59.3 | 85.9 | 69.3 | 54.7 |
| $\mathcal{A}_{\text{RGW}}$ | 66.2 | 39.5 | 67.9 | 94.0 | 77.1 | 73.6 |
| $\mathcal{A}_{\text{Aligned-MTL}}$ | 61.3 | 47.3 | 65.3 | 88.3 | 78.5 | 67.9 |
| $\mathcal{A}_{\text{CAGrad}}$ | 60.7 | 42.4 | 68.1 | 90.3 | 78.1 | 65.3 |
| $\mathcal{A}_{\text{IMTL-G}}$ | 58.7 | 44.8 | 65.2 | 87.2 | 75.0 | 65.9 |
| $\mathcal{A}_{\text{MGDA}}$ | 41.7 | 32.9 | 62.5 | 85.2 | 73.4 | 53.7 |
| $\mathcal{A}_{\text{Nash-MTL}}$ | 39.7 | 31.3 | 60.8 | 87.6 | 72.0 | 52.7 |

On EuroSAT, $\mathcal{A}_{\text{UPGrad}}$ delivers a substantial +4.5% absolute gain over standard SGD (73.0% vs 68.5%).

### Memory & Runtime Efficiency Comparison

With batch size 32 on an NVIDIA L4 GPU, training with Gramian-based SSJD is compared against naive SSJD and ERM (SGD):

| Objective / Method | SVHN Mem | CIFAR-10 Mem | EuroSAT Mem | MNIST Mem | CIFAR-10 Epoch Time | Speedup vs Naive SSJD |
|---|---|---|---|---|---|---|
| ERM (SGD) | 32.0 MB | 44.6 MB | 72.6 MB | 54.2 MB | 0.44 s | - |
| IWRM (SSJD - Naive) | 315.4 MB | 619.3 MB | 1447.5 MB | 786.0 MB | 1.78 s | - |
| IWRM (SSJD - Gramian-based) | **39.8 MB** | **75.3 MB** | **104.2 MB** | **65.6 MB** | **1.12 s** | **37.1% (1.59x faster)** |

The Gramian reverse accumulation reduces peak GPU memory consumption by **87% to 93%**, bringing multi-objective training close to standard SGD memory footprints.

### Key Findings

- **Counter-intuitive training acceleration**: Although $\mathcal{A}_{\text{Mean}}$ directly optimizes the empirical mean loss, $\mathcal{A}_{\text{UPGrad}}$ achieves faster training loss convergence across datasets. The low cosine similarity to the SGD update during early training indicates that $\mathcal{A}_{\text{UPGrad}}$ shields hard-example gradients from being overwhelmed by easy examples, fitting complex patterns earlier.
- **Dual cone refinement via batch size**: Increasing batch size in SSJD introduces more row constraints into the dual cone, tightening the feasible cone and ensuring that updates remain conflict-free with respect to a larger subset of the dataset.
- **Catastrophic collapse of scale-nonlinear baselines**: $\mathcal{A}_{\text{MGDA}}$ fails dramatically across datasets (e.g., 32.9% on CIFAR-10), demonstrating the practical danger of lacking scale linearity—any single objective gradient approaching zero paralyzes the entire update.

## Highlights & Insights

- **Gramian chain rule eliminates full Jacobian storage**: By showing that all weighted aggregations depend only on the inner product Gramian matrix, the algorithm accumulates Gramian blocks in-place during backprop, dropping memory requirements from $\mathcal{O}(m \times n)$ to $\mathcal{O}(n + m^2)$.
- **Paradigm shift with IWRM**: Rather than averaging sample losses into a scalar empirical risk, treating each sample as an individual objective protects difficult samples against majority interference.
- **Dimension-free dual QP formulation**: Formulating the dual cone projection via Lagrangian duality yields $m$ compact quadratic programming problems of dimension $m$, bypassing high-dimensional parameter space projections entirely.

## Limitations & Future Work

- **Evaluation restricted to small-scale benchmarks**: Due to the computational cost of exhaustive learning rate sweeps (43,776 runs), experiments were conducted on 1024-image subsets with small CNNs, leaving large-scale benchmarks (e.g., ImageNet, LLMs) for future work.
- **Unexploited block-diagonal activation sparsity**: In IWRM, the activation Jacobian exhibits block-diagonal sparsity across batch samples, which standard dense operators currently compute with redundant overhead.
- **CPU bottleneck in QP solving**: Solving $m$ QP problems per iteration relies on CPU-based solvers (qpsolvers); developing GPU-native parallel QP solvers is essential for larger batch sizes.

## Related Work & Insights

- **vs MGDA (Désidéri, 2012)**: MGDA finds the minimum-norm convex combination of gradients; while non-conflicting, it lacks scale linearity and easily gets trapped at weak Pareto stationary points. $\mathcal{A}_{\text{UPGrad}}$ preserves scale linearity and provably converges to the Pareto front.
- **vs PCGrad (Yu et al., 2020)**: PCGrad projects gradients onto orthogonal hyperplanes sequentially in random orders; it cannot guarantee non-conflicting descent when $m > 2$. $\mathcal{A}_{\text{UPGrad}}$ computes exact simultaneous projections onto the dual cone for any $m$.
- **vs CAGrad (Liu et al., 2021a)**: CAGrad searches within a ball of radius $c$ around the average gradient; it fails to be non-conflicting unless $c \ge 1$. $\mathcal{A}_{\text{UPGrad}}$ provides strict non-conflicting guarantees without tuning heuristic radius parameters.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates Jacobian descent, proposes the first Pareto-convergent non-conflicting aggregator $\mathcal{A}_{\text{UPGrad}}$, and introduces Gramian reverse accumulation.
- Experimental Thoroughness: ⭐⭐⭐⭐ Theoretical analysis is complete with extensive proofs; deep learning experiments are rigorous across 43k+ runs, though restricted to small-scale subsets.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematical derivations, geometric intuition, and algorithmic workflows are presented with exceptional clarity.
- Value: ⭐⭐⭐⭐⭐ The open-source TorchJD library and the IWRM framework establish powerful foundations for multi-objective deep learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SMOG: Scalable Meta-Learning for Multi-Objective Bayesian Optimization](https://en.papernotes.org/NeurIPS2026/optimization/smog_scalable_meta-learning_for_multi-objective_bayesian_optimization/)
- [\[NeurIPS 2026\] MAdam: Metric-Aware Multi-Objective Adam](https://en.papernotes.org/NeurIPS2026/optimization/madam_metric_aware_multi_objective_adam/)
- [\[ICLR 2026\] In-Context Multi-Objective Optimization](../../ICLR2026/optimization/in-context_multi-objective_optimization.md)
- [\[NeurIPS 2026\] Simple Extensions of Single-Objective Acquisition Functions and Hedge Strategies for Multi-Objective Bayesian Optimization](https://en.papernotes.org/NeurIPS2026/optimization/simple_extensions_of_single-objective_acquisition_functions_and_hedge_strategies/)
- [\[NeurIPS 2026\] SURF: Steering the Scalarization Weight to Uniformly Traverse the Pareto Front](https://en.papernotes.org/NeurIPS2026/optimization/surf_steering_the_scalarization_weight_to_uniformly_traverse_the_pareto_front/)

</div>

<!-- RELATED:END -->
