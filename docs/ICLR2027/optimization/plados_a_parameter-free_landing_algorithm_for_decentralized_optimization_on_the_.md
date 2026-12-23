---
title: >-
  [Paper Note] PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold
description: >-
  [ICLR 2027][Optimization & Theory][Stiefel Manifold] PLADOS pairs a fixed parameter-free polynomial landing map (gamma=1/3) with single-round gossip and local stochastic gradients, achieving retraction-free decentralized optimization on the Stiefel manifold with proven O(sigma/sqrt(nbK) + (n*xi^2)^(1/3)/K^(2/3)) linear node speedup.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Decentralized Optimization
  - Stiefel Manifold
  - Retraction-Free Landing
date: 2026-12-19
content_hash: 979c7ee32ae194a9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/) for clean math rendering, diagrams, and cross-venue search.

# PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold

**Conference**: ICLR 2027  
**arXiv**: [2610.07750](https://arxiv.org/abs/2610.07750)  
**OpenReview**: [https://openreview.net/forum?id=HwXLxgDn5l](https://openreview.net/forum?id=HwXLxgDn5l)  
**Area**: Optimization & Theory  
**Keywords**: Decentralized Optimization, Stiefel Manifold, Retraction-Free Landing, Parameter-Free Penalty, Linear Speedup  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/](https://en.papernotes.org/ICLR2027/optimization/plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_/)  

## TL;DR
This paper proposes PLADOS, a parameter-free retraction-free landing algorithm for decentralized stochastic optimization on the Stiefel manifold that combines a fixed $\gamma=1/3$ polynomial landing map with a single gossip round and local stochastic gradient updates, proving $O(\sigma/\sqrt{nbK}+(n\xi^2)^{1/3}/K^{2/3})$ linear speedup in the number of nodes without matrix factorizations or gradient tracking.

## Background & Motivation
Decentralized optimization allows a network of $n$ nodes to collaboratively minimize a global objective using only neighbor-to-neighbor communication, supporting large-scale principal component analysis (PCA), low-rank estimation, orthogonal representation learning, and low-rank adaptation (LoRA). Many of these applications require orthonormal decision matrices on the Stiefel manifold $\operatorname{St}(p,r)=\{X\in\mathbb{R}^{p\times r}: X^\top X = I_r\}$. Because the Stiefel manifold is nonconvex, even when every node holds a feasible orthonormal matrix, their weighted average leaves the manifold. Existing decentralized Riemannian methods such as DRSGD, DRGTA, and DPRGD restore feasibility at every iteration via QR or polar retractions—and often add multi-step consensus or gradient tracking—creating factorization and vector-transport bottlenecks that scale poorly on modern GPUs.

Centralized retraction-free landing and penalty methods avoid repeated orthonormalization by applying cheap feasibility corrections, yet extending them to decentralized stochastic optimization introduces a delicate tension. Independent local mini-batches shrink the averaged gradient variance to $\sigma^2/(nb)$, whereas cross-node data heterogeneity drives local iterates apart; on the Stiefel manifold, this consensus disagreement simultaneously degrades orthogonality and perturbs the descent of the projected network average. Worse still, exact penalty and landing methods have long suffered from sensitivity to problem-dependent penalty weights (a bottleneck highlighted by Byrd and Nocedal at ICM 1998), leaving open whether a simple decentralized stochastic landing method can jointly control consensus and orthogonality errors without penalty tuning.

The authors attack this problem through the local geometry of the consensus Stiefel manifold—the intersection of the convex consensus subspace and the nonconvex product Stiefel manifold—showing that a penalty-only operator exhibits convex-like normal contraction near this intersection. **Core idea: fix the landing coefficient universally at $\gamma=1/3$, combine one local polynomial landing map with one neighbor-mixing round and one tangent-projected stochastic gradient step per iteration, and pair a restricted secant inequality (RSI) with a tangent-preserving polar expansion to achieve retraction-free, tracker-free linear speedup in the number of nodes.**

## Method

### Overall Architecture
PLADOS solves $\min_{X\in\operatorname{St}(p,r)} f(X) := \frac{1}{n}\sum_{i=1}^n f_i(X)$ over a connected undirected network of $n$ nodes. At each iteration, every node draws an independent local mini-batch to form a tangent-projected stochastic gradient, applies the parameter-free polynomial landing map with $\gamma=1/3$ to contract its local orthogonality violation, exchanges the landed matrix once with its neighbors via a symmetric doubly stochastic weight matrix, and subtracts the scaled stochastic gradient step. On the theoretical side, the authors couple a local RSI for the penalty-only communication operator with a sharp polar projection expansion for the network average, ensuring that iterates remain inside an invariant tubular neighborhood and converge with linear node speedup.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Local Iterates & Independent Mini-Batches"] --> B["Parameter-Free Polynomial Landing Map<br/>Fixed γ=1/3 contracts normal orthogonality error"]
    B --> C["Single-Round Retraction-Free Gossip and Local Stochastic Update<br/>Neighbor mixing minus projected mini-batch step"]
    C --> D["Restricted Secant Inequality and Tangent-Normal Decoupled Analysis<br/>Joint Q-linear tube contraction and linear node speedup"]
    D -->|Next iteration| B
    D -->|Horizon K reached| E["Consensus Stiefel Stationary Solution"]
```

### Key Designs

**1. Parameter-Free Polynomial Landing Map: Contracting Orthogonality Error Without Factorizations or Penalty Tuning**

Retraction-based algorithms incur per-iteration QR or polar decompositions at every node, while standard penalty methods require tuning a problem-dependent penalty coefficient. PLADOS adopts the polynomial landing map $\phi_\gamma(X) = X - \gamma X(X^\top X - I_r)$ and fixes $\gamma = 1/3$ universally across all problems and networks:

$$Y_{i,k} = \phi(X_{i,k}) = X_{i,k} - \frac{1}{3} X_{i,k}\bigl(X_{i,k}^\top X_{i,k} - I_r\bigr)$$

This operation costs only $O(pr^2)$ local arithmetic using pure matrix multiplications and additions. At any feasible matrix $Q \in \operatorname{St}(p,r)$, its Fréchet derivative acts as the identity on the tangent space $T_Q\operatorname{St}$ and scales the normal space $N_Q\operatorname{St}$ by $|1-2\gamma| = 1/3$, leaving every feasible point fixed. Moreover, the landing correction perturbs the network average only to second order along tangent directions ($\|P_{\bar{X}_k}\widehat{F}_k\|_F^2 \le \frac{C_a}{n^2} d(\mathbf{X}_k)^4$), preserving optimization progress without any tunable feasibility parameter.

**2. Single-Round Retraction-Free Gossip and Local Stochastic Update: Preserving Variance Reduction Without Gradient Tracking**

Many decentralized manifold solvers rely on multi-step consensus loops or auxiliary gradient-tracking variables to curb local drift, which increases communication rounds and state overhead. PLADOS keeps each iteration minimal: node $i$ samples a fresh mini-batch of size $b$, projects its stochastic gradient onto the local tangent approximation via $P_{X_{i,k}}(U) = U - X_{i,k}\operatorname{sym}(X_{i,k}^\top U)$ to obtain $S_{i,k}$, communicates its landed matrix $Y_{i,k}$ once with neighbors using symmetric doubly stochastic weights $w_{ij}$, and updates:

$$X_{i,k+1} = \sum_{j=1}^{n} w_{ij} Y_{j,k} - \alpha_k S_{i,k}$$

In stacked notation, $\mathbf{X}_{k+1} = \mathbf{W}\Phi(\mathbf{X}_k) - \alpha_k \mathbf{S}_k$. Double stochasticity of $W$ ensures that the averaged sampling noise decays as $\sigma^2/(nb)$ across independent local batches. Meanwhile, any gradient component shared across nodes points along a common tangent direction whose distance to the consensus manifold starts at $O(\alpha_k^2)$, contributing only an $O(\alpha_k^4)$ term to the squared disagreement recursion and enabling linear speedup without a gradient tracker.

**3. Restricted Secant Inequality and Tangent-Normal Decoupled Analysis: Local Linear Feasibility Contraction on a Nonconvex Intersection**

The feasible consensus set $\mathcal{C} = \{\mathbf{1}\otimes Q : Q \in \operatorname{St}(p,r)\}$ intersects a convex consensus subspace with a nonconvex product Stiefel manifold, making joint control of consensus and orthogonality errors nontrivial. For the penalty-only operator $F(\mathbf{X}) = \mathbf{W}\Phi(\mathbf{X})$ and residual $\Psi(\mathbf{X}) = \mathbf{X} - F(\mathbf{X})$, the authors orthogonally decompose the normal space $N_{\bar{\mathbf{X}}}\mathcal{C}$ into a consensus-normal component (contracted by $1/3$ via landing) and a zero-average disagreement component (contracted by $\sigma_2(W) < 1$ via gossip). Inside a tubular neighborhood $d(\mathbf{X}) = \|\mathbf{X} - \bar{\mathbf{X}}\|_F \le R$, for every $\rho \in (\max\{\sigma_2(W), 1/3\}, 1)$, this yields a local Restricted Secant Inequality (RSI):

$$\langle \Psi(\mathbf{X}), \mathbf{X} - \bar{\mathbf{X}} \rangle \ge \frac{1}{2}\|\Psi(\mathbf{X})\|_F^2 + \frac{1-\rho^2}{2} d(\mathbf{X})^2$$

This convex-like inequality directly implies local Q-linear contraction $d(F(\mathbf{X})) \le \rho d(\mathbf{X})$. To transfer feasibility control into stochastic objective descent, the authors exploit the invariance of the polar factor along normal fibers to prove a first-order expansion $P_{\operatorname{St}}(\widehat{X}+\Delta) - \bar{X} = \mathcal{L}_{\widehat{X}}[P_{\bar{X}}\Delta] + \mathcal{R}_{\widehat{X}}(\Delta)$ with a product remainder $\|\mathcal{R}_{\widehat{X}}(\Delta)\|_F \le C_p \|P_{\bar{X}}\Delta\|_F \|\Delta\|_F$ (vanishing for purely normal perturbations), closing the unified convergence analysis.

### Loss & Training
Under standard regularity assumptions ($C^2$ local objectives $f_i$ on a compact tube around $\operatorname{St}(p,r)$, almost-surely bounded mini-batch gradients with projected variance $\sigma^2/b$, bounded cross-node gradient heterogeneity $\xi^2$, and a connected symmetric doubly stochastic graph $W$), PLADOS maintains tube invariance when $d(\mathbf{X}_0) \le R/2$ and $\alpha_k \le \bar{\alpha}$ under two stepsize schedules:

- **Square-root diminishing stepsize**: $\alpha_k = \alpha_0 / \sqrt{k+1}$ (horizon-free), achieving $\min_{k<K}\mathbb{E}\|\operatorname{grad}f(\bar{X}_k)\|_F^2 = O\bigl(\frac{\mathcal{E}_0}{\alpha_0\sqrt{K}} + \frac{\alpha_0\sigma^2(1+\log K)}{nb\sqrt{K}} + \frac{n\alpha_0^2(\xi^2+\sigma^2/b)}{\sqrt{K}}\bigr)$ with vanishing consensus and orthogonality errors.
- **Horizon-dependent constant stepsize**: $\alpha_K = \min\Bigl\{\bar{\alpha},\; \frac{c}{1 + \sigma\sqrt{K/(nb)} + (n\xi^2 K)^{1/3}}\Bigr\}$, yielding the average stationarity bound:

$$\frac{1}{K}\sum_{k<K} \mathbb{E}\left\|\operatorname{grad} f(\bar{X}_k)\right\|_F^2 = O\!\left(\frac{\sigma}{\sqrt{nbK}} + \frac{(n\xi^2)^{1/3}}{K^{2/3}} + \frac{n^2}{K}\right)$$

Once $K$ surpasses the network transient threshold ($K \gtrsim n^5 b/\sigma^2$ for $\sigma>0$, or $K \gtrsim n^5/\xi^2$ for $\xi>0$), the $n^2/K$ term is absorbed and PLADOS recovers the classical $K^{-1/2}$ and $K^{-2/3}$ rates of tracker-free decentralized SGD with linear speedup in $n$.

## Key Experimental Results

### Main Results
The authors evaluate PLADOS (with fixed $\gamma=1/3$ and single-round Metropolis-weight gossip) on decentralized PCA (synthetic Gaussian data and MNIST) and decentralized low-rank matrix completion (LRMC), comparing against retraction-based DRSGD and measuring MPI scalability across 8, 16, and 32 nodes. Because the paper presents empirical results as trajectory and speedup plots (Figures 2–7) rather than tabular scores, the table below summarizes the verified experimental setups and reported outcomes.

| Task & Dataset | Experimental Setup | Metric & Target Threshold | PLADOS Outcome | Baseline / Reference |
|---|---|---|---|---|
| Synthetic PCA (vs. DRSGD) | $n=8, p=10, r=5, m_i=1000, b=100$, ER(0.6) graph, 60,000 updates, $\alpha_0 \in \{0.01,0.03,0.05,0.08\}$ | Riemannian gradient norm $\|\operatorname{grad}f(\bar{X}_k)\|_F$ and subspace distance $d_s(\bar{X}_k, X^\star)$ | Matches DRSGD accuracy across all stepsizes while requiring less wall-clock time | DRSGD (1 gossip round + polar retraction) |
| Synthetic PCA (Scalability) | $p=100, r=5, m_i=60000/n, b=1$, ring graph, 300 epochs (18M sample evals), $n \in \{8,16,32\}$ | Wall-clock time to $d_s \le 0.01$ and paired speedup $T_{8,s}/T_{n,s}$ | Substantial wall-clock acceleration approaching linear scaling (with higher trial variability) | 8-node MPI baseline (1 core/node) |
| MNIST PCA (Scalability) | 60,000 images ($p=784, r=5$), ring graph, $b=1$, 300 epochs, $n \in \{8,16,32\}$ | Wall-clock time to $d_s \le 0.01$ and paired speedup | Tightly aligned epoch curves and nearly linear practical wall-clock speedup across 8–32 nodes | 8-node MPI baseline (1 core/node) |
| LRMC (Scalability) | $p=100, m=12000, r=5$, obs. prob. $0.2$, noise $\text{std}=10^{-3}$, ring, $b=12$, 800 epochs (9.6M evals), $n \in \{8,16,32\}$ | Wall-clock time to $\|\operatorname{grad}f(\bar{X}_k)\|_F \le 10^{-3}$ and paired speedup | Aligned epoch curves and nearly linear wall-clock speedup across 8, 16, and 32 nodes | 8-node MPI baseline (1 core/node) |
| Stochastic LRMC (Consensus) | $p=100, m=1000, r=5, n=8$, obs. prob. $0.5475$, ring, $b=12$, 3,000 updates, $\alpha_0 \in \{0.04,0.06,0.08\}$ | Riemannian gradient norm and consensus error $\|\mathbf{X}_k - \bar{\mathbf{X}}_k\|_F$ | Rapidly drives down consensus error with a slight wall-clock edge over DRSGD and comparable final gradient norms | DRSGD (1 gossip round + polar retraction) |

### Ablation Study
Rather than toggling architectural modules, the paper conducts controlled sensitivity analyses over graph topology, stepsize schedules, and cross-node data heterogeneity:

| Controlled Factor | Configuration | Empirical Observation | Theoretical Alignment |
|---|---|---|---|
| Graph Topology | Synthetic PCA, $n=8$, fixed $\alpha_0=0.03$, across Complete, Star, ER(0.4), ER(0.6), and ER(0.8) | Both gradient-norm and subspace-distance trajectories nearly overlap across all 5 graphs | Confirms stable contraction under $\rho_\star = \max\{\sigma_2(W), 1/3\}$ without topology-specific tuning |
| Stepsize Sensitivity | Synthetic PCA $\alpha_0 \in \{0.01,0.03,0.05,0.08\}$; LRMC $\alpha_0 \in \{0.04,0.06,0.08\}$ | Larger $\alpha_0$ accelerates early progress; all tested stepsizes remain stable without divergence | Validates that fixed $\gamma=1/3$ requires no re-tuning across stepsizes or tasks |
| Data Heterogeneity | Balanced 50,000-image MNIST PCA, 8-node ring, exact gradients ($\sigma=0$), fixed $\alpha=7\times 10^{-4}$, label-skew $\rho \in \{0,0.2,0.4,0.6,0.8,1\}$, 15,000 epochs | Higher label skew $\rho$ produces larger late-run gradient norms and subspace-distance plateaus | Matches the fixed-step noiseless residual bound $\frac{C_0\mathcal{E}_0}{\alpha K} + C_2 n\alpha^2\xi^2$ (convergence to a neighborhood) |

### Key Findings
- **Retraction removal translates directly into wall-clock savings**: Under identical stepsizes, mini-batch streams, and single-round communication on both synthetic PCA and stochastic LRMC, PLADOS matches DRSGD's stationarity and consensus accuracy while reducing wall-clock runtime by eliminating polar decompositions.
- **Robustness across topologies with zero penalty tuning**: Fixing $\gamma=1/3$ yields nearly indistinguishable convergence curves from sparse ER(0.4) and star graphs to complete graphs, demonstrating that the parameter-free landing choice works reliably in practice.
- **Heterogeneity plateaus confirm the tracker-free residual**: With exact local gradients ($\sigma=0$) and a constant stepsize, increasing label skew $\rho$ produces monotonically higher steady-state residuals, directly corroborating the $O(n\alpha^2\xi^2)$ heterogeneity term in the theory.

## Highlights & Insights
- **Universal parameter-free landing coefficient $\gamma=1/3$**: By analyzing the linearization spectrum of the penalty-only operator $F_\gamma = \mathbf{W}\Phi_\gamma$ on the normal bundle, the authors identify $\gamma=1/3$ as a problem-independent constant that guarantees normal contraction by $1/3$. This spectral approach to fixing polynomial penalty weights can be transferred to other embedded matrix manifolds such as oblique manifolds or orthogonal groups.
- **Restricted Secant Inequality on a nonconvex intersection**: Although the consensus Stiefel manifold intersects a convex subspace with a nonconvex manifold, decomposing its normal bundle into consensus-normal and zero-average components establishes a local RSI and Q-linear feasibility contraction. This proof template is directly reusable for analyzing decentralized fixed-point schemes under combined linear and smooth nonconvex constraints.
- **Tangent-preserving polar expansion with a product remainder**: Exploiting the constancy of the polar factor along normal fibers sharpens the Taylor remainder of $P_{\operatorname{St}}(\widehat{X}+\Delta)$ from $O(\|\Delta\|_F^2)$ to $O(\|P_{\bar{X}}\Delta\|_F \|\Delta\|_F)$. Eliminating pure-normal remainder terms prevents feasibility errors from polluting objective descent and is the key analytical lever behind the linear speedup proof.

## Limitations & Future Work
- **Local tube initialization and large transient threshold**: The theory requires initialization within a local tubular neighborhood ($d(\mathbf{X}_0) \le R/2$; experiments initialize all nodes identically) and stepsizes below a problem-dependent cap $\bar{\alpha}$. Furthermore, the $O(n^2/K)$ network transient is dominated only after $K \gtrsim n^5 b/\sigma^2$ (or $n^5/\xi^2$), which is steep for large sparse networks.
- **Nonzero heterogeneity floor under constant stepsizes**: Because PLADOS omits gradient tracking or history corrections (such as $D^2$) to keep communication minimal, constant-stepsize runs converge only to an $O(n\alpha^2\xi^2)$ neighborhood under heterogeneous data, requiring diminishing stepsizes for exact convergence.
- **Limited scale and task diversity in experiments**: Current benchmarks are restricted to PCA (up to $p=784$) and synthetic LRMC ($p=100, r=5$), and code is only available upon request rather than publicly released. Extending PLADOS to distributed orthogonal neural network training or decentralized Man-LoRA—and combining it with communication compression or lightweight variance/heterogeneity reduction—are natural next steps.

## Related Work & Insights
- **vs DRSGD (Chen et al., 2021)**: DRSGD achieves linear node speedup on the Stiefel manifold using Riemannian stochastic steps with per-iteration QR/polar retractions and multi-step consensus; PLADOS replaces retractions with a parameter-free $\gamma=1/3$ polynomial landing map and a single gossip round, achieving faster wall-clock convergence at comparable accuracy.
- **vs EF-Landing (Song et al., 2025) & Man-LoRA (Zhang et al., 2026)**: Both leverage retraction-free landing on the Stiefel manifold, but rely on centralized coordination (with EF-Landing requiring tuned landing parameters and Man-LoRA lacking multi-node linear speedup guarantees); PLADOS is the first decentralized stochastic landing algorithm with proven linear node speedup under heterogeneous objectives.
- **vs DRFGT (Sun et al., 2024) & RF-EXTRA (Li & Hu, 2026)**: These decentralized retraction-free methods incorporate gradient tracking or primal-dual corrections (with RF-EXTRA targeting deterministic optimization) at the cost of extra auxiliary variables and overhead; PLADOS shows that plain tracker-free gossip plus parameter-free landing already recovers the classical $O(\sigma/\sqrt{nbK} + (n\xi^2)^{1/3}/K^{2/3})$ decentralized SGD rate.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First decentralized stochastic landing algorithm on the Stiefel manifold with a universal parameter-free coefficient ($\gamma=1/3$), RSI-based contraction, and proven linear node speedup.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers synthetic/MNIST PCA, LRMC, graph sensitivity, heterogeneity skew, and 8–32 node MPI scaling, but lacks large-scale deep learning / LoRA benchmarks and compares only against DRSGD.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition, clean geometric intuition, complete self-contained proofs (Appendices A–C), and transparent experimental reporting.
- Value: ⭐⭐⭐⭐☆ Provides an unusually simple, factorization-free, penalty-tuning-free baseline for decentralized Stiefel optimization that is well suited for GPU-scale distributed training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Optimality in Decentralized Optimization under Bandwidth Constraints](optimality_in_decentralized_optimization_under_bandwidth_constraints.md)
- [\[NeurIPS 2025\] Problem-Parameter-Free Decentralized Bilevel Optimization](../../NeurIPS2025/optimization/problem-parameter-free_decentralized_bilevel_optimization.md)
- [\[ICLR 2027\] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent](broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)

</div>

<!-- RELATED:END -->
