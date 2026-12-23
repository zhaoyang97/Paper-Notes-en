---
title: >-
  [Paper Note] On the depth of monotone ReLU neural networks and ICNNs
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Learning Theory][Depth Lower Bounds] Isotonic subdifferentials rule out arbitrarily close approximation of the maximum by monotone ReLU networks, while Newton polytopes yield depth bounds for ICNNs and a separation from depth-2 unrestricted ReLU.
tags:
  - "NeurIPS 2026"
  - "Learning Theory"
  - "Depth Lower Bounds"
  - "Monotone Neural Networks"
  - "Input Convex Neural Networks (ICNN)"
  - "Newton Polytopes"
  - "Isoperimetric Inequalities"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/) for clean math rendering, diagrams, and cross-venue search.

# On the depth of monotone ReLU neural networks and ICNNs

**Conference**: NeurIPS 2026  
**arXiv**: [2505.06169](https://arxiv.org/abs/2505.06169)  
**Area**: Learning Theory  
**Keywords**: Depth Lower Bounds, Monotone Neural Networks, Input Convex Neural Networks (ICNN), Newton Polytopes, Isoperimetric Inequalities  
**Web**: [https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/](https://en.papernotes.org/NeurIPS2026/learning_theory/on_the_depth_of_monotone_relu_neural_networks_and_icnns/)  

## TL;DR
The paper uses isotonic subdifferentials to rule out arbitrarily close approximation of the maximum by monotone ReLU networks, and uses Newton polytopes to construct witnesses that depth-2 unrestricted ReLU can represent exactly but ICNNs cannot at any prescribed depth budget.

## Background & Motivation
The maximum function $\mathsf{MAX}_n(x)=\max\{x_1,\dots,x_n\}$ looks simple, but it is a test case for ReLU depth. Wang and Sun's representation result writes any continuous piecewise affine (CPWL) function of $n$ variables as a linear combination of instances of $\mathsf{MAX}_{n+1}$ applied to affine inputs. Unrestricted ReLU networks can compute the maximum by a balanced tree of pairwise comparisons in depth $\lceil\log_2 n\rceil$, but whether this upper bound is tight with arbitrary real weights remains open.

The paper turns to two models whose constraints make them easier to analyze. Monotone ReLU networks require nonnegative weights at every affine gate but allow arbitrary biases. Input convex neural networks (ICNNs) allow negative weights at affine gates that depend only on the raw inputs, while other affine gates still require nonnegative weights. This guarantees convexity in the input, not strict convexity. Since the maximum itself is monotone and convex, it shows what these gate-level constraints rule out beyond the shape of the output.

**Core idea: when negative weights are forbidden, track whether slopes can go down as inputs go up; when only later affine gates are restricted, translate depth into a polytope construction and ask which faces cannot be split across parallel sums.**

## Method

### Overall Architecture
Depth is the maximum number of ReLU gates on a directed path; an affine function has depth 0. Exact representation requires equality on every real input, with no restriction on network width beyond finiteness. The proof uses **isotonic subdifferentials** to establish the approximation obstruction directly. For positively homogeneous convex CPWL functions, the **Newton polytope translation** turns gate constraints into geometric operations and leads to two depth arguments: **supporting-face induction for simplices** and **the triangle-chain coloring game**. The diagram is a proof map, not a training or inference pipeline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    S["Gate-level weight constraints"] --> A["Isotonic subdifferentials"]
    S --> B["Newton polytope translation"]
    A --> L["Mean absolute error bound<br/>on the unit square"]
    B --> C["Supporting-face induction for simplices"]
    B --> D["Triangle-chain coloring game"]
    C --> U["Linear depth bounds<br/>for monotone ReLU and ICNNs"]
    D --> V["Depth separation<br/>for three-variable witnesses"]
```

### Key Designs

**1. Isotonic subdifferentials: Marginal slopes cannot jump down as inputs increase**

At a nondifferentiable point, the paper compares whole subdifferentials. The order $A\le B$ means that every vector in $A$ is bounded above coordinatewise by some vector in $B$, and every vector in $B$ is bounded below coordinatewise by some vector in $A$. Monotone affine gates have constant nonnegative gradients, and nonnegative weighted sums preserve this set order. As coordinates increase, a ReLU gate can turn on but cannot turn off; at zero its subdifferential is the convex hull of the incoming subdifferential and the zero vector. This gives a gate-by-gate induction (Lemma 3): $x\le y$ implies $\partial F(x)\le\partial F(y)$.

But $\mathsf{MAX}_2$ can switch its slope in $x_1$ from 1 to 0. On $[1/4,1/2]\times[0,1/4]$ the target is $x_1$; on the coordinatewise higher rectangle $[1/2,3/4]\times[3/4,1]$ it is $x_2$. Theorem 4 does not assume that small function error gives pointwise slope agreement. Instead, the proof finds a horizontal slice with small integrated error in each rectangle and applies a one-dimensional slope bound to find one witness point per slice. If the overall mean absolute error is $E$, isotonicity forces $1-128E\le128E$, hence $E\ge 1/256$. This is an expectation under the uniform distribution on the unit square, not a measured error.

**2. Newton polytope translation: The gates that count toward depth become point-hull operations**

A positively homogeneous convex CPWL function is the maximum of finitely many linear forms. The convex hull $N(F)$ of their coefficient vectors is its Newton polytope, and the original function is its support function. Nonnegative linear combinations correspond to weighted Minkowski sums; a ReLU takes the convex hull of the current polytope and the origin. Even if a network has biases, setting them to zero leaves its output unchanged when it exactly represents a positively homogeneous target. Monotone networks start with points in the nonnegative orthant. There, positive edges (each edge has coordinatewise comparable endpoints) are equivalent to isotonicity of the support function's subdifferential (Claim 13).

ICNNs can start from arbitrary real vectors, so they can translate the point to be added to the origin, take the hull, and translate back. The two translations are affine and add no ReLU depth. This lets the model build any polytope vertex by vertex; the question is whether parallel sums can bypass that sequential cost.

**3. Supporting-face induction for simplices: Peeling off one point addition drops the dimension by one**

The recurrence $m_0=0$, $m_n(x)=\operatorname{ReLU}(x_n+m_{n-1}(x_1,\ldots,x_{n-1}))$ gives a depth-$n$ monotone implementation. Expanding it yields the maximum of zero and all nonempty suffix sums. Its Newton polytope is the Schläfli orthoscheme (reversing the coordinates gives the prefix-sum vertices listed in the paper). A simplex cannot be decomposed into simpler nondegenerate Minkowski summands: every nonpoint summand is a scaled and translated copy. The proof can therefore trace through the sums to an origin-hull operation. Taking the supporting face in the positive last coordinate direction excludes the origin; translating that face into the perpendicular coordinate plane gives the polytope for $m_{n-1}$. Passing to supporting faces gate by gate adds no depth, so at least $n$ ReLUs are necessary (Theorem 7).

For ICNNs, $\mathsf{MAX}_n$ corresponds to the simplex on the standard basis vectors. Section 5 says Theorem 9 follows by analogy but does not spell out the argument, and its exact count conflicts with the depth convention in Section 1. Starting at the depth-0 function $x_1$ and using $M_j=x_j+\operatorname{ReLU}(M_{j-1}-x_j)$ to incorporate each $x_j$ uses just $n-1$ sequential ReLU gates. The term $-x_j$ comes from an affine gate on raw inputs only, and the coefficient of the previous output stays positive. The table below therefore distinguishes the paper's stated $n$ from the checkable upper bound under its definition rather than presenting $n$ as established.

**4. Triangle-chain coloring game: A planar grid cut gives the three-dimensional lower bound**

The edge graph of the witness polytope $P_r$ is the graph-distance ball $B_r$ of radius $r$ in a triangular lattice. It is planar and 3-connected, so Steinitz's theorem realizes it as a polytope. Working backward from the output, the proof tracks triangular faces connected by shared edges. In each Minkowski summand, adjacent triangles must have the same scale because they share an edge. At least one summand has positive scale and retains a scaled, translated copy of the entire chain (Lemma 18). Undoing a point-hull gate can remove only triangles that use the added point.

To track the remaining triangles, Lemma 21 uses a coloring game as a lower-bound device. A move deletes a chosen vertex and its one-hop neighborhood (at most 7 vertices). The remaining components recurse separately at a cost measured by the longest branch, not the sum. A move creates at most 6 new components. Following the largest component eventually reaches a medium-sized one, with an outer vertex boundary of size $\Omega(r)$ (Lemmas 22–23). Every vertex of that boundary must be covered by moves on the path, so the path takes $\Omega(r)$ steps. The witnesses have $m=\Theta(r^2)$ vertices, giving an ICNN depth lower bound of $\Omega(\sqrt m)$; their support functions are CPWL in three variables and have unrestricted ReLU depth at most 2.

### Loss & Training
This is a study of static expressivity. There is no training objective, dataset, benchmark, or ablation experiment.

## Experimental & Quantitative Analysis

### Proven Bounds and Comparison Units

The table reports proofs and constructions. Depth is counted in ReLU gates along a directed path, not training epochs, model size, or wall-clock time.

| Target | Restricted-model result | Unrestricted ReLU comparison | Source |
| :--- | :--- | :--- | :--- |
| $\mathsf{MAX}_2$, inputs uniform on $[0,1]^2$ | Monotone ReLU has mean absolute error at least $1/256$ and cannot represent the target exactly at any finite depth | Exact in depth $1$ | Theorem 4 (constant from the final proof inequality) |
| $\mathsf{MAX}_n$, $n\ge2$ | Fixing the other coordinates to 0 reduces to $\mathsf{MAX}_2$ on the unit square, ruling out global exact representation and uniform approximation on the unit cube | Depth upper bound $\lceil\log_2 n\rceil$ | Section 1.1, Theorem 4 |
| $m_n$ | Exact monotone ReLU depth $n$ | Maximum of $n+1$ linear forms, with depth upper bound $\lceil\log_2(n+1)\rceil$ | Theorem 7, Corollary 8 |
| $\mathsf{MAX}_n$, $n\ge2$ | Theorem 9 states exact ICNN depth $n$, but the construction above gives at most $n-1$ under the paper's gate-count definition | Depth upper bound $\lceil\log_2 n\rceil$ | Sections 1 and 5, Theorem 9 |
| Support functions of the three-dimensional witnesses $P_r$ | For each depth budget $k>0$, there is a function no depth-$k$ ICNN can represent exactly, but some depth $d\le Ck^2$ ICNN can | Depth at most $2$; the abstract separately reports construction size $O(k^2)$ | Theorems 10 and 17 |

### Why the Same Shape Constraints Behave Differently in Two and Three Dimensions

| Input dimension | Function assumptions | Monotone ReLU representability | Source |
| :--- | :--- | :--- | :--- |
| $n=2$ | Positively homogeneous, monotone, convex, CPWL, with isotonic subdifferentials | Always representable in depth $2$; the positive-edge polygon splits into a sum of positive-edge segments and triangles | Proposition 5, Lemma 15 |
| $n\ge3$ | Same assumptions | No longer sufficient: a $5$-vertex square-based pyramid gives a three-dimensional counterexample, and extra inputs can be ignored in higher dimensions | Proposition 6 |

### Key Findings
- The two-dimensional result includes homogeneity, monotonicity, and convexity as assumptions; isotonicity alone is not a sufficient condition for monotone-network representation.
- The three-dimensional result compares fixed unrestricted ReLU depth $2$ against an arbitrary prescribed ICNN budget $k$; the witness changes with $k$. The $O(k^2)$ terms bound construction size or achievable ICNN depth, not a depth ratio. The $\Omega(\sqrt m)$ lower bound is for witnesses, not for every $m$-vertex polytope.
- Theorem 4 bounds expected absolute error under a two-dimensional uniform distribution. Failure of uniform approximation follows, but the stated constant should not be read as a higher-dimensional uniform-distribution bound.

## Highlights & Insights
- **Taking width out of the proof**: A sum gate can have arbitrarily many inputs, but as long as one term keeps the whole triangle chain, the argument can follow that term backward. More parallel branches do not make the chain disappear earlier.
- **Gate-level monotonicity versus function monotonicity**: $\mathsf{MAX}_2$ is monotone and convex but lacks isotonic subdifferentials. Restricting the signs at every gate is stronger than restricting the shape of the output.

## Limitations & Future Directions
- The three-dimensional separation concerns global exact representation, not ICNN approximation on a bounded domain. The unit-square approximation lower bound is for monotone ReLU, not ICNNs.
- The geometry is most direct for positively homogeneous functions. Neither the full class of functions exactly representable by monotone ReLU in arbitrary dimension nor the exact unrestricted real-weight ReLU depth of $\mathsf{MAX}_n$ is settled here.

## Related Work & Comparison
- **Wang & Sun (2005) and Arora et al. (2018)**: $\mathsf{MAX}_{n+1}$ controls a general representation depth for CPWL functions of $n$ variables; this paper does not settle the unrestricted depth conjecture.
- **Amos et al. (2017) and Gagneux et al. (2025)**: The former introduced ICNNs, and the latter established a separation at depth 2 in two dimensions. This paper gives three-dimensional witnesses for arbitrary prescribed ICNN depth budgets.
- **Valerdi (2024)**: The earlier separation used four-dimensional cyclic polytopes and a stronger model allowing binary maximum gates. The three-dimensional separation here is for standard ReLU ICNNs, not for that stronger model.

## Ratings
- Novelty: ⭐⭐⭐⭐⭐ Bridges deep learning depth complexity with polyhedral indecomposability and planar graph isoperimetry.
- Rigor & Completeness: ⭐⭐⭐⭐⭐ Elegant, self-contained proofs establishing sharp matching upper and lower bounds.
- Writing Quality: ⭐⭐⭐⭐⭐ Masterful exposition of mathematical intuition supported by clean geometric illustrations.
- Theoretical Impact: ⭐⭐⭐⭐⭐ Solves longstanding open problems regarding monotone networks and ICNN depth complexity in learning theory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Feature Learning Dynamics in Infinite-Depth Neural Networks](https://en.papernotes.org/NeurIPS2026/learning_theory/feature_learning_dynamics_in_infinite_depth_neural_networks/)
- [\[ICLR 2026\] Characterizing the Discrete Geometry of ReLU Networks](../../ICLR2026/learning_theory/characterizing_the_discrete_geometry_of_relu_networks.md)
- [\[NeurIPS 2026\] Learning Sparse Compositional Functions with Norm-Constrained Neural Networks](https://en.papernotes.org/NeurIPS2026/learning_theory/learning_sparse_compositional_functions_with_norm_constrained_neural_networ/)
- [\[NeurIPS 2026\] Causal pieces: analysing and improving spiking neural networks piece by piece](https://en.papernotes.org/NeurIPS2026/learning_theory/causal_pieces_analysing_and_improving_spiking_neural_networks_piece_by_piece/)
- [\[NeurIPS 2026\] Neural Expansion: A Unified Mechanism for How Deep Neural Networks Generalize](https://en.papernotes.org/NeurIPS2026/learning_theory/neural_expansion_a_unified_mechanism_for_how_deep_neural_networks_gener/)

</div>

<!-- RELATED:END -->
