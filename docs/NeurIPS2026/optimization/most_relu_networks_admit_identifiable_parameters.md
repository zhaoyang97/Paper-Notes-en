---
title: >-
  [Paper Note] Most ReLU Networks Admit Identifiable Parameters
description: >-
  [NeurIPS 2026][Optimization & Theory][ReLU Networks] By introducing weighted polyhedral complexes and dependency graphs, this paper proves that deep ReLU networks of width at least two admit an open set of identifiable parameters, settles their functional dimension, and shows that minimal representations can still host non-trivial parameter redundancies.
tags:
  - "NeurIPS 2026"
  - "Optimization & Theory"
  - "ReLU networks"
  - "parameter identifiability"
  - "functional dimension"
  - "polyhedral complexes"
  - "depth separation"
date: 2026-10-30
content_hash: 2c86c4e41cf3536b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/most_relu_networks_admit_identifiable_parameters/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/most_relu_networks_admit_identifiable_parameters/) for clean math rendering, diagrams, and cross-venue search.

# Most ReLU Networks Admit Identifiable Parameters

**Conference**: NeurIPS 2026  
**arXiv**: [2605.03601](https://arxiv.org/abs/2605.03601)  
**OpenReview**: [https://openreview.net/forum?id=K82GYaldLY](https://openreview.net/forum?id=K82GYaldLY)  
**Area**: Optimization  
**Keywords**: deep ReLU networks, parameter identifiability, functional dimension, weighted polyhedral complexes, depth separation  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/most_relu_networks_admit_identifiable_parameters/](https://en.papernotes.org/NeurIPS2026/optimization/most_relu_networks_admit_identifiable_parameters/)  

> *English edition note: Translated and edited following standard terminology and verified against the original paper.*

## TL;DR

By introducing weighted polyhedral complexes and directed dependency graphs, this paper proves that every deep ReLU architecture with input and hidden layer widths at least two admits a non-empty open set of identifiable parameters, establishes their exact functional dimension, and shows that minimal functional representations can still harbor non-trivial continuous parameter redundancies.

## Background & Motivation

A central question in the mathematical foundations of deep learning is the geometric relationship between the parameter space and the space of functions realized by neural networks. For any fixed feedforward architecture, the realization map assigns network weights and biases to the continuous piecewise-linear (CPWL) function computed by the model. Due to inherent symmetries—most notably permutations of hidden units within a layer and reciprocal positive re-scalings of incoming and outgoing weights across layers—this realization map is fundamentally non-injective. Modulo these standard symmetries, a foundational open problem is whether parameters are identifiable, meaning that a function uniquely specifies its parameters up to these trivial symmetries, so that each functional fiber in the quotient parameter space consists of a single point. Parameter identifiability governs the intrinsic functional dimension of the architecture, dictates the local rank of the realization map, and directly shapes the loss landscape and implicit bias of gradient-based optimization.

Despite sustained efforts, prior theoretical guarantees remained confined to restricted architectural families or conditional regimes. Phuong and Lampert (2020) proved identifiability among generic parameters only for pyramidal networks whose layer widths monotonically decrease; Grigsby et al. (2023) and Rolnick and Kording (2020) established expected functional dimensions under the restrictive requirement that all hidden layer widths are at least the input dimension ($n_\ell \ge d \ge 2$), and their reverse-engineering reconstructions operate strictly within restricted parameter classes satisfying predefined geometric assumptions. The fundamental hurdle arises from the non-smooth nature of the ReLU activation: vanishing on a half-space and non-differentiable at zero, its activation regions partition the input space into combinatorial semi-algebraic cells where gradient cancellations and region visibility depend delicately on parameter alignments. Consequently, characterizing the maximal rank of the Jacobian across parameter space has remained an elusive challenge.

This state of affairs leaves open two fundamental questions: exactly which ReLU architectures attain their expected functional dimension, and whether all parameter redundancies in deep networks can be attributed to architectural non-minimality (overparameterization where redundant neurons can be zeroed out). **The core idea of this paper is to explicitly decouple the latent combinatorial geometry of preactivation signs (the canonical polyhedral complex) from the visible functional non-linearities (the breakpoint complex equipped with tropical weights), construct oriented slab layers on bounded polytopes that prevent gradient annihilation via transparency, and thereby prove that all architectures of width at least two possess an open set of identifiable parameters while rigorously constructing minimal architectures with positive-dimensional continuous fibers.**

## Method

### Overall Architecture

The paper establishes a rigorous geometric and topological framework that transforms neural parameter configurations into weighted polyhedral complexes, extracting intrinsic functional invariants that depend solely on the realized input-output map. The analytical pipeline progresses through four distinct stages: combinatorial complex description, dependency graph construction, inductive slab layer synthesis, and algebraic fiber dimension analysis.

Given an arbitrary deep feedforward ReLU architecture $\mathcal{A}=(n_0, n_1, \dots, n_L, n_{L+1})$ with input and hidden layer widths $n_\ell \ge 2$, the framework first tracks the zero-loci of neuron preactivations to assemble the canonical polyhedral complex, isolating bent hyperplanes where individual units change linear behaviors. It then extracts the breakpoint complex comprising facets where the gradient of the realized function genuinely jumps, assigning to each visible facet a tropical weight vector. By examining the local transverse folding geometry around codimension-two ridges, the method constructs a directed dependency graph that uniquely recovers the layer ordering of hidden neurons. Finally, by synthesizing oriented slab layers inside compact polytopes, the framework constructs an open parameter region satisfying connected transversality and transparency, and upgrades local uniqueness to unconditional identifiability across the full parameter space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Network parameters θ & architecture<br/>Widths n_ℓ ≥ 2"] --> B["1. Canonical vs Breakpoint Complexes<br/>Tropical weight c_θ on facets"]
    B --> C["2. Bending Ridges & Dependency Graph<br/>Rigid topological layer ordering"]
    C --> D["3. Oriented Slab Layers & cTPIC<br/>Bounded polytopes & transparency"]
    D --> E["4. Fiber Dimension & Nongeneric Pruning<br/>Algebraic variety dimension drop"]
    E --> F["Identifiable open set in full parameter space<br/>Functional dimension dim = ∑n_ℓ n_{ℓ-1} + n_{L+1}"]
```

### Key Designs

**1. Canonical Polyhedral Complex vs Breakpoint Complex: Decoupling Latent and Visible Geometry**

To analyze where non-linearities persist in the output, the paper rigorously distinguishes between the latent activation geometry and the functional non-linearities. The canonical polyhedral complex $\mathcal{C}_\theta$ records all preactivation sign configurations $z_j^{(\ell)}(x)=0$. However, many facets in $\mathcal{C}_\theta$ can be invisible if subsequent layers are inactive or produce identical affine maps on adjacent regions. The breakpoint complex $\mathcal{B}_\theta := \{P \in \mathcal{C}_\theta \mid P \subseteq B(f_\theta)\}$ retains exclusively those polyhedra that lie in the true non-differentiable locus $B(f_\theta)$. For every codimension-one facet $\sigma \in \mathcal{B}_\theta^{d-1}$, the paper defines its tropical weight $c_\theta(\sigma) \in \mathbb{R}^m$:

$$
c_\theta(\sigma) := (A_P - A_Q) e_{P/\sigma} = \left\|(W^{(1)})^\top D_{S_1}\cdots (W^{(\ell-1)})^\top D_{S_{\ell-1}} (W^{(\ell)})^\top e_i\right\|_2 W^{(L+1)} D_{S_L} \cdots W^{(\ell+1)} e_i
$$

where $A_P, A_Q$ denote the Jacobian matrices on adjacent maximal polyhedra and $e_{P/\sigma}$ is the relative unit normal. Under generic parameters, the paper proves that networks are supertransversal and cancellation-free, which guarantees that $\mathcal{B}_\theta$ and its tropical weights are functional invariants: two generic parameters realizing the exact same function induce identical weighted breakpoint complexes.

**2. Bending Ridges and Directed Dependency Graphs: Reconstructing Layer Precedence**

A primary challenge in parameter reconstruction is determining which hidden layer generated a visible boundary without inspecting network weights. The paper resolves this by analyzing the local geometry around codimension-two ridges $\tau \in \mathcal{B}_\theta^{d-2}$ where two bent hyperplanes intersect. When bent hyperplanes from distinct layers $k < \ell$ meet transversely, the ridge is bending: the earlier hyperplane remains locally affine-flat across the intersection, whereas the later hyperplane bends along the earlier one due to the non-linear transformation applied to its inputs.

Exploiting this geometric asymmetry, the paper defines candidate bent hyperplanes $V_{f_\theta}$ and constructs a directed dependency graph $(V_{f_\theta}, E_{f_\theta})$ containing a directed edge $(u, v)$ whenever candidate hyperplane $v$ bends along $u$. The paper proves that for any generic realization $\eta$ of $f_\theta$, any order-preserving map from candidate hyperplanes to hidden neurons must strictly preserve layer indices ($\ell_{\phi(u)} < \ell_{\phi(v)}$). This topological rigidity prevents neuron permutation across different layers and upgrades the Rolnick-Kording reverse-engineering procedure from a local reconstruction theorem into a global identifiability statement among generic parameters.

**3. Oriented Slab Layers on Bounded Polytopes: Enforcing Inductive Visibility**

Rather than relying on unbounded polyhedra and positive-axis hyperplanes as in earlier works (which frequently fail to preserve linear region visibility in subsequent layers), the authors develop an inductive construction based on compact polytopes and oriented slab layers. On a full-dimensional polytope $P \subset \mathbb{R}^d$, a slab layer partitions $P$ using parallel hyperplanes into ordered regions where the active set alternates via symmetric differences.

In each inductive step, the paper identifies an affine hyperplane $H'$ in the intermediate image polytope whose pullback remains connected and intersects all bent hyperplanes of the previous layer transversely. Crucially, the layer is constructed to be transparent on the entire image of $P$—meaning that for every point in the domain, at least one neuron remains active. This transparency condition, combined with generic cancellation-freeness, guarantees that all transverse intersections remain visible as non-zero tropical weights in the final output, thereby satisfying both the connected transverse pairwise intersection condition (cTPIC) and the linear region assumption (LRA) across the entire network.

**4. Fiber Dimension Analysis and Nongeneric Pruning: Establishing Identifiability and Minimal Redundancy**

While cTPIC and LRA ensure identifiability among generic parameters, the paper eliminates the possibility of nongeneric realizations sharing the same function. By invoking semialgebraic geometry, the authors prove that the quotient image of the nongeneric locus $N = \Theta_{\mathcal{A}} \setminus \widetilde{\Theta}_{\mathcal{A}}$ has dimension strictly lower than the quotient parameter space $\dim(\overline{\Theta}_{\mathcal{A}})$. Since the realization map attains maximal rank on the generic locus, the image of nongeneric parameters in function space forms a lower-dimensional subset, ensuring that an open subset of generic parameters is identifiable among all possible parameters.

Building on this machinery, the authors construct an architecture containing an always-active linear sub-block of two neurons in the final hidden layer. This block introduces no visible breakpoint hyperplanes while spanning the latent space, generating an exact local $GL_2(\mathbb{R})$ parameter symmetry whose fiber has dimension $4 - 2 = 2$. By computing the functional dimension drop of strict subarchitectures ($\ge 3$), the paper proves via dimension comparison that this open set of functions cannot be computed by any smaller network, thereby proving that minimal architectures can nonetheless host non-trivial continuous parameter redundancies.

## Key Experimental Results

As a foundational work in mathematical learning theory, the paper does not feature empirical benchmarking on image or text datasets. Its "experiments" consist of rigorous constructive mathematical proofs, exact dimension theorems, and concrete algebraic counterexamples that isolate failure modes.

### Main Results: Functional Dimension and Identifiability Across Architectures

The paper establishes the exact functional dimension and the existence of identifiable parameter sets for all deep ReLU architectures satisfying minimal width constraints.

| Architecture Class | Width Constraint | Identifiability Status | Functional Dimension $\dim(\mu_{\mathcal{A}}(\Theta_{\mathcal{A}}))$ | Theoretical Source & Status |
|---|---|---|---|---|
| Pyramidal Networks (Phuong & Lampert 2020) | $n_0 \ge n_1 \ge \cdots \ge n_L \ge 2$ | Generic parameters only | $\sum_{\ell=1}^{L+1} n_\ell n_{\ell-1} + n_{L+1}$ | Restricted to non-increasing widths |
| Wide Hidden Layers (Grigsby et al. 2023) | $n_\ell \ge n_0 \ge 2 \ (\forall \ell \in [L])$ | Local reverse-engineering class | $\sum_{\ell=1}^{L+1} n_\ell n_{\ell-1} + n_{L+1}$ | Requires unbounded orthant geometry |
| **All Networks (Ours, Theorem 4.11 / 4.13)** | **$n_\ell \ge 2 \ (\forall \ell \in \{0,\dots,L\})$** | **Unconditional open set in full space** | **$\sum_{\ell=1}^{L+1} n_\ell n_{\ell-1} + n_{L+1}$** | **Settled; matches exact quotient dimension** |
| Bottleneck Layers ($n_\ell = 1$, Conjecture 1) | $\exists \ell \le L, n_\ell = 1$ | Conjectured non-identifiable | Upper bounded by parameter count | 1D activation image violates cTPIC |

### Ablation Study: Structural Assumptions and Fiber Geometry

Through exact analytical constructions (Example 6.2 and Section 5), the paper ablates key structural properties to demonstrate the sharpness of its theoretical boundary conditions.

| Configuration / Variant | Fiber Dimension $\dim(\overline{\mu}^{-1}(f_\theta))$ | Architecture Minimality | Dependency Graph Ordering | Geometric Consequence & Mechanism |
|---|---|---|---|---|
| **Standard Generic (cTPIC + LRA)** | **0 (isolated singleton fiber)** | Strictly minimal | Strictly order-preserving | Complete visibility without cancellations |
| **Linear Sub-Block (Theorem 5.4)** | **$\ge 2$ (continuous 2D manifold)** | **Strictly minimal (irreducible)** | Strictly order-preserving | Minimality $\neq$ Identifiability ($GL_2$ symmetry) |
| Non-Transparent Network (Fig. 2(a)) | Undefined (lost earlier layers) | Potentially reducible | Broken graph (missing vertices) | Later inactive layers destroy LRA |
| Nongeneric Arrangement (Example 6.2) | Discrete multi-point orbit | Minimal | Order inversions / ambiguity | 3 rays realized by 3 distinct layer allocations |

### Key Findings

- **Width-Two is the Exact Phase Boundary**: The condition $n_\ell \ge 2$ is structurally necessary for transversality; when $n_\ell = 1$, the activation space collapses to a single ray, rendering transverse intersections impossible and preventing unique neuron-to-breakpoint assignment.
- **Minimality Does Not Preclude Redundancy**: An architecture can be strictly minimal (no neuron or layer can be removed without altering the function), yet harbor a 2-dimensional continuous manifold of functionally equivalent parameters originating from hidden affine subspace factorizations.
- **Generic Depth Rigidity**: For any generic parameter in the constructed open set, the dependency graph contains an uninterrupted directed chain of length $L$. Consequently, the realized function cannot be represented by any shallower network with generic weights, proving an unconditional depth hierarchy for generic functions.

## Highlights & Insights

- **Weighted Polyhedral Complexes as Invariants**: Elevates the analysis of ReLU networks from ad-hoc hyperplane arrangements to weighted complexes and tropical geometry, demonstrating that tropical weights on breakpoint facets are intrinsic functional invariants.
- **Oriented Compact Slab Constructions**: Circumvents the analytical pitfalls of unbounded polyhedra by confining layer activations within compact convex polytopes, providing an elegant template for controlling deep piecewise linear compositions.
- **Broad Theoretical Transferability**: The coarsest complex characterization and transparent slab layer techniques are directly applicable to bounding the rank of empirical NTKs, computing exact linear region counts, and formalizing network pruning limits.

## Limitations & Future Work

- **Measure of the Identifiable Region**: Although the identifiable set is proven to be non-empty and open, its global volume, measure, and probability of hit under standard random initializations remain unquantified.
- **Gap in Bottleneck Architectures**: Networks containing bottleneck layers of width $n_\ell = 1$ are not covered by the main theorems; whether such networks admit finite identifiability remains an open conjecture.
- **Discrete Finite-Sample Identifiability**: The current results assume access to the full mathematical function across its continuous domain; establishing parameter recovery guarantees from finite point evaluations remains an important direction.

## Related Work & Insights

- **vs Phuong & Lampert (2020)**: Phuong and Lampert established parameter equivalence for pyramidal architectures; this work removes all layer-width monotonicity constraints, extending identifiability to arbitrary deep networks of width $\ge 2$.
- **vs Grigsby et al. (2023) / Rolnick & Kording (2020)**: Prior reverse-engineering works operated under the assumption $n_\ell \ge d$ and proved uniqueness only within restricted geometric subclasses; this paper generalizes to all $n_\ell \ge 2$ and establishes unconditional identifiability in the full parameter space.
- **vs Sussmann (1992) / Dereich & Kassing (2022)**: While classical results in sigmoidal and shallow ReLU networks established that minimality implies uniqueness, this paper demonstrates that deep ReLU networks break this paradigm by admitting positive-dimensional continuous fibers even under strict minimality.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Resolves a longstanding open problem regarding the functional dimension of ReLU networks with a novel polyhedral and dependency graph framework.
- Theoretical Depth: ⭐⭐⭐⭐⭐ Rigorous and constructive proof pipeline connecting tropical geometry, algebraic varieties, and computational topology.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual exposition, with precise mathematical definitions and illuminating geometric figures.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational milestone in neural network parameter space geometry, depth separation, and expressivity theory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] The Symmetries of Three-Layer ReLU Networks](the_symmetries_of_three-layer_relu_networks.md)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning Dynamics and Edge of Stability](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learn/)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning and Implicit Bias](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learning_a/)
- [\[NeurIPS 2026\] Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks](https://en.papernotes.org/NeurIPS2026/optimization/retrieval-centric_deep_learning_in_growing_nonparametric_neural_networks/)
- [\[NeurIPS 2026\] Signal-Adaptive Trust Regions for Gradient-Free Optimization of Recurrent Spiking Neural Networks](https://en.papernotes.org/NeurIPS2026/optimization/signal-adaptive_trust_regions_for_gradient-free_optimization_of_recurrent_spikin/)

</div>

<!-- RELATED:END -->
