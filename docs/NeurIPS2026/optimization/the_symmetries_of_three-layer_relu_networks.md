---
title: >-
  [Paper Note] The Symmetries of Three-Layer ReLU Networks
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Others][ReLU Networks] A complete characterization of generic parameter fibers for three-layer bottleneck ReLU networks, providing explicit semi-algebraic descriptions, a polynomial-time equivalence algorithm, and gradient flow conservation laws.
tags:
  - NeurIPS 2026
  - Others
  - ReLU Networks
  - Parameter Symmetries
  - Bottleneck Architectures
  - Polyhedral Geometry
date: 2026-10-30
content_hash: 7e9b28a1f4c3d8e0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/) for clean math rendering, diagrams, and cross-venue search.

# The Symmetries of Three-Layer ReLU Networks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18319](https://arxiv.org/abs/2605.18319)  
**OpenReview**: [https://openreview.net/forum?id=jEWygfjB4I](https://openreview.net/forum?id=jEWygfjB4I)  
**Paper**: [https://arxiv.org/abs/2605.18319](https://arxiv.org/abs/2605.18319)  
**Area**: Others  
**Keywords**: ReLU networks, parameter symmetries, parameter fibers, identifiability, tropical polyhedral geometry  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/](https://en.papernotes.org/NeurIPS2026/optimization/the_symmetries_of_three-layer_relu_networks/)  

## TL;DR
The paper uses breakpoint geometry to characterize generic parameter fibers of three-layer bottleneck ReLU networks, identifies cross-layer symmetries beyond permutation and positive rescaling, gives a polynomial-time test for functional equivalence, and distinguishes which symmetries yield local invariants under gradient flow.

## Background & Motivation
Different parameters can realize exactly the same function. For a fixed architecture, these parameters form the fiber $\mathcal{S}(\theta)=\{\eta\mid f_\eta=f_\theta\}$. A parameter $\theta$ is identifiable if its fiber consists only of reparametrizations by hidden-neuron permutations and positive rescaling. Rescaling multiplies a neuron's incoming weights and bias by a positive factor and divides its outgoing weights by the same factor, leaving the function unchanged. Prior work characterizes generic fibers for one hidden layer on the full input space, but a second ReLU layer can make an earlier kink disappear from the output.

The paper asks what can be recovered from visible slope jumps, and what can change when the next layer masks a jump. **Core idea: breakpoint visibility separates recoverable geometry from parameter changes that can be compensated; second-layer signs determine identifiability, not every numerical parameter of the fiber.**

## Method

### Overall Architecture
In the architecture $\mathcal{A}=(d,n_1,n_2,m)$, the three layers are two ReLU hidden layers and an affine output layer. The bottleneck condition $n_1\le d$ and full row rank make the first hidden layer surjective onto the nonnegative orthant $\mathbb{R}_{\ge 0}^{n_1}$. Genericity also requires bent hyperplanes to meet in the expected codimensions and masked weight products to attain their maximum possible ranks (Appendix B.2). The complete classification concerns generic representatives of the same architecture, not all potentially degenerate representatives.

The proof first describes orthant fibers, then branches on first-layer hyperplane visibility: if the first layer is fixed, reuse the orthant result; if hiding occurs, describe the remaining freedom by cross-layer compensation. The branches yield the bottleneck fiber classification, from which identifiability and functional equivalence tests follow. This is a proof outline, not a forward pass or training pipeline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Orthant Fibers<br/>Weighted breakpoints and base-region affine map"] --> B{"First-Layer Hyperplane Visibility<br/>Does hiding occur?"}
    B -->|Non-hiding, no dead neurons| D["Bottleneck Fiber Classification<br/>Identifiability and functional equivalence"]
    B -->|Hiding| C["Cross-Layer Compensation<br/>Translation and single-neuron sign flips"]
    C --> D
```

### Key Designs

**1. Orthant Fibers: Separate breakpoint matching from affine compensation**

In a one-hidden-layer network, the normal slope jump along each visible breakpoint hyperplane is a constant output vector $c(i)$. The weighted hyperplanes determine the function up to a global affine term; fixing the affine map $A_Rx+b_R$ on a common full-dimensional reference region $R$ removes that ambiguity (Theorem 1, Lemma 4). A hyperplane alone does not reveal its active side: reversing a ReLU's orientation changes an affine term but not the slope jump.

With generic and minimal parameters there are no dead neurons, and $k$ nonlinear neurons account for the $k$ breakpoint hyperplanes. The remaining neurons stay on the linear branch throughout the orthant. Choose outward unit normals $a_i$ relative to $R$ and offsets $t_i$, and let $S$ contain the nonlinear neurons active on $R$. After choosing the orientations, the linear neurons and output bias must supply $A_S=A_R+\sum_{i\in S}c(i)a_i^\top$ and $b_S=b_R+\sum_{i\in S}c(i)t_i$. The output weights times nonnegative incoming weights with unit row norms must equal $A_S$; the corresponding nonnegative incoming biases and output bias must match $b_S$. These are the semi-algebraic constraints in Proposition 5. Theorem 6 gives dimensions for specific width regimes, not feasibility for every orientation.

**2. First-Layer Hyperplane Visibility: Recover the geometric set before its active side**

A second-layer preactivation is affine within each first-layer activation region. Its zero-set pieces join across regions to form a bent hyperplane. If some point on a first-layer hyperplane has strictly positive preactivation at a second-layer neuron, Theorem 2 ($d,n_1>1$) says that hyperplane still belongs to the first layer of any equivalent generic parameter. This fixes the hyperplane as a geometric set; the theorem alone does not identify its active side.

In the non-hiding generic bottleneck case without dead neurons, Appendix E.1 further recovers orientations from a constant region or second-layer breakpoint facets parallel to first-layer hyperplanes. The first layer is then fixed up to permutation and positive rescaling, reducing equivalence to the behavior of the last two layers on the entire orthant (Proposition 10).

**3. Cross-Layer Compensation: Move a kink that the output cannot see**

Under Definition 7, first-layer hyperplane $j$ is hidden if every second-layer neuron has positive weight on activation $j$ and nonpositive weights and bias elsewhere. The second layer can then turn on only where that first-layer ReLU is on its linear branch. Increasing $b_j^{(1)}$ by $t$ and decreasing each $b_i^{(2)}$ by $tW_{ij}^{(2)}$ cancel when both first-layer evaluations are on the linear branch. If either is not, the sign constraints and the bound $t\ge \max_i b_i^{(2)}/W_{ij}^{(2)}$ ensure the second-layer output stays unchanged (Lemma 8).

If $n_2\ge 2$, at least two parallel second-layer breakpoint facets in the region with only first-layer neuron $j$ active fix the hidden hyperplane's normal, leaving only translation (Proposition 11). If $n_2=1$, normalize the second-layer weights and bias to $\pm1$ by positive rescaling. Any subset of non-hidden first-layer neurons can then be flipped: subtract each flipped neuron's original affine preactivation from neuron $j$'s preactivation. The cancellation comes from $[u]_+-[-u]_+=u$. Proposition 9 gives the group $\mathcal G_j\cong(\mathbb Z_2)^{n_1-1}$, and Proposition 12 obtains the generic fiber by taking the union of the translated families from these representatives, restricting to generic parameters, and quotienting by the standard symmetries.

**4. Bottleneck Fiber Classification: Use signs for identifiability and geometry for equivalence**

For generic bottleneck parameters with $d\ge n_1\ge 2$, Theorem 13 gives exactly three ways to fail identifiability. The augmented matrix $[W^{(2)},b^{(2)}]$ must have an all-negative row (dead neuron), an all-positive row (always-linear neuron), or one all-positive weight column with all other entries, including the biases, negative (hidden hyperplane). Without these patterns, only permutations and positive rescaling remain.

Proposition 14 concerns two given generic parameters and asks if they agree on every input. Appendix E.3 first removes dead neurons. The non-hiding branch aligns the first layers and compares the last two layers' breakpoint hyperplanes, jump weights, and affine maps on a common base region. The hiding branch matches the visible hyperplanes and checks the translation compensation. With one second-layer neuron, the relative orientations give the flip subset directly, without subset enumeration. The final check uses linear equalities and inequalities in one unknown $t$; it does not approximate equivalence by sampling inputs.

## Key Experimental Results

### Main Results: Fiber Structure and Dimensions (Theory)
The paper reports no datasets, training benchmarks, or measured runtime. This table summarizes Theorem 6 and Propositions 11–12. Here $p$ is the orthant input dimension ($p=n_1$ when the result is applied to the last two layers of the three-layer network), and $q$ counts linear neurons on that orthant. Dimensions are semi-algebraic dimensions, not counts of connected components. A pointed cone contains no line.

| Setting | Feasible orientations or equivalent families | Dimension |
|---|---|---|
| Orthant, $q<\min\{p,m\}$ | Original orientation $S_\theta$ only | $q^2$ |
| Orthant, $q=p\le m$ | All $2^k$ orientations | $q^2$ |
| Orthant, $q=m<p$ | Only if $\operatorname{cone}(A_S)$ is pointed | $q^2$ |
| Orthant, $q=m+1\le p$ | All $2^k$ orientations | $m^2+m+p$ |
| Hiding, $n_2\ge 2$ | One translation family, intersected with the generic set | $1$ |
| Hiding, $n_2=1$ | Translation families for $2^{n_1-1}$ flip choices, intersected with the generic set | $1$ per family |

### Theoretical Comparison: Volume, Conservation, and Decidability
This is not an ablation study. The relative volume is a dimensionless fraction of a radius-$r$ ball ($r>0$) centered at the origin in parameter space. It follows from equal-volume sign orthants, not from an estimate of trained parameter distributions.

| Comparison | Result | Evidence and scope |
|---|---|---|
| Relative volume $v$ of identifiable parameters | $1-n_2 2^{-n_1}-n_1 2^{-n_1n_2}\le v\le (1-2^{-(n_1+1)})^{n_2}$ | Corollary 15, $d\ge n_1\ge 2$ |
| Functional equivalence for generic bottlenecks | Polynomial time | Proposition 14; no measured runtime reported |
| Wider networks without a genericity restriction; bottlenecks allowing nongeneric parameters | Worst-case coNP-hard | Appendix G.4; no formal reduction for generic wider networks |
| Layerwise mixing of linear neurons vs. translation of a hidden hyperplane | The former yields a local matrix invariant; the latter does not yield one through its tangent field | Theorem 17 and Proposition 52; other symmetries can still yield invariants |

### Key Findings
- Corollary 15's lower bound approaches $1$ when $n_1$ grows and $n_2 2^{-n_1}$ tends to zero. Increasing both widths does not necessarily improve identifiability: if $n_1$ is fixed and $n_2$ grows, the upper bound instead tends to zero. Appendix E.3 gives the per-row probability for a fixed hiding column as $2^{-(n_1+1)}$; multiplying across rows gives $2^{-(n_1+1)n_2}$, smaller than the $2^{-n_1n_2}$ used in the corollary. The table retains the published, looser bound.
- Let $U$, $V$, and $v_J$ be the outgoing weights, incoming weights, and incoming biases for the linear-neuron block. As long as gradient flow stays in the parameter orthant where those neurons stay linear, $U^\top U-VV^\top-v_Jv_J^\top$ is constant. By contrast, the hiding translation's bias direction depends on a weight whose own tangent component is zero. The mixed derivatives cannot agree, so the field cannot be the gradient of a conserved potential by the construction in Proposition 52.

## Highlights & Insights
- **Breakpoint visibility is not identifiability**: even if the output fixes the first layer, linear neurons in the last two layers can redistribute the same affine map.
- **Pairwise identifiability is insufficient**: in the four-layer construction in Proposition 16, two adjacent pairs of ReLU layers are identifiable in isolation. The bounded image of the first pair falls in the third layer's linear region, allowing the third layer and affine readout to compensate for each other.

## Limitations & Future Work
- **Bottleneck and genericity assumptions**: a wider first layer has an image that is a union of polyhedra rather than the whole orthant; nongeneric parameters can introduce coincident hyperplanes or rank degeneracies. The full classification does not carry over directly to either case.
- **Topology and depth**: dimensions of the semi-algebraic families do not determine connectivity. The paper leaves the number of connected components open; additional hidden layers require tracking the image of an entire prefix rather than only checking adjacent layers.

## Related Work & Insights
- **vs Petzka et al. (2020) & Ramakrishnan (2026)**: shallow symmetries on the full input space are the starting point. Restricting the domain to the nonnegative orthant can make a neuron with a kink on the full space stay on one branch, allowing additional affine compensation in the deeper analysis.
- **vs Rolnick & Kording (2020) & Grigsby et al. (2023)**: these works study parameter recovery and identifiability on specific parameter sets. Within the generic three-layer bottleneck regime, this paper also characterizes equivalence families for non-identifiable parameters.
- **vs Kunin et al. (2021) & Marcotte et al. (2023)**: this paper studies local conservation within a parameter orthant and distinguishes layerwise mixing of linear neurons from cross-layer translation of a hidden hyperplane.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves a longstanding open problem regarding deep ReLU parameter fibers, identifying entirely new compositional continuous and discrete symmetries.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ As a pure mathematics and computational learning theory paper, the proof framework is exhaustive, spanning closed-form semi-algebraic systems, dimension theorems, and complexity hardness reductions.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical exposition, clear geometric illustrations, and structured progression from shallow orthants to deep compositions.
- Value: ⭐⭐⭐⭐⭐ Delivers critical foundational insights for loss landscape geometry, implicit bias, identifiability, and neural network verification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Most ReLU Networks Admit Identifiable Parameters](most_relu_networks_admit_identifiable_parameters.md)
- [\[ICML 2026\] Sharp Description of Local Minima in the Loss Landscape of High-Dimensional Two-Layer ReLU Networks](../../ICML2026/optimization/sharp_description_of_local_minima_in_the_loss_landscape_of_high-dimensional_two-.md)
- [\[ICLR 2026\] Directional Convergence, Benign Overfitting of Gradient Descent in leaky ReLU two-layer Neural Networks](../../ICLR2026/optimization/directional_convergence_benign_overfitting_of_gradient_descent_in_leaky_relu_two.md)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning and Implicit Bias](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learning_a/)
- [\[NeurIPS 2026\] Mildly Overparameterized ReLU Networks on Orthogonal Data: Incremental Learning Dynamics and Edge of Stability](https://en.papernotes.org/NeurIPS2026/optimization/mildly_overparameterized_relu_networks_on_orthogonal_data_incremental_learn/)

</div>

<!-- RELATED:END -->
