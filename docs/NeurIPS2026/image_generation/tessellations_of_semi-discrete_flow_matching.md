---
distinctions: [Oral]
date: 2026-10-28
content_hash: b5a905867630ccff
description: >-
  [NeurIPS 2026][Image Generation][Flow Matching] Exact semi-discrete flow matching
  yields open, simply connected assignment cells, homeomorphic to open balls if their
  inverse-flow centers lie inside them. A planar four-point counterexample shows how
  cell geometry and terminal-map monotonicity can differ from optimal transport.
tags:
- NeurIPS 2026
- Image Generation
- Flow Matching
- Semi-Discrete Optimal Transport
- Tessellations
- Laguerre Cells
- Generative Modeling
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/tessellations_of_semi-discrete_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/tessellations_of_semi-discrete_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# Tessellations of Semi-Discrete Flow Matching

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07513](https://arxiv.org/abs/2605.07513)  
**Area**: Image Generation  
**Keywords**: Flow Matching, Semi-Discrete Optimal Transport, Tessellations, Laguerre Cells, Generative Modeling  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/tessellations_of_semi-discrete_flow_matching/](https://en.papernotes.org/NeurIPS2026/image_generation/tessellations_of_semi-discrete_flow_matching/)  

## TL;DR
With a standard Gaussian source, a uniform finite target, and independent coupling, exact semi-discrete flow matching yields open, simply connected assignment cells (homeomorphic to open balls if their inverse-flow centers lie inside them); a planar four-point counterexample shows that convexity, boundaries, boundedness, and adjacency can differ from quadratic-cost optimal transport, and that the terminal map can be non-monotone.

## Background & Motivation
Flow matching (FM) regresses velocities along a prescribed interpolation path without backpropagating through an ODE solver. Interpolations inspired by optimal transport (OT) can yield straighter sampling trajectories, but the two frameworks solve different problems: FM finds a velocity field for a given path, whereas quadratic-cost OT selects the map minimizing the total squared displacement. Matching the same source and target distributions does not mean assigning every source point to the same destination.

A standard Gaussian source and a finite target make that difference visible through assignment regions. The Laguerre cells of semi-discrete OT are intersections of affine half-spaces. Under independent coupling, semi-discrete FM has a closed-form velocity field, so the authors can set aside neural approximation and ask which initial points reach the same target atom after following the entire trajectory.

**Core idea: use late-time capture balls to characterize cell topology, then use a symmetric four-point example to test which features of Laguerre geometry fail to carry over.**

## Method

### Overall Architecture
The paper studies terminal assignments of an exact ODE rather than proposing a new generative network. Starting from a standard Gaussian source and uniformly weighted target atoms, it derives a **Closed-Form Velocity Field** and uses **Late-Time Capture** to determine which starting points belong to the same cell. The capture result supports both the **Cell Topology** proof and the **Four-Point Counterexample**; **Gaussian Smoothing** then tests whether the violation of monotonicity depends on the discrete target.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian Source and Uniform Target"] --> B["Closed-Form Velocity Field<br/>Posterior-weighted drift"]
    B --> C["Late-Time Capture<br/>Use a small ball to identify the endpoint"]
    C --> D["Cell Topology<br/>Pull back the capture ball"]
    C --> E["Four-Point Counterexample<br/>Compare endpoints along rays"]
    E --> F["Gaussian Smoothing<br/>Test non-monotonicity"]
```

### Key Designs

**1. Closed-Form Velocity Field: Posterior weights determine the instantaneous drift, not the terminal assignment**

Take independent $X_0 \sim \mathcal{N}(0,I_d)$ and $X_1 \sim \frac{1}{n}\sum_k\delta_{a_k}$, with distinct atoms $a_k$, and set $X_t=(1-t)X_0+tX_1$. Conditional on $X_1=a_k$, the intermediate position is Gaussian with mean $ta_k$ and covariance $(1-t)^2 I_d$. Bayes' rule gives the posterior weight $\alpha_k(t,z)$, and the conditional expectation $\mathbb{E}[X_1-X_0\mid X_t=z]$ gives the velocity (Eq. 6):

$$
v_t(z)=\sum_k\alpha_k(t,z)\frac{a_k-z}{1-t},\qquad
\alpha(t,z)=\operatorname{softmax}_i\!\left(-\frac{\|z-ta_i\|^2}{2(1-t)^2}\right).
$$

Starting from $x$, integrate $\dot\gamma_t(x)=v_t(\gamma_t(x))$ with $\gamma_0(x)=x$. For $t<1$, $\gamma_t$ is a bi-Lipschitz diffeomorphism; the terminal map $\gamma=\gamma_1$ sends almost every source point to a target atom and is no longer invertible. The cell $\Gamma_k=\{x:\gamma(x)=a_k\}$ depends on the entire trajectory, not on the closest atom at initialization. Corollary 1 states that translating or uniformly scaling the **target atoms** leaves the source cells unchanged, while an orthogonal transformation induces the same transformation of the cells. Proposition 2 reduces the dynamics to the affine hull $E$ of the target: first translate the target so that its affine hull passes through the origin. The squared distances then share a normal term that cancels in the softmax, and the normal displacement shrinks by a factor of $1-t$. Collinear targets therefore reduce to one dimension, where terminal assignments agree with quadratic-cost OT.

**2. Late-Time Capture: First rule out escape, then prove convergence to the atom**

Choose a radius $r$ smaller than half the minimum inter-atom distance. Near $t=1$, the squared distance to $ta_k$ is uniformly smaller than that to any other $ta_i$ inside the closed ball $\bar B_r(a_k)$, so the posterior weight $\alpha_k$ tends uniformly to 1 there (Lemma 16). On the sphere, the drift toward $a_k$ dominates the other terms, making the normal velocity strictly inward (Lemma 17). A trajectory entering the ball sufficiently late cannot leave, but confinement alone does not establish convergence to the atom.

Proposition 4 proves the second step by contradiction. If the distance does not tend to zero, the no-escape property for a smaller ball forces the trajectory to stay a positive distance from $a_k$ at all sufficiently late times. The derivative of the squared distance is then bounded above by a term of the form $-C/(1-t)$, whose integral would force the squared distance to become negative. Thus the trajectory converges; conversely, if its endpoint is $a_k$, it must eventually enter the open ball.

**3. Cell Topology: Pull the terminal problem back to an invertible time**

The capture rule gives $\Gamma_k=\bigcup_{\underline t_r<t<1}\gamma_t^{-1}(B_r(a_k))$, where $\underline t_r$ is the capture threshold. These open sets are nested: after entering the open ball, a trajectory cannot hit its boundary because the velocity there points strictly inward. The union is open, and every compact subset of the cell fits into a single sufficiently late preimage. Use a segment inside the ball to connect the images of two points, then pull it back to obtain a path inside the cell. Likewise, contract the image of an entire loop inside the ball and pull that contraction back to prove simple connectedness (Theorem 5).

Contracting each loop is not the same as contracting the whole cell at once. The authors use $p_k=\lim_{t\to1}\gamma_t^{-1}(a_k)$ as a candidate center. The velocity at the atom decays exponentially, faster than the polynomial growth of the inverse derivative, so the inverse curve has finite length and its limit lies in the cell's closure (Proposition 6). If $p_k\in\Gamma_k$, a cutoff homotopy compresses positions toward $a_k$ inside the capture ball before pulling them back. The scaling in the inner ball is $O((1-t)^3)$, which outpaces the local inverse amplification of $O((1-t)^{-2})$ and lets the homotopy extend continuously to the constant $p_k$ at $t=1$. For $d\ge3$, Appendix C.3 also establishes simple connectedness at infinity: a loop outside a suitable enlargement of a given compact set can be moved to a sphere in a shell avoiding that set, contracted there, and pulled back. This yields the open-ball homeomorphism of Theorem 7; the interior-center condition does not follow from Proposition 6.

**4. Four-Point Counterexample: Use rays to pin down assignments and non-monotonicity**

Place three outer atoms at the vertices of an equilateral triangle on the unit circle, $a_k=(\cos(2k\pi/3),\sin(2k\pi/3))$, $k=1,2,3$, and set $a_4=0$. In OT, the outer atoms have equal weights by symmetry, so three half-spaces cut out a bounded equilateral triangle for the central cell. In FM, reflection symmetry cancels transverse drift along each axis. Scalar ODE comparison shows that the negative ray $-ca_k$ ($c\ge0$) eventually enters the origin's capture ball, whereas sufficiently distant starts on the positive ray $ca_k$ enter the capture ball of $a_k$ (Lemmas 9–10, Appendix D.1). This makes the central cell unbounded. The midpoint between equally distant points on two negative rays lies on the third positive ray and, when sufficiently far out, is outside the central cell, proving non-convexity. The negative rays also separate outer cells into different sectors; together with the positive-ray assignments, Theorem 8 establishes different adjacency and non-affine boundaries.

A pair of points in different cells directly witnesses non-monotonicity (Lemma 11). Choose $x_1=c_1a_3$ in an outer cell and $x_2=\frac{c_2}{2}(1,\sqrt{3})$ in the central cell, with $c_2/2>c_1$. The first coordinate of the input difference is positive, while the output difference is $-a_3=(-1,0)$, so $\langle\gamma(x_2)-\gamma(x_1),x_2-x_1\rangle<0$. This tests the terminal map without taking derivatives of a discontinuous assignment.

**5. Gaussian Smoothing: Transfer the strict counterexample to a differentiable terminal map**

Replace each atom with an isotropic Gaussian component of standard deviation $\varepsilon$ and covariance $\varepsilon^2 I_d$. Proposition 3 concerns each fixed point inside a cell: for any error tolerance, sufficiently small $\varepsilon$ and sufficiently late $t$ keep the smoothed trajectory within that tolerance of the original endpoint. In particular, $\gamma_1^\varepsilon(x)\to\gamma(x)$. Smoothed cells are defined by the nearest atom to the smoothed endpoint, so their indicators converge pointwise inside the original cells (Corollary 15); this does not guarantee convergence of boundaries or adjacency.

The strict negative inner product persists for the same pair of points at sufficiently small positive $\varepsilon$. The smoothed terminal map is differentiable, so integrating its Jacobian along the segment shows that at some point $J_{\gamma_1^\varepsilon}+J_{\gamma_1^\varepsilon}^{\top}$ has a negative eigenvalue (Lemma 12). Non-monotonicity is therefore not merely an artifact of discrete collapse, nor does it rule out straight second-reflow trajectories: monotonicity is sufficient, not necessary.

## Key Experimental Results

### Main Results
The main comparison is the planar four-point example (Fig. 5), whose geometric differences are proved in Theorem 8. Figure 6 visualizes the monotonicity violations from Lemmas 11–12. The table distinguishes theoretical results from visualizations rather than treating them as generation-quality metrics.

| Property in the Four-Point Example | Quadratic-Cost OT | Exact Semi-Discrete FM | Evidence |
| :--- | :--- | :--- | :--- |
| Central cell boundedness | Bounded equilateral triangle | Unbounded; contains the three negative rays | Theorem 8(i), Lemma 9 |
| Outer cell adjacency | Outer cells are mutual neighbors | At least one pair adjacent in OT is not adjacent in FM; adjacency is defined by intersecting closures | Theorem 8(ii) |
| Convexity and boundaries | Convex polygons with interfaces lying on straight lines | Non-convex cells and non-affine interfaces exist | Theorem 8(iii–iv) |
| Terminal map monotonicity | Monotone | A pair of inputs has a negative monotonicity inner product | Lemma 11, Fig. 6(a) |

### Ablation Study
The paper does not report quantitative module ablations. The comparisons below cover target smoothing and a learned velocity field.

| Comparison | Setting | Source-Supported Finding |
| :--- | :--- | :--- |
| Smoothed cells (Fig. 3) | Standard deviations $\varepsilon=0.75,0.50,0.20,0$ | The figure compares smoothing levels; Proposition 3 and Corollary 15 establish pointwise convergence inside the limiting cells, not eigenvalues at these particular settings |
| Monotonicity diagnostics (Fig. 6) | In the discrete case, plot the minimum of the pairwise inner product over $y$ for each $x$; in the smoothed case, plot the minimum eigenvalue of $J+J^\top$ | Negative values cluster near interfaces in the figure; Lemma 12 proves a negative value exists for sufficiently small positive standard deviation, not that violations are confined to the interfaces |
| Learned velocity field (Appendix E, Fig. 7) | A VAE encoder parameterized by a two-layer MLP maps 784-dimensional MNIST images to 16 dimensions. Select 100 training embeddings as target atoms, 10 per class, and fit the velocity with a separate two-layer MLP with 256 hidden units | Compares OT, exact FM, and learned FM. On the 2D affine slice spanned by the first two PCA directions of the selected atoms, learned cells visually resemble the exact cells. Learned endpoints are assigned to the nearest atom, and colors denote the atom's digit label |

### Key Findings
- Boundedness and adjacency differences in the four-point example are properties of exact FM and do not require neural approximation. Visual agreement on the MNIST slice does not establish topological agreement across the full 16-dimensional cells.
- Remark 13 describes straight second reflow in this example as an observation and offers star-shaped cells as an explanation: if each segment $[x,a_k]$ stays in its original cell, that geometric condition suffices for straight trajectories. The paper does not establish star-shapedness for the example as a theorem.

## Highlights & Insights
- **Exact Analytical Benchmark for Generative Flows**: By bypassing the confounding factors of stochastic optimization and neural network capacity, this work isolates the pure geometric inductive bias encoded directly in the Flow Matching objective function.
- **Rigorous Topological Proofs via Inward Drift Confinement**: The construction of the late-time capture sphere overcomes the terminal non-invertibility barrier at $t = 1$, yielding openness and simple connectedness. Contractibility and the open-ball homeomorphism additionally require the inverse-flow center to lie inside the cell.
- **Cell Topology vs. Partition Geometry**: FM cells can be simply connected, like Laguerre cells, while differing in which cells touch and whether their boundaries lie on straight lines. The four-point example also shows that the terminal map need not be monotone.

## Limitations & Future Work
- **The Interior-Center Condition Remains Open**: Theorem 7 requires the inverse-flow center to lie strictly inside its cell. The authors report that this holds in their simulations and conjecture that it always holds, but do not give a general proof.
- **Exact vs. Learned Velocity Fields**: The theory concerns the exact velocity under independent coupling. The MNIST slice provides qualitative evidence, not a quantitative bound on how neural approximation changes cell geometry. Whether training or regularization makes the cells more like Laguerre cells remains open.
- **Scope and Open Questions**: The paper assumes distinct, uniformly weighted target atoms and linear interpolation. Non-uniform weights, nonlinear interpolation, the mean-field limit $n\to\infty$, and conditions for straight second reflow without monotonicity remain open.

## Related Work & Insights
- **vs Semi-Discrete Optimal Transport (Aurenhammer et al., Mérigot et al., Kitagawa et al.)**: Semi-discrete OT partitions space into convex polyhedral Laguerre cells with flat boundaries via Kantorovich dual potentials; semi-discrete FM partitions space into open, simply connected, but non-convex cells with curved boundaries via marginal posterior velocity integration.
- **vs Straight Flows & Reflow (Liu et al., Bansal et al., Tsimpos et al.)**: Prior work gives monotonicity as a sufficient condition for straight second-reflow trajectories. The paper proves that the four-point example is non-monotone and identifies star-shaped cells as another sufficient geometric condition for straightness.
- **vs Closed-Form Flow Matching (Bertrand et al., Hertrich et al.)**: While earlier works derived closed-form expressions for semi-discrete FM velocities to study generalization, this paper is the first to investigate the differential topology, contractibility, and tessellation geometry induced by the resulting terminal flow map.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first rigorous topological and geometric characterization of semi-discrete Flow Matching assignment cells.
- Theoretical Rigor: ⭐⭐⭐⭐⭐ Exhaustive mathematical derivations covering inward drift lemmas, finite-length curves, homotopy pullbacks, and counterexample ODEs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant notation, and well-motivated transitions between topology and geometry.
- Value: ⭐⭐⭐⭐⭐ Decisive conceptual benchmark that clarifies the fundamental distinction between Flow Matching dynamics and optimal transport geometry.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Discrete Guidance Matching: Exact Guidance for Discrete Flow Matching](../../ICLR2026/image_generation/discrete_guidance_matching_exact_guidance_for_discrete_flow_matching.md)
- [\[ICLR 2026\] AlignFlow: Improving Flow-based Generative Models with Semi-Discrete Optimal Transport](../../ICLR2026/image_generation/alignflow_improving_flow-based_generative_models_with_semi-discrete_optimal_tran.md)
- [\[NeurIPS 2026\] Discrete Flow Matching: Convergence Guarantees Under Minimal Assumptions](https://en.papernotes.org/NeurIPS2026/image_generation/discrete_flow_matching_convergence_guarantees_under_minimal_assumptions/)
- [\[NeurIPS 2026\] Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation](https://en.papernotes.org/NeurIPS2026/image_generation/trajectory_as_the_teacher_few-step_discrete_flow_matching_via_energy-navigated_d/)
- [\[ICLR 2026\] Discrete Adjoint Matching](../../ICLR2026/image_generation/discrete_adjoint_matching.md)

</div>

<!-- RELATED:END -->
