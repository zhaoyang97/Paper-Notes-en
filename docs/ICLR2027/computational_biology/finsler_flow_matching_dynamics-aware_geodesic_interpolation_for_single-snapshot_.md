---
title: >-
  [Paper Note] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference
description: >-
  [ICLR 2027][Computational Biology][Finsler Flow Matching] FFM turns discrete single-cell Markov transition kernels into a Freidlin-Wentzell Randers geometry to guide directed geodesic interpolation, optimal transport coupling, and anisotropic stochastic flow matching.
tags:
  - ICLR 2027
  - Computational Biology
  - Single-Cell Trajectory Inference
  - Finsler Geometry
  - Flow Matching
date: 2026-12-19
content_hash: 325f51a3dea3681c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/) for clean math rendering, diagrams, and cross-venue search.

# Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference

**Conference**: ICLR 2027  
**arXiv**: [2610.11318](https://arxiv.org/abs/2610.11318)  
**OpenReview**: [https://openreview.net/forum?id=CvdXzwOP6G](https://openreview.net/forum?id=CvdXzwOP6G)  
**Code**: [https://github.com/mlbelab/FinslerFlowMatching](https://github.com/mlbelab/FinslerFlowMatching)  
**Area**: Computational Biology  
**Keywords**: Single-Cell Trajectory Inference, Finsler Geometry, Flow Matching, Optimal Transport, Markov Transition Kernel  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/](https://en.papernotes.org/ICLR2027/computational_biology/finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_/)  

## TL;DR
Finsler Flow Matching (FFM) converts the first and second local spatial moments of a discrete cell-cell Markov transition kernel into a Freidlin-Wentzell-motivated Randers geometry, guiding neural directed geodesics, asymmetric optimal transport couplings, and anisotropic stochastic flow matching to substantially improve withheld intermediate-state recovery across synthetic and high-dimensional single-cell benchmarks.

## Background & Motivation
Single-cell genomics resolves a continuum of cellular states in a single cross-sectional snapshot, yet sequencing destroys each cell upon measurement, preventing direct longitudinal tracking and leaving the underlying continuous dynamics non-identifiable from snapshots alone. Experimental and computational augmentations—such as RNA velocity, lineage tracing, metabolic labeling, and multi-timepoint sampling—supply directional cues that can be unified into a cell-cell Markov transition kernel (as in CellRank). However, such transition graphs only define jump probabilities over the finite set of observed cells and do not specify how trajectories evolve continuously through state space between or beyond observed populations.

Continuous generative transport methods based on optimal transport (OT), flow matching, and Schrödinger bridges offer a complementary route, but existing formulations underutilize local transition statistics. Pure marginal transport (e.g., OT-CFM) ignores directional priors altogether. Metric Flow Matching (MFM) replaces Euclidean interpolation with geodesics under a data-dependent Riemannian metric to capture manifold anisotropy, yet Riemannian metrics are inherently symmetric and cannot encode a preferred direction of motion. Curly Flow Matching (Curly-FM) incorporates directionality via a nonzero-drift reference field such as RNA velocity, but takes only a single velocity vector per state and discards the second-order covariance structure of local transitions, making it vulnerable to noisy velocity estimates and high-dimensional manifold geometry.

This paper uses a discrete Markov transition matrix as a unified interface for heterogeneous biological priors, extracting both its first spatial moment (net preferred displacement) and second spatial moment (anisotropic transition accessibility) to induce a continuous directed geometry. **Core idea: motivated by the Freidlin-Wentzell minimum-action principle for small-noise diffusions, convert the first and second moments of a Markov transition graph into a smooth Randers-type Finsler metric, then use it to learn directed neural geodesics, solve Finsler optimal transport couplings, and distill geometry-aware stochastic conditional paths via simulation-free score and flow matching.**

## Method

### Overall Architecture
Given observed cellular states, source and target subpopulation samples, and a row-stochastic cell-cell Markov transition matrix $P$, FFM learns a continuous deterministic ODE or geometry-aware stochastic SDE transporting the source distribution to the target distribution. The pipeline proceeds in four sequential stages: first, extract local first and second spatial displacement moments from $P$, extend them smoothly via kernel smoothing, and assemble a regularized Randers-type Finsler metric $F_P$; second, train a boundary-constrained neural path interpolant by minimizing the Finsler energy to approximate directed geodesics between endpoint pairs; third, integrate the learned geodesic energy to form an asymmetric cost matrix and solve entropy-regularized Finsler OT via Sinkhorn iterations; fourth, construct anisotropic Gaussian conditional bridges around the learned geodesics using the local second moment and distill them into marginal flow and score networks via simulation-free matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Cell States + Marginals<br/>+ Markov Transition Matrix P"] --> B["Transition-Derived Randers Metric<br/>Extract 1st/2nd moments + kernel extension"]
    B --> C["Neural Finsler Geodesic Learning<br/>Minimize Finsler energy for directed paths"]
    C --> D["Finsler Optimal Transport Coupling<br/>Geodesic cost matrix + Sinkhorn plan"]
    D --> E["Anisotropic Stochastic Flow & Score Matching<br/>Gaussian bridges distilled into ODE / SDE"]
    E --> F["Output: Continuous Single-Cell Trajectories<br/>& Intermediate Distributions"]
```

### Key Designs

**1. Transition-Derived Randers Metric: jointly encoding directionality and anisotropic accessibility from local moments**

Prior geometric flow matching methods either rely on symmetric Riemannian metrics that ignore developmental direction or consume single-point velocity vectors that discard the local width and orientation of accessible transition corridors. FFM computes the first spatial moment $m(x_i) = \sum_j P_{ij}(x_j - x_i)$ and second spatial moment $C(x_i) = \sum_j P_{ij}(x_j - x_i)(x_j - x_i)^\top$ directly from the transition kernel $P$, capturing preferred displacement and local high-probability transition directions, respectively. To evaluate the metric continuously along curves without extra network training, both fields are extended via normalized non-negative kernel smoothing—which preserves positive semidefiniteness of $C(x)$—and ridge-regularized as $C_\rho(x) = C(x) + \rho I$ for strict positive definiteness.

When $P$ discretizes an underlying Itô diffusion under consistent time-space scaling, these moments uniformly recover its drift and diffusion tensor. Invoking the parameterization-invariant Freidlin-Wentzell minimum-action principle yields the regularized Randers metric:

$$F_P(x, v) = \sqrt{v^\top C_\rho(x)^{-1} v} \sqrt{m(x)^\top C_\rho(x)^{-1} m(x) + \lambda^2} - v^\top C_\rho(x)^{-1} m(x)$$

The first factor penalizes motion away from directions supported by high transition covariance, the linear term reduces cost when moving along $m(x)$ while penalizing backward motion, and the calibration factor balances their scales while $\lambda > 0$ enforces strict Randers admissibility ($\|\beta\|_{G^{-1}} < 1$). Proposition 8 and Theorem 18 prove that minimizing geodesics remain confined near high-probability directed graph paths and converge to the most probable small-noise transition curves. Notably, MFM's symmetric LAND metric emerges as a special diagonal case when the first moment is omitted.

**2. Neural Finsler Geodesic Learning: simulation-free approximation of asymmetric shortest paths**

Solving Finsler Euler-Lagrange equations directly in high-dimensional gene-expression spaces is computationally prohibitive. Following MFM, FFM parameterizes candidate curves between arbitrary endpoints $(x_0, x_1)$ as $x_{t,\eta}(x_0, x_1) = (1-t)x_0 + t x_1 + t(1-t)\varphi_\eta(t, x_0, x_1)$, where the $t(1-t)$ factor guarantees exact boundary conditions at $t=0$ and $t=1$, and the time derivative $\dot{x}_{t,\eta}$ is obtained analytically.

Because minimizers of the Finsler energy functional are constant-speed reparameterizations of Finsler geodesics, the network is trained by minimizing the expected squared metric $\mathbb{E}[F_P(x_{t,\eta}, \dot{x}_{t,\eta})^2]$ over independent endpoint pairs and uniform $t \sim \mathcal{U}[0,1]$. Unlike Curly-FM's fixed-time velocity residual, this energy inherits the time-reparameterization invariance of the geometric Freidlin-Wentzell action, avoiding arbitrary global duration assumptions across heterogeneous developmental trajectories.

**3. Finsler Optimal Transport Coupling: aligning endpoint pairings with directed transition costs**

Euclidean distances between source and target snapshots often cut across biological branches or low-density voids, causing standard OT couplings to mispair cells. Using the trained geodesic interpolant, FFM approximates the squared directed Finsler distance between each source-target pair via numerical quadrature (8 quadrature points by default): $c_{\eta^*}(x_0, x_1) = \int_0^1 F_P(x_{t,\eta^*}, \dot{x}_{t,\eta^*})^2 \,\mathrm{d}t$.

FFM then solves the entropy-regularized static OT problem on this asymmetric cost matrix using Sinkhorn iterations (with entropic weight set to $0.1$ times the median transport cost). The resulting coupling $\pi_\varepsilon^*$ respects population marginals while pairing endpoints along low-action directed corridors, markedly reducing cross-branch misassignments in bifurcating systems.

**4. Anisotropic Stochastic Flow & Score Matching: shaping conditional bridges and SDE noise with the second moment**

For non-Brownian reference diffusions with nontrivial drift and anisotropic noise, exact Schrödinger bridge conditional paths are neither Gaussian nor closed-form. Motivated by Föllmer's decomposition, FFM approximates each conditional bridge around its deterministic geodesic $\mu_t = x_{t,\eta^*}(x_0, x_1)$ using a closed-form anisotropic Gaussian path $p_t(x \mid x_0, x_1) = \mathcal{N}(x; \mu_t, \sigma^2 t(1-t) C_{\rho,t})$, where $C_{\rho,t} = C_\rho(\mu_t)$ is evaluated along the deterministic mean curve so sampling remains exact and noise aligns with accessible manifold directions.

Proposition 21 derives the exact conditional probability-flow vector field realizing this Gaussian path:

$$u_t(x \mid x_0, x_1) = \dot{\mu}_t + \frac{1-2t}{2t(1-t)}(x - \mu_t) + \frac{1}{2}\dot{C}_{\rho,t} C_{\rho,t}^{-1}(x - \mu_t)$$

Together with the closed-form conditional score $s_t(x \mid x_0, x_1) = -(\sigma^2 t(1-t))^{-1} C_{\rho,t}^{-1}(x - \mu_t)$, FFM trains a marginal flow network $\tilde{v}_\theta$ and score network $s_\psi$ via the simulation-free $[\text{SF}]^2\text{M}$ objective. At inference, one can integrate either the deterministic ODE $\mathrm{d}X_t = v_\theta(t, X_t)\,\mathrm{d}t$ or a geometry-aware SDE with diffusion matrix $g(t) C_\rho(x)^{1/2}$ and divergence drift correction $\frac{1}{2}g(t)^2 \operatorname{div}(C_\rho(x))$, preserving the same marginal density path $p_t$ while injecting anisotropic stochasticity.

### Loss & Training
All methods share an identical 4-layer MLP (width 64, SiLU activations, 32-dimensional sinusoidal time embedding) trained with Adam (learning rate $2 \times 10^{-3}$, batch size 256, gradient clipping at 5). Training runs sequentially: 2,500 iterations for the geodesic interpolant ($\mathcal{L}_{\text{geo}}$), followed by Sinkhorn coupling computation and 1,500 iterations for the deterministic flow ($\mathcal{L}_{\text{CFM}}$). The stochastic variant reuses the deterministic interpolant and coupling and trains for an additional 1,500 iterations under $\mathcal{L}_{[\text{SF}]^2\text{M}} = \mathcal{L}_{\text{CFM}} + \mathcal{L}_{\text{CSM}}$. Hyperparameters (including $\rho$ and $\lambda$) are selected on a disjoint 15% validation split using the mean of midpoint and endpoint $W_2$.

## Key Experimental Results

### Main Results
FFM is evaluated on a synthetic saddle manifold (Sheet, 4,000 points), mouse pancreatic endocrinogenesis (Pancreas, 3,696 cells with RNA-velocity kernels), human hindbrain organoid lineage recording (iTracer, 2,901 cells with multimodal kernels), mouse erythroid differentiation (Erythroid, 9,815 cells), and a synthetic bifurcation (ForkSheet, 3,000 points). The primary metric is Euclidean Wasserstein-2 distance $W_2(1/2)$ against the withheld intermediate population (lower is better).

| Benchmark & Dimension | OT-CFM | MFM (LAND) | Curly-FM | FFM (Deterministic) | FFM (Stochastic) | Gain vs. Best Baseline |
|---|---|---|---|---|---|---|
| Sheet ($d=3$, mid $W_2$) | $0.7112 \pm 0.0233$ | $0.6843 \pm 0.0074$ | $0.5221 \pm 0.0016$ | $0.1588 \pm 0.0096$ | **$0.1449 \pm 0.0116$** | -72.2% |
| Pancreas ($d=2$, mid $W_2$) | $1.8062 \pm 0.0197$ | $1.4682 \pm 0.0128$ | **$0.9773 \pm 0.1311$** | $1.6692 \pm 0.0154$ | $1.6957 \pm 0.0305$ | Behind Curly-FM |
| Pancreas ($d=20$, mid $W_2$) | $12.3484 \pm 0.0485$ | $12.0705 \pm 0.0095$ | $12.2962 \pm 0.0414$ | $10.4319 \pm 0.0896$ | **$10.4036 \pm 0.0279$** | -13.8% |
| Pancreas ($d=50$, mid $W_2$) | $13.5145 \pm 0.0466$ | $12.9526 \pm 0.0605$ | $13.3381 \pm 0.1482$ | $12.5784 \pm 0.0235$ | **$12.5732 \pm 0.0573$** | -2.9% |
| Erythroid ($d=20$, mid $W_2$) | $6.260 \pm 0.066$ | $4.855 \pm 0.054$ | $6.271 \pm 0.058$ | **$4.782 \pm 0.014$** | $4.823 \pm 0.038$ | -1.5% |
| Erythroid ($d=50$, mid $W_2$) | $7.974 \pm 0.016$ | $6.819 \pm 0.058$ | $7.864 \pm 0.025$ | $6.907 \pm 0.025$ | **$6.663 \pm 0.015$** | -2.3% |

On the iTracer hindbrain organoid dataset, FFM integrates gene expression, RNA velocity, and barcode/scar lineage similarity through a single transition-kernel interface, outperforming OT-CFM and MFM across all tested dimensions:

| Method / Kernel Variant | $d=2$ mid $W_2 \downarrow$ | $d=20$ mid $W_2 \downarrow$ | $d=50$ mid $W_2 \downarrow$ |
|---|---|---|---|
| OT-CFM | $1.3631 \pm 0.0368$ | $15.9054 \pm 0.0804$ | $18.8807 \pm 0.1172$ |
| MFM / LAND | $1.3563 \pm 0.0537$ | $15.0519 \pm 0.2250$ | $18.2036 \pm 0.2663$ |
| FFM (expression only) | $1.7162 \pm 0.9919$ | $12.8597 \pm 0.1007$ | **$16.6979 \pm 0.3020$** |
| FFM (+ velocity) | **$1.0204 \pm 0.1040$** | $12.7288 \pm 0.1253$ | $16.7371 \pm 0.2566$ |
| FFM (+ lineage) | $1.3074 \pm 0.1083$ | $12.7368 \pm 0.1455$ | $16.7415 \pm 0.2426$ |
| FFM (+ lineage + velocity) | $1.1773 \pm 0.1404$ | **$12.7121 \pm 0.1314$** | $16.9196 \pm 0.2700$ |

### Ablation Study
Ablations on Sheet ($d=3$) and Pancreas ($d=20$, five-seed mean) isolate the contributions of metric components and same-information objectives:

| Benchmark & Config | Metric (mid $W_2 \downarrow$) | Note |
|---|---|---|
| Sheet: $G=I$, no drift | $0.7165 \pm 0.0136$ | Collapses to Euclidean interpolation; misses corridor |
| Sheet: $G=C_\rho^{-1}$, no drift | $0.6672 \pm 0.0160$ | Second-moment anisotropy alone gives modest gain |
| Sheet: $G=I$, with drift | $0.2541 \pm 0.0375$ | First-moment directionality drives major reduction |
| Sheet: Full FFM ($G=C_\rho^{-1}$, with drift) | **$0.1588 \pm 0.0096$** | Directionality and anisotropy combine for best recovery |
| Pancreas ($d=20$): Graph-drift FM (control) | $11.9223 \pm 0.0909$ | Curly-style drift using only graph first moment |
| Pancreas ($d=20$): Anisotropic fixed-time FM (Eq. 25) | $11.4344 \pm 0.1067$ | Curly residual upgraded with identical 1st & 2nd moments |
| Pancreas ($d=20$): Second-moment FFM ($m=0$) | $11.4967 \pm 0.0878$ | Symmetric Riemannian special case without drift |
| Pancreas ($d=20$): FFM without 1-form term | $11.1183 \pm 0.0774$ | Keeps calibrated symmetric term, drops asymmetry |
| Pancreas ($d=20$): Full FFM (ours) | **$10.3960 \pm 0.1396$** | Full Randers geometry outperforms matched-information controls |

### Key Findings
- **Both directionality and anisotropy matter, and the Randers formulation itself adds value**: Removing directionality on Sheet increases midpoint $W_2$ from $0.1588$ to $0.6672$, while removing second-moment anisotropy raises it to $0.2541$. Crucially, on Pancreas ($d=20$), even giving a fixed-time Curly objective the exact same first and second moments ($11.4344$) trails Full FFM ($10.3960$), confirming that the parameterization-invariant Freidlin-Wentzell Randers geometry drives the gain.
- **Clear advantage in high-dimensional representations**: While Curly-FM leads on 2D projections of Pancreas and Erythroid, it degrades sharply in biologically richer $d=20$ and $d=50$ PCA spaces where FFM consistently achieves the lowest midpoint $W_2$ as well as the lowest time-averaged $\overline{W}_2$ across $[1/3, 2/3]$.
- **Modality utility is dimension-dependent, and runtime is practical**: On iTracer, velocity is best at $d=2$, lineage+velocity at $d=20$, and expression-only at $d=50$, showing that additional modalities help only when they improve kernel signal-to-noise. On a Tesla V100, deterministic FFM matches MFM's runtime (109 s at Pancreas $d=20$, roughly 57% of Curly-FM's 190 s).
- **Robust fate preservation under bifurcation imbalance**: Across ForkSheet fate-allocation sweeps from 50/50 down to 10/90, Curly-FM's lower-arm recall collapses to $0.0\%$ at 10/90, whereas FFM retains $77.8\%$ (deterministic) and $79.6\%$ (stochastic) recall.

## Highlights & Insights
- **Bridging discrete biological graphs and continuous generative flows**: Single-cell analysis has long been split between discrete Markov graph tools (like CellRank) and continuous flow models. Mapping local transition moments to a Freidlin-Wentzell Randers metric unifies heterogeneous modalities (RNA velocity, lineage tracing, expression) while subsuming MFM (symmetric limit) and Curly-FM (first-moment vector field limit) in one framework.
- **Parameterization-invariant action beats fixed-time residuals**: The matched-information ablation on Pancreas cleanly demonstrates that minimizing out transition duration via the geometric Freidlin-Wentzell action is structurally superior to fixed-time velocity matching for asynchronous cellular differentiation.
- **Transferable geometric recipe**: The pipeline of extracting local moments from a discrete Markov transition graph, forming a regularized Randers metric, and distilling neural geodesics with anisotropic Gaussian bridges generalizes naturally to molecular dynamics Markov State Models (MSMs), offline RL state-transition graphs, and other non-equilibrium stochastic systems.

## Limitations & Future Work
- **Bound by transition-kernel quality and snapshot non-identifiability**: As the authors acknowledge, FFM cannot resolve fundamental snapshot non-identifiability on its own; it inherits both the signal and artifacts of the supplied Markov kernel (e.g., extra modalities slightly hurting iTracer at $d=50$).
- **Gap between Gaussian bridges and exact diffusion theory**: Interpreting FFM geodesics as most-probable transition paths relies on diffusion-consistency and small-noise assumptions, whereas common cosine RNA-velocity kernels converge to a first-order transport limit rather than a second-order diffusion limit (making $C$ a finite-scale accessibility measure). Moreover, the anisotropic Gaussian conditional paths are tractable approximations rather than exact nonlinear diffusion bridges.
- **Hyperparameter sensitivity and modest stochastic gains**: Regularization parameters $\rho$ and $\lambda$ require dimension-specific validation tuning, and on Pancreas ($d=20$) anisotropic vs. isotropic inference noise yields nearly identical $W_2$, suggesting the stochastic branch's practical edge warrants further study. Promising future directions include modeling transition-graph uncertainty and developing conditional FFM parameterized by perturbations or experimental covariates.

## Related Work & Insights
- **vs Metric Flow Matching (MFM, Kapusniak et al., 2024)**: MFM learns neural geodesics under a data-dependent symmetric Riemannian metric (such as LAND) and therefore cannot capture directed transitions; FFM generalizes MFM to an asymmetric Randers geometry derived from Markov transition moments, recovering MFM when the first moment vanishes.
- **vs Curly Flow Matching (Curly-FM, Petrović et al., 2025)**: Curly-FM incorporates directionality from a single per-state velocity vector using a fixed-time Euclidean residual, which works well in 2D but lacks second-order manifold constraints; FFM uses local transition kernels to denoise velocity fields and capture anisotropic accessibility, yielding substantially better performance in high dimensions and imbalanced bifurcations.
- **vs Lineage-guided Finsler Geodesics (Zweig et al., 2026)**: Zweig et al. also apply Finsler geometry to trajectory inference, but derive asymmetry from a discrete categorical lineage-tree adjacency prior; FFM instead builds a smooth metric directly from cell-level transition probabilities without requiring predefined cell-type graphs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly connects discrete Markov transition moments to a Freidlin-Wentzell Randers geometry, unifying directionality and manifold anisotropy in flow matching.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic manifolds/bifurcations and three real single-cell datasets with matched-information ablations, time-grid robustness, and runtime benchmarks, though the practical benefit of anisotropic inference noise remains modest on some datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations paired with clear intuition, and notably transparent about theoretical assumptions, kernel-limit caveats, and empirical trade-offs.
- Value: ⭐⭐⭐⭐☆ Provides a versatile continuous generative interface for multimodal single-cell trajectory inference with clear transferability to other graph-based dynamical systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Interpolation-Based Conditioning of Flow Matching Models for Bioisosteric Ligand Design](../../ICLR2026/computational_biology/interpolation-based_conditioning_of_flow_matching_models_for_bioisosteric_ligand.md)
- [\[NeurIPS 2025\] Curly Flow Matching for Learning Non-gradient Field Dynamics](../../NeurIPS2025/computational_biology/curly_flow_matching_for_learning_non-gradient_field_dynamics.md)
- [\[ICLR 2027\] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)
- [\[ICML 2026\] LineageFlow: Flow Matching for High-Fidelity Family-Aware Protein Sequence Generation](../../ICML2026/computational_biology/lineageflow_flow_matching_for_high-fidelity_family-aware_protein_sequence_genera.md)
- [\[ICML 2025\] Improving Flow Matching by Aligning Flow Divergence](../../ICML2025/computational_biology/improving_flow_matching_by_aligning_flow_divergence.md)

</div>

<!-- RELATED:END -->
