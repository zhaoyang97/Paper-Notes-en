---
title: >-
  [Paper Note] Hessian Rank Constraint for Learning Structure of Nonlinear Latent Variable Models
description: >-
  [ICLR 2027][Causal Inference][Latent Causal Discovery] Proposes the cross-Hessian Rank Constraint (HRC) on observed log-densities to identify latent d-separating dimensions and recover nonlinear latent causal graphs via FOFC and PC, reaching 0.974 average F1 across five nonlinear mechanisms.
tags:
  - ICLR 2027
  - Causal Inference
  - Latent Causal Discovery
  - Hessian Rank Constraint
  - Nonlinear Measurement Models
date: 2026-12-19
content_hash: 3547fce40f777e13
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode/) for clean math rendering, diagrams, and cross-venue search.

# Hessian Rank Constraint for Learning Structure of Nonlinear Latent Variable Models

**Conference**: ICLR 2027  
**arXiv**: [2609.24241](https://arxiv.org/abs/2609.24241)  
**OpenReview**: [https://openreview.net/forum?id=CRO4nTqblR](https://openreview.net/forum?id=CRO4nTqblR)  
**Area**: Causal Inference  
**Keywords**: Latent Causal Discovery, Cross-Hessian Rank Constraint, Nonlinear Measurement Models, Rank Constraints, FOFC  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode/](https://en.papernotes.org/ICLR2027/causal_inference/hessian_rank_constraint_for_learning_structure_of_nonlinear_latent_variable_mode/)  

## TL;DR
This paper introduces the cross-Hessian Rank Constraint (HRC), which uses the rank of the observed marginal log-density cross-Hessian to identify the dimension of minimal latent d-separating sets under general nonlinear mixing, and plugs it into FOFC clustering and PC search to locate latent variables and recover their Markov equivalence class with 0.974 average F1 across five nonlinear mechanisms (vs. 0.442 for the strongest baseline).

## Background & Motivation
Discovering causal structure in the presence of causally related latent confounders remains one of the hardest open problems in causal discovery. Classical constraint-based algorithms such as FCI accommodate latent confounding among observed variables, yet they cannot determine how many latent variables exist or where they sit in the graph. A parallel line of research on latent-variable structure learning relies on cross-covariance rank constraints (such as Tetrad constraints and FOFC), higher-order moments, matrix decomposition, or mixture oracles to locate latents and recover latent graphs, but these approaches typically require linear measurement mappings or discrete latent variables that break down under realistic nonlinear data-generating processes.

Recent nonlinear extensions still lean on restrictive structural assumptions. Kong et al. (2023) address nonlinear latent hierarchical models by requiring latent variables to be deterministic functions of measured variables, an assumption violated whenever observations carry independent measurement noise. Prashant et al. (2025) leverage the Jacobian rank of conditional expectation mappings to infer separating set sizes, yet require an observed function matching the latent dimensionality that induces conditional independence, and focus primarily on specific hierarchical models. The core tension is that while cross-covariance rank cleanly reflects latent d-separation in linear Gaussian models, covariance only captures linear associations; under general nonlinear mixing with noisy measurements, the field still lacks a primitive rank-based criterion that avoids linearity or invertibility requirements.

This paper shifts focus from cross-covariance to the second-order mixed derivative of the observed marginal log-density—the cross-Hessian. In the linear Gaussian special case, cross-Hessian rank reduces exactly to cross-covariance rank (the classical Tetrad constraint). Under general nonlinear mixing, as long as the conditional log-density derivatives (conditional score functions) are affine in the latent variables—a condition naturally approximated under low noise or moderate nonlinearity—the cross-Hessian still factorizes into a low-rank product governed by the latent posterior covariance. **Core idea: formulate the cross-Hessian Rank Constraint (HRC) to identify the dimension of the minimal latent d-separator between two observed groups directly from the rank of their observed log-density cross-Hessian, paired with KDE estimation and bootstrap singular-value thresholding as a drop-in rank primitive for nonlinear FOFC clustering and PC-style latent causal discovery.**

## Method

### Overall Architecture
Starting purely from observational samples of measured variables, the framework first establishes a nonlinear rank primitive and then embeds it into a standard two-stage latent structure learning pipeline. At the foundation, the cross-Hessian Rank Constraint (HRC) relates latent d-separation dimension to the rank of the marginal log-density cross-Hessian, estimated via kernel density estimation (KDE), matrix-level bootstrap plus relative singular-value thresholding, and modal aggregation across interior evaluation points. In the downstream pure one-factor measurement application, HRC rank-one tests replace classical Tetrad tests inside FOFC to cluster pure indicators around each key latent, after which pure indicators act as observed surrogates for cross-partition HRC rank tests inside a PC search (HRC-PC) to recover the latent DAG up to Markov equivalence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed Data Samples X"] --> B["Cross-Hessian Rank Constraint & Theory<br/>Log-density cross-Hessian rank = min latent d-separator size"]
    B --> C["KDE Estimation & Bootstrap Rank Recovery<br/>Multi-point singular-value thresholding + modal aggregation"]
    C --> D["HRC-based FOFC Latent Location<br/>All-split rank-1 quartet tests → maximal pure clusters"]
    D --> E["Surrogate-based HRC-PC Structure Learning<br/>Paired conditioning surrogates → rank-driven PC search"]
    E --> F["Latent Locations + Latent Markov Equivalence Class"]
```

### Key Designs

**1. Cross-Hessian Rank Constraint & Theory: generalizing linear Tetrad rank constraints to nonlinear measurements**

In linear Gaussian models, a minimal latent d-separator of cardinality $d^*$ forces the cross-covariance matrix between two observed groups to have rank $d^*$, whereas nonlinear measurements $X_j = f_{X_j}(\mathrm{Pa}(X_j), \epsilon_{X_j})$ destroy this covariance signature. The authors instead examine the marginal log-density cross-Hessian $\mathbf{H}_{A,B} := \frac{\partial^2 \log p_{A,B}}{\partial A \partial B^\top}$ for disjoint observed sets $A$ and $B$. Because d-separation by latent set $Z$ gives $p_{A,B\mid Z} = p_{A\mid Z} p_{B\mid Z}$, differentiating through the latent marginalization yields a second-order Fisher identity: the cross-Hessian equals the posterior covariance of the two conditional score vectors given $(A, B)$. Introducing a mild affine-derivative assumption—requiring only that conditional scores $\nabla_a \log p_{A\mid Z}(a\mid z) = \mathbf{u}_A(a) + \mathbf{V}_A(a) z$ are affine in $z$, which permits genuinely nonlinear mechanisms such as $X = \exp(\Lambda Z + \epsilon)$ and iterated post-nonlinear diffeomorphic layers—produces the central low-rank factorization:

$$\mathbf{H}_{A,B} = \mathbf{V}_A(A)\,\operatorname{Cov}(Z\mid A,B)\,\mathbf{V}_B(B)^\top$$

For any separating latent set $\mathcal{Z}$ of size $d$, matrix-product rank immediately bounds $\operatorname{rank}(\mathbf{H}_{A,B}) \le d$ (Theorem 1). Under an explicit non-degeneracy condition on the minimal separator $\mathcal{Z}^*$—positive definite posterior covariance and full column-rank slope matrices so neither observed group has a zero-measurement direction—this bound tightens to exact equality $\operatorname{rank}(\mathbf{H}_{A,B}) = d^*$ (Theorem 2), and collapses to classical cross-covariance rank in linear Gaussian models (Corollary 2.1). When conditional scores are only approximately affine, Theorem 3 bounds the spectral-norm deviation $\|\mathbf{H}_{A,B}(y) - \mathbf{H}_{A,B}^{\mathrm{aff}}(y)\|_2$ in terms of the posterior support radius $\delta$ and local score curvature, showing that lower noise and milder local nonlinearity preserve the low-rank structure.

**2. KDE Estimation & Bootstrap Rank Recovery: estimating cross-Hessian rank reliably from finite samples**

Because the true marginal density is unknown, finite-sample estimation error perturbs zero singular values of the cross-Hessian into small positive numbers. The method applies kernel density estimation (KDE) to obtain a smooth density estimate $\widehat{p}_h(y)$—choosing bandwidth $h$ via leave-one-out likelihood cross-validation—and computes the cross-Hessian in closed form via the quotient rule:

$$\widehat{\mathbf{H}}_{A,B}(y) = \frac{\nabla^2_{y_A, y_B}\widehat{p}_h(y)}{\widehat{p}_h(y)} - \frac{\nabla_{y_A}\widehat{p}_h(y)\,\nabla_{y_B}\widehat{p}_h(y)^\top}{\widehat{p}_h(y)^2}$$

Since theoretical rank-recovery cutoffs depend on unknown density and smoothness constants, the authors calibrate the singular-value threshold with a matrix-level nonparametric bootstrap: each resample with replacement recomputes the KDE cross-Hessian and records its spectral-norm deviation from the full-sample estimate, taking an empirical quantile as $\tau_{\mathrm{boot}}$. To guard against retaining numerically negligible singular values when $\tau_{\mathrm{boot}}$ is small, a scale-adaptive floor $\tau_{\mathrm{rel}} = \rho \sigma_1(\widehat{\mathbf{H}}_{A,B}(y))$ is enforced, yielding the final cutoff $\tau = \max\{\tau_{\mathrm{boot}}, \tau_{\mathrm{rel}}\}$. Because HRC holds pointwise, the procedure filters out low-density candidates, evaluates rank at a finite set of interior points, and aggregates them via the modal rank (breaking ties toward the larger rank) to reduce sensitivity to any single evaluation location.

**3. HRC-based FOFC Latent Location: replacing linear quartet Tetrad tests with nonlinear rank-one tests**

Before learning edges among hidden variables, an end-to-end pipeline must determine which observed indicators share the same latent parent. Operating in the pure one-factor measurement setting—where every pure indicator has at most one latent parent, no observed parents, and uncorrelated measurement errors—the method retains the Find One Factor Clusters (FOFC) search scaffold and swaps its covariance-based Tetrad quartet test for an HRC rank-one test: a quartet of observed variables passes if all three of its pairwise partitions exhibit cross-Hessian rank one.

The algorithm scans all observed triples, keeping a triple as a candidate pure triple only if pairing it with every remaining observed variable yields a valid rank-one quartet. Retained triples are then expanded and merged into candidate clusters, and maximal non-overlapping clusters are greedily selected by size. Combined with Proposition 1 (uniqueness of a pure cluster's key latent up to perfect correlation), each recovered cluster cleanly identifies a distinct latent variable.

**4. Surrogate-based HRC-PC Structure Learning: testing latent conditional independence via cross-partition rank**

Once pure clusters are recovered, the latent variables themselves remain unobserved, preventing direct conditional independence tests. The method uses pure indicators as observed surrogates to reduce latent conditional independence to an observed cross-Hessian rank query: to test $L_i \perp\!\!\!\perp L_j \mid Q$ for a conditioning latent set $Q$ of size $q$, it constructs two disjoint observed groups $A$ and $B$ by placing one pure indicator of $L_i$ in $A$, one pure indicator of $L_j$ in $B$, and two distinct pure indicators for each latent in $Q$ split evenly across $A$ and $B$ (requiring at least two pure indicators per conditioning latent).

Theorem 4 proves that under Markov, faithfulness, and non-degeneracy conditions on a correctly recovered pure one-factor model, $L_i \perp\!\!\!\perp L_j \mid Q \iff \operatorname{rank}(\mathbf{H}_{A,B}) = q$, because d-separation of $L_i$ and $L_j$ by $Q$ makes $Q$ the exact minimal latent separator between $A$ and $B$. Plugging this surrogate rank test directly into a PC constraint-based search produces HRC-PC, which Theorem 5 proves asymptotically recovers the Markov equivalence class of the latent DAG conditional on accurate first-stage clustering and consistent empirical rank tests.

### Loss & Training
The framework is nonparametric and constraint-based, involving no neural network training or gradient optimization. Key operational settings per queried pair $(A, B)$ include selecting the KDE bandwidth $h$ once via leave-one-out likelihood cross-validation, discarding low-density candidate points below a lower quantile to form a fixed interior evaluation set $\mathcal{Y}_{\mathrm{eval}} = \{y_1, \dots, y_M\}$, calibrating the bootstrap quantile with a practical Bonferroni adjustment $q_{\mathrm{boot}} = 1 - \eta / M$ alongside a fixed relative tolerance $\rho \in (0, 1)$, and taking the modal rank across evaluation points.

## Key Experimental Results

### Main Results
Synthetic benchmarks evaluate latent Markov equivalence class recovery (F1↑ and SHD↓) across five nonlinear measurement functions (`sin`, `sinh`, `tanh`, `softplus`, and `Mixed`, where each observed variable independently selects one of the four) and latent dimensions $\{4, 6, 8, 10\}$, averaging over 10 random latent graphs and 10 random seeds per graph.

| Nonlinearity | HRC (F1↑ / SHD↓) | Prashant et al. (2025) | Kong et al. (2023) | Silva et al. (2006) | Kummerfeld & Ramsey (2016) |
|---|---|---|---|---|---|
| Mixed | **0.985 ± 0.052** / **0.093 ± 0.314** | 0.437 ± 0.326 / 2.290 ± 0.907 | 0.274 ± 0.269 / 2.953 ± 1.011 | 0.224 ± 0.284 / 3.363 ± 1.276 | 0.120 ± 0.244 / 3.060 ± 0.852 |
| Sin | **0.966 ± 0.088** / **0.193 ± 0.507** | 0.410 ± 0.318 / 2.387 ± 0.856 | 0.304 ± 0.248 / 2.827 ± 0.941 | 0.102 ± 0.196 / 3.593 ± 1.012 | 0.068 ± 0.196 / 3.150 ± 0.810 |
| Sinh | **0.996 ± 0.026** / **0.023 ± 0.151** | 0.448 ± 0.314 / 2.293 ± 0.866 | 0.237 ± 0.263 / 3.163 ± 0.980 | 0.112 ± 0.217 / 3.626 ± 1.028 | 0.110 ± 0.235 / 3.107 ± 0.934 |
| Softplus | **0.974 ± 0.083** / **0.167 ± 0.469** | 0.466 ± 0.321 / 2.217 ± 0.905 | 0.194 ± 0.265 / 3.293 ± 0.954 | 0.422 ± 0.337 / 2.826 ± 1.511 | 0.101 ± 0.231 / 3.153 ± 0.883 |
| Tanh | **0.950 ± 0.105** / **0.303 ± 0.632** | 0.449 ± 0.324 / 2.267 ± 0.912 | 0.307 ± 0.252 / 2.803 ± 0.956 | 0.206 ± 0.308 / 3.526 ± 1.488 | 0.107 ± 0.234 / 3.063 ± 0.899 |
| **Average** | **0.974 ± 0.071** / **0.156 ± 0.414** | 0.442 ± 0.320 / 2.291 ± 0.889 | 0.263 ± 0.259 / 3.008 ± 0.968 | 0.213 ± 0.297 / 3.387 ± 1.313 | 0.101 ± 0.228 / 3.107 ± 0.876 |

Scaling across increasing numbers of latent variables shows a similarly wide margin:

| Latent Dim | HRC (F1↑ / SHD↓) | Prashant et al. (2025) | Kong et al. (2023) | Silva et al. (2006) | Kummerfeld & Ramsey (2016) |
|---|---|---|---|---|---|
| 4 | **0.962 ± 0.099** / **0.203 ± 0.493** | 0.487 ± 0.259 / 2.844 ± 1.505 | 0.502 ± 0.238 / 2.404 ± 1.053 | 0.214 ± 0.297 / 3.387 ± 1.313 | 0.254 ± 0.362 / 3.500 ± 1.743 |
| 6 | **0.952 ± 0.085** / **0.469 ± 0.790** | 0.417 ± 0.176 / 5.333 ± 1.155 | 0.513 ± 0.159 / 4.716 ± 0.958 | 0.216 ± 0.220 / 5.546 ± 1.648 | 0.210 ± 0.091 / 5.328 ± 0.165 |
| 8 | **0.937 ± 0.100** / **0.972 ± 1.021** | 0.264 ± 0.161 / 8.688 ± 1.899 | 0.184 ± 0.130 / 8.732 ± 1.244 | 0.204 ± 0.186 / 8.807 ± 2.853 | 0.191 ± 0.061 / 8.452 ± 0.337 |
| 10 | **0.923 ± 0.110** / **1.214 ± 1.542** | 0.154 ± 0.105 / 12.538 ± 1.866 | 0.073 ± 0.098 / 11.084 ± 1.307 | 0.163 ± 0.138 / 11.276 ± 3.176 | 0.127 ± 0.048 / 11.036 ± 0.433 |

### Ablation Study
Appendix G.3 probes the two robustness factors highlighted by Theorem 3—measurement noise level and latent sampling range—on a 4-latent, 3-indicator-per-latent setting (L4M3, $n=3000$) where the affine-derivative assumption does not hold exactly.

| Config (Noise / Latent Range) | Cluster F1↑ | Structure F1↑ | Structure SHD↓ | Note |
|---|---|---|---|---|
| Noise 0.15, range $[-0.5, 0.5]$ | **0.9993 ± 0.0149** | **0.9643 ± 0.0991** | **0.1900 ± 0.4923** | Low noise and mild curvature closest to affine-derivative regime |
| Noise 0.25, range $[-0.5, 0.5]$ | 0.9910 ± 0.0556 | 0.9502 ± 0.1088 | 0.2820 ± 0.5789 | Slight noise increase; clustering and graph recovery stay strong |
| Noise 0.50, range $[-0.5, 0.5]$ | 0.9387 ± 0.1475 | 0.8469 ± 0.1764 | 0.9540 ± 1.0593 | Moderate noise begins degrading structure recovery |
| Noise 1.00, range $[-0.5, 0.5]$ | 0.7143 ± 0.2771 | 0.5430 ± 0.3031 | 2.0000 ± 1.1466 | High noise widens posterior support radius $\delta$, hurting rank tests |
| Noise 0.15, range $[-1, 1]$ | 0.9452 ± 0.1320 | 0.8268 ± 0.2060 | 0.8780 ± 0.9492 | Doubling latent range amplifies local score curvature |
| Noise 0.15, range $[-2.5, 2.5]$ | 0.4990 ± 0.2203 | 0.4348 ± 0.3102 | 2.3980 ± 1.1757 | Very wide range induces strong departures from affine scores |

### Key Findings
- **Decisive gains across nonlinear mechanisms**: HRC averages 0.974 F1 and 0.156 SHD across all five nonlinear settings, far ahead of the strongest nonlinear baseline Prashant et al. (2025) at 0.442 F1 (2.291 SHD) and linear covariance-rank methods at 0.101–0.213 F1.
- **Strong scaling with latent dimensionality**: Moving from 4 to 10 latents lowers HRC's F1 only slightly from 0.962 to 0.923, whereas every baseline collapses to 0.073–0.163 F1 with SHD exceeding 11.
- **Direct rank-test ablation and sample efficiency**: Holding the FOFC framework fixed and swapping only the rank criterion (Figure 4) yields substantially higher clustering F1 with HRC than with covariance rank; across sample sizes from 200 to 9000, HRC sustains high precision, recall, and F1 while baselines stagnate.
- **Real-world macroeconomic validation**: On 14 first-differenced monthly series from the August 2025 FRED-MD database, HRC recovers four economically coherent latent factors (interest rates, credit, exchange rates, and equity/volatility) and learns a sensible latent graph linking interest rates to credit and exchange rates, both of which connect to equity/volatility.
- **Sensitivity boundaries**: Empirical degradation under high measurement noise (1.00) or wide latent domains ($[-2.5, 2.5]$) aligns qualitatively with Theorem 3, confirming that posterior concentration and local curvature govern practical accuracy.

## Highlights & Insights
- **Clean unification of linear Tetrad and nonlinear rank constraints**: Expressing the marginal log-density cross-Hessian via the second-order Fisher identity as a posterior covariance of conditional scores recovers classical cross-covariance rank in linear Gaussian models while extending cleanly to nonlinear models under an affine-derivative condition.
- **Exact identifiability paired with explicit approximation bounds**: Beyond exact rank equality (Theorems 1–2) and concrete post-nonlinear multi-layer constructions (Appendix E.2), Theorem 3 explicitly bounds spectral-norm approximation error via posterior radius $\delta$ and local curvature, explaining why HRC remains effective on `sin`/`tanh` mechanisms that do not satisfy Assumption 2 exactly.
- **Modular primitive design**: Because HRC acts as a standalone rank oracle rather than a bespoke search heuristic, it slots directly into existing FOFC and PC-style workflows and can naturally extend toward more general nonlinear hierarchical rank-based discovery algorithms.

## Limitations & Future Work
- **Pure one-factor measurement restriction in the application**: While HRC itself is general, the end-to-end FOFC + HRC-PC pipeline assumes pure indicators with at most one latent parent, no observed-to-observed edges, and uncorrelated measurement errors; handling mixed indicators, correlated errors, or deeper hierarchies requires additional algorithmic machinery.
- **Curse of dimensionality in KDE cross-Hessian estimation**: Estimating second-order log-density derivatives via KDE suffers from a convergence rate of $\sqrt{\log(1/\eta)/(N h^{s+4})}$ where $s = |A| + |B| = 2 + 2q$, which scales poorly as conditioning sets grow; replacing KDE with neural score matching or implicit Hessian estimators is a natural next step.
- **High-noise / strong-curvature degradation and bootstrap theory gap**: Performance drops notably under large observation noise or wide latent domains where affine score approximations break down; moreover, the authors note that the finite-sample bootstrap calibration with data-dependent bandwidths and evaluation points lacks a formal rank-consistency proof, and HRC-PC consistency is conditioned on exact first-stage cluster recovery.

## Related Work & Insights
- **vs Silva et al. (2006) & Kummerfeld & Ramsey (2016) (FOFC)**: Classical linear latent discovery methods rely on cross-covariance rank (Tetrad constraints) to find pure clusters and orient latent graphs; this paper preserves their clustering and PC-style search skeletons while substituting cross-Hessian rank to handle nonlinear measurement processes.
- **vs Kong et al. (2023) & Prashant et al. (2025)**: Both target nonlinear latent causal discovery, but Kong et al. require latents to be deterministic functions of observations (disallowing independent measurement noise) and Prashant et al. rely on conditional-expectation Jacobian rank with specific dimensionality-matched conditional independence functions; HRC accommodates noisy nonlinear measurements and raises average F1 to 0.974 (vs. 0.263 and 0.442).
- **vs Ying et al. (2025)**: Concurrent work generalizes Tetrad constraints to nonlinear settings for testing conditional independence given a single latent variable; HRC characterizes minimal latent d-separators of arbitrary dimension and supports end-to-end latent location and latent graph discovery.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly generalizes linear Tetrad constraints to nonlinear measurement models via the second-order Fisher identity on marginal log-density cross-Hessians.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly covers five nonlinearities, latent dimensions up to 10, sample-size curves, noise/range sensitivity, and FRED-MD macroeconomic data, though higher-dimensional conditioning sets and non-KDE estimators remain untested.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally transparent about assumptions, approximation bounds, and theoretical caveats, with crisp proofs and clear illustrative examples.
- Value: ⭐⭐⭐⭐⭐ Provides a reusable, foundational rank primitive for nonlinear latent causal discovery with immediate utility for future hierarchical and representation-learning extensions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Latent Variable Causal Discovery under Selection Bias](../../ICML2025/causal_inference/latent_variable_causal_discovery_under_selection_bias.md)
- [\[ICLR 2026\] Distributional Equivalence in Linear Non-Gaussian Latent-Variable Cyclic Causal Models](../../ICLR2026/causal_inference/distributional_equivalence_in_linear_non-gaussian_latent-variable_cyclic_causal_.md)
- [\[ICLR 2026\] Causal Structure Learning in Hawkes Processes with Complex Latent Confounder Networks](../../ICLR2026/causal_inference/causal_structure_learning_in_hawkes_processes_with_complex_latent_confounder_net.md)
- [\[NeurIPS 2026\] Towards Identifiable Latent Additive Noise Models](../../NeurIPS2026/causal_inference/towards_identifiable_latent_additive_noise_models.md)
- [\[ICML 2026\] Causal-JEPA: Learning World Models through Object-Level Latent Masking](../../ICML2026/causal_inference/causal-jepa_learning_world_models_through_object-level_latent_masking.md)

</div>

<!-- RELATED:END -->
