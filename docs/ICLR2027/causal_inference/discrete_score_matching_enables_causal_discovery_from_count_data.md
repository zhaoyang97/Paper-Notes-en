---
title: >-
  [Paper Note] Discrete Score Matching Enables Causal Discovery from Count Data
description: >-
  [ICLR 2027][Causal Inference][Discrete Score Matching] Introduces conditional and off-diagonal curvature scores (CCS and OCS) to identify family-agnostic nonlinear semiparametric GLM DAGs and builds DISCO via score-entropy discrete diffusion and amortized marginal projection, scaling to 1,000-node count DAGs with 0.769 median F1 in 57.4 minutes.
tags:
  - ICLR 2027
  - Causal Inference
  - Discrete Score Matching
  - Count Data
  - Semiparametric GLM
date: 2026-12-19
content_hash: aad340fc8c5c4268
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/) for clean math rendering, diagrams, and cross-venue search.

# Discrete Score Matching Enables Causal Discovery from Count Data

**Conference**: ICLR 2027  
**arXiv**: [2609.39326](https://arxiv.org/abs/2609.39326)  
**OpenReview**: [https://openreview.net/forum?id=5zpTIz2Lly](https://openreview.net/forum?id=5zpTIz2Lly)  
**Area**: Causal Inference  
**Keywords**: Causal Discovery, Discrete Score Matching, Count Data, Semiparametric GLM, Discrete Diffusion  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/](https://en.papernotes.org/ICLR2027/causal_inference/discrete_score_matching_enables_causal_discovery_from_count_data/)  

## TL;DR
This paper introduces the conditional curvature score (CCS) and off-diagonal curvature score (OCS) to characterize and identify nonlinear semiparametric GLM DAGs without prespecifying conditional families, and implements DISCO via score-entropy discrete diffusion and amortized marginal score projection to achieve accurate count-DAG recovery across Poisson, negative binomial, binomial, and mixed-family settings while scaling to 1,000 nodes on a single GPU (median $F_1 = 0.769$ in 57.4 minutes).

## Background & Motivation
Many real-world causal discovery problems are inherently count-valued, including RNA-seq gene expression analysis, ecological species abundance surveys, and word-count topic modeling, and real datasets rarely adhere to a single discrete distribution family (for instance, sequencing studies mix negative binomial expression counts with binomial allele counts, while ecological surveys mix Poisson and overdispersed negative binomial counts). Although score-matching-based ordering methods such as SCORE, DiffAN, and DAS scale well on continuous data, extending them to count data hits two fundamental barriers: discrete probability mass functions lack continuous derivatives, and simply replacing derivatives with second-order finite differences of concrete scores does not preserve SCORE's constant-curvature sink criterion because even a sink's own conditional family introduces value-dependent curvature, termed own-factor curvature.

Existing identifiable count-DAG methods—such as overdispersion scoring (ODS), MRS, and conditionally parametric causal models—achieve identifiability only by prespecifying each node's conditional distribution family or quadratic variance function (QVF) structure. When the underlying system mixes heterogeneous or unknown count families, family misspecification degrades both topological ordering and parent recovery. Extending scalable score-matching causal discovery to counts without prespecified families, links, or variance structures therefore requires a new ordering criterion that remains blind to unknown own-factor curvature.

The authors' angle is to isolate what actually vanishes at a sink: while a sink's log-density curvature need not be constant across its support, conditioning on the node's own value $X_j$ eliminates its own-factor curvature completely, whereas any nonsink still exhibits residual curvature variation induced by nonlinear child mechanisms. **Core idea: generalize SCORE's constant-curvature criterion to the conditional curvature score (CCS) for sink identification and pair it with the off-diagonal curvature score (OCS) for parent recovery; derive a new identifiable class of family-agnostic nonlinear semiparametric GLM DAGs directly from zero CCS, and build DISCO using score-entropy discrete diffusion with amortized marginal concrete-score projection to recover large-scale count DAGs.**

## Method

### Overall Architecture
DISCO takes $n$ observations of $d$ count variables and outputs an estimated directed acyclic graph $\widehat{G}$ inside a cross-fitting workflow. It first maps each variable onto an empirical integer rank grid, trains a joint concrete-score network via score-entropy discrete diffusion, amortizes marginal concrete-score estimation across arbitrary remaining subsets using a single mask-conditioned projection network, recursively peels sinks by minimizing the CCS to recover a causal order, and finally selects parents directly from the OCS without fitting separate regressions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: n×d count observations"] --> B["Rank Transform Preprocessing<br/>Map counts to empirical rank grid with monotone invariance"]
    B --> C["Joint Concrete-Score Discrete Diffusion<br/>SEDD score-entropy estimation of neighbor probability ratios"]
    C --> D["Amortized Marginal Concrete-Score Projection<br/>Single mask-conditioned network for any subset R"]
    D --> E["CCS-Based Causal Ordering<br/>Group diagonal curvature by node rank and peel sinks"]
    E --> F["OCS-Based Parent Recovery<br/>Single shifted batch per target with cross-fold Z-score voting"]
    F --> G["Output: recovered count DAG Ĝ"]
```

### Key Designs

**1. Rank Transform Preprocessing: unifying support grids with monotone invariance**

Applying finite differences directly to raw count scales makes curvature sensitive to strictly increasing coordinate-wise transformations such as $\log(1+x)$ or $x^2+x$. On each training split, DISCO fits an empirical rank map $\widehat{T}_j$ that sends the distinct observed values of coordinate $j$ in ascending order to consecutive integers $\{0, \dots, K_j\}$, clipping out-of-range held-out values to the endpoints and assigning interior gaps strictly by order (mapping the first interior gap to rank 1 so the observed minimum stays distinct). Because this preprocessing depends solely on value ordering, Proposition 12 guarantees that DISCO with OCS-based parent selection returns the exact same graph under arbitrary strictly increasing transformations of each variable for a fixed random seed.

**2. Joint Concrete-Score Discrete Diffusion: extending score matching to discrete neighbor ratios**

Without continuous gradients on integer supports, DISCO works with the concrete score $s_{j,y}^R(x_R) := p_R(x_R^{j\to y}) / p_R(x_R)$ and fits a joint network $s_\theta(x; \sigma)$ on $R=V$. Forward corruption runs a reflecting birth–death continuous-time Markov chain on the common grid $\{0, \dots, K\}$ ($K = \max_j K_j$), restricting non-self transitions to immediate neighbors $y = x_j \pm 1$. Training minimizes SEDD's neighbor-restricted denoising score-entropy objective across a geometric noise schedule; the unique population minimizer is the exact noisy concrete score, which converges pointwise to the clean data concrete score as $\sigma \downarrow 0$.

**3. Amortized Marginal Concrete-Score Projection: avoiding per-step diffusion retraining**

Recursive sink removal requires concrete scores of the marginal distribution $P_R$ on each remaining set $R \subseteq V$, which cannot be obtained by simply slicing the joint concrete score. Proposition 10 establishes an exact conditional-expectation marginalization identity:

$$s_{j,y}^{R}(x_R) = \mathbb{E}\!\left[s_{j,y}^{V}(X_V) \mid X_R = x_R\right]$$

Leveraging this relation at every diffusion noise level, DISCO freezes the joint network to supply regression targets and trains one mask-conditioned projection network $\widehat{s}_{\theta,\phi}^R(x_R; \sigma)$ that takes zero-masked coordinates and the subset mask $R$ as input. By sampling remaining subsets of varying sizes (and the full set $V$ with probability 0.2) and learning a log-correction over a fixed baseline, DISCO replaces $O(d)$ separate diffusion trainings with a single amortized projection pass.

**4. CCS-Based Causal Ordering: removing own-factor curvature to identify semiparametric GLM sinks**

To accommodate nonconstant own-factor curvature at sinks, the paper unifies continuous derivatives and discrete forward differences under a single coordinate operator $\mathcal{D}_j$ and defines the conditional curvature score (CCS) of the diagonal log-density curvature $H_{j,R} = \mathcal{D}_j^2 \log p_R$:

$$S_j(R) = \mathbb{E}\!\left[\operatorname{Var}\!\left\{H_{j,R}(X_R) \mid X_j\right\}\right]$$

In the bivariate case, Theorem 5 proves that $S_Y = 0$ if and only if $p(y \mid x)$ takes the semiparametric GLM form $b_Y(y)\exp\{y\eta(x) - A_Y(\eta(x))\}$ with unspecified base function $b_Y$ and family, while Theorem 6 shows that $X \to Y$ is identifiable within this class if and only if the canonical-parameter function $\eta(x)$ is nonlinear. In multivariate nonlinear semiparametric GLM DAGs (Theorem 8), every ancestral remaining set $R$ decomposes curvature into an own-factor term $\kappa_j(X_j)$ and child-induced residual curvature $\psi_{j,R}(X_R)$; conditioning on $X_j$ renders $\kappa_j(X_j)$ deterministic, so $j$ is a sink of $G_R$ if and only if $S_j(R) = 0$. Empirically, DISCO averages diagonal finite-difference curvatures over near-zero noise levels $\mathcal{G}_\sigma$, computes sample-size-weighted within-rank-group variances $\widehat{S}_j(R)$ on held-out folds, and iteratively peels the minimizer as the next sink.

**5. OCS-Based Parent Recovery: reusing score networks for $O(d^2)$ scalable pruning**

Given an estimated order $\widehat{\pi}$, each target node $i$ is a sink of the ancestral marginal on $\widehat{R}_i = \{i\} \cup \mathrm{Pred}_{\widehat{\pi}}(i)$. Under $P_{\widehat{R}_i}$, the off-diagonal curvature $H_{ij,\widehat{R}_i} = \mathcal{D}_i\mathcal{D}_j \log p_{\widehat{R}_i}$ equals $\mathcal{D}_j \eta_i$ if $j \in \mathrm{Pa}_G(i)$ and vanishes otherwise, so $\mathrm{OCS}_{j\to i} = \mathbb{E}[|H_{ij,\widehat{R}_i}(X_{\widehat{R}_i})|] > 0$ exactly characterizes true parents whenever parent effects are nonconstant (even without nonlinearity). Exploiting commuting differences $H_{ij,\widehat{R}_i} = H_{ji,\widehat{R}_i}$, DISCO evaluates all predecessors of node $i$ simultaneously using just one unshifted and one $i$-shifted forward pass of the projection network, avoiding separate regression or conditional-independence tests. Within each fold, candidate OCS values for target $i$ are robustly standardized via median and IQR into $Z_{j\to i}^{(b)}$, and an edge is selected if its frequency of exceeding $\tau_Z$ across folds is at least $\pi_{\min}$ (default $\tau_Z = 2, \pi_{\min} = 1$), yielding $O(nd + d^2)$ overall complexity.

### Loss & Training
Both the joint concrete-score network and the marginal projection network use a 4-hidden-layer MLP of width 512 with SiLU activations (no hidden normalization or dropout), fed standardized features $[x/K^\vee, \log(1+x)/\log(1+K^\vee)]$ concatenated with $\log \sigma$. The joint network minimizes SEDD's denoising score-entropy loss $\mathcal{L}_{\mathrm{DSE}}(\theta)$ weighted by $\dot{\sigma}(t)$ over $\sigma \in [10^{-3}, 3]$ for up to 800 epochs (Adam, batch size 512, cosine LR from $10^{-3}$ to $10^{-5}$, 10% internal holdout early stopping). The projection network minimizes score-entropy regression against frozen joint-network outputs without $\dot{\sigma}(t)$ weighting plus a unit-weighted full-set ($R=V$) loss for 800 epochs (cosine LR from $1.5\times 10^{-3}$ to $3\times 10^{-5}$). Cross-fitting uses $B=3$ folds, evaluating curvatures over five geometrically spaced near-zero noise levels in $[10^{-3}, 5\times 10^{-3}]$ with minimum group size $n_{\min}=2$.

## Key Experimental Results

### Main Results
On the Poisson DAG scalability benchmark ($n=5000$, ER3 graphs, 240-minute wall-clock timeout, medians reported), DISCO achieves the highest $F_1$ and ordering agreement $A_{\mathrm{top}}$ at every graph size and is the only method that finishes at $d=1000$:

| Method | $d=100$ $F_1$ / Time (min) | $d=200$ $F_1$ / Time (min) | $d=500$ $F_1$ / Time (min) | $d=1000$ $F_1$ / Time (min) |
|--------|----------------------------|----------------------------|----------------------------|-----------------------------|
| **DISCO** | **0.915** / 2.7 | **0.835** / 3.5 | **0.769** / 10.8 | **0.769** / 57.4 |
| ODS (Oracle) | 0.725 / 12.5 | 0.713 / 37.0 | 0.729 / 204.7 | Timeout |
| MRS | 0.786 / 3.5 | 0.763 / 10.8 | 0.742 / 96.3 | Timeout |
| NOTEARS-MLP | 0.467 / 174.1 | Timeout | Timeout | Timeout |
| DiffAN | Timeout | Timeout | Timeout | Timeout |

Across $d=100, 200, 500, 1000$, DISCO maintains median ordering accuracy $A_{\mathrm{top}}$ of 0.937, 0.902, 0.914, and 0.908, substantially outperforming ODS (Oracle) (0.819 / 0.816 / 0.811) and MRS (0.797 / 0.779 / 0.790).

On real MLB Lahman batting counts (2019–2025, $d=17, n=1400$, four-level quantile representation q4) evaluated against seven domain-informed containment/accounting relations $\mathcal{R}_7$, family-agnostic DISCO reaches mean $A_{\mathrm{top}} = \mathbf{0.905}$ (0.843 on the expanded 17-relation set $\mathcal{R}_{17}$), whereas fixed-family ODS varies from 0.333 to 0.429 across Poi / NB / Bin specifications. Beyond standard count families, DISCO also recovers mean-parametrized COM–Poisson DAGs ($d=50, n=5000$) without knowing the shape $\nu \in \{0.5, 1, 2\}$, attaining mean $A_{\mathrm{top}}$ of 0.934, 0.928, and 0.920 ($F_1$ of 0.853, 0.877, and 0.873).

### Ablation Study
At $d=50, n=5000$ using identical fitted networks, comparing CCS against the constant-curvature criterion (Constant) and comparing three parent selectors (OCS, CAM, PCM-GAM) given the same estimated DISCO order:

| Config / Comparison | Poi | NB | Bin | Note |
|---------------------|-----|----|-----|------|
| Sink selection accuracy — Constant (%) | 68.3 | 73.3 | 80.0 | Constant curvature degraded by own-factor curvature |
| Sink selection accuracy — **CCS (%)** | **81.7** (+13.3) | **93.3** (+20.0) | **83.3** (+3.3) | Conditioning yields strong sink-selection gains |
| End-to-end DAG $F_1$ — Constant | 0.883 ± 0.037 | 0.763 ± 0.070 | **0.884 ± 0.027** | Constant slightly ahead on Binomial |
| End-to-end DAG $F_1$ — **CCS** | **0.892 ± 0.034** | **0.792 ± 0.066** | 0.877 ± 0.031 | Improves $F_1$ and SHD on Poi and NB |
| Parent recovery $F_1$ (est. order) — **OCS** | **0.858** | 0.751 | 0.828 | Zero extra regressions; best on Poi and fastest |
| Parent recovery $F_1$ (est. order) — CAM | 0.850 | **0.823** | **0.898** | Higher $F_1$ on NB and Bin at higher compute cost |
| Parent recovery $F_1$ (est. order) — PCM-GAM | 0.712 | 0.703 | 0.738 | Weaker conditional-mean independence testing |

In the monotone transformation test on Poisson DAGs ($d=50, n=5000$), DISCO preserves exact invariance with median $F_1 = \mathbf{0.894}$ ($A_{\mathrm{top}} = 0.922$) across raw counts, $\log(1+x)$, Anscombe, and $x^2+x$, whereas removing the rank transform (DISCO-NoRank) drops $F_1$ from 0.899 to 0.301 under $x^2+x$. In the projection ablation, amortized projection runs roughly 5.5× faster than stagewise direct/recursive retraining (~93s vs ~512–545s) while achieving equal or higher $A_{\mathrm{top}}$ and $F_1$ across all three families.

### Key Findings
- **Own-factor curvature explains why constant curvature breaks on counts**: For NB with $r=1$ (geometric distribution, where own-factor curvature vanishes), ODS (Oracle) remains strongest and estimating the more general conditional variance carries a modest finite-sample cost; for NB with $r=6$ and mixed families (NB $\to$ Bin $\to$ Poi), DiffAN fails to improve consistently with larger $n$, whereas DISCO achieves the highest median $F_1$ at larger sample sizes.
- **OCS trades a bit of parent-selection accuracy for dramatic scalability**: Under the true causal order, CAM reaches near-perfect $F_1$ (0.959–0.993), but under the estimated order the gap shrinks and OCS beats CAM on Poisson while keeping total complexity at $O(nd + d^2)$. Sensitivity analysis further shows that relaxing the default OCS rule ($\tau_Z=2, \pi_{\min}=1$) to $\tau_Z=1$ or $\pi_{\min}=2/3$ raises $F_1$ across all three families (e.g., NB from 0.797 to 0.870).
- **CCS also improves continuous non-Gaussian ordering**: Adapting CCS and marginal projection to DiffAN (DISCO-Cont) improves ordering accuracy on continuous Gamma DAGs ($d=30, n=5000$) over DiffAN on both ER1 ($A_{\mathrm{top}}$ 0.640 vs 0.540) and ER3 (0.718 vs 0.657), empirically confirming that the identifiable semiparametric GLM class strictly contains nonlinear Gaussian ANMs.

## Highlights & Insights
- **Tight theory derived directly from the criterion**: Rather than postulating a bespoke count SEM and designing heuristics around it, the authors generalize SCORE's $\operatorname{Var}[H_j]=0$ to $\mathbb{E}[\operatorname{Var}(H_j \mid X_j)] = 0$ and prove that zero CCS characterizes the exact semiparametric GLM conditional form, unifying continuous and count identifiability in one framework.
- **Amortized marginal concrete-score projection via conditional expectation**: Using $s_{j,y}^R(x_R) = \mathbb{E}[s_{j,y}^V(X_V) \mid X_R = x_R]$ to train a single mask-conditioned projection network eliminates $O(d)$ retraining passes while empirically outperforming stagewise fine-tuning in both accuracy and runtime.
- **Commuting-difference batching for off-diagonal curvature**: Exploiting $H_{ij,\widehat{R}_i} = H_{ji,\widehat{R}_i}$ allows DISCO to score all predecessors of node $i$ from a single $i$-shifted forward pass, cutting parent-selection network evaluations from $O(d^2)$ to $O(d)$ batches—a trick transferable to other discrete-score structure learning methods.

## Limitations & Future Work
- **End-to-end statistical consistency remains open**: Plug-in consistency (Theorem 11) assumes curvature-estimation error control (Assumption 15) and deterministic raw-OCS thresholding; establishing end-to-end convergence rates from finite-noise discrete diffusion, amortized projection, and robust cross-fold Z-score voting is left for future work.
- **Structural assumptions and support requirements**: Semiparametric GLM DAGs require parent-independent base functions $b_j$ and supports (excluding parent-dependent overdispersion parameters or feasibility constraints such as hits $\le$ at-bats in baseball), and require at least three distinct count levels per variable (excluding binary nodes).
- **Finite-sample sparsity on high-cardinality raw counts**: On uncompressed Lahman counts under admissible finite differences, DISCO's $A_{\mathrm{top}}$ collapses to 0.000 because individual rank levels have too few samples for reliable within-group variance estimation, necessitating quantile binning (q4/q6/q8); smoothing or kernel-weighted conditional variance estimation could mitigate this limitation.

## Related Work & Insights
- **vs SCORE / DiffAN / DAS (Rolland et al., 2022; Sanchez et al., 2023; Montagna et al., 2023a)**: These methods rely on constant diagonal curvature and off-diagonal Hessians for continuous nonlinear Gaussian ANMs; DISCO extends both ordering and parent recovery to family-agnostic count and non-Gaussian continuous semiparametric GLM DAGs, strictly containing nonlinear Gaussian ANMs.
- **vs ODS / MRS (Park & Raskutti, 2018; Park & Park, 2019a)**: Prior count-DAG learners obtain identifiability from prespecified Poisson, QVF, or generalized hypergeometric families; DISCO requires no family or link labels, handles mixed and non-standard families (such as COM–Poisson), and scales to $d=1000$ on a single GPU.
- **vs Generalized Score Matching for Discrete Discovery (Vo et al., 2026)**: Vo et al. use marginalization-based generalized scores under a cross-node non-decreasing conditional-randomness assumption; DISCO estimates concrete scores via SEDD discrete diffusion and proves full DAG identifiability under canonical-parameter nonlinearity without cross-node randomness ordering assumptions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Generalizing constant curvature to conditional curvature cleanly derives a new family-agnostic semiparametric GLM DAG class and pairs it effectively with discrete diffusion.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers single/mixed count families, COM–Poisson, continuous Gamma, monotone invariance, 1,000-node scalability, projection/parent ablations, and candid real-data diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Unified notation across continuous and count domains with clear intuition, rigorous proofs, and transparent discussion of boundary and preprocessing caveats.
- Value: ⭐⭐⭐⭐⭐ Closes a major gap in score-matching causal discovery for count data and offers a practical, scalable, family-agnostic algorithm for biological and ecological count applications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CausaLab: A Scalable Environment for Interactive Causal Discovery Toward AI Scientists](causalab_a_scalable_environment_for_interactive_causal_discovery_toward_ai_scien.md)
- [\[ICLR 2027\] CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery](caution_knowing_when_to_trust_llms_for_ensemble_causal_discovery.md)
- [\[NeurIPS 2025\] Differentiable Structure Learning and Causal Discovery for General Binary Data](../../NeurIPS2025/causal_inference/differentiable_structure_learning_and_causal_discovery_for_general_binary_data.md)
- [\[ICLR 2026\] Independence Test for Linear Non-Gaussian Data and Applications in Causal Discovery](../../ICLR2026/causal_inference/independence_test_for_linear_non-gaussian_data_and_applications_in_causal_discov.md)
- [\[ICLR 2026\] Influence without Confounding: Causal Discovery from Temporal Data with Long-term Carry-over Effects](../../ICLR2026/causal_inference/influence_without_confounding_causal_discovery_from_temporal_data_with_long-term.md)

</div>

<!-- RELATED:END -->
