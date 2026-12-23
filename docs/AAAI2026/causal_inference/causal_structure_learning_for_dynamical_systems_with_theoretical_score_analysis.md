---
title: >-
  [Paper Note] CaDyT: Causal Structure Learning for Dynamical Systems with Theoretical Score Analysis
description: >-
  [AAAI 2026 Oral][Causal Inference][Causal Discovery] This paper proposes CaDyT, which combines Gaussian process-based continuous-time dynamics modeling (via Adams-Bashforth integrators for exact inference) with the Minimum Description Length (MDL) principle for structure search. The method simultaneously addresses irregular sampling and causal structure identification, substantially outperforming all baselines on double-mass spring, diamond graph…
tags:
  - "AAAI 2026 Oral"
  - "Causal Inference"
  - "Causal Discovery"
  - "Gaussian Processes"
  - "MDL Principle"
  - "Dynamical Systems"
  - "Irregular Sampling"
date: 2026-05-08
content_hash: cbfec7260f999c9a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/) for clean math rendering, diagrams, and cross-venue search.

# CaDyT: Causal Structure Learning for Dynamical Systems with Theoretical Score Analysis

**Conference**: AAAI 2026 Oral  
**arXiv**: [2512.14361](https://arxiv.org/abs/2512.14361)  
**Code**: Provided in appendix  
**Area**: Causal Inference / Dynamical Systems
**Keywords**: Causal Discovery, Gaussian Processes, MDL Principle, Dynamical Systems, Irregular Sampling  
**Web**: [https://en.papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/](https://en.papernotes.org/AAAI2026/causal_inference/causal_structure_learning_for_dynamical_systems_with_theoretical_score_analysis/)  

## TL;DR
This paper proposes CaDyT, which combines Gaussian process-based continuous-time dynamics modeling (via Adams-Bashforth integrators for exact inference) with the Minimum Description Length (MDL) principle for structure search. The method simultaneously addresses irregular sampling and causal structure identification, substantially outperforming all baselines on double-mass spring, diamond graph, and Rössler oscillator benchmarks (AUPRC 0.79 vs. runner-up 0.39).

## Background & Motivation

### State of the Field

**Background**: Real-world dynamical systems evolve in continuous time, and causal discovery requires inferring dependencies among variables from observed time series. Existing methods either assume discrete time (DBN-based methods suffer from discretization errors) or cannot handle irregular sampling.

**Limitations of Prior Work**: (1) DyNoTears and VARLiNGAM assume uniform sampling intervals; (2) PC-MCI+ handles irregular data but cannot distinguish causal direction; (3) there are no theoretical scoring guarantees for structural search.

**Key Challenge**: Continuous-time modeling and causal structure identification have previously been studied independently and have not been unified.

**Goal**: Address irregular sampling and causal structure learning simultaneously within a unified framework.

**Key Insight**: GP exact inference + Adams-Bashforth multi-step integrators (for continuous-time modeling) + MDL scoring (theoretical guarantee for structure search).

**Core Idea**: Use GP+AB integrators for continuous-time modeling, and MDL scores for causal structure search, which can be theoretically shown to be a BIC-type regularized log-likelihood.

## Method

### Overall Architecture
For each variable $X_i$, the ODE component $\dot{X}_i = F_i(Pa_i)$ is modeled via GP. A greedy search over the causal graph is performed using the MDL score: forward edge addition followed by backward pruning. The three-stage search consists of: (1) edge scoring; (2) forward addition (no-hypercompression test); (3) backward pruning of redundant edges.

### Key Designs

1. **GP + Adams-Bashforth Integrators**: Order $s \in \{1,2,3\}$, with a custom kernel $K(\bar{X}^{(n)}, \bar{X}^{(m)}) = \mathbf{b}_n^\top k(\bar{X}^{[n:n+s]}, \bar{X}^{[m:m+s]}) \mathbf{b}_m$, enabling exact continuous-time inference. Higher-order integrators are more robust for cyclic systems.

2. **MDL Scoring Function**: Total description length $L(\mathcal{T}, M) = L(M) + \sum_i L(\nu_i)$, where model complexity is encoded via SVD of the kernel matrix and noise is encoded via maximum likelihood variance. **Theorem 2** proves this score is a valid regularized log-likelihood, asymptotically analogous to BIC.

3. **Three-Stage Greedy Search**: The forward stage computes gain $\Gamma_{ij}$ (reduction in description length from adding an edge); the backward stage removes redundant edges. Complexity is $O(N^3 D^3 \log D)$.

### Loss & Training
No training is required — GP hyperparameters are optimized via marginal likelihood, and structure search is performed via MDL greedy algorithm.

## Key Experimental Results

### Main Results

| Method | Double-Mass Spring AUPRC↑ | Bilinear AUPRC↑ | Rössler AUPRC↑ |
|--------|--------------------------|-----------------|----------------|
| DyNoTears | 0.22 | 0.59 | 0.34 |
| PC-MCI+ | 0.24 | 0.30 | 0.22 |
| VARLiNGAM | 0.39 | 0.44 | 0.30 |
| **CaDyT** | **0.79** | **0.79** | **0.55** |

### Ablation Study
- **Independent data sanity check**: CaDyT (AB3) discovers 0 spurious edges across 10 independent ODE graphs; VARLiNGAM, PC-MCI+, and DyNoTears exhibit 30%, 60%, and 100% false positive rates, respectively.
- **Integration order**: AB3 significantly outperforms AB1 on cyclic graphs; AB2/AB3 are more robust to irregular sampling.
- Polynomial kernels outperform RBF in certain scenarios (diamond graph AUPRC 0.925 vs. 0.866).

### Key Findings
- CaDyT substantially outperforms all baselines across all benchmarks (AUPRC gap of 0.21–0.55).
- Zero false positives on independent data, compared to 30–100% FPR for baselines.
- Irregular sampling only marginally affects performance; CaDyT maintains its largest advantage.
- The MDL score is theoretically proven to be a valid BIC-type upper bound.

## Highlights & Insights
- **The GP+MDL combination provides both theoretical guarantees and practical effectiveness** — the BIC-type upper bound of MDL ensures consistency of model selection.
- **The zero false positive result** in the sanity check is highly compelling — the high FPR of baseline methods exposes their fundamental limitations.

## Limitations & Future Work
- The $O(N^3)$ GP inference complexity limits applicability to large-scale data.
- Validation is restricted to physical dynamical systems; applicability to biological or social systems remains untested.
- Kernel type selection (RBF vs. polynomial) is required; automatic kernel selection could improve the method.

## Related Work & Insights
- **vs. DyNoTears**: A continuous optimization method that cannot handle irregular sampling and exhibits high false positive rates.
- **vs. PCMCI+**: Based on conditional independence testing, unable to identify causal direction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The unified framework of GP+AB integrators+MDL offers strong theoretical contributions.
- Experimental Thoroughness: ⭐⭐⭐⭐ Multiple physical systems + sanity checks + integration order ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical derivations with complete theorem proofs.
- Value: ⭐⭐⭐⭐ Significant advancement for continuous-time causal discovery.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Frequency-Domain Better than Time-Domain for Causal Structure Recovery in Dynamical Systems on Networks](../../ICLR2026/causal_inference/frequency-domain_better_than_time-domain_for_causal_structure_recovery_in_dynami.md)
- [\[ICLR 2026\] Causal Score Conditioning for Multi-Resolution Latent Systems](../../ICLR2026/causal_inference/causal_score_conditioning_for_multi-resolution_latent_systems.md)
- [\[ICLR 2026\] Score-based Greedy Search for Structure Identification of Partially Observed Causal Models](../../ICLR2026/causal_inference/score-based_greedy_search_for_structure_identification_of_partially_observed_cau.md)
- [\[AAAI 2026\] Sparse Additive Model Pruning for Order-Based Causal Structure Learning](sparse_additive_model_pruning_for_order-based_causal_structure_learning.md)
- [\[ICLR 2026\] Conditional Independent Component Analysis for Estimating Causal Structure with Latent Variables](../../ICLR2026/causal_inference/conditional_independent_component_analysis_for_estimating_causal_structure_with_.md)

</div>

<!-- RELATED:END -->
