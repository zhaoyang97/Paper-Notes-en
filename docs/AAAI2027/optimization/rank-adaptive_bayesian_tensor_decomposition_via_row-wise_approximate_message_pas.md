---
title: >-
  [Paper Note] Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing
description: >-
  [AAAI 2027][Optimization & Theory][Tensor Completion] CP-RAMP uses row-wise message passing and empirical Bayes to learn noise and rank, improving reconstruction error and runtime over FBCP in a fourth-order synthetic benchmark.
tags:
  - AAAI 2027
  - Optimization & Theory
  - Tensor Completion
  - Approximate Message Passing
  - Rank Adaptation
content_hash: a23768dca9a0f655
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/optimization/rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/optimization/rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas/) for clean math rendering, diagrams, and cross-venue search.

# Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.07427](https://arxiv.org/abs/2612.07427)  
**Code**: [https://github.com/BingyangCheng/CP-RAMP](https://github.com/BingyangCheng/CP-RAMP)  
**Area**: Optimization  
**Keywords**: tensor completion, approximate message passing, automatic relevance determination, rank adaptation, state evolution  
**Web**: [https://en.papernotes.org/AAAI2027/optimization/rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas/](https://en.papernotes.org/AAAI2027/optimization/rank-adaptive_bayesian_tensor_decomposition_via_row-wise_approximate_message_pas/)  

## TL;DR

CP-RAMP recovers a low-rank tensor from partial noisy observations by estimating its factors with row-wise approximate message passing, learning noise by empirical Bayes, and pruning redundant components; it achieves lower error and runtime than FBCP with the same Gaussian ARD prior family in a fourth-order synthetic completion benchmark.

## Background & Motivation

Canonical polyadic decomposition (CPD) writes a tensor as a sum of rank-one outer products. In completion, each observation constrains a sum of products involving one row from each mode. Information about one row is therefore scattered across many observations, while factors in different modes depend on one another. Exact Bayesian inference must integrate over those coupled factors. Mean-field variational inference lowers that cost by factorizing the posterior, but still repeatedly updates the factors. Matrix-unfolding methods sidestep some of the coupling, at the cost of no longer collecting evidence for each row directly under the original CP model.

Bringing approximate message passing (AMP) to completion is not as simple as filling holes with zeros and reusing a dense update. Different factor rows participate in different sets of observations, and reusing the same observation around a loop creates self-feedback. The true rank and noise variance are also unavailable to the algorithm: starting with too much rank leaves redundant components, while attributing all unexplained signal to noise weakens future updates.

**Core idea: perform row-wise inference with feedback correction in the masked CP neighborhood, then use the estimated means and uncertainties to update the noise level, shrink components, and prune the rank.**

## Method

### Overall Architecture

The inputs are noisy observed entries and a binary mask. The algorithm starts from an oversized rank without requiring the true rank or noise variance. Each iteration freezes the hyperparameters and applies Masked Neighborhood Aggregation, Onsager Correction, and Gaussian Row Denoising while sweeping across modes; it then applies Empirical Bayes and Pruning, reconstructs the tensor, and checks its relative change. The outputs are factor estimates, the completed tensor, effective rank, and noise variance. Row covariances also support predictive uncertainty estimates for missing entries. The loop performs inference and parameter learning on the current observations, without a separate supervised training stage. Fixed-parameter state evolution is an analysis tool outside this data flow.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy observations and mask"] --> B["Masked Neighborhood<br/>Aggregation"]
    B --> C["Onsager Correction"]
    C --> D["Gaussian Row Denoising"]
    D -->|Next mode| B
    D -->|All modes visited| E["Empirical Bayes<br/>and Pruning"]
    E -->|Next iteration| B
    E -->|Stop criterion or limit reached| F["Factors, completed tensor,<br/>effective rank, and noise variance"]
```

### Key Designs

**1. Masked Neighborhood Aggregation: collect evidence for each row directly in the CP model**

An entry is the sum over components of the products of coefficients from its corresponding mode rows. Fixing the latest means in the other modes makes each observed entry involving the target row a linear observation of that row. Its design vector is the element-wise product of the other rows. The local data field sums the observation-weighted design vectors, and the data precision sums their outer products, both divided by the current noise variance. The mask excludes missing entries before aggregation, so a genuine zero-valued observation is not the same as a missing entry.

CP-RAMP aggregates only observations incident to the target factor row and uses the latest available factor rows from the other modes to form the local field and data precision. In the cyclic sweep, already visited modes contribute their new estimates, while later modes contribute their estimates from the previous sweep. Mode sizes may differ; the method need not unfold the tensor into independent matrix problems. (Eqs. (3), (8)–(9); Algorithm 1.)

**2. Onsager Correction: subtract information that returns through observation loops**

The previous target estimate has already contributed to updates of neighboring rows. When those rows feed back through the same observations, they do not supply independent new evidence. The correction subtracts the pre-update target row multiplied by a reaction matrix from the local data field. For each observed neighbor and each source row in another mode, the reaction reweights that row's covariance on both sides by the element-wise product of the remaining modes' row estimates and sums the resulting contributions. It multiplies the pre-update target row because each other mode has been updated once since the target mode was last visited, using that version of the row.

The practical update uses a symmetric approximation based on the currently available moments, not the synchronous mixed-time reaction derived in the appendix. The two time conventions are not interchangeable along an iterative trajectory. By default, only covariance diagonals contribute to the reaction; the data precision, row denoiser, and posterior still use full matrices. This reduces each source mode's reaction contribution to a vector operation of length equal to the rank, without discarding within-row coupling in the denoiser. (Eqs. (8), (12); Appendices B.1 and E.1.)

**3. Gaussian Row Denoising: combine data precision with the shared prior**

Let $b$ be the corrected row vector, $S$ the local data precision, and $\Lambda=\operatorname{diag}(\lambda)$ the automatic relevance determination (ARD) prior precision shared across modes. Under the zero-mean Gaussian prior, the row posterior covariance and mean are

$$
\Sigma=(S+\Lambda)^{-1},\qquad \hat a=b\Sigma.
$$

The same component has the same prior precision in every mode. A high precision requires stronger evidence for a substantial estimate to survive shrinkage. The posterior covariance is not just a by-product: it describes local uncertainty and feeds both the Onsager correction for other rows and the next hyperparameter update. (Eqs. (7), (13)–(14).)

**4. Empirical Bayes and Pruning: convert soft shrinkage into a change in effective rank**

A full mode sweep is an approximate expectation step (E-step) with frozen parameters. Only afterward does the maximization step (M-step) update the hyperparameters. For each component, the update divides the total number of rows across all modes by the sum of that component's posterior second moments, each the squared mean plus variance. Low-energy components therefore face stronger shrinkage in the next sweep. The noise variance is the mean posterior expected squared residual over observations: the mean of the squared residual at the reconstructed mean plus its approximate posterior reconstruction variance. The second moment of the reconstruction comes from contracting row second moments across modes, so the current completion is not treated as exact.

Pruning then uses the sum of squared norms of a component's mean factor columns across modes. Components below a prescribed fraction of the largest current column energy are removed from every factor matrix and the covariance blocks. Subsequent inference operates at the reduced rank. The ARD update includes posterior variance, whereas the pruning test compares mean energy: one changes shrinkage continuously, the other changes the parameter dimension irreversibly. For a missing entry, prediction of a future noisy observation adds the noise variance back to the approximate variance of the latent entry. (Eqs. (23)–(24); Algorithm 1; Appendix D.3.)

### A Worked Example

Consider the $20\times30\times40\times50$ fourth-order tensor. Fixing one first-mode row leaves $30\times40\times50=60{,}000$ possible neighbors; with an independent Bernoulli mask at observation rate 0.2, only 12,000 enter the sums on average. Each observed entry contributes a design vector formed from the other three rows. The algorithm corrects the row field for the reaction, denoises the row, and passes its new moments to the next mode. Only after sweeping all four modes does it update the hyperparameters. If a column's mean energy falls below the relative threshold, all four modes drop that column, making the denoiser matrices smaller in the next iteration. This illustrates the data flow, not an assertion that the experiment observes exactly 12,000 neighbors every time or prunes a particular column.

## Key Experimental Results

### Main Results

Entries report NRMSE (dB, lower is better) / total single-threaded wall-clock time (seconds, lower is better). NRMSE is $20\log_{10}(\lVert\hat Z-Z\rVert_F/\lVert Z\rVert_F)$ on the corresponding evaluation subset. Synthetic results are from Table 1(b): true rank 5, signal-to-noise ratio (SNR) 10 dB, full-tensor error, and means over 10 trials. CP-RAMP and FBCP learn effective rank, whereas weighted CP-ALS and TC-AMP receive the true rank. MovieLens100K results are from Appendix Table F.10, evaluate only held-out ratings, and use no artificial noise; TC-AMP reduces to BiG-AMP in this matrix setting and estimates rank.

| Dataset and observation setting | CP-RAMP | FBCP | Weighted CP-ALS | TC-AMP |
|---|---:|---:|---:|---:|
| Fourth-order tensor, 0.1 | −32.46 / 2.44 | −31.82 / 38.92 | −22.27 / 27.09 | −4.24 / 14.76 |
| Fourth-order tensor, 0.2 | −35.47 / 3.39 | −34.57 / 41.92 | −35.47 / 4.18 | −9.61 / 10.66 |
| Fourth-order tensor, 0.3 | −37.12 / 6.97 | −35.52 / 47.92 | −34.11 / 2.65 | −12.93 / 22.45 |
| Fourth-order tensor, 0.5 | −39.31 / 10.89 | −37.72 / 61.43 | −36.32 / 1.44 | −16.33 / 11.48 |
| MovieLens100K, train on 90% of available ratings | −17.22 / 51.30 | −13.76 / 91.46 | Not reported | −12.85 / 10.28 |

At observation rate 0.2 in fourth-order completion, CP-RAMP and weighted CP-ALS with the true rank both achieve −35.47 dB, taking 3.39 and 4.18 seconds, respectively. CP-ALS takes less time at observation rates 0.3 and 0.5, so the runtime advantage over FBCP does not generalize to every baseline. The displayed table values give a 0.64 dB gain over FBCP at 0.1; the text gives 0.65 dB as the lower end of the range. The table values are retained rather than forcing agreement.

Different stopping rules can also affect total runtime. At the shared target of −20 dB in the fourth-order setting at observation rate 0.2, CP-RAMP, CP-ALS with the true rank, and FBCP take 1.17, 2.80, and 11.20 seconds, respectively. In the sparsest Guangzhou traffic setting (0.1), NRMSE on missing nonzero entries is −18.72 dB, worse than FBCP's −19.34 dB. In image inpainting, CP-RAMP achieves the lowest error on 6 of 7 images. (Main-text Tables 2–3.)

### Ablation Study

Figure 2 and its accompanying text compare three reaction implementations on $60\times60\times60$ tensors with true rank 10, initial rank 60, observation rate 0.3, and SNR 10 dB. The curves show one paired trial; the table below summarizes 10 trials and reports standard deviations for the errors.

| Reaction configuration | NRMSE (dB, mean ± standard deviation) | Mean iterations | Mean time (seconds) | Exact rank recovery |
|---|---:|---:|---:|---:|
| Diagonal | −25.44 ± 0.16 | 21.5 | 1.96 | 100% |
| Full | −25.44 ± 0.16 | 42.8 | 5.50 | 100% |
| Off | −23.00 ± 2.17 | 251.8 | 34.59 | 30% |

### Key Findings

- In this ablation, whether to use the reaction mattered more than how many covariance terms to keep. Diagonal and full reactions yielded the same reported reconstruction error and exact-rank recovery rate, but the diagonal version averaged fewer iterations. The comparison does not establish that the approximation preserves accuracy in other regimes.
- State evolution (SE) is not a rank-adaptive trajectory. Figure 3 uses the true rank, noise variance, and prior precisions, as well as a matched initialization with nonzero ground-truth overlap $q_0=0.02$. On $100\times100\times100$ tensors at rank 5 and SNR 10 dB, SE tracks informative empirical trajectories at observation rates 0.1, 0.3, and 0.5. In Appendix Table F.4, the mean absolute endpoint gaps for mode sizes 50, 100, and 150 with matched initialization are 0.58, 0.43, and 0.38 dB, respectively, although some empirical runs exhibit delayed transitions.
- Reconstruction and exact rank recovery are not interchangeable as the problem becomes harder. At rank 10 and SNR 20 dB, Appendix Table F.7 reports −30.21 ± 5.55 dB, but exact rank is recovered in only 8/10 trials and the mean relative error of the noise variance is still 36.56%.

## Highlights & Insights

- The mask determines the neighborhood both for the data terms and for the reaction, rather than replacing missingness with a single global weight. Each factor row can accumulate different evidence, and an observed-edge list is enough without storing messages for every missing entry.
- SE summarizes each mode and rank component through a scalar Gaussian channel in a large system. Overlaps for the same component multiply across other modes to determine effective precision, and subtracting tensor overlap from prior tensor power gives the reconstruction error. Proposition 1 states that with fixed rank and known, Bayes-matched hyperparameters, the fixed-point equations of formal SE coincide with the stationarity equations of the replica-symmetric (RS) potential. This does not guarantee that the algorithm reaches a fixed point or that the point is globally optimal. (Eqs. (15)–(22); Appendix C.)
- To transfer the framework to estimation with a different factor prior, one could keep masked aggregation and replace the denoiser that maps local fields to posterior moments, then evaluate its uncertainty and convergence separately. The closed-form Gaussian ARD parameter updates cannot be assumed to carry over.

## Limitations & Future Work

- The formal large-system analysis assumes fixed finite rank, proportionally growing mode dimensions, independent Bernoulli masking, and a fixed iteration horizon, and relies on cavity Gaussianity, weak dependence, self-averaging, and diagonal order parameters. The normalized noise $\tau_n=v_w/\prod_{k\ne n} I_k$ tends to a finite positive value, which is not a fixed-SNR scaling sequence. Appendix F.9 also shows different trajectories for synchronous mixed-time and practical sequential updates at positive normalized noise; stationary correspondence is not a finite-dimensional per-iteration validation.
- Pruning is irreversible, and too small a prior scale can suppress useful signal from the outset. With true factor variance 1 in Appendix F.10, initial variances 0.01 and 0.1 produce zero reconstructions even when learning is enabled. Delayed pruning or component reactivation are possible alternatives, but the paper does not test them.
- A diagonal reaction cuts only part of the computation. Full row covariance blocks are still stored, and row denoising still requires solving dense systems that grow with effective rank. Predictive-interval calibration is tested only on completed trials with matched Gaussian synthetic data (Appendix Table F.8); this does not establish calibration under structured missingness or other noise models.

## Related Work & Insights

- **vs FBCP**: Both use Gaussian ARD. FBCP updates factors through variational inference, while CP-RAMP uses corrected local fields and row covariances. Part of the fourth-order runtime difference comes from iteration counts, not a different leading order of per-iteration cost.
- **vs TC-AMP and CP-GAMP**: TC-AMP works with mode unfoldings, whereas CP-RAMP preserves the CP neighborhood directly through observed entries. CP-GAMP also learns rank and noise but denoises scalar Bernoulli–Gaussian variables. CP-RAMP instead denoises whole rows under Gaussian ARD and fixes rank in its formal analysis rather than scaling it proportionally with mode dimensions.
- **vs the tensor AMP of Kadmon and Ganguli**: Formal dynamics for asymmetric fixed-rank tensors have a precedent. The practical contribution here is to let each factor row aggregate its own masked neighborhood and learn noise and effective rank within the inference loop.

## Rating

- Novelty: 4/5. Masked row updates and rank learning fit together clearly, but both tensor AMP and ARD have precedents.
- Experimental Thoroughness: 4/5. Synthetic, applied, and reaction ablation experiments include failure regimes; runtimes still depend on the reference implementations and stopping rules.
- Writing Quality: 4/5. The paper separates the formal recursion from the practical update, but the two noise scalings require close reading.
- Value: 4/5. The work provides a useful baseline for multiway data when completion, effective rank, and uncertainty estimates are all of interest.
