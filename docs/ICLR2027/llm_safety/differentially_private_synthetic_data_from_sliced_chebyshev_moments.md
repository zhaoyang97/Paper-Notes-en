---
title: >-
  [Paper Note] Differentially Private Synthetic Data from Sliced Chebyshev Moments
description: >-
  [ICLR 2027][Safety][Differential Privacy] SPLICE releases noisy sliced Chebyshev polynomial moments along random directions and fits a mixture of categorical-Gaussian product distributions, achieving a dimension-free O~(1/sqrt(n*eps)) sliced Wasserstein-1 guarantee and state-of-the-art performance across 209 TALENT tabular datasets.
tags:
  - ICLR 2027
  - Safety
  - Differential Privacy
  - Synthetic Data
  - Sliced Wasserstein Distance
  - Chebyshev Moment Matching
date: 2026-12-19
content_hash: 818db97033456fb6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_synthetic_data_from_sliced_chebyshev_moments/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_synthetic_data_from_sliced_chebyshev_moments/) for clean math rendering, diagrams, and cross-venue search.

# Differentially Private Synthetic Data from Sliced Chebyshev Moments

**Conference**: ICLR 2027  
**arXiv**: [2610.42081](https://arxiv.org/abs/2610.42081)  
**OpenReview**: [https://openreview.net/forum?id=abP8U1HyAH](https://openreview.net/forum?id=abP8U1HyAH)  
**Code**: [https://github.com/lurosenb/splice](https://github.com/lurosenb/splice)  
**Area**: Safety  
**Keywords**: Differential Privacy, Synthetic Data, Sliced Wasserstein Distance, Chebyshev Moment Matching, Tabular Data Generation  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_synthetic_data_from_sliced_chebyshev_moments/](https://en.papernotes.org/ICLR2027/llm_safety/differentially_private_synthetic_data_from_sliced_chebyshev_moments/)  

## TL;DR
This paper introduces SPLICE, a differentially private synthetic data algorithm that releases noisy sliced Chebyshev polynomial moments along polynomially many random directions and fits a mixture of categorical-Gaussian product distributions, achieving a dimension-independent $\tilde{O}(1/\sqrt{n\epsilon})$ sliced Wasserstein-1 error bound while outperforming marginal-based baselines on both distributional fidelity and downstream utility across 209 TALENT tabular datasets.

## Background & Motivation
Differentially private (DP) synthetic data aims to produce a privacy-preserving surrogate distribution from a real dataset so that downstream machine learning and statistical analyses can run without further privacy cost. In practice, the field has split into two largely disconnected camps. Empirically competitive tabular generators (such as AIM, GEM, PrivBayes, and Private-GSD) follow the Select-Measure-Estimate paradigm by noisily measuring low-order 2-way or 3-way discrete marginals and fitting a distribution to match them; these methods require discretizing continuous features and can only preserve higher-dimensional global or causal structure as an unintended by-product.

Conversely, theoretical mechanisms targeting global statistical distances such as Wasserstein-1 ($W_1$) distance suffer an unavoidable curse of dimensionality. Even recent one-dimensional Chebyshev polynomial moment matching achieves a near-optimal $\tilde{O}(\sqrt{\log(1/\delta)}/\epsilon n)$ $W_1$ error bound, yet extending it to $d$ dimensions requires matching exponentially many multivariate polynomial products, degrading the error to $\tilde{O}(1/n^{1/d})$. Known lower bounds prove that no private algorithm can break this $2^{\Omega(d)}$ sample-complexity barrier under $W_1$. The central tension is how to obtain a meaningful global distributional guarantee in high dimensions without sacrificing practical tabular utility.

This paper's angle is to relax the global metric from standard $W_1$ to sliced Wasserstein-1 ($\mathrm{SW}_1$) distance—the average one-dimensional $W_1$ distance over uniformly random projections on the unit sphere. The authors prove that matching low-degree Chebyshev moments along a number of random directions linear in $d$ suffices to control $\mathrm{SW}_1$, and draw on tensor decomposition ideas to make the post-processing fit tractable. **Core idea: replace low-order marginal queries with a one-shot, degree-weighted Gaussian release of random sliced Chebyshev polynomial moments, and fit a mixture of categorical-Gaussian product distributions via exact differentiable moment evaluation to simultaneously achieve a dimension-free $\tilde{O}(1/\sqrt{n\epsilon})$ $\mathrm{SW}_1$ guarantee and state-of-the-art high-dimensional tabular synthesis.**

## Method

### Overall Architecture
SPLICE follows a release-once-then-fit architecture consisting of four stages: data encoding, private sliced moment release, parametric distribution fitting, and sampling. Given a tabular dataset with continuous and categorical columns, all features are normalized and mapped into the unit ball. The mechanism then samples $L$ public random unit directions on $\mathcal{S}^{d-1}$, computes the first $k$ Chebyshev polynomial moments of each 1-D projection, and adds degree-calibrated Gaussian noise to satisfy $(\epsilon,\delta)$-DP. Finally, purely as post-processing without touching the raw data again, gradient descent aligns the exact analytical moments of a mixture of categorical-Gaussian product distributions to the noisy targets, followed by sampling, coordinate-wise clipping, and de-normalization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Tabular Dataset<br/>Normalize continuous + equispaced categorical grid"] --> B["Random Sliced Chebyshev Moment Matching<br/>Sample L unit directions, compute degree-k moments"]
    B --> C["Degree-Weighted Gaussian Noise Release<br/>Scale by 1/sqrt(j) and add calibrated Gaussian noise"]
    C --> D["Mixture of Categorical-Gaussian Product Distributions<br/>K components: independent categoricals + low-rank-plus-diag Gaussian"]
    D --> E["Exact Differentiable Moment Evaluation & Robust Fitting<br/>Closed-form moments + gradient descent to noisy targets"]
    E --> F["Post-Processing Sampling, Clipping & De-normalization<br/>Output DP Synthetic Dataset"]
```

### Key Designs

**1. Random Sliced Chebyshev Moment Matching: avoiding exponential multivariate moments via linearly many random slices**

Extending 1-D Chebyshev moment matching directly to $d$ dimensions enumerates exponentially many multivariate cross-terms. SPLICE instead samples $L$ independent directions $\theta_1,\dots,\theta_L$ uniformly from the unit sphere $\mathcal{S}^{d-1}$ and measures only the first $k$ Chebyshev moments of the first kind along each 1-D projection, $m_j(\theta_\ell, p) = \mathbb{E}_{x\sim p}[T_j(\theta_\ell^\top x)]$. While averaging 1-D Jackson-type bounds over all directions immediately bounds $\mathrm{SW}_1(p,q)$, the key theoretical contribution is proving uniform concentration of the empirical average over $L$ random directions simultaneously for all candidate measures $q$ on $\mathcal{B}^d$:

$$\mathrm{SW}_1(p,q) \le \frac{36}{k} + \frac{1}{L}\sum_{\ell=1}^{L}\left(\sum_{j=1}^{k}\frac{(m_j(\theta_\ell,p)-m_j(\theta_\ell,q))^2}{j^2}\right)^{1/2} + \frac{32}{\beta}\sqrt{\frac{d\log(6Lk^2)}{L}}$$

A naive $\epsilon$-net over all distributions on $\mathcal{B}^d$ would still incur a $2^{O(d)}$ covering number. The proof sidesteps this via symmetrization and a Gaussian comparison lemma that reduces the supremum to a random linear functional of moments; because linear functionals over probability measures are maximized at single-point (Dirac) distributions, it suffices to cover the Euclidean ball $\mathcal{B}^d$ itself (log-covering number $O(d)$). Consequently, matching the first $O(1/\alpha)$ Chebyshev moments along $L = \tilde{O}(d/\alpha^2)$ random directions guarantees $\alpha$ error in $\mathrm{SW}_1$.

**2. Degree-Weighted Gaussian Noise Release: allocating privacy budget by degree and canceling dimension in the utility bound**

In the $\mathrm{SW}_1$ bound, higher-degree moments carry diminishing $1/j^2$ weights. Adding uniform noise across all degrees wastes privacy budget and causes squared $\ell_2$ sensitivity to grow linearly with $k$. SPLICE scales each degree-$j$ moment by $1/\sqrt{j}$ before applying the standard Gaussian mechanism, which is equivalent to adding $\mathcal{N}(0, j\sigma^2)$ noise to the unscaled degree-$j$ moment and shrinks the squared $\ell_2$ sensitivity under replacement adjacency to $\frac{4L}{n^2}(1+\log k)$, yielding $(\epsilon,\delta)$-DP.

A subtle argument in the utility proof removes the dimension $d$ altogether. Directly bounding the fitting error by the total noise norm creates a trade-off in $L$ that leaves a $d^{1/4}$ factor. Instead, using the optimality of the fitted minimizer $q$, the error reduces to the correlation between noise and zero-recentered Chebyshev polynomials $T_j(\theta_\ell^\top x) - T_j(0)$. Because the empirical second-moment matrix of random unit directions has largest eigenvalue $\lambda_{\max}(S) \approx 1/d$, it cancels the factor of $d$ coming from the net size. Setting $k=\lceil\sqrt{n\epsilon}\rceil$ and $L=\lceil dn\epsilon(1+\log(n\epsilon))\rceil$ yields the dimension-free bound $\mathrm{SW}_1(p,q) \le \tilde{O}(1/\sqrt{n\epsilon})$.

**3. Mixture of Categorical-Gaussian Product Distributions: $O(Kd)$ parameters for mixed types and higher-order dependencies**

Minimizing the moment objective over arbitrary measures on $\mathcal{B}^d$ is intractable with $2^{O(d)}$-parameter histograms. Drawing from CP tensor decomposition and Gaussian mixture models, SPLICE parameterizes the synthetic distribution $\hat{q}$ as a mixture of $K$ product components: within component $h$, each categorical variable follows an independent categorical distribution $\phi^{(h,a)}$ over equispaced grid points in $[-1,1]$, while all continuous variables follow a joint Gaussian $\mathcal{N}(\mu_h, \Sigma_h)$ with low-rank-plus-diagonal covariance $\Sigma_h = U_h U_h^\top + \mathrm{diag}(D_h)$ of rank $R$:

$$\hat{q}(x_C, x_N) = \sum_{h=1}^{K} \pi_h \left(\prod_{a \in C} \phi^{(h,a)}(x_a)\right) \cdot \mathcal{N}(x_N; \mu_h, \Sigma_h)$$

This representation uses only $O(K(d_C r_{\max} + d_N R))$ parameters (with $K=5$ and $R=2$ sufficing across the benchmark). Although categorical and continuous blocks are independent within a single component, mixing $K$ components captures rich categorical-categorical and categorical-continuous interactions, while the Gaussian block produces smooth continuous samples free of discretization artifacts.

**4. Exact Differentiable Moment Evaluation & Robust Fitting: closed-form gradient optimization without Monte Carlo sampling**

Estimating model moments via Monte Carlo sampling introduces high gradient variance during fitting. SPLICE instead computes $m_j(\theta_\ell, \hat{q})$ in exact, differentiable closed form. Expanding each Chebyshev polynomial in the monomial basis splits the expectation across mixture components; within component $h$, the projection $\theta^\top x$ is a sum of independent scalar categorical terms and a continuous projection $\theta_N^\top x_N$. Each categorical term's raw moments are finite sums, and $\theta_N^\top x_N$ is a univariate Gaussian with mean $\theta_N^\top \mu_h$ and variance $\|U_h^\top \theta_N\|_2^2 + \sum_{i\in N} D_{h,i}\theta_i^2$, whose raw moments have standard closed-form expressions. Combining these iteratively via the binomial expansion for independent sums enables exact backpropagation in PyTorch Autograd.

### Loss & Training
During encoding, continuous columns are linearly scaled to $[-1,1]$, categorical levels are mapped to equispaced grids in $[-1,1]$, and projections are divided by $\sqrt{d}$ so the rescaled data lies inside $\mathcal{B}^d$; noise variance is calibrated via the analytic Gaussian mechanism. In the post-processing fit, simplex constraints on $\pi$ and $\phi^{(h,a)}$ are enforced with softmax reparameterization and positive covariance diagonals with log reparameterization. To stabilize the non-convex optimization, continuous means are warm-started via least squares from degree-1 moments, and the weighted moment objective is trained with a Huber loss ($\delta=0.5$) to cap noisy high-degree residuals, alongside light entropy and ridge regularization, random restarts, and exponential moving averaging (EMA) of parameters.

All experiments use fixed defaults with no per-dataset tuning: $K=5$ mixture components, covariance rank $R=2$, $L=\min(\text{theory}, 300)$ directions, $k=\min(\text{theory}, 30)$ Chebyshev degree, and Adam with cosine learning rate schedule for 2,000 iterations at learning rate $0.02$. At sampling time, a component $h\sim \pi$ is drawn, categorical and continuous values are sampled independently, continuous draws are clipped coordinate-wise to $[-1,1]$ (satisfying the unit-ball support assumption of Theorem 5), and all columns are de-normalized.

## Key Experimental Results

### Main Results
Experiments span 209 tabular datasets from the TALENT benchmark (75 binary classification, 47 multiclass classification, 87 regression) across privacy budgets $\epsilon \in \{0.5, 1, 3, 10\}$ with $\delta=10^{-9}$ and 5 seeds per cell, aggregated over 184 well-formed tasks (real-data ceiling AUC $\ge 0.7$ or $R^2 \ge 0.3$). All methods follow the standard public-schema convention, where SPLICE uses only per-column bounds and categorical level sets (the smallest metadata footprint among all baselines).

**Table 1: Distributional fidelity at $\epsilon=1$ across five metrics (lower is better; $n$ denotes shared datasets per column)**

| Method | 1-way TVD ($n=58$) | 2-way TVD ($n=58$) | 3-way TVD ($n=58$) | $\mathrm{MMD}^2$ ($n=40$) | $\mathrm{SW}_1$ ($n=40$) | Mean Fidelity Rank ($\epsilon=1$) |
|------|------|------|------|------|------|------|
| PrivBayes | 0.214 ± 0.027 | 0.442 ± 0.037 | 0.642 ± 0.041 | 0.057 ± 0.016 | 0.032 ± 0.002 | 3.40 |
| AIM (2-way) | **0.143 ± 0.028** | 0.412 ± 0.038 | 0.638 ± 0.042 | 0.058 ± 0.012 | 0.036 ± 0.004 | 2.40 |
| AIM (3-way) | **0.143 ± 0.028** | 0.420 ± 0.038 | 0.650 ± 0.040 | 0.061 ± 0.012 | 0.039 ± 0.004 | 3.60 |
| GEM (2-way) | 0.189 ± 0.026 | 0.438 ± 0.036 | 0.658 ± 0.039 | 0.065 ± 0.016 | 0.036 ± 0.002 | 4.20 |
| GEM (3-way) | 0.243 ± 0.025 | 0.462 ± 0.036 | 0.662 ± 0.039 | 0.088 ± 0.018 | 0.045 ± 0.003 | 6.20 |
| Private-GSD | 0.270 ± 0.027 | 0.486 ± 0.035 | 0.668 ± 0.038 | 0.077 ± 0.013 | 0.047 ± 0.004 | 6.80 |
| **SPLICE (Ours)** | 0.187 ± 0.013 | **0.388 ± 0.023** | **0.586 ± 0.030** | **0.043 ± 0.006** | **0.026 ± 0.003** | **1.40** |

**Table 2: Downstream TSTR (train-on-synthetic, test-on-real) mean rank across privacy budgets (rank 1 is best out of 6; Private-GSD is excluded as it covers only 10 of 73 well-formed regression tasks)**

| Method | Cls $\epsilon=0.5$ ($n=91$) | Cls $\epsilon=1.0$ | Cls $\epsilon=3.0$ | Cls $\epsilon=10.0$ | Reg $\epsilon=0.5$ ($n=67$) | Reg $\epsilon=1.0$ | Reg $\epsilon=3.0$ | Reg $\epsilon=10.0$ |
|------|------|------|------|------|------|------|------|------|
| PrivBayes | 3.13 ± 0.16 | 2.95 ± 0.17 | **2.32 ± 0.15** | **1.71 ± 0.11** | 4.07 ± 0.19 | 3.36 ± 0.19 | 3.06 ± 0.21 | 2.27 ± 0.18 |
| AIM (2-way) | 4.52 ± 0.15 | 4.22 ± 0.17 | 3.68 ± 0.16 | 3.27 ± 0.17 | 3.37 ± 0.16 | 3.45 ± 0.17 | 3.49 ± 0.18 | 3.78 ± 0.18 |
| AIM (3-way) | 4.98 ± 0.12 | 5.11 ± 0.11 | 5.14 ± 0.12 | 4.93 ± 0.13 | 3.54 ± 0.19 | 3.91 ± 0.18 | 4.21 ± 0.15 | 4.30 ± 0.15 |
| GEM (2-way) | **2.64 ± 0.16** | **2.71 ± 0.15** | 3.35 ± 0.16 | 3.90 ± 0.15 | 3.64 ± 0.21 | 3.73 ± 0.20 | 4.12 ± 0.19 | 4.27 ± 0.18 |
| GEM (3-way) | 2.79 ± 0.17 | 3.12 ± 0.16 | 3.44 ± 0.17 | 3.98 ± 0.15 | 3.79 ± 0.20 | 4.36 ± 0.19 | 4.40 ± 0.18 | 4.66 ± 0.16 |
| **SPLICE (Ours)** | 2.95 ± 0.16 | 2.89 ± 0.16 | 3.07 ± 0.17 | 3.20 ± 0.17 | **2.58 ± 0.25** | **2.19 ± 0.22** | **1.72 ± 0.13** | **1.73 ± 0.10** |

### Ablation Study
Appendices F.1 and G break down downstream utility across all four learners (Table 5), compare SPLICE representation variants (CP categorical product mixture, low-rank GMM, and the full mixed block), and compare sliced versus multivariate Chebyshev moments on 4-D data:

**Table 3: Per-learner TSTR mean rank at $\epsilon=1$ (lower is better) and SPLICE model-variant ablation summary**

| Config / Learner Breakdown | Cls LogReg / RF / XGB / TabPFN | Reg Ridge / RF / XGB / TabPFN | Note |
|------|------|------|------|
| PrivBayes | 3.02 / **2.56** / **2.71** / 2.85 | 3.27 / 3.04 / 3.18 / 3.40 | Strong on discrete classification at loose $\epsilon$, lags on regression |
| AIM (2-way) | 4.24 / 4.08 / 4.03 / 4.14 | 3.43 / 3.96 / 3.97 / 3.34 | Best 1-way TVD, limited on continuous regression due to binning |
| **SPLICE (mixed block)** | **2.53** / 2.84 / 2.90 / **2.83** | **2.10** / **2.03** / **1.82** / **2.31** | Best on regression across all 4 learners; best overall on mixed tables |
| SPLICE variant: GMM | Best on continuous-heavy ($\le 0.3$ discrete) | Optimal on continuous features, degrades on pure discrete | Confirms the Gaussian block drives continuous-feature fidelity |
| SPLICE variant: CP product | Best on discrete-heavy ($\ge 0.7$ discrete) | Suffers quantization error on continuous features | Confirms categorical product factors are essential for discrete columns |
| Multivariate Chebyshev (unsliced, 4D) | At most 2nd on loose-$\epsilon$ classification, never 1st | Behind sliced variants at every $\epsilon$ | Slicing improves utility even at $d=4$ where curse of dimensionality is mild |

### Key Findings
- **Higher-order fidelity and causal structure gains widen with interaction order**: Although SPLICE never explicitly queries any marginal, it ranks first on 3-way TVD at every budget, first on 2-way TVD for $\epsilon \ge 1$, and first on both $\mathrm{SW}_1$ and RBF-kernel $\mathrm{MMD}^2$ across all budgets. On GRaSP causal discovery ($n=11$ datasets), SPLICE roughly doubles undirected edge recovery at $\epsilon \le 3$ (0.42–0.49 vs. 0.00–0.37 for the best marginal baseline).
- **Empirical convergence closely tracks theory**: Across 36 datasets, the measured $\mathrm{SW}_1$ decay curve as $\epsilon$ increases matches the rate predicted by Theorem 5 (parameterized per dataset $(n,d)$ and scaled by a constant) almost exactly.
- **Dominance on continuous/mixed tables vs. trade-off on discrete classification**: SPLICE leads regression at every budget and across all four downstream learners (Ridge, RF, XGBoost, TabPFN), while ranking 2nd–3rd on classification because mapping unordered categorical levels onto an equispaced interval in $[-1,1]$ introduces artificial ordinal geometry under linear projection.
- **Nearly flat resource scaling and zero failures**: Because raw data is compressed in a single $O(n)$ pass into a fixed $Lk$-dimensional sketch, SPLICE runs in 30–120 seconds across a controlled grid of 12,500–400,000 rows and 6–24 columns (scaling fit $t \propto n^\alpha c^d$ gives $\alpha \le 0.09, c \le 1.05$) with under 1 GB peak GPU memory. It completed all 16,800 benchmark generations with zero failures, whereas PrivBayes (34), AIM-2way (34), AIM-3way (153), GEM-3way (50), and Private-GSD (host OOM on large tables) all experienced timeouts or failures.

## Highlights & Insights
- **Single-point extremization eliminates exponential distribution covering**: Rather than building an $\epsilon$-net over all probability measures on $\mathcal{B}^d$, Lemma 3 uses symmetrization and Gaussian comparison to reduce the supremum to a linear functional maximized at Dirac point masses, slashing log-covering complexity from $2^{O(d)}$ to $O(d)$. This proof template transfers cleanly to other random-projection estimation and private release analyses.
- **Zero-recentering plus isotropy cancels dimension cleanly**: In Theorem 5, subtracting $T_j(0)$ from each Chebyshev polynomial exposes a variance controlled by $\lambda_{\max}(S) \approx 1/d$ of the random direction second-moment matrix, exactly canceling the factor of $d$ from the net bound and removing the $d^{1/4}$ penalty of naive noise-norm analyses.
- **Sampling-free closed-form differentiable moment fitting**: Combining CP tensor structure with a low-rank-plus-diagonal Gaussian mixture and computing exact projected moments via binomial convolution removes Monte Carlo variance and graphical-model blowup, offering a reusable blueprint for sketch-based mixed-type tabular generation even outside DP (such as federated sketch aggregation).

## Limitations & Future Work
- **Artificial ordering of unordered categorical features**: Mapping nominal categories onto equispaced points in $[-1,1]$ distorts unordered discrete columns, explaining why SPLICE trails PrivBayes or GEM on discrete-heavy classification tasks; exploring one-hot or simplex embeddings prior to random slicing is a natural next step.
- **Gap between theoretical global minimizer and non-convex fitting**: Theorem 5 assumes exact minimization over all probability measures on $\mathcal{B}^d$, whereas the practical algorithm performs non-convex gradient descent over a fixed-capacity ($K=5, R=2$) mixture family with Huber loss and post-hoc clipping, leaving approximation and optimization errors outside the formal bound.
- **Public schema assumption and ultra-high-dimensional regimes**: Like competing baselines, SPLICE treats per-column bounds and categorical level sets as public metadata (albeit with the smallest footprint among compared methods), so strict end-to-end DP deployments must reserve budget for bound estimation; additionally, the capped defaults ($L \le 300, k \le 30$) remain to be stress-tested on tables with hundreds of columns.

## Related Work & Insights
- **vs Marginal-based methods (AIM / GEM / PrivBayes / Private-GSD)**: These Select-Measure-Estimate mechanisms directly measure noisy 2-way/3-way discrete marginals and excel on 1-way fidelity or discrete-heavy classification, but require binning continuous features and suffer combinatorial scaling in width and cardinality; SPLICE replaces marginals with sliced Chebyshev moments, handling continuous geometry natively and capturing higher-order/causal structure in nearly constant runtime.
- **vs Multivariate Chebyshev moment matching (Musco et al., 2025)**: Prior work achieves near-optimal 1-D $W_1$ error but degrades to $O(1/n^{1/d})$ in $d$ dimensions due to exponentially many multivariate products; SPLICE relaxes the target to $\mathrm{SW}_1$ via random 1-D slices, achieving a dimension-free $\tilde{O}(1/\sqrt{n\epsilon})$ rate and even outperforming the multivariate variant at $d=4$.
- **vs Private feature-sketch generators (DP-MERF / Hermite features / Slicing mechanisms)**: While sharing the release-once-then-fit structure, prior feature-sketch methods match kernel MMD or smoothed $f$-divergences without guarantees on a standard distributional metric and have not matched marginal-based SOTA on large tabular benchmarks; SPLICE is the first to pair a formal $\mathrm{SW}_1$ guarantee with benchmark-leading tabular utility.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unites random slicing, Chebyshev moment matching, and exact differentiable mixed-product fitting with sharp theoretical proofs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation over 209 tabular datasets, 4 privacy budgets, 5 fidelity metrics, 4 downstream learners, causal discovery, and controlled resource scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clear proof intuition, and thorough reproducibility appendices with complete tables and open-source code.
- Value: ⭐⭐⭐⭐⭐ Bridges the longstanding gap between theoretically grounded global DP guarantees and practical, zero-failure tabular synthetic data generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Tight End-to-End Accounting for Differentially Private Synthetic Data](tight_end-to-end_accounting_for_differentially_private_synthetic_data.md)
- [\[ICLR 2027\] Differentially Private Mixing of Public Datasets Improves Private Learning](differentially_private_mixing_of_public_datasets_improves_private_learning.md)
- [\[ACL 2026\] Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG)](../../ACL2026/llm_safety/differentially_private_synthetic_text_generation_for_retrieval-augmented_generat.md)
- [\[ICML 2025\] POPri: Private Federated Learning using Preference-Optimized Synthetic Data](../../ICML2025/llm_safety/popri_private_federated_learning_using_preference-optimized_synthetic_data.md)
- [\[ICLR 2026\] Secret-Protected Evolution for Differentially Private Synthetic Text Generation](../../ICLR2026/llm_safety/secret-protected_evolution_for_differentially_private_synthetic_text_generation.md)

</div>

<!-- RELATED:END -->
