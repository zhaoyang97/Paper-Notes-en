---
title: >-
  [Paper Note] Ordinary Least Squares as an Attention Mechanism
description: >-
  [NeurIPS 2026][Time Series][Ordinary Least Squares (OLS)] This paper proves that ordinary least squares (OLS) out-of-sample predictions are algebraically equivalent to a restricted linear attention module, viewing least squares as inner-product similarity retrieval in an orthonormal predictor space, and introduces a lightweight polynomial Regression Block that matches FT-Transformer on tabular data with ~30% of the parameters.
tags:
  - "NeurIPS 2026"
  - "Time Series"
  - "Ordinary Least Squares (OLS)"
  - "Attention Mechanism"
  - "Similarity-Based Retrieval"
  - "Regression Block"
  - "Tabular Transformers"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/time_series/ordinary_least_squares_as_an_attention_mechanism/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/time_series/ordinary_least_squares_as_an_attention_mechanism/) for clean math rendering, diagrams, and cross-venue search.

# Ordinary Least Squares as an Attention Mechanism

**Conference**: NeurIPS 2026  
**arXiv**: [2504.09663](https://arxiv.org/abs/2504.09663)  
**Area**: Time Series  
**Keywords**: Ordinary Least Squares (OLS), Attention Mechanism, Similarity-Based Retrieval, Regression Block, Tabular Transformers  
**Web**: [https://en.papernotes.org/NeurIPS2026/time_series/ordinary_least_squares_as_an_attention_mechanism/](https://en.papernotes.org/NeurIPS2026/time_series/ordinary_least_squares_as_an_attention_mechanism/)  

## TL;DR
This paper proves that ordinary least squares (OLS) out-of-sample predictions are algebraically equivalent to a restricted linear attention module, viewing least squares as inner-product similarity retrieval in an orthonormal predictor space, and introduces a lightweight polynomial Regression Block that matches FT-Transformer on tabular data with ~30% of the parameters.

## Background & Motivation
Self-attention mechanisms are the foundational building block of modern large language models and sequence architectures. Yet, for researchers and practitioners grounded in classical applied statistics and econometrics, the query-key-value (QKV) paradigm borrowed from information retrieval can feel conceptually foreign and disconnected from standard regression analysis. Conventionally, statistical learning treats linear regression as an optimization problem estimating a static parameter vector, whereas deep learning views attention as a dynamic, data-driven weighted retrieval module over tokens. Although prior literature has observed empirical connections between attention and kernel smoothers or explored in-context learning where trained Transformers implement gradient steps approximating least squares, these studies take a one-way perspective: examining what statistical estimator an already-trained network simulates, rather than what attention operations classical regression already inherently contains.

The core tension behind this divide lies in the prevailing belief that ordinary least squares is purely correlation-driven and global, whereas attention mechanisms are fundamentally proximity-driven and local. In reality, when inspecting the algebraic structure of out-of-sample predictions, OLS leads a double life: every prediction is an exact similarity-weighted average of training responses, where the weights correspond to inner products between test and training feature vectors mapped into an orthonormalized coordinate system. This means that even standard, unmodified OLS—without kernels or softmax—is an attention module in disguise, where the optimal embedding matrix is supplied in closed form by the sample inverse Gram matrix $(\boldsymbol{X}'\boldsymbol{X})^{-1}$.

The paper attacks this question from the reverse direction by establishing a direct, bi-directional equivalence between classical least squares and attention modules, demystifying the attention mechanism through classical linear algebra and feeding statistical regularization insights back into transformer architecture design. **Core idea: formalize OLS test predictions as a restricted linear cross-attention module whose unique optimal geometry is the empirical precision matrix $(\boldsymbol{X}'\boldsymbol{X})^{-1}$, and conversely replace the attention sublayer of tabular Transformers with an explicit polynomial regression block that matches baseline accuracy at roughly 30% of the parameters.**

## Method

### Overall Architecture
The theoretical framework begins with the spectral decomposition of the sample covariance matrix, establishing an exact mapping between linear regression predictions and attention retrieval scores. It then extends this identity across dimensionality reduction (principal component regression, PCR), shrinkage regularization (ridge regression), nonlinear row-wise softmax normalization (Attention Regression), and multi-layer stacks. In the reverse direction, the paper introduces the "Regression Block" for tabular architectures, replacing the multi-head softmax attention sublayer with an explicit degree-2 polynomial expansion, frozen PCA compression, and ridge-initialized linear regression.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Design Matrices X_train, y, X_test"] --> Decomp["Orthonormal Embedding Mapping<br/>W = U Λ^{-1/2} maps to uncorrelated factor space"]
    Decomp --> LinearAttn["Equivalent Restricted Attention Formulation<br/>Q=X_test W, K=X_train W, V=y"]
    LinearAttn --> Ext["Extensions & Evolutionary Paths"]
    Ext --> ExtPCR["Dimensionality Reduction & Shrinkage Constraints<br/>Truncated PCR eigenvectors & Ridge damping"]
    Ext --> ExtSoftmax["Nonlinear Attention Regression<br/>Softmax simplex constraint & multi-head Cholesky parameterization"]
    Ext --> RegBlock["Reverse Engineering: Regression Block Architecture<br/>Degree-2 polynomial cross-features + frozen PCA + Ridge warm start"]
    ExtPCR --> Out["Out-of-Sample Predictions y_hat"]
    ExtSoftmax --> Out
    RegBlock --> Out
```

### Key Designs

**1. Orthonormal Embedding Mapping: reframing least squares as inner-product retrieval**
In standard OLS, the parameter vector is estimated as $\hat{\boldsymbol{\beta}} = (\boldsymbol{X}_{\text{train}}'\boldsymbol{X}_{\text{train}})^{-1}\boldsymbol{X}_{\text{train}}'\boldsymbol{y}$, yielding test predictions $\hat{\boldsymbol{y}}_{\text{test}} = \boldsymbol{X}_{\text{test}}(\boldsymbol{X}_{\text{train}}'\boldsymbol{X}_{\text{train}})^{-1}\boldsymbol{X}_{\text{train}}'\boldsymbol{y}$ for test features $\boldsymbol{X}_{\text{test}} \in \mathbb{R}^{J \times P}$. Using the spectral decomposition $(\boldsymbol{X}_{\text{train}}'\boldsymbol{X}_{\text{train}})^{-1} = \boldsymbol{U}\Lambda^{-1}\boldsymbol{U}'$ and splitting the inverse eigenvalues as $\Lambda^{-\frac{1}{2}}\Lambda^{-\frac{1}{2}}$, the test prediction formula factorizes cleanly into factor scores:
$$\hat{\boldsymbol{y}}_{\text{test}} = \underbrace{\boldsymbol{X}_{\text{test}}\boldsymbol{U}\Lambda^{-\frac{1}{2}}}_{\boldsymbol{F}_{\text{test}}} \underbrace{\Lambda^{-\frac{1}{2}}\boldsymbol{U}'\boldsymbol{X}_{\text{train}}'}_{\boldsymbol{F}_{\text{train}}'} \boldsymbol{y}_{\text{train}} = [\boldsymbol{F}_{\text{test}}\boldsymbol{F}_{\text{train}}']\boldsymbol{y}_{\text{train}}$$
Here, $\boldsymbol{F}_{\text{train}} \in \mathbb{R}^{N \times P}$ satisfies $\boldsymbol{F}_{\text{train}}'\boldsymbol{F}_{\text{train}} = \boldsymbol{I}_P$, representing mutually uncorrelated orthonormal factor scores. For any individual test observation $j$, the prediction is a similarity-weighted sum of observed training responses: $\hat{y}_j = \sum_{i=1}^N \langle F_j, F_i \rangle y_i$. Unlike nearest-neighbor methods that assign equal, non-negative weights to local points, OLS similarity weights vary smoothly and can be negative, allowing polar opposite observations in the orthonormalized space to contribute with an inverted sign while eliminating redundant weights caused by predictor collinearity.

**2. Equivalent Restricted Attention Formulation: QKV mapping and optimal embedding uniqueness**
Under the standard attention definition $\text{Attention}(\boldsymbol{Q},\boldsymbol{K},\boldsymbol{V}) = g(\frac{\boldsymbol{Q}\boldsymbol{K}'}{\sqrt{P}})\boldsymbol{V}$, setting the activation function $g(\cdot)$ to the identity map $I(\cdot)$, the query projection to $\boldsymbol{W}_Q = \boldsymbol{U}\Lambda^{-\frac{1}{2}}$, the key projection to $\boldsymbol{W}_K = \boldsymbol{U}\Lambda^{-\frac{1}{2}}$, and value weights to $\boldsymbol{w}_v = \mathbf{1}$ produces:
$$\boldsymbol{Q} = \boldsymbol{X}_{\text{test}}\boldsymbol{W}_Q, \quad \boldsymbol{K} = \boldsymbol{X}_{\text{train}}\boldsymbol{W}_K, \quad \boldsymbol{V} = \boldsymbol{y}\boldsymbol{w}_v \implies \boldsymbol{Q}\boldsymbol{K}' = \boldsymbol{X}_{\text{test}}(\boldsymbol{X}_{\text{train}}'\boldsymbol{X}_{\text{train}})^{-1}\boldsymbol{X}_{\text{train}}'$$
Under this formulation, the linear attention output matches OLS predictions identically. Furthermore, viewing the problem as optimizing an embedding geometry matrix $\boldsymbol{\Omega} \equiv \boldsymbol{W}_Q\boldsymbol{W}_K'$ rather than coefficients:
$$\hat{\boldsymbol{\Omega}} \in \arg\min_{\boldsymbol{\Omega} \in \mathbb{R}^{P \times P}} \|\boldsymbol{y} - \boldsymbol{X}_{\text{train}}\boldsymbol{\Omega}\boldsymbol{X}_{\text{train}}'\boldsymbol{y}\|^2$$
the paper proves that if the embedding is required to minimize squared error across every possible outcome vector $\boldsymbol{y}$ (not merely one realization), the minimizer is unique and equals $(\boldsymbol{X}_{\text{train}}'\boldsymbol{X}_{\text{train}})^{-1}$. Hence, training a linear attention module with gradient descent on squared error naturally converges to the OLS predictor.

**3. Dimensionality Reduction & Shrinkage Constraints: unifying PCR and Ridge inside attention**
When predictors are high-dimensional or collinear, direct matrix inversion inflates variance. Projecting into a compressed subspace of dimension $L < P$ via $\boldsymbol{W}_Q = \boldsymbol{W}_K = \boldsymbol{U}_L\Lambda_L^{-\frac{1}{2}}$ directly recovers Principal Component Regression (PCR), which evaluates linear attention on the leading $L$ principal components. Similarly, applying an $L_2$ penalty yields ridge regression, modifying the singular value scaling to $(\Lambda + \lambda\boldsymbol{I})^{-1}$. Thus, OLS, Ridge, and PCR represent three instances of the same attention module differing only in the diagonal scaling matrix:
$$\boldsymbol{D}_{\text{OLS}} = \Lambda^{-1}, \quad \boldsymbol{D}_{\text{ridge}} = (\Lambda + \lambda\boldsymbol{I})^{-1}, \quad \boldsymbol{D}_{\text{PCR}} = \text{diag}(\lambda_1^{-1}, \dots, \lambda_L^{-1}, 0, \dots, 0)$$
This structural identity bridges precision-matrix estimation techniques (such as Ledoit-Wolf shrinkage, factor models, and covariance thresholding) directly into the design and regularization of attention weight matrices.

**4. Nonlinear Attention Regression: multi-head parameterization under a softmax simplex**
Introducing row-wise softmax normalization constrains attention weights to a non-negative probability simplex ($\sum_i \omega_{ji} = 1, \omega_{ji} \ge 0$). This eliminates negative attention weights, turning the estimator into a convex combination smoother akin to random forests. To optimize this non-convex objective, the paper introduces multi-head Attention Regression:
$$\hat{\boldsymbol{y}} = \sum_{m=1}^M \alpha_m \left[ \text{softmax}\left(\boldsymbol{X}^*(\boldsymbol{L}_m\boldsymbol{L}_m')\boldsymbol{X}_{\text{train}}'\right)\boldsymbol{y} \right]$$
Each head learns a unique metric parameterized via the Cholesky factorization $\boldsymbol{\Omega}_m = \boldsymbol{L}_m\boldsymbol{L}_m'$ to guarantee positive semi-definiteness. Every head is initialized from the Cholesky factor of the ridge precision matrix scaled by $\sqrt{N}$ with added Gaussian noise, and jointly trained using L-BFGS with early stopping under Frobenius norm regularization.

**5. Reverse Engineering: Regression Block architecture replacing attention sublayers**
Inspired by the realization that attention functions as feature regression, the paper inverts the relationship by designing a "Regression Block" for tabular architectures. Inside an FT-Transformer backbone with residual connections and LayerNorm, multi-head softmax attention is completely replaced with an explicit degree-2 polynomial expansion:
$$\text{LN}\left(\boldsymbol{h} + \boldsymbol{W}\,\text{PCA}(\text{polycross}(\boldsymbol{h}))\right)$$
The token representations are expanded into linear, squared, and pairwise cross-product features ($O(P^2)$ width), compressed by a frozen PCA to 200 principal components, and linearly projected via $\boldsymbol{W}$ back into the residual stream. The projection matrix is warm-started from a ridge fit ($\lambda=1$). The entire model requires only a single block (versus three blocks in FT-Transformer), slashing trainable parameters to roughly 30% of the baseline.

### Loss & Training
For Attention Regression, the optimization objective minimizes penalized mean squared error:
$$\mathcal{L} = \frac{1}{N}\left\|\boldsymbol{y} - \sum_{m=1}^M \alpha_m \text{softmax}\left(\boldsymbol{X}_{\text{train}}(\boldsymbol{L}_m\boldsymbol{L}_m')\boldsymbol{X}_{\text{train}}'\right)\boldsymbol{y}\right\|^2 + \lambda\sum_{m=1}^M \|\boldsymbol{L}_m\|_F^2$$
Optimization is performed via L-BFGS with early stopping; if an optimization run fails (e.g., test $R^2 < 0.1$), it is automatically refit with $\lambda=10^{-5}$. For the tabular Regression Block experiments, training uses Adam with a constant learning rate of $10^{-3}$, weight decay $10^{-4}$, batch size 256, dropout 0.1, gradient clipping at norm 1.0, and up to 200 epochs with early stopping (patience 10 on a 15% validation split).

## Key Experimental Results

### Main Results
Evaluations were conducted across 8 standard UCI/OpenML tabular regression benchmarks under 5 random 80/20 splits (sample sizes capped at $N=5000$). Baselines include OLS, Random Forest, MLP, FT-Transformer, alongside the proposed 5-head Attention Regression and the single-layer Regression Block.

| Dataset | $N$ | $P$ | OLS | Random Forest | MLP | FT-Transformer | Att. Reg (Ours) | Reg. Block (Ours) |
|---|---|---|---|---|---|---|---|---|
| California | 5000 | 8 | 0.597 | 0.777 | 0.763 | 0.764 | 0.738 | **0.766** |
| Yacht | 308 | 6 | 0.562 | 0.979 | 0.970 | 0.988 | 0.958 | **0.989** |
| Energy | 768 | 8 | 0.913 | 0.996 | 0.994 | 0.994 | 0.995 | **0.995** |
| Concrete | 1030 | 8 | 0.624 | 0.892 | 0.895 | 0.898 | 0.837 | **0.907** |
| Airfoil | 1503 | 5 | 0.497 | 0.910 | 0.917 | 0.924 | 0.757 | **0.927** |
| Abalone | 4177 | 7 | 0.260 | 0.322 | 0.323 | 0.324 | 0.312 | **0.329** |
| Kin8nm | 5000 | 8 | 0.430 | 0.664 | 0.912 | 0.914 | 0.851 | **0.920** |
| Protein | 5000 | 9 | 0.285 | 0.521 | 0.486 | 0.426 | 0.361 | **0.455** |

### Ablation Study
Appendix E presents a systematic 10-configuration ablation grid examining polynomial expansion, PCA compression, softmax attention, depth, and parameter budget:

| Config | Variant Description | Mean $R^2$ | Params ($P=8$) | Key Observations |
|---|---|---|---|---|
| A0 | Baseline FT-Transformer (3 blocks, $d=64$) | 0.779 | 101,697 | Standard multi-head self-attention tabular baseline |
| A1 | A0 + degree-2 polynomial inputs | 0.773 | 106,305 | Polynomial inputs are redundant for FT-T, causing slight degradation |
| A2 | Regression Block w/o polynomial expansion | 0.572 | 21,697 | Severe drop (-0.215), showing explicit cross-features drive performance |
| A3 | Regression Block w/o PCA compression | 0.773 | 173,249 | Params jump 5.7x while accuracy dips slightly (-0.013); PCA saves compute |
| A4 | Softmax attention restored into 1-block skeleton | 0.669 | 34,177 | 1-block softmax collapses (-0.117); regression head is far superior shallowly |
| A5 | FT-Transformer narrowed to RB budget | 0.772 | 33,013 | 3-block narrow softmax holds (0.772), showing budget alone is not the cause |
| A6 | Regression Block stacked to 3 blocks | 0.772 | 89,921 | Stacking degrades performance (-0.015), consistent with operator idempotence |
| A7 | Regression Block widened to FT-T budget | 0.787 | 101,249 | Widening yields negligible gain (+0.001); compact single block is saturated |
| RB | Full proposed Regression Block | **0.786** | 30,401 | Outperforms FT-Transformer across all 8 datasets at ~30% parameter count |
| T | Trimmed config (no FFN, 50 PCA components) | 0.774 | 7,489 | Operates at 7.4% of FT-T parameters, lagging by only 0.005 in mean $R^2$ |

### Key Findings
- **Polynomial Expansion Drives Non-Linearity**: Removing the polynomial expansion (A2) incurs the largest penalty across all configurations ($-0.215$, $p < 0.001$). The magnitude of this loss correlates strongly with the gap between Random Forest and OLS (rank correlation 0.74), confirming that explicit feature interaction stands in directly for attention.
- **Superiority of Regression in Shallow Architectures**: Placing a softmax head back into the Regression Block's single-block skeleton (A4) causes mean $R^2$ to plunge to 0.669. This demonstrates that explicit regression with ridge warm-starting is vastly more effective than softmax attention when operating with low layer depth.
- **Asymmetric Response to Stacking**: While softmax attention requires deep stacks to build representational capacity (0.779 at 3 blocks vs. 0.669 at 1 block), the Regression Block performs best as a single block (0.786), degrading when stacked to 3 layers (0.772), echoing the idempotent projection property of least squares.
- **Statistically Significant Efficiency**: The Regression Block leads FT-Transformer on all 8 datasets (sign test $p = 0.008$), yielding an average paired difference of $+0.0070$ across 40 dataset/split evaluations ($p = 0.009$).

## Highlights & Insights
- **OLS Reinterpreted as a Geometric Retrieval System**: Demystifies the connection between linear regression and attention mechanisms by proving that out-of-sample least-squares predictions are inner-product similarity weighted averages in an orthonormal factor space.
- **The Trade-Off of Softmax Non-Negativity**: Clarifies the structural penalty imposed by the softmax simplex constraint, which strips away the signed, negative-weight cancellation inherent in linear least squares.
- **Highly Efficient Plug-and-Play Regression Block**: Offers a practical architectural paradigm for tabular modeling: explicitly expanding feature interactions, compressing them with unsupervised PCA, and warm-starting linear layers with ridge regression outperforms multi-layer attention while cutting parameter counts by 70%.

## Limitations & Future Work
- **Quadratic Growth with Input Dimension**: Pairwise polynomial expansion grows at $O(P^2)$. In very high-dimensional settings (e.g., 40+ dimensions as tested in Appendix F), computing cross-features and fitting full-scale PCA becomes memory and computationally demanding.
- **Local Nature of the Equivalence in Deep Transformers**: The strict algebraic equivalence to OLS holds exactly only for a single restricted attention module without intervening non-linear activations. In deep networks interleaved with LayerNorm and MLPs, the regression interpretation applies conditionally to the local representations entering each block rather than globally end-to-end.
- **Pseudo-Out-of-Sample Information Leakage in Time Series**: As analyzed in Appendix A.4, while causal masking prevents attention weights from directly referencing future timesteps, evaluating similarities through an empirical covariance matrix estimated over the full sequence still induces subtle leakage, preventing it from fully replacing recursive estimation.

## Related Work & Insights
- **vs. Kernel Methods & Representer Theorem**: While the representer theorem frames regularized solutions as linear combinations of kernel inner products, the dual coefficients remain abstract weights. This paper shows that unmodified OLS directly computes inner products in an orthonormalized predictor space governed by the sample precision matrix.
- **vs. In-Context Learning Regression (Garg et al. / von Oswald et al.)**: Prior studies demonstrate that deep Transformers trained on regression tasks emulate gradient descent or ridge estimators. This paper reverses the perspective, showing that the core prediction rule of least squares is itself an attention mechanism, explaining why Transformers naturally master regression.
- **vs. FT-Transformer**: FT-Transformer uses multi-layer self-attention to implicitly learn feature interactions. The Regression Block explicitly computes degree-2 polynomial interactions and compresses them via PCA, replacing multi-head attention with explicit regression and outperforming the baseline with fewer parameters and lower depth.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a foundational, elegant algebraic equivalence between classical OLS and attention mechanisms.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 96 synthetic conditions, 8 tabular benchmarks, and 10 systematic ablation configurations with paired statistical tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition bridging econometrics and modern deep learning.
- Value: ⭐⭐⭐⭐⭐ Delivers both fundamental conceptual clarity and a highly practical, parameter-efficient architecture for tabular modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Progressive Memory Transformer: Memory-Aware Attention for Time-Series](https://en.papernotes.org/NeurIPS2026/time_series/progressive_memory_transformer_memory-aware_attention_for_time-series/)
- [\[NeurIPS 2026\] CVTA: Cross-Variable Temporal Attention for Multivariate Irregular Time Series Prediction](https://en.papernotes.org/NeurIPS2026/time_series/cvta_cross_variable_temporal_attention_for_multivariate_irregular_time_series_pr/)
- [\[ICML 2025\] Customizing the Inductive Biases of Softmax Attention using Structured Matrices](../../ICML2025/time_series/customizing_the_inductive_biases_of_softmax_attention_using_structured_matrices.md)
- [\[ICLR 2026\] Local Geometry Attention for Time Series Forecasting under Realistic Corruptions](../../ICLR2026/time_series/local_geometry_attention_for_time_series_forecasting_under_realistic_corruptions.md)
- [\[CVPR 2025\] FLAVC: Learned Video Compression with Feature Level Attention](../../CVPR2025/time_series/flavc_learned_video_compression_with_feature_level_attention.md)

</div>

<!-- RELATED:END -->
