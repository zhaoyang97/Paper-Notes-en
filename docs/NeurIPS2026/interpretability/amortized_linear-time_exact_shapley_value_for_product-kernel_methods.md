---
title: >-
  [Paper Note] Amortized Linear-time Exact Shapley Value for Product-Kernel Methods
description: >-
  [NeurIPS 2026][Interpretability][Shapley values] PKeX-Shapley introduces a distribution-free neutral-factor removal operator and a prefix-suffix elementary symmetric polynomial recursion to evaluate exact Shapley values for all d features in O(d^2 n) overall time (amortized linear time per feature), extending to exact MMD and HSIC statistical discrepancy attributions.
tags:
  - "NeurIPS 2026"
  - "Interpretability"
  - "Shapley values"
  - "product-kernel methods"
  - "elementary symmetric polynomials"
  - "MMD"
  - "HSIC"
content_hash: 6879ce38403aa9bd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/amortized_linear-time_exact_shapley_value_for_product-kernel_methods/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/amortized_linear-time_exact_shapley_value_for_product-kernel_methods/) for clean math rendering, diagrams, and cross-venue search.

# Amortized Linear-time Exact Shapley Value for Product-Kernel Methods

**Conference**: NeurIPS 2026  
**arXiv**: [2505.16516](https://arxiv.org/abs/2505.16516)  
**Code**: [https://anonymous.4open.science/r/PKeX-Shapley-B1C0/](https://anonymous.4open.science/r/PKeX-Shapley-B1C0/)  
**Area**: Interpretability  
**Keywords**: Shapley values, product-kernel methods, elementary symmetric polynomials, interpretability, statistical discrepancy attribution  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/amortized_linear-time_exact_shapley_value_for_product-kernel_methods/](https://en.papernotes.org/NeurIPS2026/interpretability/amortized_linear-time_exact_shapley_value_for_product-kernel_methods/)  

## TL;DR

PKeX-Shapley exploits the multiplicative structure of product kernels to define a parameter-free removal operator, computing exact Shapley values for all $d$ features jointly in $\mathcal{O}(d^2 n)$ total time (amortized linear time per feature) via prefix-suffix elementary symmetric polynomial recursions, and generalises to MMD and HSIC attribution.

## Background & Motivation

Kernel methods are foundational across machine learning and statistics owing to their flexibility, theoretical guarantees, and universal approximation capabilities in reproducing kernel Hilbert spaces (RKHS). They underpin high-stakes applications ranging from non-linear regression and classification to two-sample hypothesis testing, independence testing, and causal discovery. However, the black-box nature of kernel decision functions has historically hindered their deployment in safety-critical domains where rigorous interpretability is mandatory. Shapley values from cooperative game theory offer the premier axiomatic attribution framework, satisfying efficiency, symmetry, dummy player, and linearity properties.

Translating Shapley values to machine learning involves two fundamental obstacles. First, defining an effective value function typically requires simulating absent features through interventional or observational distributions. Both demand background sampling or density estimation, introducing high empirical variance and arbitrary background dependencies; even kernel-specialized methods like RKHS-SHAP fall back on regression-based sampling approximations. Second, exact evaluation mandates computing marginal contributions over all $2^d$ feature coalitions, which is computationally intractable for $d > 20$, while Monte Carlo and regression approximations suffer from substantial estimation errors that compound rapidly with dimensionality.

Product kernels—including isotropic and anisotropic RBF kernels, Laplacian kernels, and Cauchy kernels—are widely used in practice and retain universality. The authors recognize that their coordinate-wise factorization offers a unique mathematical opening to circumvent both hurdles simultaneously. **Core Idea: leverage the intrinsic multiplicative factorization of product kernels to formulate a distribution-free neutral-factor removal operator that induces a closed-form functional decomposition, and exploit a prefix-suffix generating polynomial dynamic programming scheme to evaluate exact Shapley values for all $d$ features jointly in amortized linear time per feature.**

## Method

### Overall Architecture

PKeX-Shapley targets learning models of the form $f(\boldsymbol{x}) = \sum_{i=1}^n \alpha_i k(\mathbf{X}^{(i)}, \boldsymbol{x})$ where $k$ is a product kernel. The attribution pipeline consists of three stages: first, defining a parameter-free, sample-free value function via the neutral-factor removal operator ($k_j \mapsto 1$); second, reformulating single-feature marginal contributions as weighted sums of elementary symmetric polynomials (ESPs) over leave-one-out kernel vectors; third, using coupled forward prefix and backward suffix dynamic programming recursions to evaluate all $d$ feature attributions jointly in $\mathcal{O}(d^2 n)$ total operations with guaranteed numerical stability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input model and instance<br/>Test point x, training data X, coefficients α"] --> B["Neutral-factor removal operator<br/>Extract 1D kernel vectors z_i = k_i(X_i, x_i)"]
    B --> C["Forward prefix polynomial recursion<br/>Build prefix coefficient table Γ_j,t"]
    B --> D["Backward suffix weighted recursion<br/>Build suffix aggregation table G_j,t"]
    C --> E["Prefix-suffix bilinear aggregation<br/>Dual dot product sum_t Γ_j-1,t ⊙ G_j+1,t"]
    D --> E
    E --> F["Exact Shapley values for all features<br/>O(dn) per feature, O(d^2 n) overall"]
```

### Key Designs

**1. Neutral-Factor Removal Operator and Closed-Form Functional Decomposition**

Traditional attribution methods simulate missing features via marginal expectations or conditional distributions, requiring background reference samples and numerical integration. For product kernels $k(\boldsymbol{x}, \boldsymbol{x}') = \prod_{j \in \mathcal{D}} k_j(x_j, x'_j)$, the paper introduces the canonical neutral-factor removal operator: removing a feature subset $\mathcal{T}$ replaces each coordinate kernel factor $k_j$ ($j \in \mathcal{T}$) with the multiplicative identity $1$. Under the canonical additive decomposition framework of Gevaert & Saeys, this operator uniquely defines the functional decomposition $f_{\mathcal{S}}(\boldsymbol{x}_{\mathcal{S}}) = \sum_{i=1}^n \alpha_i \prod_{j \in \mathcal{S}} (k_j(x_j, X_{i,j}) - 1)$ via Möbius inversion. The resulting value function possesses an exact, closed form:
$$v_{\boldsymbol{x}}(\mathcal{S}) = \boldsymbol{\alpha}^\top k_{\mathcal{S}}(\mathbf{X}_{\mathcal{S}}, \boldsymbol{x}_{\mathcal{S}}) - f_\emptyset$$
where $f_\emptyset = \sum_{i=1}^n \alpha_i$ is a constant that cancels in all marginal differences $v_{\boldsymbol{x}}(\mathcal{S} \cup \{j\}) - v_{\boldsymbol{x}}(\mathcal{S})$. Crucially, this value function is parameter-free, requires no background sampling or density estimation, and evaluates in $\mathcal{O}(|\mathcal{S}| \cdot n)$ time.

**2. Polynomial Formulation via Newton's Identities**

Under the neutral-factor value function, the marginal contribution of feature $j$ to coalition $\mathcal{S}$ factorizes as $\boldsymbol{\alpha}^\top [ (k_j(\mathbf{X}_j, x_j) - \mathbf{1}) \odot k_{\mathcal{S}}(\mathbf{X}_{\mathcal{S}}, \boldsymbol{x}_{\mathcal{S}}) ]$. Letting $\boldsymbol{z}_i = k_i(\mathbf{X}_i, x_i) \in \mathbb{R}^n$ and $\mathcal{Z}_{-j} = \{\boldsymbol{z}_1, \dots, \boldsymbol{z}_d\} \setminus \{\boldsymbol{z}_j\}$, the sum of kernel terms over all coalitions of fixed cardinality $|\mathcal{S}|=q$ corresponds to the degree-$q$ elementary symmetric polynomial $e_q(\mathcal{Z}_{-j})$. Using Newton's identities, $e_q$ can be computed recursively from the power-sum vectors $p_r(\mathcal{Z}_{-j}) = \sum_{\boldsymbol{z} \in \mathcal{Z}_{-j}} \boldsymbol{z}^r$:
$$e_q(\mathcal{Z}_{-j}) = \frac{1}{q} \sum_{r=1}^q (-1)^{r-1} e_{q-r}(\mathcal{Z}_{-j}) \odot p_r(\mathcal{Z}_{-j})$$
The exact Shapley value for feature $j$ is thus given in closed form by:
$$\phi_j^{\boldsymbol{x}} = \boldsymbol{\alpha}^\top \left( (\boldsymbol{z}_j - \mathbf{1}) \odot \sum_{q=0}^{d-1} \mu(q) e_q(\mathcal{Z}_{-j}) \right)$$
where $\mu(q) = \frac{q!(d-q-1)!}{d!}$ are the Shapley combinatorial weights. This reduces the complexity of evaluating a single feature from $\mathcal{O}(2^d n)$ to quadratic $\mathcal{O}(d^2 n)$.

**3. Prefix-Suffix Generating Polynomials and Amortized Linear Complexity**

Computing each feature independently would cost $\mathcal{O}(d^3 n)$ and recompute redundant intermediate terms. The paper structures the leave-one-out generating polynomial $p_{-j}(s) = \bigodot_{i \neq j} (\mathbf{1} + \boldsymbol{z}_i s)$ by factoring it into prefix and suffix polynomials: $p_{j-1}^{\mathrm{pref}}(s) = \sum_{t=0}^{j-1} \mathbf{\Gamma}_{j-1,t} s^t$ and $p_{j+1}^{\mathrm{suf}}(s) = \sum_{u=0}^{d-j} \mathbf{R}_{j+1,u} s^u$. Absorbing the Shapley weights into the suffix polynomial yields aggregated quantities $\mathbf{G}_{j+1,t} = \sum_{u=0}^{d-j} \mu(t+u) \mathbf{R}_{j+1,u}$, turning the weighted ESP sum into a compact bilinear dot product:
$$\sum_{q=0}^{d-1} \mu(q) e_q(\mathcal{Z}_{-j}) = \sum_{t=0}^{j-1} \mathbf{\Gamma}_{j-1,t} \odot \mathbf{G}_{j+1,t}$$
The prefix table $\mathbf{\Gamma}$ and aggregated suffix table $\mathbf{G}$ satisfy simple dynamic programming relations:
$$\mathbf{\Gamma}_{j,t} = \mathbf{\Gamma}_{j-1,t} + \boldsymbol{z}_j \odot \mathbf{\Gamma}_{j-1,t-1}, \quad j = 1,\dots,d$$
$$\mathbf{G}_{j,t} = \mathbf{G}_{j+1,t} + \boldsymbol{z}_j \odot \mathbf{G}_{j+1,t+1}, \quad j = d,\dots,1$$
Both tables of size $d \times d \times n$ are computed in $\mathcal{O}(d^2 n)$ time and space, after which each Shapley value is extracted in $\mathcal{O}(dn)$ operations. This yields an overall cost of $\mathcal{O}(d^2 n)$ for all $d$ features, or amortized $\mathcal{O}(dn)$ per feature. Unlike interpolation-based TreeSHAP adaptations or FFT/Chebyshev approaches—which fail catastrophically for $d > 40$ due to exponential conditioning of Vandermonde matrices and phase cancellation—this recursion uses solely additions and element-wise multiplications, preserving numerical stability up to $d = 1000$.

**4. Extension to Kernel Statistical Discrepancies (MMD and HSIC)**

The framework naturally extends beyond supervised prediction to key statistical measures:
- **Maximum Mean Discrepancy (MMD)**: For comparing distributions $\mathbb{P}$ and $\mathbb{Q}$, setting $k_q \mapsto 1$ yields an exact decomposition of empirical $\widehat{\mathrm{MMD}}^2$. The marginal difference factorizes into $(k_q - 1)$ and leave-one-out ESPs, producing closed-form Shapley values $\phi_q^{\mathrm{MMD}}$ that isolate the variables driving distributional drift or two-sample rejection.
- **Hilbert-Schmidt Independence Criterion (HSIC)**: For dependence testing $\mathrm{tr}(\mathbf{K}\mathbf{H}\mathbf{L}\mathbf{H}) / (n-1)^2$ with product kernel $\mathbf{K} = \bigodot_{j=1}^d \mathbf{K}_j$, setting absent kernel matrices to the identity $\mathbf{K}_j \mapsto \mathbf{1}\mathbf{1}^\top$ yields the exact recursive attribution $\phi_j^{\mathrm{HSIC}} = \frac{1}{(n-1)^2} \mathrm{tr}\left( \mathbf{H}\mathbf{L}\mathbf{H} \left( (\mathbf{K}_j - \mathbf{1}\mathbf{1}^\top) \odot \sum_{q=0}^{d-1} \mu(q) E_q(\mathcal{K}_{-j}) \right) \right)$, providing a principled global feature selection metric.

### A Worked Example

Consider a $d=3$ feature model for an instance $\boldsymbol{x}$ with 1D kernel evaluations $\boldsymbol{z}_1, \boldsymbol{z}_2, \boldsymbol{z}_3 \in \mathbb{R}^n$:
1. **Initialization**: Set $\mu(0) = \frac{0!2!}{3!} = \frac{1}{3}$, $\mu(1) = \frac{1!1!}{3!} = \frac{1}{6}$, $\mu(2) = \frac{2!0!}{3!} = \frac{1}{3}$. Boundary states are $\mathbf{\Gamma}_{0,0} = \mathbf{1}$ and $\mathbf{G}_{4,t} = \mu(t)\mathbf{1}$.
2. **Forward Pass ($\mathbf{\Gamma}$)**:
    - For $j=1$: $\mathbf{\Gamma}_{1,0} = \mathbf{1}$, $\mathbf{\Gamma}_{1,1} = \boldsymbol{z}_1$.
    - For $j=2$: $\mathbf{\Gamma}_{2,0} = \mathbf{1}$, $\mathbf{\Gamma}_{2,1} = \boldsymbol{z}_1 + \boldsymbol{z}_2$, $\mathbf{\Gamma}_{2,2} = \boldsymbol{z}_1 \odot \boldsymbol{z}_2$.
3. **Backward Pass ($\mathbf{G}$)**:
    - For $j=3$: $\mathbf{G}_{3,0} = \frac{1}{3}\mathbf{1} + \frac{1}{6}\boldsymbol{z}_3$, $\mathbf{G}_{3,1} = \frac{1}{6}\mathbf{1} + \frac{1}{3}\boldsymbol{z}_3$.
    - For $j=2$: $\mathbf{G}_{2,0} = \mathbf{G}_{3,0} + \boldsymbol{z}_2 \odot \mathbf{G}_{3,1} = \frac{1}{3}\mathbf{1} + \frac{1}{6}\boldsymbol{z}_3 + \boldsymbol{z}_2 \odot (\frac{1}{6}\mathbf{1} + \frac{1}{3}\boldsymbol{z}_3)$.
4. **Evaluating Feature $j=2$**:
    - Extract prefix $\mathbf{\Gamma}_1$ and suffix $\mathbf{G}_3$, summing over $t \in \{0, 1\}$:
     $$\mathbf{\Gamma}_{1,0} \odot \mathbf{G}_{3,0} + \mathbf{\Gamma}_{1,1} \odot \mathbf{G}_{3,1} = \frac{1}{3}\mathbf{1} + \frac{1}{6}(\boldsymbol{z}_1 + \boldsymbol{z}_3) + \frac{1}{3}\boldsymbol{z}_1 \odot \boldsymbol{z}_3$$
    - Multiply by $(\boldsymbol{z}_2 - \mathbf{1})$ and take the inner product with $\boldsymbol{\alpha}$ to obtain $\phi_2^{\boldsymbol{x}}$ directly without exploring subsets.

### Loss & Training

PKeX-Shapley operates as a post-hoc explainer on trained kernel models:
- **Support Vector Machines (SVM)**: Optimized using Optuna across 5-fold cross-validation over 100 trials, with log-uniform searches for penalty parameter $C \in [10^{-5}, 10^5]$ and RBF bandwidth $\gamma \in [10^{-5}, 10^3]$.
- **Gaussian Process (GP) Regression**: Optimized via 5-fold cross-validation with an RBF kernel $C(1.0) \times \mathrm{RBF}(1.0)$, optimizing length-scales via marginal likelihood maximization.
- **MMD & HSIC Setups**: Kernel bandwidths were selected using the median heuristic rule.

## Key Experimental Results

### Main Results

Evaluations were performed on a 24-core CPU with 16GB RAM. The authors assessed numerical stability and efficiency across dimensions $d \in [10, 1000]$ on synthetic regression datasets ($n=500$), measuring Shapley efficiency sum error $\mathbb{E}[|\sum_j \phi_j - (f(x) - v(\emptyset))|]$ and wall-clock execution time (seconds) across 5 trials.

| Dimension $d$ | PKeX-Shapley Error | PKeX-Shapley Time (s) | FFT Error | FFT Time (s) | Chebyshev Error | Chebyshev Time (s) |
|---|---|---|---|---|---|---|
| $d = 10$ | $2.26 \times 10^{-12}$ | $1.22 \times 10^{-3}$ | $4.83 \times 10^{-12}$ | $1.55 \times 10^{-3}$ | $4.35 \times 10^{-10}$ | $1.38 \times 10^{-3}$ |
| $d = 20$ | $1.14 \times 10^{-12}$ | $2.88 \times 10^{-3}$ | $2.07 \times 10^{-9}$ | $4.13 \times 10^{-3}$ | $2.61 \times 10^{-4}$ | $2.71 \times 10^{-3}$ |
| $d = 30$ | $1.01 \times 10^{-12}$ | $4.78 \times 10^{-3}$ | $1.03 \times 10^{-6}$ | $6.94 \times 10^{-3}$ | $1.70 \times 10^{2}$ | $4.52 \times 10^{-3}$ |
| $d = 50$ | $3.64 \times 10^{-13}$ | $1.05 \times 10^{-2}$ | $9.77 \times 10^{-3}$ | $1.68 \times 10^{-2}$ | $2.77 \times 10^{10}$ | $9.89 \times 10^{-3}$ |
| $d = 70$ | $4.55 \times 10^{-13}$ | $1.81 \times 10^{-2}$ | $8.15 \times 10^{0}$ | $2.97 \times 10^{-2}$ | $2.99 \times 10^{16}$ | $1.79 \times 10^{-2}$ |
| $d = 100$ | $1.07 \times 10^{-12}$ | $3.38 \times 10^{-2}$ | $5.28 \times 10^{7}$ | $5.55 \times 10^{-2}$ | $1.53 \times 10^{22}$ | $3.20 \times 10^{-2}$ |
| $d = 200$ | $5.46 \times 10^{-13}$ | $1.18 \times 10^{-1}$ | $8.60 \times 10^{27}$ | $2.19 \times 10^{-1}$ | $3.93 \times 1045$ | $1.15 \times 10^{-1}$ |
| $d = 500$ | $2.50 \times 10^{-13}$ | $6.98 \times 10^{-1}$ | $3.57 \times 10^{85}$ | $1.71 \times 10^{0}$ | $1.10 \times 10^{102}$ | $9.61 \times 10^{-1}$ |
| $d = 1000$ | $1.73 \times 10^{-12}$ | $2.65 \times 10^{0}$ | $2.90 \times 10^{183}$ | $1.36 \times 10^{1}$ | $3.72 \times 10^{199}$ | $3.75 \times 10^{0}$ |

### Ablation & Downstream Verification

For global feature selection via HSIC, the top 20% ranked features were selected to train a Gaussian Process with an RBF kernel across 7 benchmark datasets. Five-fold cross-validation performance is reported (Accuracy $\uparrow$ for classification, MAPE $\downarrow$ for regression).

| Method | sonar (Acc $\uparrow$) | Wisconsin (Acc $\uparrow$) | ionosphere (Acc $\uparrow$) | breast cancer (MAPE $\downarrow$) | skillcraft (MAPE $\downarrow$) | sml (MAPE $\downarrow$) | parkinson (MAPE $\downarrow$) |
|---|---|---|---|---|---|---|---|
| **PKeX-Shapley** | $0.808 \pm 0.030$ | $\mathbf{0.909 \pm 0.015}$ | $0.878 \pm 0.036$ | $\mathbf{0.850 \pm 0.010}$ | $\mathbf{1.000 \pm 0.020}$ | $0.999 \pm 0.001$ | $\mathbf{0.125 \pm 0.022}$ |
| HSICLasso | $0.808 \pm 0.044$ | $0.884 \pm 0.010$ | $0.912 \pm 0.035$ | $1.000 \pm 0.080$ | $2.175 \pm 0.429$ | $1.354 \pm 0.726$ | $1.170 \pm 0.269$ |
| Mutual Info (MI) | $\mathbf{0.875 \pm 0.053}$ | $0.900 \pm 0.015$ | $\mathbf{0.937 \pm 0.023}$ | $1.000 \pm 0.080$ | $1.134 \pm 0.099$ | $\mathbf{0.196 \pm 0.071}$ | $0.214 \pm 0.004$ |
| Lasso | $0.842 \pm 0.038$ | $0.900 \pm 0.024$ | $0.932 \pm 0.021$ | $1.000 \pm 0.080$ | $1.821 \pm 0.680$ | $1.000 \pm 0.000$ | $1.000 \pm 0.000$ |
| K-Best | $0.779 \pm 0.040$ | $\mathbf{0.909 \pm 0.015}$ | $0.869 \pm 0.018$ | $1.000 \pm 0.080$ | $1.134 \pm 0.099$ | $0.257 \pm 0.086$ | $1.018 \pm 0.076$ |
| Tree Ensemble | $0.837 \pm 0.059$ | $0.887 \pm 0.033$ | $0.926 \pm 0.031$ | $1.000 \pm 0.080$ | $2.175 \pm 0.429$ | $1.000 \pm 0.000$ | $0.214 \pm 0.004$ |

### Key Findings

- **Extreme Numerical Robustness**: Whereas FFT- and Chebyshev-based interpolations suffer exponential error blowup beyond $d = 30$–$50$ due to ill-conditioned Vandermonde systems and alternating complex phase cancellations, PKeX-Shapley maintains near machine precision ($\approx 10^{-12}$) up to $d = 1000$.
- **Decisive Speedup over Sampling**: In 50-dimensional non-linear settings, sampling baselines (Kernel SHAP, RKHS-SHAP, GEMFIX) require roughly 30 seconds per instance even with only 500 coalition samples, while suffering severe degradation in active-feature recovery on complex targets (e.g., degree-10 polynomial or exponential). PKeX-Shapley computes exact values in $\approx 2$ seconds per instance with zero sampling error.
- **Superior Global Feature Selection**: PKeX-Shapley outperforms the tailored HSICLasso benchmark on 5 out of 7 datasets, demonstrating consistently lower error and smaller variance across regression tasks.

## Highlights & Insights

- **Algebraic Synergy with Game Theory**: Rather than viewing kernel non-linearity as an obstacle to exact Shapley attribution, the paper demonstrates that product kernels' multiplicative identity ($1$) provides a natural neutral removal element, reconciling kernel methods directly with canonical ANOVA functional decompositions.
- **Amortized Bilinear Dual DP**: By folding the Shapley combinatorial weights into the backward suffix DP table, evaluating all $d$ leave-one-out coalitions reduces to a bilinear dot product between forward prefix and backward suffix coefficients, dropping total complexity from $\mathcal{O}(d^3 n)$ to $\mathcal{O}(d^2 n)$.
- **Beyond Prediction to Statistical Testing**: The extension of Shapley attribution to MMD and HSIC creates a unified framework for identifying which specific covariates drive distributional discrepancy (covariate shift) and statistical dependence.

## Limitations & Future Work

- **Restricted to Product Kernels**: The formulation fundamentally relies on product factorization across dimensions (e.g., coordinate RBF, Laplacian); it cannot be directly applied to kernels with full covariance matrices (such as Mahalanobis kernels) or non-separable graph kernels.
- **First-Order Attributions Only**: The present dynamic programming scheme is established for main-effect Shapley values; generalizing the prefix-suffix recursion to higher-order Shapley-Taylor interaction indices remains an open challenge.
- **Lack of Stochastic Moment Bounds**: Unlike FANOVA GPs, product kernels lack component orthogonality, making exact polynomial-time computation of higher-order posterior variances of Shapley values challenging.

## Related Work & Insights

- **vs RKHS-SHAP (Chau et al., 2022)**: RKHS-SHAP utilizes conditional kernel mean embeddings for generic RKHS functions, but relies on regression-based coalition sampling to estimate Shapley values; PKeX-Shapley achieves closed-form exact attributions in amortized linear time without sampling.
- **vs TreeSHAP (Lundberg et al., 2020)**: Linear TreeSHAP leverages polynomial interpolation bounded by tree depth $D \ll d$; for kernel methods where polynomial degree equals $d-1$, interpolation becomes numerically singular, whereas PKeX-Shapley's purely additive DP remains stable up to $d=1000$.
- **vs FANOVA GP (Mohammadi et al., 2026)**: Mohammadi et al. derive closed-form stochastic attributions for FANOVA GPs with $\mathcal{O}(d^3 n)$ complexity across features; PKeX-Shapley lowers the total cost to $\mathcal{O}(d^2 n)$ via prefix-suffix aggregation.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ [First amortized linear-time exact Shapley algorithm for product-kernel methods, elegantly leveraging generating polynomial duality]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive verification up to $d=1000$, non-linear feature recovery comparisons, MMD two-sample testing, and 7-dataset feature selection]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous mathematical exposition with clear theorem proofs and clean recursive definitions]
- Value: ⭐⭐⭐⭐⭐ [Resolves a longstanding computational bottleneck in exact kernel explainability with high practical utility]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] How are Linear Representations Learned? Exact Solutions to the Dynamics of Abstract Concept Acquisition](https://en.papernotes.org/NeurIPS2026/interpretability/how_are_linear_representations_learned_exact_solutions_to_the_dynamics_of_abstra/)
- [\[NeurIPS 2026\] Generalized Priority-Aware Shapley Value](https://en.papernotes.org/NeurIPS2026/interpretability/generalized_priority_aware_shapley_value/)
- [\[ICML 2026\] ShaplEIG: Bayesian Experimental Design for Shapley Value Estimation](../../ICML2026/interpretability/shapleig_bayesian_experimental_design_for_shapley_value_estimation.md)
- [\[NeurIPS 2026\] Localizing Input Uncertainty Quantification for Large Language Models via Shapley Values](https://en.papernotes.org/NeurIPS2026/interpretability/localizing_input_uncertainty_quantification_for_large_language_models_via_s/)
- [\[ICLR 2026\] The Price of Amortized inference in Sparse Autoencoders](../../ICLR2026/interpretability/the_price_of_amortized_inference_in_sparse_autoencoders.md)

</div>

<!-- RELATED:END -->
