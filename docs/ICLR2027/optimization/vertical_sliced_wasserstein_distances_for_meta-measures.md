---
title: >-
  [Paper Note] Vertical Sliced Wasserstein Distances for Meta-Measures
description: >-
  [ICLR 2027][Optimization & Theory][Meta-Measures] Introduces Vertical Sliced Wasserstein (VSW), a scalable metric on distributions of distributions that projects inner measures via Gaussian-process test functions, eliminating inner optimal transport while achieving 2.3x-5.7x speedups over DSW.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Meta-Measures
  - Optimal Transport
  - Sliced Wasserstein Distance
date: 2026-12-19
content_hash: b2fa49c4f7da8655
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/) for clean math rendering, diagrams, and cross-venue search.

# Vertical Sliced Wasserstein Distances for Meta-Measures

**Conference**: ICLR 2027  
**arXiv**: [2610.20743](https://arxiv.org/abs/2610.20743)  
**OpenReview**: [https://openreview.net/forum?id=dyRAZ3n57Z](https://openreview.net/forum?id=dyRAZ3n57Z)  
**Area**: Optimization & Theory  
**Keywords**: Meta-Measures, Optimal Transport, Sliced Wasserstein Distance, Gaussian Process, Particle Gradient Flow  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/](https://en.papernotes.org/ICLR2027/optimization/vertical_sliced_wasserstein_distances_for_meta-measures/)  

## TL;DR
This paper introduces the Vertical Sliced Wasserstein (VSW) distance for distributions of distributions (meta-measures), projecting each inner measure to a scalar via Gaussian-process continuous test functions before applying one-dimensional outer optimal transport, yielding a true metric with dimension-free statistical rates, 2.3x-5.7x speedups over DSW across point-cloud, patch, and shape benchmarks, and an explicit particle gradient for optimization.

## Background & Motivation
Numerous machine learning problems involve distributions of distributions, formally modeled as meta-measures $\mathbb{P} \in \mathcal{P}(\mathcal{P}(\Omega))$: a dataset is a distribution over class-conditional distributions, a collection of 3D shapes is a distribution over point-cloud empirical measures, and similar hierarchical structures arise in document collections, single-cell populations, and mixture models. Comparing two meta-measures requires capturing variation both within each inner distribution and across the outer population. The canonical transport metric for this space is Wasserstein-over-Wasserstein (WoW) and its dataset-comparison counterpart OTDD, which uses inner Wasserstein distances as the ground cost of an outer optimal transport (OT) problem. Evaluating WoW directly is computationally prohibitive, however, because it solves many inner OT problems and suffers from the curse of dimensionality in statistical estimation at both the inner and outer levels.

To make meta-measure comparison tractable, recent methods extend slicing to $\mathcal{P}(\mathcal{P}(\Omega))$. Double-Sliced Wasserstein (DSW) first projects multivariate inner measures to 1D, builds quantile representations in $L^2([0,1])$, and applies a second functional slicing step; Busemann-based approaches slice along geodesics of Wasserstein space; and s-OTDD relies on moment-based projections. Although far cheaper than exact WoW, all of these methods still slice along the "horizontal" transport geometry of inner measures or surrogates thereof. They require per-distribution sorting and quantile construction or parametric surrogates, and leave theoretical gaps—Busemann projections are not yet known to distinguish general meta-measures, while moment projections require extra assumptions that moments uniquely determine the measures.

This paper takes a complementary dual perspective: rather than slicing along the displacement geometry of inner measures, it exploits the linear functional structure of $\mathcal{P}(\Omega) \subset C(\Omega)^*$ to compress each inner measure "vertically" into a single scalar expectation against a continuous test function, then compares the resulting scalar distributions via 1D Wasserstein distance. **Core idea: sample continuous test functions from a Gaussian process with a universal covariance kernel, map every inner measure to its scalar expectation, and average the 1D outer Wasserstein distance across slices—defining the Vertical Sliced Wasserstein (VSW) distance that avoids inner OT and quantile grids while preserving metricity, weak-topology metrization, and dimension-independent statistical convergence.**

## Method

### Overall Architecture
Given two empirical meta-measures on a compact metric space $\Omega \subset \mathbb{R}^d$ (each represented as a collection of empirical point clouds), VSW avoids inner OT and per-cloud sorting altogether. First, a shared random Fourier feature (RFF) basis maps all points of every inner measure into a fixed-dimensional feature space and averages them once per inner measure. Next, sampling Gaussian weights produces $L$ continuous test-function slices from $\mathrm{GP}(0, \kappa)$, compressing each inner measure to a single scalar per slice. Finally, for each slice the outer scalar sets are sorted to compute the closed-form 1D $p$-Wasserstein distance and averaged across slices. For optimization and generative modeling, local constancy of the sorting permutation combined with analytic test-function gradients yields an explicit particle gradient of empirical $\mathrm{VSW}_2^2$ to drive particle flows or train parametric generators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: two empirical meta-measures<br/>(collections of inner point clouds)"] --> B["Shared Random Fourier Feature Projection<br/>encode & average inner points once"]
    B --> C["Vertical Test-Function Slicing<br/>sample Gaussian weights for inner scalars"]
    C --> D["Outer 1D Quantile Matching & Hilbertian Kernels<br/>sort for closed-form 1D W_p & average"]
    D -->|distance evaluation & kernel methods| E["Output: VSW distance / characteristic kernel"]
    D -->|particle optimization & generation| F["Explicit Particle Gradient Flow<br/>backpropagate via sorting permutation"]
    F --> G["Output: updated particles / generator parameters"]
```

### Key Designs

**1. Vertical Test-Function Slicing: replacing inner optimal transport with dual linear functionals**

Horizontal slicing methods such as DSW and Busemann slicing operate along the spatial displacement geometry of inner measures, forcing per-distribution sorting or geodesic approximations. Grounded in Riesz-Markov duality on compact $\Omega$, VSW projects each inner measure $\mu \in \mathcal{P}(\Omega)$ against a continuous test function $f \in C(\Omega)$ via $P_f(\mu) := \int_\Omega f\,\mathrm{d}\mu$. Because this projection is affine along probability mixtures $(1-t)\mu_0 + t\mu_1$ rather than displacement interpolations, the authors term it "vertical." Drawing $f$ from a centered Gaussian process $\sigma = \mathrm{GP}(0, \kappa)$ with a continuous, positive definite, universal kernel $\kappa$ (such as the Gaussian RBF kernel), the order-$p$ Vertical Sliced Wasserstein distance is defined as:

$$\mathrm{VSW}_p(\mathbb{P}, \mathbb{Q}) := \left( \int_{C(\Omega)} \mathrm{W}_p^p\big((P_f)_\# \mathbb{P}, (P_f)_\# \mathbb{Q}\big) \,\mathrm{d}\sigma(f) \right)^{1/p}$$

Because every test function collapses an entire inner distribution to a scalar, outer comparison reduces to 1D Wasserstein distance on $\mathbb{R}$. Universality of $\kappa$ ensures that the RKHS $\mathcal{H}_\kappa$ is dense in $C(\Omega)$ and hence $\mathrm{supp}(\sigma) = C(\Omega)$; combining this with the Cramér-Wold theorem and Dynkin's $\pi$-$\lambda$ theorem proves that $\mathrm{VSW}_p$ is a genuine metric on $\mathcal{P}(\mathcal{P}(\Omega))$ for every $p \in [1, \infty)$ and metrizes weak convergence without additional moment or regularity assumptions on the meta-measures. Geometrically, VSW bridges kernel methods and optimal transport: on Dirac meta-measures it restricts exactly to scaled MMD ($\mathrm{VSW}_p(\delta_\mu, \delta_\nu) = c_p^{1/p}\mathrm{MMD}_\kappa(\mu, \nu)$), while on general meta-measures it is sandwiched between the MMD of intensity measures and Wasserstein-over-MMD, strictly separating meta-measures that share identical mean intensities but differ in outer structure.

**2. Shared Random Fourier Feature Projection: eliminating inner sorting with linear-time evaluation**

Sampling exact sample paths from an infinite-dimensional Gaussian process is impractical in high dimensions. For translation-invariant kernels $\kappa$ on $\Omega \subset \mathbb{R}^d$ with Bochner spectral measure $\tau_\kappa$, VSW approximates each slice using $R$ random Fourier features, $f_R(x) = \sqrt{2/R}\sum_{r=1}^R a_r \cos(\langle \omega_r, x \rangle + b_r)$ with $a_r \sim \mathcal{N}(0, 1)$, $\omega_r \sim \tau_\kappa$, and $b_r \sim \mathrm{Unif}[0, 2\pi]$. Drawing independent frequencies and phases for each of $L$ slices over meta-measures with at most $N$ inner distributions of $n$ points each costs $O(LNnRd + LN\log N)$.

To accelerate evaluation substantially, the practical implementation shares a single Fourier basis $(\omega_r, b_r)_{r=1}^R$ across all $L$ slices and resamples only the Gaussian weight vector $a \sim \mathcal{N}(0, I_R)$. Each inner measure's $R$-dimensional feature mean is computed once and reused across slices, reducing complexity to $O(NnRd + LNR + LN\log N)$ and avoiding the inner quantile construction required by DSW. The authors transparently note that conditioning on a finite basis yields a Gaussian-sliced Wasserstein distance between RFF mean embeddings in $\mathbb{R}^R$ (scaled by $\sqrt{R}$ for $p=2$), which is formally a pseudometric at finite $R$, whereas Karhunen-Loève truncations are proven to converge uniformly to the exact metric as $R \to \infty$.

**3. Outer 1D Quantile Matching & Hilbertian Kernels: characteristic meta-kernels and dimension-free rates**

On each slice, 1D optimal transport is given in closed form by the $L^p$ distance between quantile functions. For $p=2$, mapping a meta-measure $\mathbb{P}$ to its slice-wise quantile function $T(\mathbb{P})(f, u) := q_{(P_f)_\# \mathbb{P}}(u)$ defines an isometric embedding of $(\mathcal{P}(\mathcal{P}(\Omega)), \mathrm{VSW}_2)$ into the separable Hilbert space $L^2(C(\Omega) \times (0,1), \sigma \otimes \lambda)$. By Schoenberg's theorem and Bernstein's characterization of completely monotone functions, the kernel $K_{\gamma, \beta}(\mathbb{P}, \mathbb{Q}) = \exp(-\gamma \mathrm{VSW}_2(\mathbb{P}, \mathbb{Q})^\beta)$ is positive definite, continuous, universal, and characteristic on compact $(\mathcal{P}(\mathcal{P}(\Omega)), \text{weak})$ for all $\gamma > 0$ and $\beta \in (0, 2]$, enabling kernel two-sample testing and kernel machines directly over meta-measures.

Under the two-stage sampling model ($N$ outer draws of inner measures, each observed via $n$ samples), VSW achieves dimension-independent convergence exponents: $\mathbb{E}\,\mathrm{VSW}_p(\mathbb{P}, \widetilde{\mathbb{P}}_{N,n}) = O(N^{-1/(2p)} + n^{-1/2})$, alongside an $O(L^{-1/2})$ Monte Carlo error for the powered distance estimator $\widehat{\mathrm{VSW}}_L^p$. For $p=2$, the paper shows via a two-atom construction that the worst-case outer rate $N^{-1/4}$ is sharp, and proves that it improves to the parametric $N^{-1/2}$ rate whenever projected laws satisfy a finite density-regularity integral condition.

**4. Explicit Particle Gradient Flow: extending VSW to high-dimensional transport and hierarchical generation**

To optimize meta-measures directly, the authors fix a target empirical meta-measure $\mathbb{Q}$ and treat the support points $X = (x_{ij}) \in (\mathbb{R}^d)^{N \times n}$ of the source clouds as variables under $\mathcal{F}(X) := \mathrm{VSW}_2^2(\mathbb{P}_X, \mathbb{Q})$. Although 1D sorting is non-smooth in general, whenever $\kappa$ is characteristic and the inner clouds within the source and within the target are pairwise distinct as measures, the projected scalars are almost surely pairwise distinct under $\sigma$, making the optimal sorting permutation $\pi_f$ locally constant around $X$. Applying Borell-TIS moment bounds to construct an $L^1(\sigma)$-integrable dominating envelope justifies interchanging differentiation and expectation, yielding the explicit particle gradient:

$$\nabla_{x_{ij}} \mathcal{F}(X) = \frac{2}{Nn}\,\mathbb{E}_{f \sim \sigma}\!\left[\big(s_i(f) - t_{\pi_f(i)}(f)\big)\nabla f(x_{ij})\right]$$

where $s_i(f)$ and $t_k(f)$ are the scalar means of the source and target inner clouds under slice $f$, and $\nabla f_R(x)$ has a closed-form sine expression for RFF slices. This enables direct Euclidean particle flows $\dot{x}_{ij} = -\nabla_{x_{ij}}\mathcal{F}(X)$ on high-dimensional image clouds as well as end-to-end backpropagation through differentiable hierarchical generators $x_{ij} = g_\theta(z_i, \zeta_{ij})$.

### Loss & Training
Across all distance benchmarks, VSW uses the Gaussian RBF kernel whose bandwidth $\ell$ is set once per comparison via the median heuristic over 2,000 uniformly sampled points pooled from both meta-measures. Feature and slice budgets scale with the task: $R=128$ is used for dataset distances ($L \in [10^3, 10^4]$), point clouds ($L=2000$), and image patches ($L=2000$), while 1D local distance distributions in shape classification require only $L=100, R=16$. For the ImageNet particle gradient flow ($\Omega \subset \mathbb{R}^{12288}$, $N=5$ classes with $n=20$ images of size $64\times 64$ each), fresh slices ($L=8000, R=4096$) are drawn every step, gradients are rescaled by $Nn$, and particles are updated for 110,000 steps using heavy-ball momentum ($0.9$) under a two-phase bandwidth schedule (a large bandwidth first aligns cloud clusters before a smaller bandwidth resolves individual images, resetting momentum at the switch), completing in roughly 6 minutes on a single GPU. For 2D parametric generation (Checkerboard and 8-Gaussians), a lightweight MLP generator is trained directly with the empirical $\mathrm{VSW}_2^2$ loss.

## Key Experimental Results

### Main Results
On five shape classification benchmarks, each shape's pairwise distance matrix is represented as a meta-measure of 1D local distance distributions, evaluated via 3-NN accuracy over 1,000 random 25%/75% splits alongside mean CPU time per distance computation:

| Method | 2D Shapes Acc. / Time | Animals Acc. / Time | FAUST-500 Acc. / Time | FAUST-1000 Acc. / Time | MNIST-2000 Acc. / Time |
|--------|-----------------------|---------------------|-----------------------|------------------------|------------------------|
| **VSW (Ours)** | 97.7±2.6% / 0.35 ms | 99.0±1.3% / 0.34 ms | **39.0±5.5%** / 2.80 ms | 41.2±6.0% / **3.76 ms** | **96.5±3.4%** / **7.48 ms** |
| SQW | 99.4±1.2% / 0.93 ms | 99.3±1.0% / 0.95 ms | 37.5±5.5% / 6.51 ms | 40.8±6.0% / 10.15 ms | 86.0±4.3% / 18.46 ms |
| TLB | **100.0±0.2%** / 0.91 ms | **100.0±0.0%** / 0.97 ms | 36.7±5.6% / 40.96 ms | 40.2±6.0% / 163.06 ms | 95.5±3.3% / 653.84 ms |
| STLB | 98.5±2.0% / 0.99 ms | 99.0±1.3% / 1.00 ms | 35.2±5.5% / 10.01 ms | 38.4±5.9% / 10.65 ms | 82.2±3.8% / 18.36 ms |
| AE | 99.7±0.8% / **0.13 ms** | 97.9±1.8% / **0.13 ms** | 37.5±5.7% / **2.63 ms** | **42.0±5.9%** / 4.46 ms | 93.2±4.0% / 19.79 ms |
| GW | 99.7±0.6% / 3.1 ms | **100.0±0.0%** / 6.2 ms | 29.2±4.4% / 346.3 ms | 33.0±5.3% / 1824.7 ms | timeout |

Wall-clock runtime per single distance evaluation on 3D point-cloud distributions (662 ShapeNet test chairs vs. 662 PVD generated chairs, 2,048 points per cloud, single NVIDIA RTX A5000 GPU) and image-patch distributions (32 grayscale $64\times 64$ Perlin-noise images, 3,249 patches of size $8\times 8$ per image, CPU):

| Benchmark & Hardware | OT-NNA | Exact WoW | DSW (Vectorized) | VSW (Ours) | Speedup vs. DSW |
|----------------------|--------|-----------|------------------|------------|-----------------|
| ShapeNet Chairs Point Clouds (GPU) | 6077.65 s | 3094.22 s | 0.0709 ± 0.00017 s | **0.0125 ± 0.00003 s** | **5.7×** |
| Perlin-Noise Image Patches (CPU) | — | 669 s | 298 ms | **67 ms** | **4.4×** |

### Ablation Study
Ablation on the VSW-specific number of random Fourier features $R$ on FashionMNIST dataset distance (30 disjoint sub-dataset pairs evaluated for correlation against exact OTDD, mean±std over 5 independent draws) at matched slicing budgets $L = S = 10^3$ and $10^4$:

| Config (Slice Budget) | Pearson (↑) | Spearman (↑) | Time 5–10k (ms) | Time $10^4$ (ms) | Time $6\times 10^4$ (ms) |
|-----------------------|-------------|--------------|-----------------|------------------|--------------------------|
| VSW, $R=8$ ($10^3$) | 0.6030±0.0548 | 0.6015±0.0695 | 3.4 | 3.2 | 12.8 |
| VSW, $R=16$ ($10^3$) | 0.7931±0.0362 | 0.7750±0.0519 | 3.6 | 3.8 | 17.7 |
| VSW, $R=64$ ($10^3$) | 0.8044±0.0164 | 0.8174±0.0309 | 5.6 | 6.5 | 36.4 |
| **VSW, $R=128$ ($10^3$)** | 0.8413±0.0115 | 0.8575±0.0151 | 8.2 | 10.4 | 61.4 |
| VSW, $R=512$ ($10^3$) | 0.8730±0.0116 | 0.8878±0.0051 | 22.1 | 25.9 | 224.3 |
| VSW, $R=1024$ ($10^3$) | **0.8803±0.0049** | **0.8897±0.0117** | 54.9 | 75.5 | 401.0 |
| DSW ($10^3$) | 0.7215±0.0373 | 0.7356±0.0359 | 46.9 | 47.7 | 141.9 |
| s-OTDD ($10^3$) | 0.2813±0.1932 | 0.2948±0.1429 | 291.7 | 388.6 | 2403.4 |
| **VSW, $R=128$ ($10^4$)** | 0.8468±0.0080 | 0.8629±0.0095 | 25.8 | 27.2 | 79.0 |
| VSW, $R=512$ ($10^4$) | 0.8768±0.0070 | 0.8893±0.0116 | 84.3 | 82.3 | 289.0 |
| DSW ($10^4$) | 0.8396±0.0125 | 0.8385±0.0151 | 90.6 | 104.4 | 438.2 |
| s-OTDD ($10^4$) | 0.4897±0.0670 | 0.5305±0.0608 | 2955.9 | 3889.8 | 24193.5 |

### Key Findings
- **Clear sweet spot for $R$ and strong low-slice performance**: At $L=10^3$, VSW outperforms both DSW and s-OTDD in mean Pearson and Spearman correlations for every $R \ge 16$; increasing $R$ improves alignment with diminishing returns past $R=512$, making $R=128$ an effective trade-off (5.5× faster than DSW at $6\times 10^4$ samples and $10^4$ slices).
- **Runtime advantage widens on larger collections**: On shape classification, VSW runs 2.3–2.8× faster than SQW across all five datasets; on the largest benchmark (MNIST-2000), VSW achieves the highest accuracy (96.5%) in 7.48 ms, outperforming SQW (86.0%, 18.46 ms) and TLB (95.5%, 653.84 ms) while GW times out.
- **Faithful sensitivity and faster optimization convergence**: Across ModelNet-10 point-cloud perturbations (shape count, Gaussian noise, resolution) and Perlin-noise image patches (persistence and lacunarity), VSW closely tracks exact WoW and DSW trends. On 2D hierarchical generation (Checkerboard and 8-Gaussians), VSW reduces point-level $\mathrm{W}_2^2$ error faster in wall-clock time than DSW and MMDSW, and empirical scaling on Gaussian-mixture meta-measures for $d \in \{2, 10, 20, 50, 100\}$ confirms nearly dimension-invariant $L^{-1/2}$, $N^{-1/2}$, and $n^{-1}$ slopes.

## Highlights & Insights
- **Shifting from "horizontal" transport slicing to "vertical" dual slicing**: Treating inner probability measures as linear functionals on $C(\Omega)$ rather than geometric objects sliced via displacement interpolation collapses each inner distribution to one scalar in a single pass, removing inner OT and quantile grids without sacrificing metricity.
- **Unifying MMD and Wasserstein-over-Wasserstein in one Hilbertian metric**: VSW restricts identically to MMD on Dirac meta-measures yet preserves outer transport discrimination across non-trivial populations, while its $L^2$ quantile embedding for $p=2$ automatically yields a family of universal, characteristic kernels on $\mathcal{P}(\mathcal{P}(\Omega))$.
- **Amortized RFF projection paired with rigorous particle differentiation**: Hoisting the Fourier feature map outside the slice loop drops complexity from $O(LNnRd)$ to $O(NnRd + LNR)$, and the almost-sure no-ties proof legitimizes differentiating through 1D sorting, making VSW immediately usable as a differentiable loss for meta-measure flows, dataset distillation, and hierarchical generative models.

## Limitations & Future Work
- **Gap between theoretical GP slices and finite RFF practice**: As the authors explicitly note, random Fourier features lack a quantitative coupling bound translating uniform covariance convergence into sliced-distance error, and finite-$R$ shared-basis VSW is strictly a pseudometric on $\mathcal{P}(\mathcal{P}(\Omega))$. Likewise, minibatch gradients for parametric generators target the expected empirical minibatch objective rather than population $\mathrm{VSW}_2^2$, and gradient convergence remains unproved.
- **Sensitivity to kernel bandwidth in high dimensions**: While the median heuristic works reliably for offline comparisons, high-dimensional ImageNet particle flows require a manually designed two-phase bandwidth schedule to balance cluster alignment and image detail, and the sup-norm moment $\Lambda_p = \mathbb{E}_\sigma \|f\|_\infty^p$ entering statistical constants grows with domain diameter relative to bandwidth.
- **Scaling generative modeling and continuum flow theory**: Parametric generative modeling is only demonstrated on 2D toy distributions (Checkerboard and 8-Gaussians), leaving high-dimensional point-cloud or image hierarchical generation for future work; formulating a continuum WoW gradient flow for the VSW functional on $(\mathcal{P}(\mathcal{P}(\Omega)), \mathbb{W}_2)$ and proving discrete-scheme convergence also remain open.

## Related Work & Insights
- **vs DSW (Piening & Beinert, 2026)**: DSW first slices multivariate inner measures to 1D, constructs $L^2([0,1])$ quantile representations, and applies functional GP slicing; VSW applies test functions directly in the ambient space without inner slicing or quantile construction, achieving 2.3–5.7× speedups and substantially stronger OTDD correlation at low slice budgets.
- **vs s-OTDD (Nguyen et al., 2025) & Busemann Slicing (Bonet et al., 2025a)**: s-OTDD relies on moment projections requiring moment-determinacy assumptions, and Busemann slicing along Wasserstein geodesics is not yet proven to separate arbitrary meta-measures; VSW guarantees metricity and weak-topology metrization purely from kernel universality and markedly outperforms s-OTDD in OTDD correlation on FashionMNIST.
- **vs Hierarchical IPM (Catalano & Lavenant, 2024) & MMDSW (Bonet et al., 2025b)**: Hierarchical IPM also uses test functionals and attains an $N^{-1/2}$ outer rate, but requires solving an optimization problem over test functions; MMDSW builds an MMD with sliced-Wasserstein kernels. VSW requires no inner or functional optimization and converges faster in wall-clock time on parametric generation benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ A clean conceptual pivot from horizontal transport slicing to vertical dual test-function slicing with cohesive metric, kernel, and statistical theory.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers dataset distances, 3D point clouds, image patches, shape classification, high-dimensional image flows, and 2D generation, though high-dimensional parametric generation remains unexplored.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous proofs paired with refreshingly candid remarks on finite-RFF pseudometrics, sharp worst-case rates, and minibatch gradient bias.
- Value: ⭐⭐⭐⭐⭐ Combines true metricity, characteristic meta-kernels, dimension-free rates, and major runtime gains, making it a strong foundational tool for comparing and optimizing distributions of distributions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Statistical and Computational Guarantees of Kernel Max-Sliced Wasserstein Distances](../../ICML2025/optimization/statistical_and_computational_guarantees_of_kernel_max-sliced_wasserstein_distan.md)
- [\[ICLR 2027\] Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning](adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Mapping the Solution-Set Structure of Grokking on Latin Squares](mapping_the_solution-set_structure_of_grokking_on_latin_squares.md)
- [\[ICLR 2027\] Efficient Long-Horizon Learning for Learned Optimization](efficient_long-horizon_learning_for_learned_optimization.md)

</div>

<!-- RELATED:END -->
