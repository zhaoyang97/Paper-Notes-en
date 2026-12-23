---
title: >-
  [Paper Note] SPECTOR: Spectral Tree Operator Realization for Time-Series Priors
description: >-
  [ICLR 2027][Time Series][Time-Series Foundation Models] SPECTOR compiles compositional kernel trees into linear-time spectral, feature-space, and time-domain samplers for in-situ synthetic pretraining, achieving 74-91% win rates across 210 zero-shot forecasting tasks.
tags:
  - ICLR 2027
  - Time Series
  - Time-Series Foundation Models
  - Synthetic Pretraining
  - Compositional Kernel Priors
  - Spectral Tree Sampling
  - Zero-Shot Forecasting
date: 2026-12-19
content_hash: 8c0098d26ccda990
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/spector_spectral_tree_operator_realization_for_time-series_priors/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/spector_spectral_tree_operator_realization_for_time-series_priors/) for clean math rendering, diagrams, and cross-venue search.

# SPECTOR: Spectral Tree Operator Realization for Time-Series Priors

**Conference**: ICLR 2027  
**arXiv**: [2612.08457](https://arxiv.org/abs/2612.08457)  
**OpenReview**: [https://openreview.net/forum?id=0C0MWB7O7c](https://openreview.net/forum?id=0C0MWB7O7c)  
**Area**: Time Series  
**Keywords**: time-series foundation models, synthetic pretraining, compositional kernel priors, spectral tree sampling, zero-shot forecasting  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/spector_spectral_tree_operator_realization_for_time-series_priors/](https://en.papernotes.org/ICLR2027/time_series/spector_spectral_tree_operator_realization_for_time-series_priors/)  

## TL;DR
SPECTOR is a realization compiler for compositional time-series priors that compiles sum-product kernel expression trees directly into linear-time spectral, feature-space, and time-domain samplers without materializing covariance matrices, achieving 74-91% pairwise win rates across 6 forecasting architectures and 210 zero-shot univariate tasks while enabling bottleneck-free in-situ pretraining.

## Background & Motivation
Zero-shot time-series foundation models (TSFMs) must generalize across domains, sampling frequencies, and forecast horizons with frozen weights, which requires broad pretraining coverage. Public real-world time-series corpora remain far smaller than text corpora and are hard to scale due to licensing constraints, privacy risks, temporal leakage, and train-test contamination. Consequently, recent TSFMs rely heavily on synthetic series, with several efforts training entirely on simulated data. When synthetic trajectories are generated on demand during optimization—an approach the authors term *in-situ pretraining*—the pretraining distribution becomes a portable, versionable program rather than a static disk corpus, simplifying data lineage while allowing targeted iteration on observed failure modes.

Making in-situ pretraining practical at modern context lengths requires a generative prior that is simultaneously expressive and fast, yet existing generators sit on opposite sides of a sharp trade-off. Compositional Gaussian process (GP) generators such as KernelSynth and CauKer combine a compact vocabulary of base kernels via random sums and products to produce rich multiscale dynamics, but realizing them through dense $T \times T$ covariance factorization incurs $O(T^3)$ time and $O(T^2)$ memory, forcing offline generation of fixed corpora. Conversely, parametric state-space and structural simulators such as ETS, ForecastPFN, and SarSim0 scale linearly in sequence length, but their fixed templates restrict structural diversity and yield weaker downstream transfer.

This paper breaks the convention of evaluating a composite kernel into a dense Gram matrix before sampling. By treating a sum-product kernel expression tree as a stochastic-process program and decoupling its syntax from its covariance semantics, SPECTOR recursively executes each subtree in the cheapest representation that preserves its statistical properties. **Core idea: introduce a hierarchical realization compiler that dispatches subtrees of a compositional kernel expression to exact spectral tree sampling, finite-rank feature compilation, Gaussian modulation, or direct time-domain recursion, achieving $O(T)$ covariance-free sampling while expanding compositional expressivity.**

## Method

### Overall Architecture
SPECTOR generates length-$T$ synthetic time series on the fly from random sum-product kernel programs without ever constructing a $T \times T$ covariance matrix. For each base path, the pipeline draws 1 to 5 leaves from a weighted bank of 18 base kernels and processes and folds them left-associatively into a sum-product expression tree. A recursive realization compiler then traverses the tree top-down, dispatching each subtree to the strongest available operator in priority order—spectral tree compilation for stationary subtrees, feature-space compilation for finite-rank subtrees, Gaussian modulation for mixed finite-rank products, and direct time-domain recursion or pointwise path composition as fallback. Finally, groups of realized base paths pass through a two-stage augmentation pipeline consisting of random DAG structural causal mixing and value-space transforms before being fed directly to the model trainer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sample 1-5 weighted leaves<br/>Build sum-product expression tree"] --> B["Hierarchical Compiler & Spectral Tree Sampling<br/>Recursive frequency draws for stationary subtrees"]
    B --> C["Finite-Rank Feature Compilation & Gaussian Modulation<br/>Basis expansion and envelope modulation"]
    C --> D["Direct Time-Domain Recursion & Expanded Bank<br/>Wiener/heavy-tailed leaves and path composition"]
    D --> E["Two-Stage Nonlinear & Value Augmentation<br/>Random DAG mixing + quantization/spikes/envelopes"]
    E --> F["Stream length-T training batches on the fly"]
```

### Key Designs

**1. Hierarchical Compiler & Spectral Tree Sampling: eliminating covariance factorization via Bochner semiring isomorphism**

Conventional compositional GP samplers bottleneck at $O(T^3)$ because they evaluate the entire expression tree into a dense time-domain Gram matrix before Cholesky factorization. SPECTOR first establishes a general covariance-consistency theorem (Proposition 2.1): assigning independent zero-mean second-order realizations to each leaf and evaluating sums and products pointwise in path space always reproduces the exact composite covariance. While pointwise path products alone do not preserve Gaussianity, SPECTOR exploits algebraic structure on stationary subtrees to compile them with stronger law-preserving guarantees.

By Bochner's theorem, continuous stationary positive-semidefinite kernels under addition and pointwise multiplication are isomorphic as a commutative semiring to finite nonnegative symmetric spectral measures under addition and convolution (Proposition 2.2). Theorem 2.3 turns this isomorphism into a recursive frequency-sampling program: a bottom-up pass caches each node's zero-lag variance mass $k(0)$ (adding masses at sum nodes, multiplying at product nodes). To draw one frequency, a sum node routes randomly to a child in proportion to its mass, while a product node draws independent frequencies from both children and returns their sum—never forming the composite spectral density. Given $M$ sampled frequencies $\omega_m$ and uniform phases $b_m \sim \mathrm{Unif}[0, 2\pi]$, the time-domain path is synthesized directly as:

$$f_M(t) = \sqrt{\frac{2\,k(0)}{M}} \sum_{m=1}^{M} \cos(\omega_m t + b_m)$$

For every finite $M$, $f_M$ has exact target covariance in expectation, converges to the target GP law at rate $O(M^{-1/2})$, and runs in $O(nM + MT)$ time for a tree with $n$ leaves. Notably, using a modest feature budget ($M=64$) acts as beneficial implicit regularization on deep kernel compositions, improving downstream pretraining transfer over exact Cholesky draws.

**2. Finite-Rank Feature Compilation & Gaussian Modulation: handling nonstationary products without rank blowup**

Trend, growth, and structural-break kernels are nonstationary and therefore fall outside Bochner's theorem. For finite-rank kernels admitting an explicit inner-product form $k_{\mathrm{FR}}(t, t') = \psi(t)^\top \psi(t')$—including DotProduct, Polynomial, Jacobi, Hermite, Windowed, and ChangePoint—SPECTOR uses a second semiring homomorphism (Proposition 2.4). Within a finite-rank subtree, sums compile to feature concatenation and products compile to tensor products, allowing exact GP path sampling via $\psi(t)^\top z$ with $z \sim \mathcal{N}(0, I_r)$ in $O(rT)$ time.

Pure tensor-product compilation, however, multiplies feature rank across chained products ($r_1 r_2$) and does not directly handle mixed products between finite-rank and stationary subtrees. SPECTOR resolves this through Gaussian modulation (Proposition 2.5): when a rank-$r$ finite-rank subtree multiplies any Gaussian-realizable subtree, the compiler replaces the $r$ scalar Gaussian weights with $r$ independent path realizations $g_j(t)$ of the second factor:

$$f(t) = \sum_{j=1}^{r} \psi_j(t)\, g_j(t)$$

This operation preserves both the exact product covariance and the full GP law in $O(rMT)$ time, enabling deterministic trends, localized temporal windows, and sigmoidal regime shifts to modulate arbitrary stationary seasonal processes cheaply.

**3. Direct Time-Domain Recursion & Expanded Bank: supporting stochastic drift, heavy-tailed noise, and transients**

Several temporal behaviors essential to real-world forecasting are neither stationary nor finite-rank, notably Brownian drift (Wiener), higher-order integrated Wiener processes, and heavy-tailed Student-$t$ noise. SPECTOR incorporates these as directly realizable leaves: Wiener and $k$-th order integrated Wiener paths are sampled via $O(T)$ cumulative sums, ArcCosine uses random projections with Heaviside/ReLU activations, and Student-$t$ noise is drawn i.i.d. in time. Whenever a mixed product falls outside spectral, feature-space, or Gaussian-modulation rules, the compiler falls back to pointwise path multiplication (Proposition 2.1), guaranteeing exact composite covariance while unlocking non-Gaussian process laws that no covariance-only GP sampler can produce.

Because adding a new base process requires only a local frequency sampler, feature map, or $O(T)$ time-domain generator, SPECTOR expands KernelSynth's 5-kernel bank to 18 entries spanning five behavioral families: smooth stationary (RBF, Matérn, RationalQuadratic, Constant), periodic waveforms (ExpSineSquared and non-sinusoidal square/triangle/sawtooth/comb PeriodicWaveform), rough noise (Gaussian White and Student-$t$), trend and stochastic drift (DotProduct, Polynomial, Jacobi, Hermite, Wiener, IntegratedWiener, ArcCosine), and regime/transient dynamics (Windowed, ChangePoint, Wiener×Stationary).

**4. Two-Stage Nonlinear & Value Augmentation: adding cross-series coupling and observation artifacts**

Linear kernel combinations alone produce predominantly continuous, symmetric trajectories and underrepresent nonlinear coupling, discrete demand counts, and sudden impulses. SPECTOR appends a lightweight two-stage augmentation pipeline executed in memory. Stage 1 applies a Structural Causal Model (SCM) with probability 1.0: a random 8-node DAG with maximum in-degree 6 takes base SPECTOR paths at root nodes, propagates them through random Gaussian linear combinations and nonlinear activations sampled from $\{\text{linear}, \text{ReLU}, \text{sigmoid}, \sin, \text{mod}, \text{leakyReLU}\}$, and selects 4 output nodes per group.

Stage 2 applies one of three value-space transforms with probability 0.5 per series: non-equidistant quantization onto $L \sim U(3, 20)$ discrete levels, TiRex-style periodic spike injection with varied shapes and widths, or piecewise-linear amplitude modulation with up to 5 random changepoints. Together, these stages complement the kernel bank with realistic nonlinearities and heteroscedastic or discrete observation patterns.

### A Worked Example
Following Appendix B.2, consider a heterogeneous 3-leaf program $\mathcal{T} = (\mathrm{Linear}_{\sigma_0=0} \times \mathrm{Periodic}_{P=24}) + \mathrm{Student}\text{-}t_{\mathrm{df}=5}$ sampled at length $T=336$ with $M=64$ spectral features:

1. **Root dispatch**: The top-level node is a sum, so the compiler realizes the left and right subtrees independently and adds them pointwise.
2. **Mixed product via Gaussian modulation**: The left child multiplies finite-rank Linear ($\psi(t) = (0, t/336)$) with stationary Periodic ($P=24$). The spectral tree sampler draws 64 harmonic frequencies $2\pi n/24$ weighted by modified Bessel coefficients and synthesizes a periodic GP path $g(t)$ in $O(MT)$ time, which is then modulated directly by the linear envelope $t/336$ to create linearly growing seasonality.
3. **Direct time-domain non-Gaussian leaf**: The Student-$t_5$ leaf shares the flat covariance of white noise (variance 0.1) but carries kurtosis 9 instead of 3. The compiler draws $\varepsilon_t$ directly in time and adds it to the modulated seasonal curve, producing a nonstationary, non-Gaussian base series $z_1(t)$.
4. **Two-stage augmentation**: Feeding $z_1$ alongside a drifting periodic path $z_a$ (compiled from $\mathrm{Periodic} \times \mathrm{RBF}$) into a random DAG node $z_3 = \mathrm{ReLU}(0.9 z_a + 0.6 z_1 - 1)$ clips negative troughs to zero, after which 6-level quantization $Q_6$ snaps values onto discrete steps—all without constructing a $336 \times 336$ covariance matrix.

### Loss & Training
All six forecasting architectures (N-BEATS, MQCNN, Chronos-2, PatchTST-FM, S4D, and TiRex) are trained under a shared probabilistic forecasting protocol using the multi-quantile pinball loss. Main experiments use maximum sequence length $L=1024$ and forecast horizon $H=128$, while long-context comparisons against published HuggingFace checkpoints scale to $L=8192$.

Pretraining runs fully in situ: for PatchTST-FM, each of 8 GPUs uses 4 CPU data-loader workers that sample expression trees, realize paths with $M=64$, apply DAG and value augmentations, and slice random 64-896 context windows with 128-step targets directly in memory without writing to disk. With 8 CPU workers generating a batch of 64 series in 17.23 ms ($T=1024$) and 74.52 ms ($T=4096$), data generation completely overlaps with A100 compute, yielding an effective step time within 1.02×-1.03× of reading a pre-stored disk corpus.

## Key Experimental Results

### Main Results
Across M-Series (13 tasks, sCRPS), GiftEval (97 tasks, sCRPS), and FEV-Bench (100 tasks, SQL)—210 univariate zero-shot tasks in total at $L=1024$—SPECTOR ranks first in all 18 architecture-benchmark combinations (Skill Score % $\uparrow$, Table 1):

| Benchmark / Generator | N-BEATS | MQCNN | Chronos-2 | PatchTST-FM | S4D | TiRex |
|-----------------------|---------|-------|-----------|-------------|-----|-------|
| **M-Series** — ETS | 13.20 | 7.65 | 8.83 | 12.76 | 12.97 | 9.46 |
| **M-Series** — ForecastPFN | 5.47 | 1.80 | 6.20 | 9.51 | 7.57 | 9.91 |
| **M-Series** — KernelSynth | 1.45 | 1.55 | -0.44 | 1.94 | 6.07 | -1.51 |
| **M-Series** — CauKer | 9.21 | 11.49 | 7.10 | 13.23 | 15.41 | 12.35 |
| **M-Series** — SarSim0 | 13.30 | 1.37 | 15.51 | 14.88 | 17.38 | 13.65 |
| **M-Series** — **SPECTOR (Ours)** | **17.72** | **16.84** | **16.20** | **20.96** | **21.21** | **18.02** |
| **GiftEval** — ETS | 15.36 | 10.02 | 22.40 | 19.75 | 22.34 | 15.55 |
| **GiftEval** — ForecastPFN | 20.56 | 9.44 | 23.03 | 17.21 | 19.33 | 12.74 |
| **GiftEval** — KernelSynth | 29.21 | 26.65 | 30.73 | 30.00 | 32.14 | 23.41 |
| **GiftEval** — CauKer | 36.64 | 33.99 | 41.23 | 39.76 | 40.90 | 38.95 |
| **GiftEval** — SarSim0 | 30.25 | 23.13 | 31.00 | 32.29 | 32.11 | 21.55 |
| **GiftEval** — **SPECTOR (Ours)** | **40.33** | **35.28** | **45.56** | **43.72** | **43.03** | **41.30** |
| **FEV-Bench** — ETS | 24.37 | 20.33 | 23.79 | 25.16 | 26.02 | 22.52 |
| **FEV-Bench** — ForecastPFN | 26.28 | 19.29 | 26.75 | 28.78 | 27.91 | 25.19 |
| **FEV-Bench** — KernelSynth | 25.85 | 23.21 | 24.93 | 28.50 | 30.53 | 22.52 |
| **FEV-Bench** — CauKer | 34.28 | 31.80 | 33.78 | 36.59 | 37.99 | 34.98 |
| **FEV-Bench** — SarSim0 | 29.62 | 22.94 | 31.75 | 31.34 | 32.19 | 29.26 |
| **FEV-Bench** — **SPECTOR (Ours)** | **36.58** | **34.08** | **37.63** | **39.99** | **39.96** | **37.43** |

End-to-end throughput measurements (batch size 64, 8 CPU workers + 1 A100 PatchTST, Table 3) confirm that SPECTOR removes the data-loading bottleneck of compositional priors:

| Data Loader / Train Step Metric | $T=1024$ | $T=4096$ | Note |
|---------------------------------|----------|----------|------|
| Cholesky (KernelSynth) generation | 914.29 ms | 19,510.52 ms | Cubic scaling stalls training |
| SPECTOR ($M=64$) generation | 17.23 ms | 74.52 ms | 53× / 262× faster than Cholesky |
| Fixed corpora disk loading | 3.89 ms | 4.10 ms | Offline storage baseline |
| Effective PatchTST step — Cholesky | 921.21 ms (11.2×) | 19,684.97 ms (79.2×) | Severe slowdown vs. fixed corpus |
| Effective PatchTST step — SPECTOR | 83.69 ms (1.02×) | 257.22 ms (1.03×) | Near-zero overhead for in-situ training |
| Effective PatchTST step — Fixed corpora | 82.05 ms (1.0×) | 248.65 ms (1.0×) | Reference step time |

At $L=8192$ on the FEV-Bench univariate subset, SPECTOR-only PatchTST-FM surpasses its published real+synthetic HuggingFace checkpoint (33.1 vs. 32.5 Skill Score), while SPECTOR-only Chronos-2 trails its real+synthetic checkpoint by only 1.2 points and beats its published synthetic-only checkpoint (HF-synth) by 1.9 points (34.8 vs. 33.0).

### Ablation Study
Component-wise ablations on PatchTST-FM isolate the effects of SPECTOR sampling, the 18-kernel bank, augmentations, and context length (Skill Score % $\uparrow$, Table 28):

| Data Budget | Sampling | Aug. | Exp. Bank | $L$ | M-Series | GiftEval (Short / Med / Long) | FEV-Bench (Uni / Multi / Cov) |
|-------------|----------|------|-----------|-----|----------|-------------------------------|-------------------------------|
| 10M offline | Cholesky | × | × | 1024 | 1.94 | 31.93 / 27.30 / 27.48 | 20.21 / 39.63 / 26.96 |
| 10M offline | SPECTOR | × | × | 1024 | 4.43 | 38.99 / 32.16 / 32.43 | 24.91 / 47.75 / 28.26 |
| OTF online | SPECTOR | × | × | 1024 | 2.31 | 39.23 / 31.62 / 33.11 | 24.05 / 47.50 / 28.50 |
| OTF online | SPECTOR | × | ✓ | 1024 | 20.63 | 43.51 / 30.69 / 27.31 | 29.90 / 49.19 / 35.32 |
| OTF online | SPECTOR | ✓ | × | 1024 | 14.76 | 45.38 / 39.81 / 36.69 | 28.46 / 52.01 / 34.87 |
| OTF online | SPECTOR | ✓ | ✓ | 1024 | 20.96 | 46.93 / 41.00 / 37.38 | 31.29 / 53.06 / 36.99 |
| OTF online | SPECTOR | ✓ | ✓ | 8192 | 19.92 | 48.76 / 52.20 / 52.61 | 33.12 / 56.56 / 38.95 |

### Key Findings
- **Finite-feature realization acts as beneficial implicit regularization**: Holding KernelSynth's legacy 5-kernel bank, zero augmentations, and the 10M sample budget fixed, swapping only Cholesky for SPECTOR sampling improves PatchTST-FM by +2.5 to +6.3 pp across the three benchmarks. Spectral diagnostics show up to $1.5\times$ lower mid- and high-frequency energy in deep compositions while preserving low-frequency structure, pointing to a helpful spectral attenuation effect.
- **Expanded kernel bank and augmentations are strongly complementary**: Expanding to 18 kernels yields major gains on M-Series (2.31 → 20.63) and the FEV-Bench univariate/covariate tracks by enriching univariate dynamics, whereas augmentations contribute more strongly to medium/long GiftEval horizons and multivariate tracks; combining both delivers the best overall skill. Even when all baseline generators share the identical SPECTOR augmentation pipeline, SPECTOR still leads by +1.89 / +1.75 / +1.91 pp across M-Series, GiftEval, and FEV-Bench (winning 70.0% and 71.9% of the 210 tasks against augmented KernelSynth and CauKer).
- **Long-context scaling drives large horizon gains, with strong robustness to hyperparameters**: Scaling sequence length from 1024 to 8192 boosts GiftEval long-horizon Skill Score by +15.23 pp (37.38 → 52.61), directly justifying linear-time sampling. Meanwhile, varying spectral features $M$ across a 16× range (16 to 256) shifts scores by at most 0.9 pp, and leave-one-out mixture ablations show that dropping SPECTOR from a 6-generator mixture causes the largest drop (-2.5 on GiftEval, -3.0 on FEV-Bench).

## Highlights & Insights
- **Reframing kernel composition as a compiler rather than matrix evaluation**: Separating expression-tree syntax from realization semantics lets Bochner's spectral isomorphism and finite-rank feature homomorphisms collapse $O(T^3)$ GP sampling to $O(MT)$ while making new base processes plug-and-play.
- **Turning finite-feature approximation into a pretraining advantage**: Contrary to the assumption that random Fourier features merely trade accuracy for speed, controlled ablations show finite-$M$ spectral trees consistently beat exact Cholesky sampling on downstream zero-shot forecasting, suggesting that moderating high-frequency spectral complexity improves synthetic-to-real transfer.
- **Programmable in-situ priors enable closed-loop capability design**: Encoding the entire pretraining distribution as fast, disk-free code allows researchers—or automated agentic loops—to patch specific failure modes by adding base processes or adjusting grammar weights, a paradigm readily transferable to scientific simulation and continuous-signal foundation models.

## Limitations & Future Work
- **Complexity depends on bounded tree size and feature rank**: Linear $O(T)$ scaling assumes bounded composition depth; deep products of finite-rank kernels multiply feature dimensionality, and Gaussian modulation cost scales linearly with rank $r$.
- **Theoretical gaps in finite-feature regularization and non-Gaussian laws**: Why finite-$M$ spectral attenuation consistently improves zero-shot pretraining remains empirically observed rather than causally proven, and fallback pointwise path products induce tree-dependent non-Gaussian higher-order moments whose pretraining properties warrant deeper study.
- **Manually specified prior and univariate primary scope**: Kernel bank weights, composition grammar, and augmentation probabilities remain hand-crafted rather than learned automatically. Although preliminary Chronos-2 experiments in Table 29 show that SCM groups directly transfer to multivariate and covariate-aware pretraining (+5.33 pp on covariate tasks), systematic cross-architecture multivariate evaluation is left for future work.

## Related Work & Insights
- **vs KernelSynth (Ansari et al., 2024)**: KernelSynth pioneered random sum-product compositions of 5 base kernels for TSFM pretraining but relies on $O(T^3)$ Cholesky factorization and Gaussian assumptions; SPECTOR preserves compositional flexibility while compiling trees into $O(T)$ covariance-free samplers, expands the bank to 18 processes including non-Gaussian heavy-tailed noise, and outperforms KernelSynth even on the identical 5-kernel bank.
- **vs CauKer (Xie et al., 2026)**: CauKer augments KernelSynth with random SCM DAGs to inject nonlinearities and cross-series dependencies, yet inherits cubic covariance sampling; SPECTOR integrates SCM mixing into its augmentation stage while eliminating dense covariance bottlenecks underneath, winning 71.9% of tasks against CauKer even under identical augmentations.
- **vs SarSim0 (Oreshkin et al., 2026) / ETS / ForecastPFN**: Parametric simulators naturally support $O(T)$ on-the-fly generation but commit to rigid ARIMA or multiplicative trend-seasonality templates; SPECTOR matches their practical CPU throughput while offering open-ended compositional coverage, covering 77-96% of baseline UMAP density contours while adding 9-56% novel regions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elevates compositional kernel sampling to a principled multi-space realization compiler backed by clean semiring theory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 diverse architectures, 210 zero-shot tasks, thorough ablations, throughput benchmarks, and real+synthetic checkpoint comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from algebraic theory to recursive algorithms, concrete worked examples, and thorough appendices.
- Value: ⭐⭐⭐⭐⭐ Unlocks practical long-context in-situ synthetic pretraining for time-series foundation models without sacrificing prior diversity.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Sonnet: Spectral Operator Neural Network for Multivariable Time Series Forecasting](../../AAAI2026/time_series/sonnet_spectral_operator_neural_network_for_multivariable_time_series_forecastin.md)
- [\[ICLR 2026\] A Spectral-Grassmann Wasserstein metric for operator representations of dynamical systems](../../ICLR2026/time_series/a_spectral-grassmann_wasserstein_metric_for_operator_representations_of_dynamica.md)
- [\[AAAI 2027\] Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection](../../AAAI2027/time_series/beyond_synthetic_priors_context-aware_learning_curve_extrapolation_for_data_coll.md)
- [\[ICML 2026\] Generalizing Multi-scale Time-Series Modeling with a Single Operator](../../ICML2026/time_series/generalizing_multi-scale_time-series_modeling_with_a_single_operator.md)
- [\[ICLR 2027\] CTIA-ODE: Continuous-Time Inter-Variable Attention for Long-Term Time Series Forecasting](ctia-ode_continuous-time_inter-variable_attention_for_long-term_time_series_fore.md)

</div>

<!-- RELATED:END -->
