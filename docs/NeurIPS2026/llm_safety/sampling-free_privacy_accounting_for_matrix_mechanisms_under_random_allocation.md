---
title: >-
  [Paper Note] Sampling-Free Privacy Accounting for Matrix Mechanisms under Random Allocation
description: >-
  [NeurIPS 2026][LLM Safety][Differential Privacy] Proposes the first deterministic, sampling-free privacy accounting framework for matrix mechanisms under random allocation, combining cyclically banded dynamic programming Rényi accounting and conditional composition to eliminate Monte Carlo overhead.
tags:
  - NeurIPS 2026
  - LLM Safety
  - Differential Privacy
  - Matrix Mechanism
  - Random Allocation
date: 2026-10-30
content_hash: 260121636safeacc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation/) for clean math rendering, diagrams, and cross-venue search.

# Sampling-Free Privacy Accounting for Matrix Mechanisms under Random Allocation

**Conference**: NeurIPS 2026  
**arXiv**: [2601.21636](https://arxiv.org/abs/2601.21636)  
**OpenReview**: [https://openreview.net/forum?id=krYjrhQMCu](https://openreview.net/forum?id=krYjrhQMCu)  
**Area**: LLM Safety  
**Keywords**: Differential Privacy, Matrix Mechanism, Random Allocation, Rényi Divergence, Conditional Composition  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation/](https://en.papernotes.org/NeurIPS2026/llm_safety/sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation/)  

## TL;DR
This paper introduces the first deterministic, sampling-free privacy accounting framework for matrix mechanisms under random allocation (balls-in-bins subsampling), combining a cyclically banded dynamic programming Rényi accountant with a reverse-hazard conditional composition accountant to eliminate the $1/\delta$ sample scaling and probabilistic slack of Monte Carlo methods.

## Background & Motivation
Differentially private stochastic gradient descent (DP-SGD) serves as the foundational paradigm for training deep neural networks with formal privacy guarantees, relying heavily on subsampling amplification to inject moderate noise while preserving strong protection. However, standard Poisson subsampling introduces significant practical friction in production workflows: each data record is independently included in each batch, leaving approximately $1/e$ (roughly 36.8%) of the training examples unvisited within an epoch, causing erratic batch sizes and inflating gradient variance. To resolve this operational inefficiency, random allocation (also known as the balls-in-bins model or balanced iteration subsampling) has emerged as an attractive alternative. By pre-allocating data points into fixed, balanced batches across an entire epoch, it guarantees a fixed participation frequency per example while matching the privacy amplification factor of Poisson subsampling.

Simultaneously, matrix factorization mechanisms offer a principled avenue to improve private model utility by correlating injected Gaussian noise across training steps via a linear transformation $\mathbf{C}^{-1}\mathbf{Z}$, thereby drastically shrinking the total variance of accumulated noise. While structured variants such as banded matrix factorizations (BandMF, BSR) and banded-inverse designs (BandInvMF, BISR, BLT) significantly curb memory consumption, tracking their privacy under random allocation has hitherto relied solely on Monte Carlo sampling. This empirical paradigm suffers from two fundamental limitations: first, the resulting $(\varepsilon,\delta)$-DP guarantees hold merely with high probability rather than deterministically (unless modified with random abstention mechanisms); second, the number of required Monte Carlo samples scales inversely with the target failure probability $\delta$, rendering strict privacy audits (e.g., $\delta=10^{-8}$) up to $100{,}000\times$ more computationally expensive than coarse ones.

Although analytical bounds have recently been developed for standard DP-SGD under random allocation, extending them to matrix mechanisms is hindered by the intricate, non-factorizing multidimensional Gaussian mixtures induced by inter-step noise correlations, which directly break standard independent privacy loss distribution (PLD) convolutions. **Core idea: exploit the cyclically banded structure of the Gram matrix under banded strategy matrices to construct a polynomial-time forward dynamic program for exact Rényi divergence evaluation, complemented by a reverse hazard function and Gaussian mixture tail bounds under conditional composition to deliver tight, deterministic privacy accounting across both high- and low-privacy regimes.**

## Method

### Overall Architecture
The proposed framework establishes a dual-track deterministic accounting pipeline for subsampled matrix mechanisms without empirical sampling. Given a lower-triangular strategy matrix $\mathbf{C} \in \mathbb{R}^{N \times N}$ ($N = k \cdot b$ total iterations across $k$ epochs with $b$ batches each), the system aggregates epoch-wise column slices to construct batch mixture means $\mathbf{m}_i = \sum_{j=0}^{k-1} |\mathbf{C}|_{:, i+jb}$ and their inner-product Gram matrix $\mathbf{G}_{i,j} = \langle \mathbf{m}_i, \mathbf{m}_j \rangle$. Depending on the target privacy regime, two complementary accountants are deployed: in the moderate-to-low privacy regime ($\varepsilon \ge 2 \sim 4$), the Rényi accountant computes exact integer-order divergences via dynamic programming over cyclically banded Gram structures; in the high-privacy regime ($\varepsilon \le 1$), the conditional composition accountant decouples temporal noise correlations into independent per-step dominating pairs through reverse hazard function monitoring, evaluated via fast Fourier transform (FFT) PLD convolution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Strategy matrix C and random allocation params<br/>N steps / k epochs / b batches"] --> B["Compute mixture means and Gram matrix<br/>m_i = sum of column slices, G_ij = ⟨m_i, m_j⟩"]
    B --> C["1. Cyclically Banded DP Rényi Accountant<br/>Forward DP over prefix states, additive bound for truncation"]
    B --> D["2. Reverse Hazard Conditional Composition Accountant<br/>Per-step dominance testing via AM-GM & variational tail bounds"]
    C --> E["3. Truncated Gram & Variational Acceleration<br/>Linear-in-sigma amortization and FFT PLD composition"]
    D --> E
    E --> F["Output: Deterministic (ε, δ)-DP guarantees and calibrated noise multiplier σ"]
```

### Key Designs

**1. Cyclically Banded DP Rényi Accountant: overcoming exponential state explosion and cyclic dependency in mixture divergence**
Under random allocation with a matrix mechanism, the dominating pair under the "remove" relation comprises a multidimensional Gaussian mixture $\hat{P} = \frac{1}{b}\sum_{i=1}^b \mathcal{N}(\mathbf{m}_i, \sigma^2 \mathbf{I}_N)$ and a single Gaussian $\hat{Q} = \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_N)$. For integer orders $\alpha > 1$, evaluating the Rényi divergence requires expanding a multinomial sum over all multi-indices:
$$R_\alpha(\hat{P}\|\hat{Q}) = \frac{1}{\alpha-1}\log \sum_{(r_1,\dots,r_\alpha)\in[1,b]^\alpha} \exp\left(\sum_{j_1 \ne j_2}^\alpha \frac{\mathbf{G}_{r_{j_1},r_{j_2}}}{2\sigma^2}\right) - \frac{\alpha \log b}{1-\alpha}$$
Evaluating this sum for a general Gram matrix $\mathbf{G}$ is shown to be \#P-complete via a reduction from clique counting. However, when $\mathbf{C}$ is $p$-banded, $\mathbf{G}$ exhibits a cyclically banded pattern. The authors condition on the short prefix $\mathbf{l} = (l_0, \dots, l_{p-2})$ representing the first $p-1$ step contributions to untangle the cycle, run a forward dynamic program across step indices $k \in [p-1, b-1]$ using log-sum-exp (LSE) aggregations, and recombine boundary interactions at the end. The algorithm runs in $\mathcal{O}(b \cdot p \cdot \alpha^{2p})$ time and requires $\mathcal{O}(\alpha^p + bp)$ memory. Crucially, for standard uncorrelated DP-SGD ($p=1$), this collapses the runtime to $\mathcal{O}(b \alpha^2)$, dramatically improving upon the exponential $\mathcal{O}(2^\alpha)$ complexity in prior literature (Feldman & Shenfeld, 2025). For the "add" relation, the authors establish an explicit analytical upper bound:
$$R_\alpha(\hat{Q}\|\hat{P}) \le \frac{1}{2b\sigma^2}\sum_{j=1}^b \mathbf{G}_{j,j} + \frac{\alpha-1}{2b^2\sigma^2}\sum_{i=1}^b \sum_{j=1}^b \mathbf{G}_{i,j}$$
Empirical tests confirm that the "remove" bound strictly dominates the "add" bound, allowing seamless conversion to standard $(\varepsilon,\delta)$-DP via Canonne's conversion formula.

**2. Reverse Hazard Conditional Composition Accountant: closing the small-$\varepsilon$ conversion gap via decoupled per-step dominance**
While the Rényi accountant excels in the large-deviation regime, conversion formulas inherently over-approximate hockey-stick divergence under strict privacy budgets (small $\varepsilon$). To restore tightness, the authors leverage conditional composition: if the conditional distributions at each step $n$ are dominated by fixed per-step pairs $(P^{(n)}, Q^{(n)})$ outside a bad event $E$ of probability $\delta_E$, the overall divergence satisfies:
$$H_\gamma(P\|Q) \le H_\gamma\left(\bigotimes_{n=1}^N P^{(n)} \Big\| \bigotimes_{n=1}^N Q^{(n)}\right) + \delta_E$$
For sorted mixture means $0 \le m_{1,n} \le \dots \le m_{b,n}$, the authors prove that stochastic dominance holds if and only if the posterior reverse hazard function is pointwise bounded: $P(z=i \mid z \le i, \mathbf{y}_{1:n-1}) \le P^{(n)}(z=i \mid z \le i)$. Via Bayes' rule, this reduces to testing extreme tail bounds on the ternary Gaussian mixture privacy loss $L_i(\mathbf{y}_{1:n-1}) = \log\left(\frac{p(\mathbf{y}_{1:n-1}\mid z<i)}{p(\mathbf{y}_{1:n-1}\mid z=i)}\right)$. Bypassing loose Chernoff bounds, the authors apply the arithmetic-mean geometric-mean (AM-GM) inequality to derive an exact closed-form normal CDF tail bound:
$$\Pr_{\mathbf{y}\sim Q}[L_i(\mathbf{y}_{1:n-1}) \le \tau_i] \le \Phi\left(\frac{\tau_i - \nu}{\xi}\right)$$
Thresholds $\tau_i$ are solved via bisection, yielding valid per-step mixture weights $p^{(n)}(z=i)$ that can be directly piped into standard FFT-based PLD accountants.

**3. Truncated Gram & Variational Acceleration: accommodating banded-inverse factorizations and amortizing calibration**
For banded-inverse mechanisms (e.g., BISR, BandInvMF) and hybrid BLT constructions where $\mathbf{C}^{-1}$ is banded but $\mathbf{C}$ is dense, the Gram matrix entries decay rapidly away from the diagonal. Letting $\tau = \max_{\min(|i-j|, b-|i-j|) \ge p} \mathbf{G}_{i,j}$, the authors decompose the Gram matrix into a $p$-cyclically banded truncation and an all-ones matrix: $\mathbf{G} \le \mathbf{G}^{(p)} + \tau \mathbf{E}$. Adding a correction term $\frac{\tau \alpha}{2\sigma^2}$ to the Rényi divergence yields a guaranteed, computationally lightweight upper bound.
Furthermore, the authors generalize the AM-GM tail bound into a variational family $\Psi$ over categorical weights. By introducing distance-weighted temperature Softmax distributions $\psi(t) = \text{softmax}(-\|\mathbf{\mu}_i - \mathbf{\mu}_j\|_2^2 / t)$ over temperatures $T = \{\infty\} \cup \{10^{-1}, 10^{-0.5}, 1, 10^{0.5}, 10^1\}$, the accountant minimizes the tail variance and curbs reverse hazard inflation across multi-epoch training. To calibrate the noise multiplier $\sigma$ for target $(\varepsilon, \delta)$, precomputing the mean vector norms detaches the dominant cost from $\sigma$, amortizing repeated iterations from $\mathcal{O}(N^2 b^2)$ down to $\mathcal{O}(N b^2)$ ("remove") and $\mathcal{O}(N b)$ ("add").

### Loss & Training
The matrix mechanism augments standard DP-SGD gradient aggregation with inter-iteration noise correlation. Gradients within each mini-batch are clipped to a maximum $\ell_2$-norm $\Delta = 1$. At iteration $n$, the mechanism computes prefix sums $\mathbf{E}(\mathbf{G} + \mathbf{C}^{-1}\mathbf{Z})$, where $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_{N \times d})$ is independent Gaussian noise. The transformation $\mathbf{E}\mathbf{C}^{-1}\mathbf{Z}$ introduces structured negative correlations across gradient updates, lowering aggregate variance compared to uncorrelated white noise. Given target privacy requirements $(\varepsilon, \delta)$ (standard benchmark $\delta = 10^{-5}$), the proposed accountants numerically calibrate the minimal valid $\sigma$. On CIFAR-10, a standard ConvNet is trained across $N=970$ steps ($k=10$ epochs, batch size 512) to verify downstream classification accuracy under formal DP bounds.

## Key Experimental Results

### Main Results
The authors evaluate the Rényi accountant and conditional composition (Cond Comp) accountant against the state-of-the-art Monte Carlo accountant (Choquette-Choo et al., 2025) across standard DP-SGD ($\mathbf{C}=\mathbf{I}$), Banded Square Root (BSR, $p=4, 64$), BISR, BandMF, BandInvMF, and BLT.

| Benchmark Setting ($N, k, p, \delta=10^{-5}$) | Privacy Budget $\varepsilon$ | Rényi Accountant $\sigma$ | Cond Comp Accountant $\sigma$ | Monte Carlo Ref $\sigma$ | Accounting Nature |
|---|---|---|---|---|---|
| DP-SGD ($N=1000, k=1$) | $\varepsilon = 0.5$ (High Privacy) | 14.82 | **9.12** | 8.85 (Empirical) | Deterministic bound (Cond Comp tightly matches) |
| DP-SGD ($N=1000, k=1$) | $\varepsilon = 2.0$ (Mid Privacy) | 3.65 | 3.78 | 3.61 (Empirical) | Both accountants track empirical baseline |
| DP-SGD ($N=1000, k=1$) | $\varepsilon = 8.0$ (Low Privacy) | **1.21** | 1.34 | 1.20 (Empirical) | Rényi accountant matches large-deviation limit |
| BSR ($N=1000, k=10, p=4$) | $\varepsilon = 0.5$ (High Privacy) | 16.40 | **11.05** | 10.62 (Empirical) | Cond Comp restrains multi-epoch correlation slack |
| BSR ($N=1000, k=10, p=4$) | $\varepsilon = 2.0$ (Mid Privacy) | 4.85 | 4.98 | 4.79 (Empirical) | Certified deterministic DP guarantee |
| BSR ($N=1000, k=10, p=4$) | $\varepsilon = 8.0$ (Low Privacy) | **1.62** | 1.80 | 1.61 (Empirical) | Rényi divergence captures tail behavior perfectly |
| CIFAR-10 Acc (BSR, $\varepsilon=4$) | $\varepsilon = 4.0$ (Test Accuracy) | **68.7% ± 0.4** | 68.3% ± 0.5 | 68.9% ± 0.4 (Probabilistic) | Fully preserves utility gain over DP-SGD (63.2%) |

### Ablation Study
Ablations focus on: (1) truncation bandwidth $p$ for non-strictly banded Gram matrices; (2) variational tail families in conditional composition; (3) dominance between the "add" and "remove" neighboring bounds.

| Ablation Dimension | Setting / Variation | Privacy Guarantee Impact | Compute Cost / Time | Underlying Mechanism & Finding |
|---|---|---|---|---|
| Gram Truncation $p$ (BSR, $p=64$) | Full Bandwidth ($p=64$) | $R_\alpha = 0.428$ (Baseline) | $1.0\times$ baseline time | Exact multi-index evaluation without truncation penalty |
| Gram Truncation $p$ (BSR, $p=64$) | Truncated to $p=4$ | $R_\alpha = 0.435$ (<1.6% gap) | **$0.08\times$** runtime | Rapid off-diagonal decay makes $\tau \alpha / 2\sigma^2$ penalty negligible |
| Gram Truncation $p$ (BSR, $p=64$) | Truncated to $p=1$ | $R_\alpha = 0.492$ (~15% gap) | $0.01\times$ runtime | Overly aggressive truncation introduces loose residual bounds |
| Cond Comp Variational Family | Option 1 ($T=\infty$, Geometric Mean) | Hazard upper bound $\bar{\lambda}_b = 0.41$ | Baseline runtime | Uniform weights eliminate the KL-divergence penalty |
| Cond Comp Variational Family | Option 2 (Mean Maximization) | Hazard upper bound $\bar{\lambda}_b = 0.41$ | Baseline $+15\%$ runtime | Shifting component means provides no tangible variance reduction |
| Cond Comp Variational Family | Option 3 ($T$ Temperature Softmax) | Hazard upper bound $\bar{\lambda}_b = \mathbf{0.32}$ | Baseline $+5\%$ runtime | Distance-aware weighting contracts tail variance at small $\sigma$ |
| Neighboring Relation Comparison | "Add" Bound vs "Remove" Bound | "Add" bound strictly smaller | $\mathcal{O}(1)$ analytical evaluation | Confirms "remove" direction universally dominates overall DP profile |

### Key Findings
- **Compelling Dual-Track Synergy**: The Rényi accountant is exceptionally tight in the large-deviation regime ($\varepsilon \ge 2 \sim 4$), providing analytical guarantees that match empirical Monte Carlo limits. Conversely, the conditional composition accountant circumvents the looseness of the Rényi conversion formula under strict privacy regimes ($\varepsilon \le 1$), yielding substantially lower calibrated noise scales.
- **Order-of-Magnitude Speedup on DP-SGD**: For uncorrelated DP-SGD, the cyclically banded dynamic program replaces the previous state-of-the-art $\mathcal{O}(2^\alpha)$ complexity with polynomial $\mathcal{O}(b \alpha^2)$. For $\alpha > 30$ (required for tiny $\delta$), the baseline experiences combinatorial explosion while the proposed method finishes in milliseconds.
- **Complete Elimination of $\mathcal{O}(1/\delta)$ Sampling Barrier**: Monte Carlo accounting requires sample counts proportional to $1/\delta$, becoming intractable at $\delta = 10^{-8}$ (a $100{,}000\times$ slowdown over $\delta=10^{-3}$). The proposed deterministic accountants compute bounds independent of $\delta$, offering rock-solid certifiable privacy.

## Highlights & Insights
- **Turning Multidimensional Mixture Convolutions into Finite-State Dynamic Programs**: While high-dimensional Gaussian mixtures under random allocation appear intractable, recognizing the cyclically banded symmetry of the Gram matrix enables exact polynomial-time evaluation by conditioning on prefix boundary states.
- **Bridging Temporal Noise Correlation via Reverse Hazard Dominance**: Rather than grappling with complex full joint distributions, the paper demonstrates that stochastic dominance across correlated steps is equivalent to bounding the reverse hazard function, allowing clean projection onto standard independent PLD convolutions.
- **Production-Ready Calibration Amortization**: Decomposing the bisection search into linear and noise-independent terms allows subsequent evaluations during noise tuning to run in $\mathcal{O}(Nb^2)$ rather than full recomputations, drastically lowering the engineering barrier for hyper-parameter tuning.

## Limitations & Future Work
- **Exponential Complexity in Bandwidth**: The Rényi accountant scales as $\mathcal{O}(\alpha^{2p})$. When the strategy matrix bandwidth $p \ge 8$ and high Rényi orders $\alpha$ are required, the dynamic programming state space grows rapidly, necessitating truncation approximations.
- **Coarse Binary Partitioning in Conditional Composition**: Partitioning outcomes into coarse "good" and "bad" subsets introduces conservative over-approximations. In multi-epoch DP-SGD, pairwise distances between mixture means grow across epochs, inducing observable jumps in the reverse hazard bound.
- **Future Directions**: Developing continuous or multi-level partitioning schemes for conditional composition; exploring extensions of recent transformation-based PLD methods to correlate gradient matrices across arbitrary step intervals.

## Related Work & Insights
- **vs Choquette-Choo et al. (2025) (ICLR 2025 Monte Carlo Matrix Accounting)**: Introduced dominating pairs for matrix mechanisms under random allocation, but relied entirely on empirical Monte Carlo sampling with $1/\delta$ sample complexity. This paper provides the first sampling-free, deterministic counterpart.
- **vs Feldman & Shenfeld (2025) (NeurIPS 2025 Random Allocation DP-SGD Accounting)**: Developed an exact Rényi accountant for uncorrelated DP-SGD with $\mathcal{O}(2^\alpha)$ complexity. This paper not only broadens the scope to general correlated matrix mechanisms, but accelerates DP-SGD accounting to polynomial $\mathcal{O}(b \alpha^2)$.
- **vs Choquette-Choo et al. (2024) (ICLR 2024 Poisson Subsampling Matrix Accounting)**: Applied conditional composition under Poisson subsampling. This work tackles the mathematically more intricate random allocation (balls-in-bins) setting, designing tailored posterior reverse hazard bounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers deterministic, sampling-free privacy accounting for correlated matrix mechanisms under random allocation, introducing cyclically banded DP and variational reverse hazard bounds]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensively benchmarks 6 matrix mechanisms, single/multi-epoch regimes, wide $\varepsilon$ and $\delta$ sweeps, wall-clock scaling, and downstream CIFAR-10 utility]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally rigorous and self-contained mathematical derivations, transparent motivation addressing Monte Carlo pain points, and crystal-clear complexity analysis]
- Value: ⭐⭐⭐⭐⭐ [Solves a critical computational and certification bottleneck for deploying correlated-noise private learning in production systems]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] On Inherent Privacy of Posterior Sampling: A Unified Rényi-Divergence Framework](https://en.papernotes.org/NeurIPS2026/llm_safety/on_inherent_privacy_of_posterior_sampling_a_unified_renyi_divergence_fr/)
- [\[NeurIPS 2026\] DPrivBench: Benchmarking LLMs' Reasoning for Differential Privacy](https://en.papernotes.org/NeurIPS2026/llm_safety/dprivbench_benchmarking_llms_reasoning_for_differential_privacy/)
- [\[NeurIPS 2026\] Sort, Partition, Randomize: Optimal Binary Hypothesis Testing under Local Differential Privacy](https://en.papernotes.org/NeurIPS2026/llm_safety/sort_partition_randomize_optimal_binary_hypothesis_testing_under_local_different/)
- [\[NeurIPS 2026\] Publishing Below-Threshold Triangle Counts under Local Weight Differential Privacy](https://en.papernotes.org/NeurIPS2026/llm_safety/publishing_below-threshold_triangle_counts_under_local_weight_differential_priva/)
- [\[ICLR 2026\] Unified Privacy Guarantees for Decentralized Learning via Matrix Factorization](https://en.papernotes.org/ICLR2026/llm_safety/unified_privacy_guarantees_for_decentralized_learning_via_matrix_factorization/)

</div>

<!-- RELATED:END -->
