---
title: >-
  [Paper Note] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity
description: >-
  [ICLR 2027][Learning Theory][Neural Approximation] Proves d+1 is the exact minimum hidden neuron count for arbitrary-accuracy uniform approximation on [0,1]^d (d >= 2), with closed-form (d,1) constructions attaining optimal Theta(eps^{-d/alpha}) bit complexity and elementary d+3/d+2 variants.
tags:
  - ICLR 2027
  - Learning Theory
  - Neural Approximation Theory
  - Fixed-Size Universal Approximators
  - Bit Complexity
date: 2026-12-19
content_hash: 27c9c82c3a8f35d2
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/) for clean math rendering, diagrams, and cross-venue search.

# Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity

**Conference**: ICLR 2027  
**arXiv**: [2609.35628](https://arxiv.org/abs/2609.35628)  
**OpenReview**: [https://openreview.net/forum?id=KCMR4XvFWM](https://openreview.net/forum?id=KCMR4XvFWM)  
**Area**: Learning Theory  
**Keywords**: neural approximation theory, fixed-size universal approximators, optimal neuron count, bit complexity, superexpressive activation functions  
**Web**: [https://en.papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/](https://en.papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/)  

## TL;DR
This paper proves that for any dimension $d \ge 2$, the exact minimum number of hidden neurons needed by a standard feedforward network to uniformly approximate continuous functions on $[0,1]^d$ to arbitrary accuracy is $d+1$, providing two closed-form $(d,1)$ constructions (one achieving information-theoretically optimal $\Theta(\varepsilon^{-d/\alpha})$ bit complexity via spanning-tree differences) and a closed-form elementary floor-exponential construction with $d+3$ neurons ($d+2$ with one skip connection).

## Background & Motivation
Classical universal approximation theorems (Cybenko, Hornik) and quantitative ReLU approximation theory require the network size to grow unboundedly as the target accuracy $\varepsilon \to 0$. Maiorov and Pinkus (1999) opened a contrasting regime: with a carefully chosen analytic sigmoidal activation, a fixed-size two-hidden-layer network can uniformly approximate every $f \in C([0,1]^d)$ to arbitrary precision by varying only its parameters. Subsequent works (Ismailov, Guliyev & Ismailov, Yarotsky, Zhang et al.) made the activations progressively more explicit and even elementary, yet single-activation constructions without skip connections remained at $O(d^2)$ hidden neurons (earlier claims of $9d+3$ or $3d+2$ summed multiple subnetworks with separate first layers while counting only one first layer). Even when allowing two different elementary activations and skip connections, Yarotsky's best known bound stood at $d+2$, leaving the exact minimum neuron count open.

A deeper tension lies in the hidden storage cost and computability behind tiny architectures. Zhang et al. observed a "curse of memory" in fixed-size universal approximators without quantifying it, while earlier elementary-activation constructions (Yarotsky, Zhang et al.) relied on the density of irrational windings on a torus—existence arguments that yield no closed-form parameters and are practically infeasible to compute even on small problems. Moreover, because superexpressive networks possess infinite VC dimension, neuron or parameter counts alone cannot capture how much information a network stores; measuring the total binary length of rational parameters (bit complexity) is required to benchmark against the Kolmogorov–Tikhomirov $\varepsilon$-entropy lower bound.

This paper resolves both questions together by reducing uniform approximation on $[0,1]^d$ to uniform grid quantization followed by address-indexed decoding, and by pairing matching lower bounds with explicit rational constructions. **Core idea: use a width-$d$ first hidden layer to quantize input coordinates into a base-$(M+1)$ cell address, pack the target function's quantized values (or their spanning-tree neighbor differences) into a single closed-form integer bias decoded by the remaining layer(s), and prove via a first-layer rank argument and distributional directional derivatives that $d+1$ hidden neurons cannot be reduced.**

## Method

### Overall Architecture
All constructions share a single grid-quantization backbone. Given $f \in C([0,1]^d)$ with $\|f\|_{L^\infty} \le R$ and target accuracy $\varepsilon > 0$, one selects a dyadic step $\delta \in (\varepsilon/4, \varepsilon/2]$, grid resolution $M$ satisfying $\omega_f(1/M) \le \varepsilon/2$, and a power-of-two radix $B$, partitioning $[0,1]^d$ into $K = (M+1)^d$ half-open cells $Q_\ell$. For any input $x$, the $d$ neurons in the first hidden layer apply coordinate-wise floor operations $m_j(x_j) = \lfloor M x_j \rfloor$, whose weighted sum forms the unique cell address $r(x) \in \{0,\dots,K-1\}$. Each network variant then decodes the cell's quantized index $q_{r(x)}$ from one closed-form integer parameter using its activation, and an affine output layer restores $-R + \delta q_{r(x)}$ with uniform error strictly below $\varepsilon$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Input x ∈ [0,1]^d"] --> H1["Grid Quantization & Addressing<br/>Layer-1 d neurons floor coords into r(x)"]
    H1 -->|"Optimal d+1 neurons · digit lookup"| D1["Digit-Extraction Activation ϱ<br/>Single neuron reads q_r(x) from Nf"]
    H1 -->|"Optimal d+1 neurons · bit-optimal"| D2["Spanning-Tree Difference Encoding & ϱ̃<br/>Single neuron sums base-5 tree diffs"]
    H1 -->|"Elementary d+3 / d+2(skip)"| D3["Elementary Floor-Exponential σ<br/>2^(-r log2 B) shift + floor decoding"]
    D1 --> Out["Affine Output Layer<br/>Outputs f̂_r(x) = -R + δ q_r(x)"]
    D2 --> Out
    D3 --> Out
```

### Key Designs

**1. Grid Quantization & Addressing: bijectively encoding $d$-dimensional coordinates into one cell index with $d$ neurons**

To avoid $O(d^2)$ subnetwork sums or non-constructive torus windings, the first hidden layer dedicates exactly one neuron per input dimension to discretize $[0,1]^d$. Each neuron scales and shifts its coordinate into the activation's floor branch to obtain $m_j(x_j) = \lfloor M x_j \rfloor \in \{0,\dots,M\}$. Passing these outputs through the fixed weight vector $(1, M+1, \dots, (M+1)^{d-1})$ computes the base-$(M+1)$ address $r(x) = \sum_{j=1}^d (M+1)^{j-1} m_j(x_j) \in \{0,\dots,K-1\}$. Because every point in cell $Q_\ell$ lies within $\ell_\infty$-distance $1/M$ of its representative grid point $x^{(\ell)}$ and the quantized value $\hat{f}_\ell = -R + \delta q_\ell$ has error below $\delta \le \varepsilon/2$, realizing $\hat{f}_{r(x)}$ guarantees $\|f - \Phi\|_{L^\infty([0,1]^d)} < \varepsilon$.

**2. Digit-Extraction Activation $\varrho$: attaining the optimal $d+1$ hidden-neuron count in closed form**

Once $r(x)$ is formed, achieving the minimum total count of $d+1$ hidden neurons requires a single second-layer neuron to retrieve $q_{r(x)}$. The paper defines an explicit, problem-independent piecewise-constant activation $\varrho \in L^1_{\text{loc}}(\mathbb{R})$: on $(-\infty, 0)$ it equals $\lfloor t \rfloor$ to power the first layer, while $[0, \infty)$ is partitioned into blocks $[S_n, S_{n+1})$ enumerating every $n \in \mathbb{N}_+$, every $n$-digit base-$(n+1)$ integer $j$, and every position $r \in \{0,\dots,n-1\}$, taking the constant value $b_r(j)$ (the $r$-th digit of $j$) on the unit interval $I_{n,j,r} = [S_n + nj + r, S_n + nj + r + 1)$. Packing $q_0,\dots,q_{K-1}$ into $J_f = \sum_{\ell=0}^{K-1} q_\ell (n+1)^{n-1-\ell}$ with $n = \max\{K, B-1\}$ and setting the second-layer bias via $N_f = S_n + n J_f$, the single second-layer neuron evaluates $\varrho(N_f + r(x)) = q_{r(x)}$. The resulting $(d,1)$ network uses $3d+3$ nonzero rational parameters, all given in closed form.

**3. Spanning-Tree Difference Encoding & $\tilde{\varrho}$: removing the log factor to achieve optimal $\Theta(\varepsilon^{-d/\alpha})$ bit complexity**

Storing absolute indices $q_\ell \in \{0,\dots,B-1\}$ spends $\log_2(n+1)$ or $\log_2 B$ bits per cell, giving $\Phi^{\varrho}_{f,\varepsilon}$ a bit complexity of $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ over the $\alpha$-Hölder class $H^\alpha_{\lambda,R}([0,1]^d)$—a logarithmic factor above the Kolmogorov–Tikhomirov $\varepsilon$-entropy lower bound $\Omega(\varepsilon^{-d/\alpha})$. Inspired by neighbor-difference coding, the paper equips $\{0,\dots,K-1\}$ with a fixed spanning tree rooted at $0$: the parent $p(\ell)$ of any $\ell \neq 0$ decrements the lowest nonzero base-$(M+1)$ digit of $\ell$ by $1$. Since neighboring grid points differ by $1/M$ in only one coordinate, $\omega_f(1/M) \le \varepsilon/2 < 2\delta$ forces every difference $\Delta_\ell = q_\ell - q_{p(\ell)}$ into $\{-2,-1,0,1,2\}$, which fits in a single base-5 digit.

$$\tilde{J}_f := \sum_{\ell=1}^{K-1} (\Delta_\ell + 2)\, 5^{\ell-1}, \qquad \sum_{k \in A(\ell)} \Delta_k = q_\ell - q_0$$

The redesigned piecewise-constant activation $\tilde{\varrho}$ partitions $[0,\infty)$ into blocks indexed by grid shapes $(M,d)$ and sums the base-5 digits of $\tilde{J}_f$ (shifted by $-2$) along the path $A(\ell)$ from $\ell$ to the root $0$, outputting $q_{r(x)} - q_0$ in one neuron while the output bias $-R + \delta q_0$ restores the baseline. This preserves the $(d,1)$ architecture while tightening the stored integer $\tilde{N}_f$ to $K \log_2 5 + O(\log(1/\varepsilon)) = \Theta(\varepsilon^{-d/\alpha})$ bits, achieving simultaneous optimality in both neuron count and bit complexity.

**4. Elementary Floor-Exponential Activation $\sigma$: closed-form $d+3$ (or $d+2$ with skip) networks without lookup activations**

Because $\varrho$ and $\tilde{\varrho}$ embed lookup tables into the real line, the paper replaces table lookup with elementary radix arithmetic using a single elementary activation:

$$\sigma(t) = \begin{cases} 2^t - 1, & t < 0, \\ \lfloor t \rfloor, & t \ge 0. \end{cases}$$

Packing the quantized values into the base-$B$ integer $A_f = \sum_{\ell=0}^{K-1} q_\ell B^\ell$ (with $B$ a power of two), the $r(x)$-th digit is recovered by $q_{r(x)} = \lfloor A_f / B^{r(x)} \rfloor - B \lfloor A_f / B^{r(x)+1} \rfloor$. A three-hidden-layer network of widths $(d,1,2)$ executes this directly: layer 1 computes $u(x) = \lfloor M x \rfloor$ on the nonnegative branch; layer 2 uses one neuron on the negative exponential branch to produce $v(x) = \frac{1}{2} B^{-r(x)} - 1$; layer 3 applies the floor branch to two neurons to obtain $T_0(x) = \lfloor A_f B^{-r(x)} \rfloor$ and $T_1(x) = \lfloor A_f B^{-r(x)-1} \rfloor$; and the output layer subtracts $B T_1$ from $T_0$. Adding one skip connection from layer 2 to the output eliminates the $T_0$ neuron (widths $(d,1,1)$, $d+2$ neurons total): replacing $\lfloor A_f B^{-r(x)} \rfloor$ with $A_f B^{-r(x)}$ adds a fractional remainder $\delta \eta_{r(x)} \in [0, \delta)$ that partially offsets the downward floor quantization bias and keeps the uniform error below $\varepsilon$. Unlike Yarotsky's $d+2$ construction, this uses a single elementary activation with closed-form rational parameters evaluable via bit shifts.

**5. Exact Lower Bound & Continuity Boundary: proving $\nu_d = d+1$ and characterizing the $L^\infty$ vs. $L^p$ gap**

Theorem 3.4 establishes that no network in $\mathcal{N}^{\text{skip}}(n; \phi)$ with $|n| \le d$ and $\phi \in L^1_{\text{loc}}(\mathbb{R})$ is universal for $d \ge 2$ by combining two activation-independent obstructions. First, if the first hidden layer has width $n_1 < d$, the weight matrix $W_1$ has a nontrivial kernel along which the network is constant, forcing a positive $L^\infty$ error against $f_0(x) = \zeta \|x - x_0\|_\infty^\alpha$ (Proposition 3.2). Second, if the network has depth $L=1$, choosing a unit direction orthogonal to each neuron's weight vector and composing their distributional directional derivatives yields an operator $L_v$ that annihilates every single-layer network ($\phi \in L^1_{\text{loc}}$) while leaving the real-analytic test function $h(x) = \exp(\|x\|_2^2)$ nonzero, again forcing a uniform lower bound (Proposition 3.3). Together they force $|n| \ge d+1$, proving $\nu_d = d+1$. Appendix E further proves that discontinuity is necessary for $L^\infty$ optimality at $d=2$: no 3-neuron continuous-activation network without skip connections can uniformly approximate $f_c(x) = \|x-x_0\|_2 + \frac{1}{10}(y_1^3+2y_2^3)$ (Proposition E.1). Yet under $L^p$ ($0 < p < \infty$), replacing the jumps of $\varrho$ with linear ramps of geometrically shrinking widths along the negative axis yields a continuous activation $\varrho_c$ that recovers the $(d,1)$ architecture with the same bit complexity (Theorem E.3). Appendix F extends both upper and lower bounds to $d_{\text{out}}$-dimensional outputs, showing $\nu_{d,d_{\text{out}}} = d + d_{\text{out}}$ without skip connections.

### A Worked Example
Consider $d=2$ and grid resolution $M=3$ (Figure 1 and Table 5). Layer 1 maps $(x_1, x_2) \in [0,1]^2$ to integer coordinates $m_1, m_2 \in \{0,1,2,3\}$, which layer 2 encodes into $K = (3+1)^2 = 16$ base-4 addresses $\ell \in \{0,\dots,15\}$. For a point in cell $Q_{14}$ (base-4 address $(32)_4$, i.e., $m_1=2, m_2=3$), the spanning tree of $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ repeatedly decrements the lowest nonzero base-4 digit to trace the root path $(32)_4 \to (31)_4 \to (30)_4 \to (20)_4 \to (10)_4 \to (0)_4$, giving $A(14) = \{14, 13, 12, 8, 4\}$. The single second-layer neuron extracts those five base-5 digits from $\tilde{N}_f$, subtracts $2$ from each, and sums them to recover $q_{14} - q_0$; adding the output bias $-R + \delta q_0$ yields $\hat{f}_{14}$ exactly.

## Key Experimental Results

### Main Results
The paper benchmarks its theoretical constructions against prior fixed-size universal approximators (Table 1) and performs exact-arithmetic numerical verification (Section 6, Appendices F–H) in Python using `Fraction` and `gmpy2` arbitrary-precision integers (`mpz`) on four 2D functions $f_1,\dots,f_4$ (including the non-smooth $1/2$-Hölder function $f_2$ and the level-3 Koch snowflake distance function $f_4$), two 3D functions $f_5, f_6$ (evaluated on 3,004 or 3,008 exact dyadic/boundary/corner test points), and the 2D vector field $f_7$.

| Reference / Construction | Hidden Neurons | Depth | Activation | Parameters | Parameter Form | Bit Complexity on $H^\alpha_{\lambda,R}$ |
|---|---|---|---|---|---|---|
| Maiorov & Pinkus (1999) | $O(d^2)$ | 2 | analytic sigmoidal | $O(d^2)$ | existence | — |
| Yarotsky (2021) | $d+2$ (skip) | 3 | two: floor + analytic (E) | $2d+5$ | existence | — |
| Zhang et al. (2022) | $\le 396d(2d+1)$ | 11 | $C^0$ EUAF (E) | $O(d^2)$ | existence | — |
| Li et al. (2026) ($L^p$) | $3d+13$ | 6 | Lipschitz DTA (E) | $\le 8d+27$ | closed-form | — |
| **Ours $\Phi^{\varrho}_{f,\varepsilon}$ (Thm 3.1)** | **$d+1$ (optimal)** | 2 | explicit piecewise const. $\varrho$ | $3d+3$ | **closed-form** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **Ours $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ (Thm 3.1)** | **$d+1$ (optimal)** | 2 | explicit piecewise const. $\tilde{\varrho}$ | $3d+3$ | **closed-form** | **$\Theta(\varepsilon^{-d/\alpha})$ (optimal)** |
| **Ours $\Phi^{\sigma}_{f,\varepsilon}$ (Thm 4.1)** | $d+3$ | 3 | single floor-exponential $\sigma$ (E) | $2d+8$ | **closed-form** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **Ours $\Phi^{\sigma,\text{skip}}_{f,\varepsilon}$ (Thm 4.1)** | $d+2$ (skip) | 3 | single floor-exponential $\sigma$ (E) | $2d+6$ | **closed-form** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **Ours $\Phi^{\varrho_c}_{f,\varepsilon,p}$ ($L^p$, Thm E.3)** | $d+1$ | 2 | explicit continuous $\varrho_c$ | $3d+3$ | **closed-form** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |

The table below summarizes the finest tested accuracy for each function from Table 6 and Table 2, reporting grid size $K$, integer encoding bit lengths, and empirical maximum errors (all strictly below $\varepsilon$):

| Function ($d, \alpha$) | Target $\varepsilon$ | Grid $K$ | $\operatorname{bit}(A_f)$ | $\operatorname{bit}(N_f)$ | $\operatorname{bit}(\tilde{N}_f)$ | $E_\varrho / E_{\tilde{\varrho}} / E_\sigma$ | $E_{\sigma,\text{skip}}$ |
|---|---|---|---|---|---|---|---|
| $f_1$ ($d=2, \alpha=1$) | $2^{-7}$ ($0.00781$) | 649,636 | 6,496,358 | 12,544,008 | **1,508,426** | 0.0056 | 0.0045 |
| $f_2$ ($d=2, \alpha=1/2$) | $2^{-3}$ ($0.125$) | 616,225 | 4,313,574 | 11,851,923 | **1,430,848** | 0.0911 | 0.0734 |
| $f_3$ ($d=2, \alpha=1$) | $2^{-5}$ ($0.03125$) | 1,481,089 | 11,848,711 | 30,359,706 | **3,439,002** | 0.0301 | 0.0276 |
| $f_4$ ($d=2, \alpha=1$, Koch) | $2^{-5}$ ($0.03125$) | 1,375,929 | 11,007,430 | 28,057,917 | **3,194,828** | 0.0268 | 0.0209 |
| $f_5$ ($d=3, \alpha=1$) | $2^{-4}$ ($0.0625$) | 2,000,376 | 14,002,630 | 41,871,557 | **4,644,749** | 0.0476 | 0.0412 |
| $f_6$ ($d=3, \alpha=1$) | $2^{-4}$ ($0.0625$) | 704,969 | 4,934,781 | 13,695,580 | **1,636,906** | 0.0517 | 0.0453 |
| $f_7$ ($d=2, d_{\text{out}}=2$) | $2^{-6}$ ($0.01563$) | 324,900 | 6,497,998 | 11,897,622 | **1,508,824** | 0.0081 | 0.0066 |

### Ablation Study
Rather than neural module ablations, Appendix G (Tables 3 and 4) provides a systematic computational-cost comparison across all four constructions, pairing asymptotic bit-operation bounds with single-threaded wall-clock times (AMD Ryzen Threadripper PRO 5975WX, Python + `gmpy2`, evaluation median over 32 random dyadic points):

| Construction | Theoretical Construction | Theoretical Evaluation | $f_1$ ($\varepsilon=2^{-7}$) Constr. / Eval. | $f_5$ ($\varepsilon=2^{-4}$) Constr. / Eval. | Dominant Bottleneck |
|---|---|---|---|---|---|
| $\Phi^{\varrho}_{f,\varepsilon}$ | $O(\varepsilon^{-2d/\alpha}\log^2(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | 14,442 s / 56 ms | 198,147 s / 242 ms | >88% of build time spent summing $S_n$ |
| $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | 34 ms / 23 ms | 155 ms / 98 ms | Base-5 conversion & path digit extraction |
| $\Phi^{\sigma}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | 19 ms / **0.10 ms** | 45 ms / **0.19 ms** | Power-of-two radix $B$ enables pure bit shifts |
| $\Phi^{\sigma,\text{skip}}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | 19 ms / **0.15 ms** | 45 ms / **0.36 ms** | Shares $A_f$ build; shift eval with lower error |

### Key Findings
- **Tight asymptotic constants confirmed numerically**: Across all 28 scalar settings and 6 vector settings, the normalized bit-length ratios $\operatorname{bit}(A_f)/(K\log_2 B)$, $\operatorname{bit}(N_f)/(n\log_2(n+1))$, and $\operatorname{bit}(\tilde{N}_f)/(K\log_2 5)$ converge cleanly to $1.0000$ as $\varepsilon$ decreases, matching Theorem 5.1.
- **Order-of-magnitude compression from spanning-tree differences**: On the largest 3D setting ($f_5$, $K=2{,}000{,}376$), $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ uses 4.64M bits—nearly 9× smaller than $\Phi^{\varrho}_{f,\varepsilon}$ (41.87M bits) and 3× smaller than $\Phi^{\sigma}_{f,\varepsilon}$ (14.00M bits).
- **Skip connection lowers both neuron count and empirical error**: Because floor quantization $q_\ell = \lfloor (f(x^{(\ell)})+R)/\delta \rfloor$ introduces a nonnegative downward truncation bias, retaining the fractional term $\delta \eta_{r(x)} \in [0,\delta)$ via the skip connection partially cancels this bias, making $E_{\sigma,\text{skip}}$ consistently smaller than $E_\varrho / E_{\tilde{\varrho}} / E_\sigma$ across every tested function and accuracy.
- **Elementary activation dominates in runtime**: Because $B$ is a power of two, evaluating $\Phi^{\sigma}_{f,\varepsilon}$ reduces to right-shifting $A_f$, taking at most $0.19\text{ ms}$ even at $1.4\times 10^7$ bits, whereas building $\Phi^{\varrho}_{f,\varepsilon}$ takes tens of hours due to the non-closed-form offset sum $S_n$.

## Highlights & Insights
- **Settles the exact minimum neuron count for fixed-size universality**: Pairs an explicit closed-form $(d,1)$ network without skip connections with a clean lower bound ($\nu_d = d+1$ for all $d \ge 2$ and all $\phi \in L^1_{\text{loc}}$) based on first-layer rank deficiency and distributional directional-derivative annihilation, while clarifying nonstandard neuron counts in early literature.
- **Quantifies the "curse of memory" and achieves simultaneous optimality**: By framing encoding cost via rational bit complexity and connecting it to Kolmogorov–Tikhomirov $\varepsilon$-entropy, the paper proves $\Omega(\varepsilon^{-d/\alpha})$ bits are unavoidable for any fixed-size approximator, and attains this exact bound alongside $d+1$ neurons via base-5 spanning-tree difference coding.
- **First closed-form single-elementary-activation universal approximator**: Replaces non-constructive irrational torus windings with a simple piecewise floor-exponential activation $\sigma$, achieving $d+3$ neurons ($d+2$ with skip) with rational parameters that support exact-arithmetic verification at $10^7$-bit scale.
- **Sharp separation between $L^\infty$ and $L^p$ continuity**: Demonstrates that $d+1$ neurons in $L^\infty$ necessarily require discontinuity (proved for $d=2$), whereas weakening to $L^p$ ($0 < p < \infty$) allows a continuous ramp-smoothed activation $\varrho_c$ to preserve the $(d,1)$ architecture and bit complexity.

## Limitations & Future Work
- **Pure representational theory, not trainable in practice**: As the authors acknowledge, minimal neuron count does not imply small memory or efficient optimization. Encoding integers reach millions of bits even at moderate $\varepsilon$, far exceeding standard floating-point precision (FP32/FP64) and gradient-based training, and lookup activations $\varrho, \tilde{\varrho}$ are non-differentiable.
- **Not bit-optimal for higher smoothness $s > 1$**: As noted in Remark 5.3, piecewise-constant cell approximation requires at least $\Omega(\varepsilon^{-d})$ bits regardless of smoothness $s > 1$, missing the $\Theta(\varepsilon^{-d/s})$ $\varepsilon$-entropy rate achievable with local polynomial/Taylor approximations.
- **Open theoretical problems**: Section 7 highlights three open questions: whether an elementary discontinuous activation can reach $d+1$ neurons (or $d+2$ without skip connections); what the exact minimum neuron count is for $L^\infty$ approximation with continuous activations; and whether fixed-size networks can achieve $\Theta(\varepsilon^{-d/s})$ bit complexity for $s > 1$.

## Related Work & Insights
- **vs Maiorov & Pinkus (1999) / Ismailov (2014) / Guliyev & Ismailov (2018)**: These foundational works established fixed-size universal approximation using analytic or $C^\infty$ sigmoidal activations, but require $O(d^2)$ hidden neurons under standard feedforward counting and give only existence proofs; this paper reaches the exact lower bound $d+1$ with closed-form rational weights.
- **vs Yarotsky (2021) & Zhang et al. (2022)**: Both introduced elementary superexpressive activations (e.g., floor+analytic, $\sin/\arcsin$, EUAF), with Yarotsky achieving $d+2$ neurons using two activations and skip connections, but relied on non-constructive irrational windings; this paper attains $d+2$ (skip) and $d+3$ (no skip) with a single elementary activation in closed form and rigorously quantifies Zhang et al.'s "curse of memory."
- **vs Li et al. (2026)**: Concurrent work gave closed-form $L^p$ constructions with $3d+13$ neurons using a Lipschitz activation (DTA) and bounded parameter magnitude ($\log T \ge c\varepsilon^{-d/\alpha}$) under continuity; this paper's bit-complexity lower bound holds for arbitrary (including discontinuous) activations, while cutting neuron count to the optimal $d+1$ even in $L^\infty$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the exact minimum neuron count ($\nu_d = d+1$) for fixed-size universal approximation and delivers the first construction simultaneously optimal in neuron count and bit complexity.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough exact-arithmetic verification up to $4.1\times 10^7$ bits across 2D/3D scalar and vector functions, complemented by operation-count and runtime analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp notation, rigorous proofs, and transparent discussion of historical neuron-counting conventions, continuity obstructions, and practical limitations.
- Value: ⭐⭐⭐⭐⭐ Closes a longstanding theoretical gap linking minimal neural architecture size to information-theoretic storage limits.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)
- [\[ICLR 2026\] The Effect of Attention Head Count on Transformer Approximation](../../ICLR2026/learning_theory/the_effect_of_attention_head_count_on_transformer_approximation.md)
- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)

</div>

<!-- RELATED:END -->
