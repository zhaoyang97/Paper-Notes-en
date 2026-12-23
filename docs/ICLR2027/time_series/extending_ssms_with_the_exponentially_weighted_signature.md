---
title: >-
  [Paper Note] Extending SSMs with the Exponentially Weighted Signature
description: >-
  [ICLR 2027][Time Series][State-Space Models] Introduces the exponentially weighted signature (EWS), unifying path signatures and state-space models under a linear CDE with arbitrary generators, causal clocks, and higher truncation depths, achieving top accuracy and rank on long time-series classification and state tracking.
tags:
  - ICLR 2027
  - Time Series
  - State-Space Models
  - Path Signature
  - Controlled Differential Equations
date: 2026-12-19
content_hash: 6246c8dbeac3e312
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/) for clean math rendering, diagrams, and cross-venue search.

# Extending SSMs with the Exponentially Weighted Signature

**Conference**: ICLR 2027  
**arXiv**: [2603.19198](https://arxiv.org/abs/2603.19198)  
**OpenReview**: [https://openreview.net/forum?id=8vm8TVPHjv](https://openreview.net/forum?id=8vm8TVPHjv)  
**Code**: [https://github.com/alexandre-bloch/exponentially-weighted-signature](https://github.com/alexandre-bloch/exponentially-weighted-signature)  
**Area**: Time Series  
**Keywords**: State-Space Models, Path Signature, Exponentially Weighted Signature, Controlled Differential Equations, Long Sequence Modeling  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/](https://en.papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/)  

## TL;DR
This paper introduces the exponentially weighted signature (EWS), a continuous-time layer that unifies path signatures and state-space models (SSMs) as solutions to a linear controlled differential equation, extending depth-one SSMs with arbitrary matrix generators, causal clocks, and higher truncation depths while retaining group-like structure, universality, and parallel associative scans.

## Background & Motivation
State-space models (SSMs) have become a dominant backbone for long-sequence modeling because their linear state recurrences enable parallel training alongside constant-memory recurrent inference. Viewed in continuous time, both linear time-invariant (LTI) SSMs—such as S4, S5, LinOSS, and D-LinOSS—and input-selective SSMs such as the Mamba family can be cast as linear controlled differential equations (linear CDEs) driven by the input path. Underlying every linear CDE is the signature of its driving path, a graded collection of iterated integrals whose linear functionals are universal on compact sets of paths.

Despite this theoretical bridge, classical signatures and modern SSMs suffer from complementary limitations. The path signature has no learnable parameters and weights all historical increments equally, lacking the fading memory required for stable long-sequence learning; prior extensions such as the exponentially fading memory (EFM) signature rely on fixed positive diagonal decay rates and a plain time clock, preventing them from capturing damped oscillations or polynomial memory kernels. Conversely, existing SSMs only compute depth-one iterated integrals: a single layer is strictly linear in the input path and must be stacked with nonlinearities to capture higher-order temporal or cross-channel interactions. Furthermore, LTI SSMs lack reparametrization invariance, while diagonal selective SSMs like Mamba struggle on formal-language state-tracking tasks that require negative eigenvalues or undamped rotations.

The authors bridge rough-path algebra and practical SSM design by weighting every increment inside the iterated integrals with the matrix exponential of a learnable generator evaluated over elapsed causal clock time. **Core idea: formulate the exponentially weighted signature (EWS) with a learnable lift, an arbitrary matrix generator (including rotation and Jordan blocks), a causal clock, and higher truncation depths, yielding a parallel-scannable layer that strictly generalizes LTI and selective SSMs while preserving the group-like algebra and universality of the signature.**

## Method

### Overall Architecture
An EWS layer ingests a bounded-variation path constructed from discrete observations (via piecewise-linear interpolation or cumulative integration), computes elapsed causal clock time from path increments, lifts the input channels through a learnable matrix, and evaluates depth-$N$ iterated integrals whose increments are exponentially weighted relative to the terminal clock time. Using a modified Chen identity, local interval transforms are combined via a parallel associative scan over the sequence length. The resulting graded tensor state can feed directly into a linear readout for single-layer sequence classification, or pass through depth-wise graded normalization and a gated residual feed-forward network when stacked into multi-block architectures.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Observed Sequence<br/>Bounded-Variation Path X"] --> B["Causal Clock Mechanism<br/>Non-Decreasing / Stopping Clock"]
    A --> C["Spectral & Jordan Block Generators<br/>Learnable Lift B & Generator A"]
    B --> D["EWS & Linear CDE Formulation<br/>Local Depth-N Weighted Integrals"]
    C --> D
    D --> E["Modified Chen Identity Parallel Scan<br/>Associative Reduction (r1,S1)★(r2,S2)"]
    E --> F["Graded Norm & Readout / Residual Block<br/>Sequence or Classification Output"]
```

### Key Designs

**1. EWS & Linear CDE Formulation: Bringing Fading Memory into Group-Like Iterated Integrals**

Classical signatures lack fading memory, whereas the Volterra signature weights increments locally between adjacent integration vertices and consequently loses the group-like algebraic structure. EWS resolves this by anchoring the exponential weighting of every increment in an iterated integral to the terminal clock time $\theta_t$. Given a generator $A \in \mathbb{R}^{m\times m}$, lift $B \in \mathbb{R}^{m\times d}$, and causal clock $\theta$, the depth-$n$ EWS over $[s,t]$ is defined as:

$$S_{\mathbb{A}}(X;\theta)_{s,t}^{(n)} = \int_{s < t_1 < \cdots < t_n < t} \big(e^{-(\theta_t - \theta_{t_1})A} B dX_{t_1}\big) \otimes \cdots \otimes \big(e^{-(\theta_t - \theta_{t_n})A} B dX_{t_n}\big)$$

This recovers the standard signature when $A=0, B=I$ and the EFM signature when $A$ is positive diagonal, $B=I$, and $\theta_t = t$. Extending $e^{-rA}$ as an algebra automorphism $D_A^r(v_1 \otimes \cdots \otimes v_n) = (e^{-rA}v_1) \otimes \cdots \otimes (e^{-rA}v_n)$ with induced derivation $\Lambda_A$, the authors prove that the EWS is the unique solution to the linear CDE $dS_{s,t} = -\Lambda_A S_{s,t} d\theta_t + S_{s,t} \otimes B dX_t$, making it a structured linear CDE (SLiCE). Crucially, because the weighting is anchored at the fixed endpoint $t$, the EWS over $[s,t]$ equals the ordinary signature of a re-weighted path. It therefore remains group-like and satisfies the shuffle product identity: any degree-$N$ polynomial of depth-one coordinates is a linear functional of the depth-$N$ EWS, providing single-layer nonlinearity and universality whenever paths are separated. Whereas a general SLiCE of state size $K=\sum_{n\le N}m^n$ requires $\mathcal{O}(dK)$ parameters, EWS generates all $K$ coordinates from $\mathcal{O}(m^2+dm)$ (or $\mathcal{O}(m+dm)$ for structured families) parameters, with length-independent factorial bounds $C^n/n!$ under positive-definite generators.

**2. Spectral & Jordan Block Generators: Oscillatory and Polynomial Memory Kernels Beyond Diagonal Decay**

At depth one, EWS computes a linear filter over lifted increments with kernel $e^{-(\theta_t-\theta_u)A}$, so the spectrum of $A$ governs its temporal basis. Real diagonal matrices yield only monotone Laplace decay modes (the regime of EFM and Mamba-1), which require large width to approximate oscillatory dynamics. The authors parametrize four learnable generator families: real diagonal, $2\times 2$ rotation blocks (conjugate pairs $a \pm i\omega$), dense/skew-symmetric matrices, and real or complex Jordan blocks.

With $2\times 2$ rotation blocks, the kernel produces damped sinusoids $e^{-ar}\cos(\omega r)$ and $e^{-ar}\sin(\omega r)$, turning depth-one EWS into a learnable short-time Fourier transform (STFT) filter bank whose higher depths linearly capture band energies and cross-channel interactions. Beyond diagonalizable dynamics, Proposition 2 establishes that a Jordan block of size $K+1$ with eigenvalue $\lambda \ge 0$ generates polynomial-exponential (gamma) memory kernels directly at depth one:

$$g_\ell(X)_t = \int_0^t \frac{(t-u)^\ell}{\ell!} e^{-\lambda(t-u)} dX_u^i, \qquad \ell \le K$$

For any $\ell \ge 1$, no generator diagonalizable over $\mathbb{C}$—of any state dimension—can represent $g_\ell$ as a depth-one linear readout; even the classical signature requires depth at least $\ell+1$ when $\lambda=0$, and neither finite-depth signatures (for $\lambda>0$) nor EFM can represent it exactly.

**3. Causal Clock Mechanism: Generalizing Step Sizes to Reparametrization-Invariant and Stopping Clocks**

LTI SSMs advance memory strictly with physical time, sacrificing reparametrization invariance and uniform handling of uninformative segments. EWS replaces fixed step sizes with a causal clock $\theta_{t_j} = \sum_{t_i \le t_j} f(\Delta X_i)$ drawn from five families: time ($\Delta t$), variation ($\|\Delta X\|$), blended ($\alpha\Delta t + (1-\alpha)\|\Delta X\|$), gated ($\mathrm{ReLU}(w\cdot \Delta X - b)$), and clamped ($\frac{1}{c}\sum_{k=1}^K \min(1, \mathrm{ReLU}(w\cdot \Delta X - b_k))$).

This generalizes SSM step sizes along two axes. When $f$ is positively homogeneous (such as the variation clock or zero-bias gated clock), EWS simultaneously achieves reparametrization invariance and fading memory—combining properties that LTI SSMs and classical signatures cannot hold together. Meanwhile, gated and clamped clocks act as stopping clocks: whenever $f(\Delta X)=0$, clock time halts and the state experiences zero decay. Paired with undamped rotation blocks, the layer rotates its state only on informative tokens and preserves phase indefinitely across irrelevant inputs, which is essential for length-generalizing state tracking.

**4. Modified Chen Identity Parallel Scan & Closed-Form SSM Conversion: Parallel Efficiency and Exact Equivalence**

Because the exponential weights depend on the terminal time $t$, the classical Chen identity does not directly apply. Theorem 1(ii) proves that EWS satisfies a modified Chen identity for every $u \in [s,t]$:

$$S_{\mathbb{A}}(X;\theta)_{s,t} = D_A^{\theta_t - \theta_u}\big(S_{\mathbb{A}}(X;\theta)_{s,u}\big) \otimes S_{\mathbb{A}}(X;\theta)_{u,t}$$

Consequently, the binary operator $(r_1, S_1) \star (r_2, S_2) = (r_1 + r_2,\, D_A^{r_2}(S_1) \otimes S_2)$ over pairs of clock increments and local EWS states is strictly associative, enabling $O(\log L)$-depth parallel associative scans at arbitrary truncation depth.

At depth one, holding the input piecewise constant between observations (rectilinear embedding so $X_t = \int_0^t x_s ds$ is piecewise linear) turns the modified Chen identity into the exact recurrence $S_j = e^{-\Delta\theta_j A} S_{j-1} + G_{\Delta\theta_j}(A) B x_j$ with $G_r(A) = \int_0^r e^{-sA} ds$, avoiding discretization error entirely. Matching coefficients via $A = -\Delta^{-1}\log(\bar{A})$ and $B = G_\Delta(A)^{-1}\bar{B}$ converts trained S4D, S5, S4, LRU, LinOSS-IM, LinOSS-IMEX, and nearly all D-LinOSS layers into depth-one EWS in closed form (verified to $10^{-15}\text{–}10^{-10}$ relative error). Setting the clock to the accumulated step size $\theta_t = \sum_{s\le t}\Delta_s$ similarly maps each channel of Mamba-1 and each head of Mamba-2 exactly to a depth-one EWS.

### Loss & Training
- **Local interval evaluation**: At depth $N=1$, local EWS updates $\varphi_1(-\Delta\theta A)B\Delta X$ are computed exactly to floating-point precision. At depth $N=2$, rotation and Jordan families use closed-form analytical expressions, while general generators use a numerical approximation with median relative error $10^{-5}\text{–}10^{-4}$.
- **Graded normalization & residual blocks**: Because tensor levels scale as $C^n/n!$, stacked EWS blocks apply level-wise RMS normalization $\Gamma(S)^{(n)} = g_n S^{(n)} / \max\{\rho_n, \varepsilon_n\}$ before linear projection $C$, residual addition, and a gated GELU feed-forward branch.
- **Task setups**: UEA classification and synthetic tasks use a single EWS layer with linear readout (Adam, cross-entropy/MSE). PPG-DaLiA stacks 4 depth-one blocks (complex Jordan generator + clamped clock, L2 loss); Weather uses 1 depth-one block (real Jordan generator + time clock, L1 loss); formal-language state tracking stacks 2 depth-one blocks (gated/clamped clock with rotation/skew generator in block 1, variation clock in block 2, AdamW with cosine decay and label smoothing), trained on lengths 3–40 and evaluated on 40–256.

## Key Experimental Results

### Main Results

**Table 1: Test accuracy (%) on six UEA long multivariate time-series classification datasets (5-seed mean ± std)**

| Model | EigenWorms | Ethanol | Heartbeat | Motor | SCP1 | SCP2 | Avg. Acc. | Avg. Rank | Mean Params |
|-------|-----------|---------|-----------|-------|------|------|-----------|-----------|-------------|
| Log-NCDE | 85.6±5.1 | 34.4±6.4 | 75.2±4.6 | 53.7±5.3 | 83.1±2.8 | 53.7±4.1 | 64.3 | 7.50 | 74.5k |
| S5 | 81.1±3.7 | 24.1±4.3 | 77.7±5.5 | 47.7±5.5 | **89.9±4.6** | 50.5±2.6 | 61.8 | 7.83 | 84.3k |
| Mamba | 70.9±15.8 | 27.9±4.5 | 76.2±3.8 | 47.7±4.5 | 80.7±1.4 | 48.2±3.9 | 58.6 | 10.33 | 477.2k |
| BD-SLiCE | 86±4 | 29±7 | 77±6 | 53±3 | 85±2 | 54±8 | 64.0 | 6.50 | 4.0k |
| LinOSS-IM | **95.0±4.4** | 29.9±0.6 | 75.8±3.7 | 60.0±7.5 | 87.8±2.6 | 58.2±6.9 | 67.8 | 3.67 | 272.4k |
| D-LinOSS | 93.9±3.2 | 29.9±0.6 | 75.8±4.9 | **61.1±2.0** | 88.9±3.0 | **58.6±2.3** | 68.0 | 3.17 | 270.4k |
| PD-SSM | 90.0±5.7 | 34.7±4.0 | **80.0±2.6** | 60.0±3.7 | 80.9±2.0 | 56.1±8.6 | 67.0 | 4.50 | 134.9k |
| FLASH PD-SSM | 93.8±1.4 | 43.7±2.9 | 77.2±6.6 | 57.9±6.0 | 86.1±2.8 | 56.1±3.1 | 69.1 | 3.83 | – |
| **EWS (single layer)** | 93.3±1.4 | **71.9±4.8** | **80.0±4.5** | **61.1±5.0** | 87.1±2.5 | 56.5±5.8 | **75.0** | **2.33** | **3.8k** |

**Table 2: Long-horizon regression (PPG-DaLiA, length 49,920) and forecasting (Weather, horizon 720)**

| Task / Metric | Model | Error | Params | Note |
|---------------|-------|-------|--------|------|
| PPG-DaLiA (MSE $\times 10^{-2}$) | Mamba | 10.65±2.20 | 797k | Stacked selective SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | Log-NCDE | 9.56±0.59 | 76k | Neural CDE |
| PPG-DaLiA (MSE $\times 10^{-2}$) | LinOSS-IM | 6.4±0.23 | 29k | Oscillatory SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | D-LinOSS | 6.16±0.73 | 151k | Damped oscillatory SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | **EWS ($N=1$)** | **5.90±0.73** | **11k** | 4 blocks, complex Jordan + clamped clock, 13× fewer params |
| Weather (MAE) | Informer | 0.731 | 19.5M | Long-sequence Transformer |
| Weather (MAE) | S4 | 0.578 | ≈100k | LTI SSM |
| Weather (MAE) | D-LinOSS | 0.538±0.052 | 301k | 5-seed mean |
| Weather (MAE) | LinOSS-IMEX | 0.508 | 1.3M | 5 stacked blocks |
| Weather (MAE) | **EWS ($N=1$)** | **0.473±0.002** | **19k** | Single block, real Jordan + time clock |

### Ablation Study

**Table 3: Formal-language state tracking and EWS clock/generator ablations (length 40–256 accuracy %)**

| Config / Model | Cycle nav. | Even pairs | Mod. arith. | Parity | Avg. | Note |
|----------------|-----------|-----------|------------|--------|------|------|
| S4D | 23.7±1.1 | 68.7±4.7 | 21.7±0.4 | 51.2±1.0 | 41.3 | Fixed-step LTI SSM |
| Mamba | 48.4±2.2 | **100.0±0.0** | 33.1±6.6 | 54.2±2.1 | 58.9 | Real diagonal selective SSM |
| Mamba-3 | 69.0±11.7 | **100.0±0.0** | 46.8±5.5 | 76.5±7.8 | 73.0 | Rotation coupled with decay |
| Gated DeltaProduct$[-1,1]$ | 46.3±6.6 | **100.0±0.0** | 78.4±10.9 | 98.0±1.4 | 80.7 | Non-diagonal Householder updates |
| D-DE-SLiCE | 73.3±29.4 | 84.8±8.5 | **98.4±0.7** | 83.8±11.3 | 85.1 | Structured linear CDE |
| PD-SSM | 99.5±0.7 | 99.7±0.3 | 96.2±3.4 | 99.9±0.1 | 98.8 | Sparse permutation-diagonal SSM |
| **EWS (full)** | **99.99±0.01** | **100.0±0.0** | 96.7±0.8 | **99.99±0.01** | **99.2** | Gated/clamped clock + rotation/skew generator |
| EWS w/ time clock | 28.9±1.6 | 58.1±1.3 | 20.7±0.4 | 53.1±0.8 | 40.2 | Drops to LTI level (-59.0%) |
| EWS w/ real diagonal generator | 52.1±3.2 | 99.6±0.3 | 39.7±3.2 | 54.9±1.0 | 61.6 | Loses complex/negative eigenvalues (-37.6%) |
| EWS w/ both (learned EFM) | 50.2±9.5 | 90.9±2.0 | diverged | 54.7±0.6 | – | Loses both selectivity and rotations |

**Table 4: Truncation depth ablation on UEA classification (selected configurations, test accuracy %)**

| Dataset | $N=1$ | $N=2$ | $N=3$ | Validation-selected depth & gain vs. $N=1$ |
|---------|-------|-------|-------|--------------------------------------------|
| EigenWorms | 85.6±4.8 | **93.3±1.4** | 92.2±4.1 | $N=2$ (+7.7%) |
| EthanolConcentration | 66.3±8.9 | **71.9±4.8** | 71.4±3.7 | $N=2$ (+5.6%) |
| Heartbeat | 76.1±5.9 | 77.4±2.7 | **80.0±4.5** | $N=3$ (+3.9%) |
| MotorImagery | 50.5±6.8 | 52.6±7.4 | **61.1±5.0** | $N=3$ (+10.6%) |
| SelfRegulationSCP1 | 86.1±3.8 | **87.1±2.5** | 81.7±2.1 | $N=2$ (+1.0%) |
| SelfRegulationSCP2 | **58.6±5.3** | 47.4±6.2 | 56.5±5.8 | $N=3$ (-2.1%) |

### Key Findings
- **Higher truncation depth unlocks single-layer nonlinearity**: On synthetic spectral targets, depth-one EWS already matches causal STFT coefficients $F_1$ (MSE $3.5\times 10^{-5}$ vs. $>0.44$ for EFM/Signature), but stalls at majority-class accuracy (69.5%) regardless of width on quadratic high-band energy $F_2$ and burst detection $F_3$; depth two drops $F_2$ MSE to $7.3\times 10^{-4}$ and lifts $F_3$ accuracy to 94.7%. On TUAB abnormal EEG detection (Appendix F.2), an 8-head depth-two EWS (20k params) achieves 79.90% balanced accuracy and 0.8824 AUROC, far above depth one (62.47% / 0.6665) and matching pretrained BIOT (3.2M params).
- **Both learned clocks and non-real spectra are indispensable for state tracking**: Replacing the learned gated/clamped clock with a time clock collapses average regular-language accuracy from 99.2% to 40.2% because rotations can no longer condition on token occurrences. Restricting generators to real diagonal matrices drops accuracy to 61.6%, confirming that undamped rotations (complex/negative eigenvalues) are required for parity, cycle navigation, and modular arithmetic.
- **Extreme parameter efficiency vs. higher-depth memory cost**: A single EWS layer averages just 3.8k parameters across UEA while outperforming multi-block SSMs with 270k parameters, including a large margin on EthanolConcentration (71.9% vs. 43.7%, verified not to stem solely from derivative-path preprocessing). However, depth $N=3$ with wider states incurs substantial activation memory—peaking at 34.5GB on MotorImagery.

## Highlights & Insights
- **Terminal-time anchoring preserves group-like algebra**: Unlike the Volterra signature's local vertex-to-vertex kernel weighting, anchoring every increment's exponential weight to the terminal clock time makes the EWS an ordinary signature of a re-weighted path over each interval. This single architectural choice preserves shuffle closure, universality, and the associative modified Chen identity needed for parallel scans.
- **Jordan blocks bring gamma memory kernels to depth-one SSMs**: Whereas existing SSMs almost exclusively employ diagonal or diagonalizable $2\times 2$ oscillatory blocks, the paper proves Jordan blocks unlock polynomial-exponential memory kernels at depth one, and validation organically selects Jordan generators on Weather, PPG-DaLiA, and EigenWorms.
- **Lossless closed-form conversion of pretrained SSMs**: Demonstrating $10^{-15}\text{–}10^{-10}$ numerical equivalence for converting S4, S5, LRU, LinOSS, D-LinOSS, Mamba-1, and Mamba-2 into depth-one EWS gives practitioners a direct pathway to lift trained SSM checkpoints into continuous-time or higher-depth EWS models.

## Limitations & Future Work
- **Exponential state-size growth with truncation depth**: Depth $n$ requires $m^n$ state coordinates, causing peak memory to grow rapidly despite small parameter counts (34.5GB on MotorImagery; out-of-memory at $N=3$ for 8-head TUAB). Hardware-aware fused scan kernels and log-signature compression exploiting group-like redundancy (reducing depth two from $m^2$ to $m(m-1)/2$) are concrete next steps.
- **Dense sampling overhead and solvable Lie algebra constraint**: Like standard SSMs, EWS updates at every observation, making densely sampled series expensive; adapting log-ODE multi-step updates from Log-NCDE could mitigate this. Additionally, a single EWS layer generates a solvable Lie algebra and cannot represent non-solvable finite automata without stacking layers.
- **Scalar clock sharing and per-dataset configuration search**: All generator blocks within a layer share a single scalar clock (unlike Mamba-3's per-rotation angles), so extending to vector-valued clocks remains future work. Current benchmarks also rely on Optuna searches to pick generator families, clocks, and path preprocessing per dataset, leaving a unified default configuration and large-scale language modeling untested.

## Related Work & Insights
- **vs. EFM Signature (Abi Jaber & Sotnikov, 2025) & Volterra Signature (Hager et al., 2026)**: EFM is restricted to fixed positive real diagonal rates and a time clock, precluding oscillatory or polynomial kernels; Volterra signatures support general kernels but sacrifice group-like structure and associative parallel scans. EWS strictly generalizes EFM with learnable arbitrary generators and causal clocks while retaining group-like algebra.
- **vs. Structured Linear CDEs (SLiCE, Walker et al., 2025)**: SLiCE directly parametrizes linear CDE vector fields with $\mathcal{O}(dK)$ parameters for state size $K$. EWS is a highly structured SLiCE whose $K$-dimensional tensor dynamics are induced solely by $(A, B)$, providing shuffle closure and spectral inductive biases that substantially outperform BD-SLiCE and D-DE-SLiCE on UEA classification and state tracking.
- **vs. Mamba / Mamba-2 / LinOSS / D-LinOSS**: Each of these SSMs embeds exactly as a depth-one EWS special case. EWS extends them with undamped rotations (avoiding Mamba-3's coupled decay), learnable Jordan blocks, and single-layer higher-depth integrals, though it currently lacks the device-optimized CUDA kernels that power Mamba at LLM scale.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly unifies path signatures and mainstream SSMs via terminal-anchored exponential weighting, combining Jordan-block spectral theory, causal clocks, and parallel-scannable higher depths.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic spectral recovery, long time-series classification, regression, forecasting, EEG detection, formal-language state tracking, and exact SSM conversion checks; minor gaps are per-dataset search overhead and absence of large-scale NLP benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous yet intuitive presentation where theoretical propositions directly predict and explain empirical ablations.
- Value: ⭐⭐⭐⭐⭐ Provides both a unifying theoretical foundation for continuous-time sequence models and a clean open-source JAX implementation with broad impact for time-series and scientific ML.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] WaLRUS: Wavelets for Long-range Representation Using SSMs](../../NeurIPS2025/time_series/walrus_wavelets_for_long-range_representation_using_ssms.md)
- [\[ICML 2025\] WAVE: Weighted Autoregressive Varying Gate for Time Series Forecasting](../../ICML2025/time_series/wave_weighted_autoregressive_varying_gate_for_time_series_forecasting.md)
- [\[NeurIPS 2025\] Scalable Signature Kernel Computations for Long Time Series via Local Neumann Series Expansions](../../NeurIPS2025/time_series/scalable_signature_kernel_computations_for_long_time_series_via_local_neumann_se.md)
- [\[ICLR 2027\] MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting](muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti.md)
- [\[ICLR 2027\] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode.md)

</div>

<!-- RELATED:END -->
