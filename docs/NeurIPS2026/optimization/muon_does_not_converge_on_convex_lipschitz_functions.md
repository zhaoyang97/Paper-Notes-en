---
title: >-
  [Paper Note] Muon Does Not Converge on Convex Lipschitz Functions
description: >-
  [English edition / 英文版][NeurIPS2026][Optimization] The paper shows that the spectral descent optimizer Muon fails to converge on convex Lipschitz objectives regardless of stepsize schedule, proves its equivalence to signed momentum on diagonal matrices, and reveals that an error-feedback theoretical fix actually degrades empirical performance on CIFAR-10 and nanoGPT.
tags:
  - "NeurIPS2026"
  - "Optimization"
  - "Muon"
  - "spectral descent"
  - "convex Lipschitz functions"
  - "error feedback"
  - "signed momentum"
content_hash: 61f60177e93e895e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions/) for clean math rendering, diagrams, and cross-venue search.

# Muon Does Not Converge on Convex Lipschitz Functions

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08980](https://arxiv.org/abs/2605.08980)  
**OpenReview**: [https://openreview.net/forum?id=78YklG22EU](https://openreview.net/forum?id=78YklG22EU)  
**Area**: Optimization  
**Keywords**: optimization theory, Muon optimizer, convex Lipschitz functions, error feedback, non-Euclidean subgradient methods  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions/](https://en.papernotes.org/NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions/)  

## TL;DR

The paper proves that the spectral descent optimizer Muon fails to converge on convex Lipschitz objectives even with decaying stepsize schedules, shows that it reduces to signed momentum on diagonal matrices, and demonstrates that while error feedback restores theoretical convergence, this theoretical fix substantially degrades empirical performance in real-world vision and language model pretraining.

## Background & Motivation

A major foundation of theoretical optimization in modern deep learning—underpinning celebrated methods such as AdaGrad, RMSProp, Adam, Shampoo, and Schedule-Free—is the class of convex and Lipschitz continuous functions. For years, the convex Lipschitz formulation has served as one of the most reliable and predictive mathematical frameworks for analyzing subgradient descent, adaptive preconditioning, and last-iterate loss dynamics. Recently, the Muon optimizer and its variants have achieved remarkable empirical breakthroughs in scaling modern neural networks, powering speedruns on nanoGPT and pretraining frontier LLMs up to 1.6T parameters (including Moonlight, Kimi, and DeepSeek-V4). However, nearly all existing theoretical convergence analyses for Muon explicitly rely on smoothness assumptions.

This dichotomy exposes a fundamental foundational question: is the classical convex Lipschitz model suitable for understanding why Muon works? Conceptually, as a constrained or regularized non-Euclidean subgradient method utilizing polar factors under the spectral operator norm, Muon shares deep geometric roots with matrix-preconditioned algorithms like Shampoo. One might naturally expect standard nonsmooth convex convergence guarantees to hold. Yet, non-Euclidean operators interacting with Polyak-style momentum create delicate trajectory dynamics, where update biases can persistently drive iterates away from stationary points.

This paper shows that the convex Lipschitz framework is fundamentally mismatched with Muon. **Core idea: by establishing an exact reduction of Muon to signed momentum on diagonal matrices, the authors construct convex Lipschitz counterexamples proving that Muon cannot converge under any offline or adaptive stepsize schedule; furthermore, while error feedback (EF-Muon) theoretically rescues anytime convergence by treating polar updates as biased compressions, this theoretical fix degrades practical training on CIFAR-10 and nanoGPT, proving that Muon's empirical power stems from smooth and non-convex structure outside the convex Lipschitz model.**

## Method

### Overall Architecture

To diagnose the convergence behavior of Muon and general non-Euclidean subgradient schemes on nonsmooth convex objectives, the authors develop a unified analytical pipeline encompassing four interconnected stages: algebraic reduction, counterexample construction, operator compression analysis, and error-feedback correction. First, optimization over matrix parameters is specialized to objectives depending only on diagonal entries, reducing matrix polar factor updates directly to coordinatewise sign momentum. Second, two-dimensional saddle-like piecewise linear geometries are constructed to show that the iterates become trapped on cyclic boundaries. Third, general non-Euclidean linear maximization oracles (LMOs) are formally connected to biased compression operators. Finally, a momentum-aware error feedback scheme (EF-M) is introduced to restore global anytime convergence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Matrix Parameter Objective<br/>Convex Lipschitz loss f(W)"] --> Red["Diagonal Reduction<br/>polar factor reduces to elementwise sign"]
    Red --> CE["Counterexample Dynamics<br/>Coordinates trapped on invariant subspace"]
    CE --> Op["Compression Operator Equivalence<br/>LMO sharp operator mapped to δ-compressor"]
    Op --> EF["Error Feedback & Momentum Memory<br/>EF-M tracks residual Pt to restore convergence"]
    EF --> Out["Convergence vs Empirical Falsification<br/>Theoretical O(1/√T) rate but worse real training loss"]
```

### Key Designs

**1. Diagonal Reduction of Polar Descent: Mapping Spectral Descent to Signed Momentum**

Spectral subgradient descent updates matrix parameters along the polar factor of the gradient matrix, defined via the reduced singular value decomposition $W = U \Sigma V^\top$ as $\operatorname{polar}(W) = U V^\top$. When the objective function depends solely on the diagonal elements $f(W) = f_{\operatorname{diag}}(\operatorname{diag}(W))$, every subgradient $G_t \in \partial f(W_t)$ is strictly a diagonal matrix. For any rectangular diagonal matrix $A = \operatorname{Diag}(a)$, its singular values are the magnitudes $|a_i|$, while the outer product of the left and right singular vectors precisely yields $\operatorname{sign}(a_i)$. Consequently, $\operatorname{polar}(A) = \operatorname{sign}(A)$. The paper rigorously proves that on diagonal functions, Muon's momentum update $M_t = \beta M_{t-1} + (1-\beta) G_t$ and parameter update $W_{t+1} = W_t - \lambda_t \operatorname{polar}(M_t)$ reduce identically to the signed momentum algorithm (Signum). This reduction bypasses matrix non-commutativity and allows one to study Muon via exact lower-dimensional coordinate dynamics.

**2. Saddle-Like Convex Counterexamples: Resonant Subgradients and Trajectory Locking**

Using the diagonal reduction, the authors construct a bivariate nonsmooth convex Lipschitz objective:
$$f(W) = c |W_{11} + W_{22}| + |W_{11} - W_{22}|, \quad c \in (0,1)$$
which has a unique minimizer at the origin $W_{11}^* = W_{22}^* = 0$. Projecting onto the orthogonal coordinates $u_1 = [1, 1]^\top$ and $u_2 = [1, -1]^\top$, the algorithm exhibits a failure mode: under offline stepsize sequences (Counterexample 3.3) with $c = \frac{1-\beta}{2}$, the subgradient along $u_2$ alternates sign at each iteration, completely dominating the momentum term $m_t$. The update step along the $u_1$ direction is frozen identically to zero. Iterates satisfy $f(W_t) - \inf f \geq 1-\beta$ and $\|W_t - W^*\|_F \geq \frac{1-\beta}{2}$ for all $t$, failing to converge even if the stepsizes $\lambda_t$ vanish strictly to zero. Under adaptive stepsize schedules and low momentum $\beta \in [0, 1/2)$ (Counterexample 3.4), the reachable trajectories avoiding this trap form a set of measure zero, proving that Muon fails even local convergence for almost every continuous random initialization.

**3. Sharp Operators as Compression: Connecting Non-Euclidean Descent to Biased Quantization**

In regularized non-Euclidean subgradient descent, parameter updates rely on the linear maximization oracle $\operatorname{LMO}_{\|\cdot\|}(M) = \operatorname{argmax}_{\|X\| \leq 1} \langle X, M \rangle$ scaled by the dual norm $\|M\|_*$, also known as the sharp operator. The authors prove that for any norm satisfying $\alpha \|W\|_F \leq \|W\| \leq \beta \|W\|_F$, the scaled operator $\mathcal{C}(W) := \alpha^2 \|W\|_* \operatorname{LMO}_{\|\cdot\|}(W)$ is a contractive $\delta$-compression operator satisfying:
$$\|W - \mathcal{C}(W)\|_F^2 \leq (1 - \delta) \|W\|_F^2, \quad \delta = \frac{\alpha^2}{\beta^2}$$
For the matrix operator norm $\|\cdot\|_{\operatorname{op}}$, the dual norm is the nuclear norm $\|\cdot\|_{\operatorname{nuc}}$, the minimal Frobenius LMO selection is the polar factor $\operatorname{polar}(W)$, and the contraction factor is $\delta = 1 / \min\{m, n\}$. This establishes that regularized Muon updates are mathematically equivalent to biased gradient compression operators from distributed optimization, providing the theoretical justification for why Muon exhibits non-convergence without error correction.

**4. Error Feedback with Momentum (EF-M): Tracking Quantization Drift to Restore Convergence**

To repair non-convergence on convex Lipschitz functions, the authors propose Algorithm 1 (EF-M / EF-Muon). By introducing an error memory tensor $E_t \in \mathbb{R}^{m \times n}$, the algorithm combines the accumulated historical error with the stepsize-scaled momentum into an error-corrected message $P_t = E_t + \lambda_t M_t$. The iterate is updated using the compressed output $W_{t+1} = W_t - \mathcal{C}(P_t)$, while the unexpressed residual is retained in memory $E_{t+1} = P_t - \mathcal{C}(P_t)$. For any convex Lipschitz stochastic problem with subgradient variance bounded by $\sigma^2$ and stepsize schedule $\lambda_t = 1/\sqrt{t+1}$, Theorem 4.2 proves that the averaged iterate $\bar{W}_T = \frac{1}{T+1} \sum_{t=0}^T W_t$ satisfies:
$$\mathbb{E}[f(\bar{W}_T)] - f(W^*) \leq \frac{\|W_0 - W^*\|_F^2}{2\sqrt{T+1}} + \sigma^2 \left( \frac{2\sqrt{1-\delta}}{\delta} + \frac{\beta}{1-\beta} + \frac{1}{2} \right) \frac{1 + \log(T+1)}{\sqrt{T+1}}$$
achieving the minimax-optimal $\mathcal{O}\left(\frac{\log T}{\sqrt{T}}\right)$ anytime convergence guarantee on nonsmooth convex objectives.

### Loss & Training

When training deep networks spanning heterogeneous parameter blocks (linear weights, attention matrices, and bias vectors $\mathbb{R}^{m_1 \times n_1} \times \dots \times \mathbb{R}^{m_L \times n_L} \times \mathbb{R}^k$), the paper defines a product-space norm leading to MuonMax and EF-MuonMax. For matrix layers $\ell \in [L]$, the compression operator computes:
$$\mathcal{C}(P_t)^\ell = \min\left\{s, \frac{1}{L}\right\} \frac{\sum_{j=1}^L \frac{1}{\sqrt{d_j}} \|P_t^j\|_{\operatorname{nuc}}}{\sqrt{d_\ell}} \operatorname{polar}(P_t^\ell)$$
where $d_\ell = \min\{m_\ell, n_\ell\}$. Non-matrix parameters (biases and 1D normalization weights) are updated using a paired optimizer, specifically signed momentum for CIFAR-10 and NAdamW for nanoGPT. Hyperparameters include momentum decay $\beta$, base learning rate $\lambda$, layer scaling $s$, and learning rate multipliers.

## Key Experimental Results

### Main Results

The authors empirically test whether the error-feedback fix (which guarantees convex Lipschitz convergence) improves practical deep learning performance. Benchmarks evaluate two representative settings: image classification with a 36M parameter WideResNet-28-10 on CIFAR-10, and autoregressive language modeling with a 206M parameter nanoGPT on the FineWeb-Edu 10B token subset. Methods compared include Vanilla Muon, the uncorrected product-norm baseline MuonMax, and the error-corrected EF-MuonMax. Hyperparameters were tuned across 30 to 60 trials per configuration using the init2winit benchmark framework on TPU v5 lite hardware.

| Task | Method | Learning Rate | LR Multiplier | Validation CE Loss | Empirical Relative Performance |
|---|---|---|---|---|---|
| Image classification (CIFAR-10, 36M WRN) | Vanilla Muon | $10^{-4}$ | 1.0 | 0.287 | Competitive baseline |
| Image classification (CIFAR-10, 36M WRN) | MuonMax | $5 \times 10^{-4}$ | 100.0 | **0.265** | Best overall accuracy |
| Image classification (CIFAR-10, 36M WRN) | EF-MuonMax | $5 \times 10^{-3}$ | 30.0 | 0.388 | Substantial degradation (+46.4% error) |
| Language modeling (FineWeb-Edu 10B, 206M) | Vanilla Muon | $1.36 \times 10^{-4}$ | 28.6 | **3.01** | Best perplexity/loss |
| Language modeling (FineWeb-Edu 10B, 206M) | MuonMax | 0.01 | 30.0 | 3.27 | Solid runner-up (+0.26) |
| Language modeling (FineWeb-Edu 10B, 206M) | EF-MuonMax | 0.01 | 30.0 | 3.43 | Worst validation loss (+0.42) |

### Ablation Study

An ablation contrasting theoretical convergence guarantees with practical performance across optimizer formulations highlights the divergence between theory and deep learning practice:

| Configuration / Setting | Convex Lipschitz Convergence | Iterate Update Dynamics | Real Deep Learning Validation Loss |
|---|---|---|---|
| Vanilla Muon (specGD + Polyak momentum) | ❌ Diverges (Counterexamples 3.3 & 3.4) | Pure polar factor projection, sign oscillation on diagonal | Excellent: 0.287 (Vision) / **3.01** (nanoGPT) |
| MuonMax (nuclear norm regularized LMO) | ❌ Diverges (Constrained by Counterexample 3.4) | Layer-balanced spectral updates, biased compression | Strong: **0.265** (Vision) / 3.27 (nanoGPT) |
| EF-MuonMax (error feedback memory added) | ✅ Converges ($\mathcal{O}(\log T / \sqrt{T})$ anytime rate) | Error residual accumulation forces Euclidean gradient alignment | Severely degraded: 0.388 (Vision) / 3.43 (nanoGPT) |

### Key Findings

- **Complete Disconnect Between Convex Theory and Practice**: Although EF-MuonMax is the only method with proven convergence on convex Lipschitz objectives, its empirical validation loss severely degrades compared to uncorrected MuonMax (increasing from 0.265 to 0.388 on CIFAR-10, and from 3.27 to 3.43 on nanoGPT).
- **Polar LMO Is Not Merely a Lossy Compressor**: In distributed optimization, compression is an undesirable communication artifact that error feedback successfully rectifies. In Muon, however, orthogonalizing updates along polar factors acts as an inductive bias that homogenizes spectral scaling across matrix weights. Forcing iterates to repay gradient residuals through error feedback cancels this geometric inductive bias.
- **Worst-Case Convex Lipschitz Class Is Misleading for Muon**: Much like the history of Adam and AMSGrad—where fixing Adam's non-convergence on convex Lipschitz functions yielded no real-world gain—worst-case nonsmooth convex analysis fails to capture the true mathematical reasons behind Muon's effectiveness.

## Highlights & Insights

- **Polar Equivalence to Coordinate Signum**: Proving that the matrix polar factor collapses to elementwise sign operators on diagonal matrices provides an elegant analytical bridge, allowing researchers to transfer non-convergence insights from signSGD to deep matrix optimizers.
- **Critical Methodological Reality Check**: The paper provides a cautionary tale against universally adopting convex Lipschitz theory for modern deep learning optimizers. It demonstrates that algorithms excelling in production models can explicitly fail worst-case convex nonsmooth guarantees precisely because their success relies on smooth, non-convex landscape geometry.

## Limitations & Future Work

- **Scope of the Counterexamples**: Counterexample 3.3 assumes non-increasing stepsize schedules and a restricted set of initializations. Counterexample 3.4 establishes divergence for almost all initial points under adaptive stepsizes, but is restricted to low momentum values $\beta \in [0, 1/2)$, excluding the high-momentum regime ($\beta \approx 0.9$ to $0.95$) predominantly used in frontier models.
- **Unaddressed Practical Factors**: The analysis considers Polyak momentum with constant $\beta$, omitting increasing momentum schedules ($\beta_t \uparrow 1$), Nesterov acceleration, and numerical perturbations from Newton-Schulz matrix polynomial approximations.
- **Future Directions**: Theory for Muon must be formulated under alternative frameworks, such as generalized smoothness, directional curvature models, or representation learning dynamics in overparameterized networks.

## Related Work & Insights

- **vs signSGD & Error Feedback (Karimireddy et al., 2019)**: Karimireddy et al. demonstrated that signSGD fails on convex Lipschitz objectives and proved that error feedback restores convergence in distributed training. This paper extends that compression-and-feedback insight to non-Euclidean matrix norms, but critically finds that error feedback hurts deep learning performance when applied to polar updates.
- **vs Adam & AMSGrad (Reddi et al., 2018)**: Reddi et al. proved Adam's divergence on convex Lipschitz functions and introduced AMSGrad. This paper establishes an exact conceptual analogue for Muon, proving that theoretical fixes derived from worst-case convex nonsmoothness do not translate to better neural network optimizers.
- **vs Shampoo & AdaGrad (Gupta et al., 2018; Duchi et al., 2011)**: While Shampoo and AdaGrad are grounded in convex online learning and adaptive preconditioning, Muon relies on orthogonalizing gradient directions. This paper confirms that Muon belongs to an entirely different optimization regime that cannot be validated using preconditioned subgradient theory.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Establishes the exact reduction of Muon to signed momentum on diagonal matrices and delivers definitive non-convergence counterexamples for spectral descent.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Features rigorous mathematical proofs paired with comprehensive grid searches on CIFAR-10 and 206M nanoGPT models.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical exposition, structured arguments, and transparent discussion of theoretical implications.
- Value: ⭐⭐⭐⭐⭐ Provides vital guidance to the optimization community, preventing dead ends in convex nonsmooth analysis and redirecting theoretical attention toward smooth and non-convex models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] ECPv2: Fast, Efficient, and Scalable Global Optimization of Lipschitz Functions](../../AAAI2026/optimization/ecpv2_fast_efficient_and_scalable_global_optimization_of_lipschitz_functions.md)
- [\[ICLR 2026\] Error Feedback for Muon and Friends](../../ICLR2026/optimization/error_feedback_for_muon_and_friends.md)
- [\[NeurIPS 2026\] Muon Dynamics as a Spectral Wasserstein Flow](muon_dynamics_as_a_spectral_wasserstein_flow.md)
- [\[NeurIPS 2026\] Cumulative-Goodness Free-Riding in Forward-Forward Networks: Real, Repairable, but Not Accuracy-Dominant](https://en.papernotes.org/NeurIPS2026/optimization/cumulative-goodness_free-riding_in_forward-forward_networks_real_repairable_but_/)
- [\[NeurIPS 2026\] Move on Muon: A Hamiltonian Probability Gradient Flow Perspective of Muon Optimizer](https://en.papernotes.org/NeurIPS2026/optimization/move_on_muon_a_hamiltonian_probability_gradient_flow_perspective_of_muon_op/)

</div>

<!-- RELATED:END -->
