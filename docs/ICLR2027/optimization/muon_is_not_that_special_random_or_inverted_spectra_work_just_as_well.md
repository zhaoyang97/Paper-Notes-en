---
title: >-
  [Paper Note] Muon is Not That Special: Random or Inverted Spectra Work Just as Well
description: >-
  [ICLR 2027][Optimization & Theory][Spectral Optimizers] Challenges the LMO geometric narrative of Muon via Freon (Schatten quasi-norm updates) and Kaon (chaotic random spectra), showing performance is governed by batch gradient alignment, directional descent potential, and step-size stability.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Spectral Optimizers
  - Muon
  - Non-Euclidean Optimization
date: 2026-12-19
content_hash: 4f10cdcf7c277e98
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/) for clean math rendering, diagrams, and cross-venue search.

# Muon is Not That Special: Random or Inverted Spectra Work Just as Well

**Conference**: ICLR 2027  
**arXiv**: [2605.11181](https://arxiv.org/abs/2605.11181)  
**OpenReview**: [https://openreview.net/forum?id=708MZ9pBGw](https://openreview.net/forum?id=708MZ9pBGw)  
**Area**: Optimization & Theory  
**Keywords**: spectral optimizers, Muon, non-Euclidean optimization, linear minimization oracle, Schatten quasi-norm  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/](https://en.papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/)  

## TL;DR
By introducing Freon (a Schatten quasi-norm optimizer family) and Kaon (an optimizer that replaces singular values with chaotic random noise), this paper refutes the prevailing linear minimization oracle (LMO) geometric explanation of Muon and shows that optimization performance is instead governed by batch gradient alignment, local directional descent potential, and step-size stability.

## Background & Motivation
Matrix-based spectral optimizers such as Shampoo and Muon have achieved strong empirical results in large-scale language model pretraining, sparking renewed interest in non-Euclidean steepest descent methods. The dominant theoretical narrative explains Muon through Linear Minimization Oracles (LMOs) and strict geometric preconditioning: by whitening the gradient's singular value spectrum to all ones, Muon adheres closely to the spectral-norm geometry and is presumed to obtain superior descent directions under ill-conditioned curvature or heavy-tailed distributions.

Recent benchmarking studies, however, have exposed cracks in this geometric account—showing that the gains of spectral optimizers narrow under careful baseline tuning and depend heavily on batch size—while isotropic curvature analyses suggest that optimal updates need only preserve singular-value ordering rather than perform complete whitening. This raises a fundamental question: does Muon succeed because it tracks an ideal target geometry, or is the LMO framework obscuring a more basic mechanism behind spectral optimization?

This paper systematically relaxes geometric preconditioning across three steps: zeroing out top singular values (TruncatedSGD), extrapolating past proper Schatten norms into inverted quasi-norm spectra (Freon), and discarding coherent geometry altogether by replacing singular values with chaotic noise (Kaon), before analyzing the exact local Taylor expansion of the loss. **Core idea: strict adherence to a target spectral geometry is practically irrelevant to Muon's performance—both LMO-violating inverted spectra and randomized chaotic spectra match Muon, because actual progress is controlled by the tradeoff between batch gradient alignment $\gamma_k$, local directional descent potential $\Phi_k$, and the near-constant optimal step-size stability induced by spectral normalization.**

## Method

### Overall Architecture
The paper unifies spectral matrix optimizers under the framework of Preconditioned Spectral Descent, where a gradient with SVD $G_k = U_k \operatorname{diag}(\sigma_k) V_k^\top$ is mapped to an update direction $D_k = U_k \operatorname{diag}(p_k(\sigma_k)) V_k^\top$. Starting from this formulation, the authors first isolate the effect of suppressing large singular values with TruncatedSGD and characterize the theoretical limits of LMOs. They then construct Freon to sweep smoothly across Schatten norms and into the quasi-norm regime via a provably optimal coupled QDWH-Cholesky rational iteration, followed by Kaon, which uses a chaotic third-order logistic matrix recurrence to randomize singular values with zero geometric target. Finally, discarding global LMO bounds, they decompose the local second-order Taylor expansion into batch gradient alignment $\gamma_k$ and directional descent potential $\Phi_k$, analyzing both quantities asymptotically in a random feature (RF) model and empirically in GPT-2 training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Stochastic Gradient Matrix G_k"] --> B["Preconditioned Spectral Descent & TruncatedSGD<br/>Unify spectral maps and prune top singular values"]
    B -->|Explore generalized spectral powers| C["Freon Quasi-Norm & Coupled QDWH<br/>Mean-norm scaling with rational iteration"]
    B -->|Discard target geometry entirely| D["Kaon Chaotic Spectral Reshaping<br/>Cubic chaotic recurrence for random spectra"]
    C --> E["Local Descent Decomposition & Step-Size Analysis<br/>Trade off alignment γ_k and descent potential Φ_k"]
    D --> E
    E --> F["Stable Step-Size Parameter Update"]
```

### Key Designs

**1. Preconditioned Spectral Descent & TruncatedSGD: Exposing the Structural Limits of LMOs**

To move beyond unitarily invariant LMO assumptions, the authors formalize Preconditioned Spectral Descent as $X_{k+1} = X_k - \alpha_k \langle G_k, D_k \rangle D_k$ with $D_k = U_k \operatorname{diag}(p_k(\sigma_k)) V_k^\top$. Theorem 2.1 establishes that while every regularized steepest descent update under a unitarily invariant matrix norm takes this form, the converse holds only if $p_k$ preserves the non-decreasing order of $\sigma_k$. Consequently, no unitarily invariant LMO can suppress or invert harmful large singular directions in a mini-batch gradient. To test whether large singular values alone explain SGD's instability, the authors introduce TruncatedSGD, which zeros out the top $p\%$ of singular values and rescales the update 2-norm back to the untruncated gradient. In parallel, Theorem 2.3 proves that any spectral map satisfying basic sufficient-descent and boundedness conditions achieves classical $\mathcal{O}(1/K)$ stationarity convergence without deriving from an LMO.

**2. Freon Quasi-Norm & Coupled QDWH: Crossing the Norm Boundary with Stable Rational Iterations**

To interpolate between SGD ($c=0$) and Muon ($c=1/2$) and extrapolate into inverted spectra, the authors derive steepest descent under Schatten $p$-norms with dual exponent $q$ ($1/p + 1/q = 1$, $c = 1 - q/2$), yielding the Freon update:

$$D = (G_n G_n^\top)^{-c} G_n, \qquad G_n = \frac{G}{\|G\|_q}$$

For $c > 1/2$ ($p \in (0,1), q < 0$), the Schatten functional becomes a quasi-norm that violates the triangle inequality; the resulting update amplifies small singular values and suppresses large ones, placing it strictly outside any unitarily invariant LMO. To transfer learning rates cleanly across exponents, the authors anchor all update balls inside the spectral ball via the mean Schatten norm $\|\cdot\|_{p,\mathrm{mean}} = r^{-1/p}\|\cdot\|_p$. This normalization also makes the $p \to 0$ ($c=1$) pseudoinverse-like limit well-defined, and Theorem 2.6 shows that this limit update is equivariant under layerwise scaling and orthogonal network symmetries, rendering the optimization trajectory invariant.

Computing $(GG^\top)^{-a/b}G$ efficiently for $a/b \neq 1/2$ is notoriously unstable with polynomial iterations like Polar Express, because forming ill-conditioned matrix powers introduces spurious negative eigenvalues and amplifies floating-point error. Building on Zolotarev's best rational approximants and the Remez algorithm, the authors generalize QDWH (QR-based Dynamically Weighted Halley) to arbitrary rational exponents $a/b$ (Hölder Express). Theorem 2.7 proves optimality at every step with a doubly exponential convergence rate $\|\mathcal{G} - O_T(G)\|_2 \le C |1 - l^b|^{(n+d+1)^T}$. Practically, Algorithm 4 implements a Coupled QDWH-Cholesky iteration: it initializes a factor $L$ via a thin QR of the augmented gradient so that $LL^\top = GG^\top + \epsilon I$, and applies block-QR decompositions at each step to form $(I + \gamma_t LL^\top)^{-1}$ implicitly without ever squaring condition numbers.

**3. Kaon Chaotic Spectral Reshaping: Disproving the Need for Precise Geometry**

Observing that Freon performs similarly across nearly all $c > 0$, the authors test whether the target singular-value distribution matters at all by replacing the gradient's singular values with random noise. To implement this without an SVD, Kaon lifts the chaotic third-order generalized logistic map $x_{t+1} = \lambda x_t (1 - x_t^2)^2$ to matrix iterations:

$$A_t = X_{t-1} X_{t-1}^\top, \qquad B_t = (I - A_t)^2, \qquad X_t = 4.1 \cdot B_t X_{t-1}$$

Setting $\lambda = 4.1$ drives the iterates into a chaotic attractor supported on $(0, 1.175)$, returning $X_T / 1.175$. Kaon matches Muon's Newton-Schulz iteration count $T$ and leading-order matrix-multiplication cost $T(4r^2 s + 2r^3)$ FLOPs, yet encodes no coherent geometric objective. Theorem 2.5 proves that replacing singular values with i.i.d. positive random samples still preserves an almost-sure $\mathcal{O}(1/K)$ convergence rate, and empirically Kaon matches Muon on both NanoGPT and GPT-2.

**4. Local Descent Decomposition & Step-Size Analysis: Explaining Optimization via $\gamma_k$ and $\Phi_k$**

Setting aside global LMO bounds, the authors apply an exact second-order Taylor expansion to $\Delta_k = \langle \widetilde{G}_k, D_k \rangle D_k$, expressing the per-step loss change as $f(X_{k+1}) - f(X_k) = -\Phi_k (\gamma_k - \tfrac{1}{2}\alpha_k \lambda_k)(\alpha_k \lambda_k)$ in terms of two local quantities:

$$\gamma_k := \frac{\langle G_k, D_k \rangle}{\langle \widetilde{G}_k, D_k \rangle}, \qquad \Phi_k := \frac{\langle \widetilde{G}_k, D_k \rangle^2}{\langle D_k, \nabla^2 f(Z_k)[D_k] \rangle}$$

Here $\gamma_k$ is the batch gradient alignment (consistency between full and mini-batch gradients along $D_k$), $\Phi_k$ is the local directional descent potential, and $\lambda_k = \langle D_k, \nabla^2 f(Z_k)[D_k] \rangle$ is the directional curvature. At the optimal step size $\alpha_k^* = \gamma_k / \lambda_k$, the optimal loss reduction is $-\frac{1}{2}\Phi_k \gamma_k^2$. In the proportional asymptotic limit ($n/b \to \delta$) of a random feature regression model, Propositions 3.1–3.2 and Theorem 3.3 show that under exact line search, standard GD actually achieves greater or equal loss reduction than Muon, reversing prior fixed-step conclusions. However, optimal GD requires a wildly oscillatory, unusable step-size schedule, whereas spectral descent keeps $\|DA\|_F^2$ nearly constant so a single fixed learning rate remains near-optimal throughout training. On GPT-2, shifting $c$ into the quasi-norm regime ($c \approx 2/3$ or $3/4$) deliberately sacrifices some alignment $\gamma_k$ in exchange for a large boost in $\Phi_k$ while targeting the high-SNR mid-spectrum singular values.

### Loss & Training
Standard cross-entropy language modeling loss and quadratic random-feature regression loss are kept unchanged. For Freon's rational iteration, the authors fit closed-form schedules as functions of effective denominator degree $b$: cushion factor $\delta(b) = (1.84 \times 10^{-8})^{1/b}$ (bounding $\max_t \gamma_t \le 10^5$) and spectral lower bound $l(b) = (10^{-11})^{2/b}$ (ensuring convergence within 5 steps). NanoGPT experiments run on 8 NVIDIA H100 80GB GPUs, tuning $(\eta_{\mathrm{matrix}}, \eta_{\mathrm{base}})$ over a 16-point grid, followed by an 84-run sensitivity sweep over joint scale factors $\rho \in \{0.03, 0.1, 0.3, 1, 3, 10, 30, 100\}$ across 3 seeds (42, 43, 44) with 5 matrix iterations for Muon, Kaon, and Freon. GPT-2 (124M parameters, 12 layers, 12 heads, embedding dim 768) is trained on WikiText-2 (118M tokens) with context length 512, batch size 8, gradient norm clipping 1.0, and a 5% warmup plus constant-then-linear decay schedule (momentum 0.9 for SGD/TruncatedSGD; 0.95 for Muon/Kaon/Freon).

## Key Experimental Results

### Main Results
Primary evaluations span NanoGPT pretraining (8×H100, 3 seeds, Figures 2–3) and full optimizer-family learning-rate sweeps on GPT-2 124M / WikiText-2 (Figure 4). Because the paper reports validation losses as error-band curves rather than tabular decimals, the table below summarizes the exact tuned hyperparameters from Table A.1 alongside the comparative outcomes from Figures 2–4:

| Optimizer | Spectral Map | Matrix Steps | NanoGPT Tuned $(\eta_{\mathrm{matrix}}, \eta_{\mathrm{base}})$ | NanoGPT / GPT-2 Validation Outcome (Figs. 2–4) |
|-----------|--------------|--------------|------------------------------------------------------------------|------------------------------------------------|
| SGD | $p(\sigma) = \sigma / \|\sigma\|_2$ | — | — (WikiText-2 sweep) | Weakest baseline; destabilized by large top singular values |
| TruncatedSGD | Zero out top $p\%$ singular values | SVD | — (WikiText-2 sweep, 0.1%–10%) | Clearly improves over SGD, but still falls short of Muon |
| Muon | Polar whitening ($c=1/2$) | 5 NS steps | $(2\times 10^{-2},\; 2\times 10^{-2})$ | Strong baseline with wide learning-rate stability |
| Kaon | Chaotic random spectrum ($\lambda=4.1$) | 5 chaotic steps | $(2\times 10^{-2},\; 8\times 10^{-3})$ | Closely matches Muon in both validation curves and LR sensitivity |
| Freon ($c=2/3$) | Schatten quasi-norm inverted spectrum | 5 QDWH steps | $(2\times 10^{-2},\; 2\times 10^{-2})$ | Strictly outside LMO norms; matches or slightly improves on Muon |
| Freon ($c=3/4$) | Schatten quasi-norm inverted spectrum | 5 QDWH steps | $(2\times 10^{-2},\; 8\times 10^{-3})$ | Strictly outside LMO norms; closely matches Muon |

### Ablation Study
Diagnostic ablations dissect singular-value truncation, exponent extrapolation, random-feature step-size dynamics, and single-batch versus full-dataset curvature in GPT-2 (Figures 4, 5, 6, H.1, I.1–I.11):

| Diagnostic Axis | Configuration / Sweep | Key Experimental Parameters | Main Finding |
|-----------------|-----------------------|-----------------------------|--------------|
| Top-SV Truncation | TruncatedSGD percentage | Swept $0, 0.1, 0.5, 1, 2, 5, 10\%$ | Suppressing large singular values is necessary for stability, but insufficient to reach Muon |
| Freon Exponent | $c = a/b$ interpolation/extrapolation | Swept $\{0, 1/4, 1/3, 1/2, 2/3, 3/4, 1\}$ | Nearly all $c>0$ perform similarly; GPT-2 optima concentrate in the quasi-norm region $[1/2, 1]$ |
| Random Features (ReLU) | Feature matrix $A \in \mathbb{R}^{100\times 400}$ | $\mathrm{st}(A)\approx 3.06, \|A\|_{\mathrm{op}}\approx 80.87$, 1000 iters | With exact line search, Optimal GD beats SpecGD but has wildly oscillating step sizes; SpecGD optimal step size is constant |
| Random Features (SwiGLU) | Feature matrix $A \in \mathbb{R}^{100\times 400}$ | $\mathrm{st}(A)\approx 29.96, \|A\|_{\mathrm{op}}\approx 22.15$, 400 iters | Higher stable rank shifts optimal $c$ toward GD; power-law scaling rule $c^\star = \beta/(2\alpha)$ beats greedy per-step $c$ |
| Single-Batch vs. Full-Val | 48 GPT-2 weight matrices | 12 blocks × 4 matrices; GGN vs. exact forward $\Delta f$ | Single-batch local landscape favors $c=1$, whereas full-validation optimal $c$ fluctuates wildly across batches |

### Key Findings
- **Suppressing large singular values is necessary but not sufficient**: Zeroing the top $1\%$–$10\%$ of singular values in TruncatedSGD substantially outperforms vanilla SGD, confirming instability from extreme singular values, yet still leaves a clear gap to Muon, Kaon, and Freon.
- **Optimal GPT-2 exponents lie outside any proper norm and shift dynamically**: Full-validation forward sweeps across all 48 GPT-2 weight matrices (Figures 6, I.7) show near-optimal $c$ concentrating in $[1/2, 1]$, while fluctuating strongly across batches and checkpoints—ruling out a single static optimal geometry.
- **High signal-to-noise ratio lives in the middle of the spectrum**: Tracking $\Phi_k$ and $\gamma_k$ across GPT-2 layers reveals that batch and full gradients agree best in the mid-range singular values rather than at either extreme ($c=0$ or $c=1$). Choosing $c \approx 3/4$ trades away some alignment $\gamma_k$ to gain a large amplification in $\Phi_k$.
- **Greedy adaptive exponent selection hurts long-term dynamics**: In RF regression, greedily choosing $c$ to maximize one-step quadratic decrease accelerates early descent but degrades final loss compared to the fixed analytical scaling rule $c^\star = \beta/(2\alpha)$ derived from power-law spectral decay $\sigma_i \propto i^{-\alpha}, k_i \propto i^{-\beta}$.

## Highlights & Insights
- **Scientific falsification via an "absurd" counterexample (Kaon)**: Rather than proposing yet another heuristic geometry, the authors construct Kaon to randomize singular values using chaotic matrix iterations at the exact same FLOP cost as Muon's Newton-Schulz loop while preserving $\mathcal{O}(1/K)$ convergence. Demonstrating parity with Muon cleanly disproves the claim that exact spectral whitening geometry is essential.
- **Coupled QDWH-Cholesky (Hölder Express) for stable fractional matrix powers**: Extending Zolotarev rational approximants and block-QR implicit inversion to arbitrary rational powers $(GG^\top)^{-a/b}G$ overcomes the finite-precision divergence of polynomial iterations for $a/b \neq 1/2$ with doubly exponential convergence, providing a reusable numerical primitive for spectral and second-order methods.
- **Reframing Muon's advantage as step-size optimality**: By evaluating exact line search in the RF model, the paper reveals that standard GD does not lack per-step descent potential—it lacks a stable step-size schedule. Spectral normalization's real operational win is stabilizing directional curvature so a constant learning rate stays near-optimal, pointing future optimizer design toward curvature stabilization rather than exotic norm geometries.

## Limitations & Future Work
- **Narrow empirical and theoretical scope**: The authors note that experiments are restricted to a random feature model and a single language-model family (GPT-2 / NanoGPT), leaving open how $\gamma_k$ and $\Phi_k$ behave in vision, diffusion, or RL settings; moreover, the exact RF asymptotics strictly assume mean-zero activations, excluding ReLU.
- **Diagnostic rather than predictive power**: Because $\gamma_k$ and $\Phi_k$ depend on stochastic batch curvature and intermediate Taylor points $Z_k$, they can only be evaluated post-factum. Attempts to dynamically adapt the Schatten exponent $c$ step-by-step failed due to severe batch-to-batch fluctuations.
- **Computational overhead of Freon**: While Coupled QDWH-Cholesky is numerically stable, its block-QR steps are significantly more expensive in wall-clock time than pure matrix-multiply Newton-Schulz iterations; given that Muon, Kaon, and Freon perform similarly, investing in lighter-weight step-size stabilization or mid-spectrum shaping appears more promising than optimizing Freon further.

## Related Work & Insights
- **vs Muon (Jordan et al., 2024) & Polar Express (Amsel et al., 2026)**: Prior work uses Newton-Schulz or optimal polynomials to compute the polar factor as a spectral-norm LMO. This paper generalizes Polar Express to arbitrary rational powers (Hölder Express / Freon) while simultaneously showing via Kaon that exact polar whitening is unnecessary for strong performance.
- **vs Spectral Descent Theory (Davis & Drusvyatskiy, 2026; Su, 2025; Gonon et al., 2026)**: Davis & Drusvyatskiy analyzed spectral descent under deterministic, fixed-step LMO updates. This paper extends that local framework to stochastic gradients, variable step sizes, and non-LMO updates, showing that optimal line search reverses the GD vs. Muon ranking and isolates step-size constancy as Muon's true edge.
- **vs Singular-Value Clipping (Jiang et al., 2026)**: Concurrent work approximates fixed-value clipping under the hypothesis that batch noise concentrates in the largest singular values. Through TruncatedSGD and $\gamma_k/\Phi_k$ diagnostics, this paper shows that clipping top singular values alone is insufficient and that mid-spectrum SNR and directional curvature play decisive roles.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Uses Kaon's chaotic random spectra and Freon's quasi-norm inverted spectra to decisively challenge the prevailing LMO geometric narrative.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Combines RF asymptotics, WikiText-2 sweeps, 8×H100 NanoGPT sensitivity tests, and layerwise GGN/exact diagnostics, though limited to GPT-2 and lacking exact numerical loss tables in the main text.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp problem framing with tight progression from counterexamples and numerical analysis to mechanistic local diagnostics.
- Value: ⭐⭐⭐⭐⭐ Provides a much-needed course correction for non-Euclidean optimization research, redirecting attention from handcrafted norm geometries to step-size stability and local descent potential.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[NeurIPS 2026\] Muon Does Not Converge on Convex Lipschitz Functions](../../NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions.md)
- [\[ICLR 2027\] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences](from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence.md)

</div>

<!-- RELATED:END -->
