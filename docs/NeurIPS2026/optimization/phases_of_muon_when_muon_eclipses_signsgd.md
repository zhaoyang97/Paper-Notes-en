---
title: >-
  [Paper Note] Phases of Muon: When Muon Eclipses SignSGD
description: >-
  [NeurIPS 2026][Optimization & Theory][Muon Optimizer] Derives exact deterministic learning dynamics for stochastic SignSVD (Muon) and SignSGD via random matrix theory, uncovering square-root preconditioning, critical batch effects, and a three-phase diagram.
tags:
  - NeurIPS 2026
  - Optimization & Theory
  - Muon Optimizer
  - SignSVD
  - Random Matrix Theory
date: 2026-10-31
content_hash: b8d4a91c7ef20a31
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/phases_of_muon_when_muon_eclipses_signsgd/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/phases_of_muon_when_muon_eclipses_signsgd/) for clean math rendering, diagrams, and cross-venue search.

# Phases of Muon: When Muon Eclipses SignSGD

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09552](https://arxiv.org/abs/2605.09552)  
**OpenReview**: [https://openreview.net/forum?id=iXZjCLrCHW](https://openreview.net/forum?id=iXZjCLrCHW)  
**Area**: Optimization & Theory  
**Keywords**: Muon optimizer, SignSVD, SignSGD, random matrix theory, learning rate scaling laws  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/phases_of_muon_when_muon_eclipses_signsgd/](https://en.papernotes.org/NeurIPS2026/optimization/phases_of_muon_when_muon_eclipses_signsgd/)  

## TL;DR
This paper derives exact deterministic risk dynamics for stochastic spectral optimizers (SignSVD/Muon) and coordinate-wise sign methods (SignSGD/Adam) via random matrix theory on high-dimensional matrix linear regression, proving square-root spectral preconditioning at large batch sizes, critical resolution transitions, and a three-phase diagram under power-law data anisotropy.

## Background & Motivation
Practical training of deep learning models, especially large language models, is overwhelmingly dominated by stochastic first-order optimizers with diagonal preconditioning, notably robust variants of Adam. However, neural network parameters inherently possess matrix and tensor geometry, and back-propagation gradients exhibit structured low-rank outer-product correlations across layers that coordinate-wise diagonal preconditioning fundamentally cannot exploit. Recently, the Muon optimizer—which approximates spectral whitening of matrix gradients via Newton–Schulz iterations—has demonstrated empirical convergence rates that markedly surpass Adam in LLM pretraining workloads. Despite these empirical breakthroughs, the fundamental mechanisms governing Muon's learning dynamics, its scaling with batch size and dimension, and its interaction with data covariance structures have remained poorly understood.

The core tension behind this knowledge gap is twofold: conventional optimization theory either relies on worst-case non-convex convergence bounds (e.g., $\mathcal{O}(1/\sqrt{T})$) that fail to differentiate spectral preconditioning from standard SGD, or restricts itself to single-step updates and full-batch gradient flow that discard the stochastic mini-batch noise and finite-sample dimensional effects. Consequently, the field lacks a principled theoretical framework to explain why Muon requires a learning rate larger than Adam by a factor of $\sqrt{N}$ in practice, and under what rigorous conditions spectral whitening genuinely eclipses diagonal adaptive methods.

This paper tackles the challenge by formulating a high-dimensional matrix-valued linear regression task that preserves the outer-product gradient structure of neural network linear layers. Utilizing random matrix theory and resolvent deterministic equivalents from free probability, the authors deduce closed-form deterministic risk recursions for stochastic SignSVD (the idealized whitening limit of Muon) and stochastic SignSGD (a tractable proxy for Adam). **Core idea: by establishing a self-consistent resolvent fixed-point system in the high-dimensional proportional limit, the stochastic learning dynamics are decoupled into explicit drift and volatility kernels, demonstrating that SignSVD achieves square-root spectral preconditioning for large batches and induces a three-phase performance diagram across power-law anisotropic spectra.**

## Method

### Overall Architecture
The analysis considers a matrix-valued linear regression model with parameter matrix $W \in \mathbb{R}^{N_{\mathrm{out}} \times N_{\mathrm{in}}}$ and teacher $W^\star$. The single-sample inputs satisfy $x_{\mathrm{in}} \sim \mathcal{N}(0, \Sigma_{\mathrm{in}})$ and $x_{\mathrm{out}} \sim \mathcal{N}(0, \Sigma_{\mathrm{out}})$, where $x_{\mathrm{out}}$ acts as the upstream back-propagated error and $x_{\mathrm{in}}$ as the incoming activation. For a mini-batch of size $B$, the sample gradient is $G_{t+1}(\Delta_t) = \frac{1}{B} \sum_{i=1}^B (x_{\mathrm{out}}^i \otimes x_{\mathrm{in}}^i) \langle x_{\mathrm{out}}^i \otimes x_{\mathrm{in}}^i, \Delta_t \rangle$ with parameter error $\Delta_t = W_t - W^\star$. Spectral optimizers update the weights via singular value transformation $\widetilde{G}_{t+1} = U_t \mathrm{diag}(\varphi(\sigma_i^2)\sigma_i) V_t^\top$, where SignSVD adopts $\varphi(z) = z^{-1/2}$ ($\widetilde{G}_{t+1} = U_t V_t^\top$) and Muon applies a Newton–Schulz polynomial approximation. Conversely, SignSGD applies elementwise signs $(\widehat{G}_{t+1})_{ij} = \mathrm{sign}((G_{t+1})_{ij})$.

In the proportional high-dimensional limit ($N_{\mathrm{in}}, N_{\mathrm{out}}, B \to \infty$ with fixed aspect ratios), the projected risk $\mathscr{Q}_{ij}(t) = (u_i^\top \Delta_t v_j)^2$ onto the population covariance eigenvectors concentrates deterministically, driven end-to-end by universal drift kernels $\mathfrak{d}_{ij}$ and volatility kernels $\mathfrak{v}_{ij}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Outer-Product Mini-Batch Gradient<br/>G = 1/B ∑ (x_out ⊗ x_in)⟨x_out ⊗ x_in, Δ⟩"] --> B["Resolvent Fixed-Point System<br/>Four-equation self-consistent system for resolvent traces"]
    B --> C["Spectral Decomposition & Kernel Computation<br/>Closed-form drift d_ij and volatility v_ij"]
    C --> D["Universal Projected Risk Recursion<br/>Q_ij(t+1) = Q_ij(t) - 2η d_ij Q_ij/√R + η² v_ij"]
    D -->|Isotropic Spectrum| E["Equal Rate & Learning Rate Scaling<br/>Identical convergence rates; lr differs by √N"]
    D -->|Power-Law Anisotropic Spectrum| F["Spectral Phase Transition & Three Phases<br/>Resolution threshold i# and (α, β) phase diagram"]
```

### Key Designs

**1. Resolvent Fixed-Point System: Closed-Form Characterization of High-Dimensional Drift and Volatility**

To overcome the analytical bottleneck of nonlinear matrix singular value transformations under high-dimensional random matrix inputs, the paper applies Gaussian integration by parts (Stein's lemma) and deterministic equivalent methods to the resolvent $R(z) = (G_{t+1} G_{t+1}^\top / (2\mathscr{R}) - z I_{N_{\mathrm{out}}})^{-1}$. The drift kernel $\mathfrak{d}_{ij}$ and volatility kernel $\mathfrak{v}_{ij}$ are computed via a closed four-equation self-consistent system over scalar Stieltjes transforms:
$$\sigma = \frac{1}{B} \sum_{i} \frac{\mu_i}{\tilde{s}_1 \mu_i - z}, \quad \tilde{\sigma} = \frac{1}{B} \sum_{j} \frac{\lambda_j}{s_1 \lambda_j - z}, \quad \tilde{s}_1 \sigma = s_1 \tilde{\sigma} = f\left(\frac{1}{\sqrt{-2z \sigma \tilde{\sigma}}}\right)$$
where $f(\xi) = \mathbb{E}_{V \sim \mathcal{N}(0, 1)} [V^2 / (V^2 + 2\xi^2)]$. Under SignSVD whitening ($\varphi(z) = z^{-1/2}$), the risk prefactor cancel out exactly ($\sqrt{\mathscr{R}}\,\varphi(2\mathscr{R}x) = 1/\sqrt{2x}$), making the drift kernel scale-invariant with respect to $\mathscr{R}(t)$ and rendering the non-convex empirical risk trajectories fully solvable in closed deterministic form.

**2. Critical Batch Effect: Mini-Batch Size as a Spectral Resolution Scale**

Under small-batch regimes, the rank of the stochastic gradient is bounded by $\min\{N_{\mathrm{in}}, N_{\mathrm{out}}, B\}$, preventing uniform preconditioning across all spectral dimensions. Under the half-anisotropic power-law model $\mu_i = i^{-\alpha}$ ($\alpha > 0$), the analysis uncovers a sharp spectral resolution threshold $i_{\#}$:
$$i_{\#} \sim \begin{cases} B, & \alpha > 1 \\ B^{1/\alpha} / N^{1/\alpha - 1}, & \alpha < 1 \end{cases}$$
Eigenmodes above the threshold $i \le i_{\#}$ are resolved by the batch and enjoy the square-root preconditioning drift $\mathfrak{d}_i \propto \sqrt{\mu_i}$ of SignSVD. Conversely, unresolved modes $i > i_{\#}$ are corrupted by sub-sampled sampling noise, where the dynamics degenerate to standard SGD/SignSGD linear drift $\mathfrak{d}_i \propto \mu_i$. Only when $B \ge N$ is the entire eigenspace fully resolved, enabling SignSVD to achieve optimal spectral acceleration across the full spectrum.

**3. Three-Phase Competition Diagram: Spectral Phase Transitions under Data Anisotropy**

To rigorously resolve the debate on whether Muon universally outperforms Adam, the authors evaluate the time to a $4\epsilon$-approximate solution, $t_{4\epsilon}$, under optimal constant learning rates tuned such that the steady-state noise floor is exactly $\epsilon$. Parameterizing the initial residual alignment by $\mathscr{Q}_i(0) = i^{-\beta}$, the $(\alpha, \beta)$ plane partitions into three fundamentally distinct regimes:
- **Phase A ($\beta < 1$): SignSVD Uniformly Favored**. The target residual has significant energy in high-index, small-eigenvalue modes (hard, bias-dominated regime). The $\sqrt{\mu_i}$ drift of SignSVD yields polynomial-in-$1/\epsilon$ speedups over the $\mu_i$ drift of SignSGD as $\epsilon \to 0$.
- **Phase B ($1 < \beta < \alpha + 1$): Mixed Crossover Phase**. Large eigenvalues dominate early loss decay, allowing SignSGD to lead at coarse target tolerances $\epsilon$; however, as $\epsilon \to 0$, SignSVD's preconditioning on smaller modes overtakes SignSGD, producing trajectory crossing.
- **Phase C ($\beta > \alpha + 1$): SignSGD Uniformly Favored**. The target is strongly aligned with the top dominant eigenspaces. Both algorithms exhibit a matching asymptotic time scale $\mathcal{O}(\epsilon^{-1/2})$, but SignSGD achieves a strictly smaller noise shell coefficient $\mathcal{S}$, maintaining a constant-factor advantage throughout training.

### Loss & Training
Under the mean squared error objective, optimal time-dependent step-sizes $\eta_\star(t) = 2 \mathfrak{d} \sqrt{\mathscr{R}(t)} / \mathfrak{v}$ are derived for both algorithms in the isotropic setting ($\Sigma = I$):
$$\eta_\star^{\mathrm{s\text{-}SVD}}(t) = \frac{2 C(N/B) \sqrt{\mathscr{R}(t)}}{\min\{B, N\}}, \quad \eta_\star^{\mathrm{s\text{-}SGD}}(t) = \frac{2 \mathcal{N}_B \sqrt{\mathscr{R}(t)}}{\sqrt{\pi} N^2}$$
where $\mathcal{N}_B \sim \sqrt{B}$. In the large-batch regime ($B \ge N$), their ratio satisfies $\eta_\star^{\mathrm{s\text{-}SVD}} / \eta_\star^{\mathrm{s\text{-}SGD}} \asymp \sqrt{N}$, which formalizes and refines the empirically observed "Moonshot" $\sqrt{N}$ learning-rate scaling rule. In the small-batch regime ($B \le N$), the ratio becomes $N / \sqrt{B}$.

## Key Experimental Results

### Main Results
The theoretical deterministic equivalents were validated against extensive numerical simulations of the stochastic algorithms. In the isotropic benchmark ($\Sigma_{\mathrm{in}} = \Sigma_{\mathrm{out}} = I$), the optimal learning rate scaling and per-step contraction rates demonstrate exact quantitative alignment:

| Evaluation Metric ($N=B$) | Theoretical Prediction | Empirical $N=128$ | Empirical $N=256$ | Empirical $N=512$ | Theory-Data Alignment |
|---|---|---|---|---|---|
| SignSVD Optimal LR $\eta_\star / \sqrt{\mathscr{R}}$ | $\frac{2 C(1)}{N} \approx \frac{1.77}{N}$ | 0.0138 | 0.0069 | 0.0035 | Theoretical line passes through 80% CI center |
| LR Ratio $\eta_\star^{\mathrm{s\text{-}SVD}} / \eta_\star^{\mathrm{s\text{-}SGD}}$ | $\asymp \sqrt{N}$ | $11.3 \times$ | $16.0 \times$ | $22.6 \times$ | Matches the $\sqrt{N}$ scaling rule precisely |
| Per-Step Convergence $1 - \mathrm{rate}_{\mathrm{s\text{-}SVD}}$ | $2 C(1)^2 / N$ | 0.0123 | 0.0061 | 0.0031 | Matches exact theoretical contraction |
| Rate Ratio $(1-\mathrm{rate}_{\mathrm{s\text{-}SVD}})/(1-\mathrm{rate}_{\mathrm{s\text{-}SGD}})$ | $\pi C(1)^2 \approx 0.98 \approx 1$ | 0.982 | 0.980 | 0.985 | Equivalent convergence rates on isotropic data |

### Ablation Study
On the half-anisotropic power-law data spectrum ($\mu_i = i^{-\alpha}, \mathscr{Q}_i(0) = i^{-\beta}$), the asymptotic scaling of time-to-$4\epsilon$, $t_{4\epsilon}$, across phase boundaries verifies the theoretical transitions in the large-batch regime ($B \ge N$):

| Phase / Configuration | Parameters $(\alpha, \beta)$ | SignSVD Time Scale $t_{4\epsilon}^{\mathrm{s\text{-}SVD}}$ | SignSGD Time Scale $t_{4\epsilon}^{\mathrm{s\text{-}SGD}}$ | Dominant Algorithm & Trajectory Pattern |
|---|---|---|---|---|
| Isotropic Baseline ($\Sigma = I$) | $\alpha=0, \beta=0$ | $\mathcal{O}(\epsilon^{-1/2})$ | $\mathcal{O}(\epsilon^{-1/2})$ | Tie (separated only by a constant ratio) |
| Phase A (Bias-Dominated) | $\alpha=1.5, \beta=0.7$ | $\mathcal{O}(\epsilon^{-0.625})$ | $\mathcal{O}(\epsilon^{-1.250})$ | SignSVD uniformly dominates with polynomial divergence |
| Phase B (Intermediate Crossover) | $\alpha=1.5, \beta=1.5$ | $\mathcal{O}(\epsilon^{-0.500})$ | $\mathcal{O}(\epsilon^{-0.750})$ | Crossover: SignSGD leads at large $\epsilon$, SignSVD wins at small $\epsilon$ |
| Phase C (Easy / Top-Eigenmode) | $\alpha=1.5, \beta=3.0$ | $\mathcal{O}(\epsilon^{-0.500})$ | $\mathcal{O}(\epsilon^{-0.500})$ | SignSGD uniformly dominates via smaller noise shell $\mathcal{S}$ |

### Key Findings
- **High Fidelity of Muon to SignSVD Theory**: Numerical simulations of practical Muon using 5 Newton–Schulz iterations closely track the theoretical trajectories of idealized SignSVD across all phases, confirming that Newton–Schulz truncation preserves the underlying spectral dynamics.
- **Robustness Under Momentum**: While heavy-ball momentum rescales the effective noise constant by $\sqrt{(1+\beta_{\mathrm{mom}})/(1-\beta_{\mathrm{mom}})}$, the fundamental power-law decay exponents and the geometry of the $(\alpha, \beta)$ phase boundaries remain strictly invariant.
- **Small-Batch Tuning Stability**: When $B \le N$, SignSVD's optimal learning rate is virtually independent of batch size $B$, whereas SignSGD requires tuning proportionally to $\sqrt{B}$, explaining why Muon's hyperparameter tuning is often more predictable in practice.

## Highlights & Insights
- **Extension of RMT Homogenization to Matrix Optimization**: Generalizes prior random matrix homogenization from scalar-loss vector SGD to matrix-parameter outer-product gradient operators via self-consistent resolvent systems.
- **Demystifying the $\sqrt{N}$ Learning Rate Rule**: Rigorously proves that the empirical Moonshot $\sqrt{N}$ learning rate multiplier between Muon and Adam is an intrinsic dimensional consequence of spectral norm normalization versus entrywise sign scaling.
- **Dismantling the Universal Superiority Myth**: Reveals that non-diagonal preconditioning is not universally superior; for problems dominated by top principal components (Phase C), Adam-like entrywise methods can systematically outperform Muon.

## Limitations & Future Work
- **Omission of Nonlinear Feature Learning**: The linear matrix regression setup does not account for internal representation learning or edge-of-stability dynamics present in deep neural architectures.
- **Half-Anisotropic Simplification**: The closed-form analytical phase diagram assumes an isotropic input covariance ($\Sigma_{\mathrm{in}} = I$); fully dual-anisotropic spectra remain characterized primarily via fixed-point integrals rather than explicit phase exponents.
- **Future Directions**: Extending the framework to multi-layer random features and derivation of compute-optimal neural scaling laws under spectral optimization.

## Related Work & Insights
- **vs SignSGD / Adam (Bernstein et al., 2018; Xiao et al., 2025)**: SignSGD performs entrywise sign normalization that is sensitive to coordinate rotations; SignSVD acts on the singular basis, conferring rotation invariance and true non-diagonal preconditioning.
- **vs Shampoo / K-FAC (Martens & Grosse, 2015; Gupta et al., 2018)**: Shampoo requires explicit tracking and inversion of Kronecker factor matrices; Muon/SignSVD implicitly computes polar decomposition directly on the gradient matrix, eliminating high-order tensor overhead.
- **vs Worst-Case Non-Convex Complexity (Chen et al., 2026; Shen et al., 2025)**: Standard non-convex analyses yield $\mathcal{O}(1/\sqrt{T})$ rates for both Muon and SGD, obscuring condition-number acceleration; the high-dimensional RMT approach precisely captures spectral condition-number gains.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous high-dimensional random matrix theoretical framework for spectral optimizers.
- Experimental Thoroughness: ⭐⭐⭐⭐ Extensive numerical simulations validate the deterministic predictions, though missing end-to-end full LLM pretraining runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and sharp physical intuition.
- Value: ⭐⭐⭐⭐⭐ Provides foundational insights and scaling guidelines for next-generation foundation model optimizers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When and Why SignSGD Outperforms SGD: A Theoretical Study Based on $\ell_1$-norm Lower Bounds](when_and_why_signsgd_outperforms_sgd_a_theoretical_study_based_on_ell_1-norm_low.md)
- [\[NeurIPS 2026\] Move on Muon: A Hamiltonian Probability Gradient Flow Perspective of Muon Optimizer](https://en.papernotes.org/NeurIPS2026/optimization/move_on_muon_a_hamiltonian_probability_gradient_flow_perspective_of_muon_op/)
- [\[NeurIPS 2026\] From SGD to Muon: Adaptive Optimization via Schatten-p Norms](https://en.papernotes.org/NeurIPS2026/optimization/from_sgd_to_muon_adaptive_optimization_via_schatten_p_norms/)
- [\[NeurIPS 2026\] Intrinsic Muon: Spectral Optimization on Riemannian Matrix Manifolds](intrinsic_muon_spectral_optimization_on_riemannian_matrix_manifolds.md)
- [\[NeurIPS 2026\] Tensorion: A Tensor-Aware Generalization of the Muon Optimizer](https://en.papernotes.org/NeurIPS2026/optimization/tensorion_a_tensor-aware_generalization_of_the_muon_optimizer/)

</div>

<!-- RELATED:END -->
