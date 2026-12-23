---
title: >-
  [Paper Note] Quantifying Concentration Phenomena of Mean-Field Transformers in the Low-Temperature Regime
description: >-
  [NeurIPS 2026][Optimization & Theory] This paper provides a quantitative convergence analysis of mean-field transformer dynamics in the low-temperature regime, proving non-asymptotic concentration bounds in Wasserstein distance toward the push-forward projection on the dominant eigenspace of VB^T over O(log β) timescales and uncovering a terminal phase dominated by V.
tags:
  - "NeurIPS 2026"
  - "Optimization & Theory"
  - "Mean-Field Limit"
  - "Self-Attention Dynamics"
  - "Wasserstein Distance"
  - "Laplace Principle"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/quantifying_concentration_phenomena_of_mean-field_transformers_in_the_low-temper/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/quantifying_concentration_phenomena_of_mean-field_transformers_in_the_low-temper/) for clean math rendering, diagrams, and cross-venue search.

# Quantifying Concentration Phenomena of Mean-Field Transformers in the Low-Temperature Regime

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10931](https://arxiv.org/abs/2605.10931)  
**OpenReview**: [https://openreview.net/forum?id=tLcRuEazgY](https://openreview.net/forum?id=tLcRuEazgY)  
**Area**: Optimization & Theory  
**Keywords**: mean-field limit, self-attention dynamics, Wasserstein distance, low-temperature regime, Laplace principle  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/quantifying_concentration_phenomena_of_mean-field_transformers_in_the_low-temper/](https://en.papernotes.org/NeurIPS2026/optimization/quantifying_concentration_phenomena_of_mean-field_transformers_in_the_low-temper/)  

## TL;DR
This paper rigorously characterizes the inference dynamics of deep transformers via continuous-time mean-field continuity equations, establishing the first non-asymptotic Wasserstein convergence bound toward the push-forward projection $\Pi_\sharp \rho_0$ on the dominant eigenspace of $VB^\top$ within $t \lesssim \mathcal{O}(\log \beta)$, and uncovering a terminal phase transition governed by the spectrum of $V$.

## Background & Motivation
Transformers powered by self-attention mechanisms have established themselves as the foundational architecture for modern large language and foundation models. Despite their widespread empirical success, rigorously understanding how internal representations evolve across deep layers during inference remains a profound mathematical challenge. To investigate these forward-pass representation dynamics, recent theoretical advances model deep encoder-only networks with LayerNorm (or RMSNorm) through the lens of continuous-time interacting particle systems: tokens are treated as particles constrained to the unit hypersphere $\mathbb{S}^{d-1}$, and their infinite-depth, large-token limit is formulated as a non-local continuity equation.

In self-attention modules, the inverse-temperature parameter $\beta$ dictates the concentration sharpness of the softmax attention distribution. Qualitative asymptotic results have demonstrated that in the zero-temperature limit ($\beta \to \infty$), the mean-field continuity equation converges to a deterministic transport equation whose long-time solutions collapse onto the dominant eigenspace of $VB^\top$, where $B = Q^\top K$ denotes the key-query interaction matrix and $V$ is the value matrix. However, existing theories suffer from critical shortcomings: they are largely non-quantitative, lacking explicit non-asymptotic convergence rates in terms of $\beta$ and inference depth $t$. Moreover, they overlook the delicate interplay between finite positive temperatures and inference time, leaving open the question of what happens in realistic finite-temperature regimes.

This paper resolves these theoretical bottlenecks by importing analytical machinery from consensus-based global optimization (CBO) and interacting particle systems—specifically, a quantitative Laplace principle and Lyapunov stability techniques on Riemannian manifolds. **The core idea is to establish a quantitative Wasserstein stability estimate between finite-temperature and zero-temperature continuity equations via a spherical Laplace principle, coupled with a Lyapunov dissipation analysis identifying the stationary measure as the push-forward projection $\Pi_\sharp \rho_0$, thereby rigorously bounding token concentration over the early metastable timescale $t \lesssim \mathcal{O}(\log \beta)$.**

## Method

### Overall Architecture
The paper analyzes the mean-field continuity equation on the unit hypersphere $\mathbb{S}^{d-1}$ governing the token spatial probability distribution $\rho_t^\beta \in \mathcal{P}(\mathbb{S}^{d-1})$:
$$
\partial_t \rho_t^\beta = -\operatorname{div}\left(\rho_t^\beta \, \mathrm{P}_x\left(\int_{\mathbb{S}^{d-1}}\frac{\exp(\beta\langle x, By\rangle)}{\int_{\mathbb{S}^{d-1}}\exp(\beta\langle x, Bz\rangle)\,\mathrm{d}\rho_t^\beta(z)}Vy\,\mathrm{d}\rho_t^\beta(y)\right)\right),
$$
where $B = Q^\top K \in \mathbb{R}^{d \times d}$ is invertible, $V \in \mathbb{R}^{d \times d}$ is the value weight matrix, and $\mathrm{P}_x(y) = y - \langle x, y\rangle x$ denotes orthogonal projection onto the spherical tangent space $\mathrm{T}_x\mathbb{S}^{d-1}$.

The theoretical architecture bridges two complementary regimes using a metric triangle inequality in the 2-Wasserstein space: the first component leverages a quantitative spherical Laplace principle to bound the velocity field discrepancy between the positive-temperature flow $\rho_t^\beta$ and the deterministic zero-temperature flow $\rho_t$; the second component identifies the stationary distribution of the zero-temperature flow as the push-forward $\Pi_\sharp \rho_0$ onto the dominant eigenspace $E$ of $VB^\top$ and proves its exponential convergence via a dedicated Lyapunov functional. Combining both bounds reveals an early metastable concentration phase followed by a late-stage spectral transition.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial distribution ρ₀ ∈ 𝒫(𝕊ᵈ⁻¹)"] --> B["Wasserstein Stability via Quantitative Laplace Principle<br/>W₂(ρₜᵝ, ρₜ) ≤ 2√(log(β+1)/β) (e^{C₁t} - e^{C₀t})"]
    A --> C["Zero-Temperature Flow Invariance & Lyapunov Decay<br/>W₂(ρₜ, Π_♯ ρ₀) ≤ √(2𝒱_p(ρ₀)) exp(-pγ/σ_max(B) · t)"]
    B --> D["Metric Triangle Coupling for Non-Asymptotic Bound<br/>W₂(ρₜᵝ, Π_♯ ρ₀) ≤ Thermal Drift Term + Dynamical Convergence Term"]
    C --> D
    D -->|Time scale t ≲ 𝒪(log β)| E["Early Metastable Concentration Phase<br/>Tokens concentrate exponentially onto eigenspace E of VBᵀ"]
    D -->|Time scale t ≳ 𝒪(log β)| F["Terminal Spectral Phase Transition<br/>Tokens drift and cluster along dominant eigenspace F of V"]
```

### Key Designs

**1. Quantitative Laplace Principle in Wasserstein Space: Bounding Thermal Discrepancies**

As $\beta \to \infty$, the softmax-weighted interaction field converges point-wise toward the directional maximizer $y^*(x) = \frac{B^\top x}{\|B^\top x\|}$. To establish explicit non-asymptotic bounds at finite $\beta$, the authors extend the quantitative Laplace principle to spherical domains:
$$
\|m_{\beta, \varrho}(x) - y^*(x)\| \leq \sqrt{r^2 + \frac{2q}{\sigma_{\min}(B)}} + \frac{2e^{-\beta q}}{\varrho(\mathcal{B}_r(y^*(x)))}, \quad \forall r, q > 0.
$$
Under the assumption of an initial Lipschitz density bounded below by $\ell_0 > 0$, the spatial density is proven to maintain a positive lower bound $\min f_t^\beta(x) \geq \frac{1}{2}\ell_0 e^{-C_0 t}$ across finite time horizons. Integrating this stability estimate within optimal transport theory yields the explicit Wasserstein distance bound:
$$
W_2(\rho_t^\beta, \rho_t) \leq 2\sqrt{\frac{\log(\beta+1)}{\beta}}\left(e^{C_1 t} - e^{C_0 t}\right).
$$

**2. Push-Forward Characterization of the Zero-Temperature Stationary Limit**

Prior studies observed that zero-temperature dynamics collapse onto the dominant eigenspace $E$ of $VB^\top$, but failed to characterize the limiting distribution. Under the condition that $VB^\top$ is symmetric with spectral gap $\gamma = \mu_1 - \mu_2 > 0$, the authors introduce the radial projection mapping $\Pi(x) = \frac{\mathrm{P}_E x}{\|\mathrm{P}_E x\|}$. By establishing that the zero-temperature velocity field satisfies:
$$
D\Pi(x) \mathrm{P}_x\left(\frac{VB^\top x}{\|B^\top x\|}\right) = 0, \quad \forall x \in \mathbb{S}^{d-1} \setminus E^\perp,
$$
they prove that the push-forward distribution is strictly invariant over time, i.e., $\Pi_\sharp \rho_t = \Pi_\sharp \rho_0$ for all $t \geq 0$. This rigorously proves that the limiting equilibrium retains the exact spatial geometry of the initial data rather than collapsing into a trivial single Dirac mass.

**3. Singular Lyapunov Functional and Exponential Convergence Rates**

To quantify the rate of concentration toward $E$, the authors construct an energy Lyapunov functional based on the ratio of orthogonal complement norms:
$$
\mathcal{V}_p(\varrho) \coloneqq \int_{\mathbb{S}^{d-1}} \frac{\|(\mathrm{Id} - \mathrm{P}_E)x\|^{2p}}{\|\mathrm{P}_E x\|^{2p}} \,\mathrm{d}\varrho(x), \quad p \in (0, 1].
$$
Using a cutoff Lipschitz regularization $R_{p, K}(x) = \min\{R_p(x), K\}$ and Rademacher's theorem, they prove a strict dissipation differential inequality along the zero-temperature flow:
$$
\frac{\mathrm{d}}{\mathrm{d}t} \mathcal{V}_p(\rho_t) \leq -\frac{2p\gamma}{\sigma_{\max}(B)} \mathcal{V}_p(\rho_t) \implies \mathcal{V}_p(\rho_t) \leq \mathcal{V}_p(\rho_0) \exp\left(-\frac{2p\gamma}{\sigma_{\max}(B)} t\right).
$$
Combined with the geometric distance bound $\|x - \Pi(x)\|^2 \leq 2 R_p(x)$, this guarantees exponential decay in Wasserstein distance: $W_2(\rho_t, \Pi_\sharp \rho_0) \leq \sqrt{2\mathcal{V}_p(\rho_0)} \exp\left(-\frac{p\gamma}{\sigma_{\max}(B)} t\right)$.

### Loss & Training
This work examines the representation flow during the **inference phase** where trained parameter matrices $Q, K, V$ remain fixed. Numerical validations simulate the mean-field continuity equation via an explicit Euler particle scheme with time step $\Delta t = 0.01$ utilizing the CBX particle optimization library:
$$
w_{ij} \leftarrow \frac{\exp(\beta \langle x_i, B x_j\rangle)}{\sum_{k=1}^n \exp(\beta \langle x_i, B x_k\rangle)}, \quad m_i \leftarrow \sum_{j=1}^n w_{ij} x_j, \quad x_i \leftarrow \frac{x_i + \Delta t \, \mathrm{P}_{x_i} V m_i}{\|x_i + \Delta t \, \mathrm{P}_{x_i} V m_i\|}.
$$

## Key Experimental Results

### Main Results
To validate Theorem 1 and investigate long-time behavior beyond the early regime, numerical experiments evaluate particle systems ($n=200 \sim 2000$ tokens) on $\mathbb{S}^{d-1}$ under uniform and von Mises-Fisher mixtures, tracking alignment scores with eigenspace $E$ of $VB^\top$ and eigenspace $F$ of $V$, alongside $W_2$ evolution.

| Setup ($\beta$ regime) | Theoretical Time Window $t \lesssim \mathcal{O}(\log \beta)$ | Peak Alignment with $E$ | Terminal Phase Transition to $F$ | $W_2(\rho_t^\beta, \Pi_\sharp \rho_0)$ Trajectory |
|---|---|---|---|---|
| Low inverse temp $\beta = 10$ | $t \lesssim 2.30$ | ~0.72 | Yes (dominates rapidly around $t \approx 5$) | Minimum reached early, followed by rapid thermal divergence |
| Medium inverse temp $\beta = 30$ | $t \lesssim 3.40$ | ~0.89 | Yes (begins drifting around $t \approx 8$) | Distinct U-shaped curve matching analytical upper bound |
| High inverse temp $\beta = 10^3$ | $t \lesssim 6.91$ | > 0.98 | Yes (transition delayed to $t > 15$) | Extended near-zero plateau confirming metastability |
| Zero-temperature $\beta = \infty$ | Full horizon $t \in [0, \infty)$ | 1.00 (asymptotically exact) | No (permanently trapped at $E$) | Strictly monotonic exponential decay, confirming Corollary 2 |

### Ablation Study
The authors ablate key theoretical assumptions on matrix structures (symmetry of $VB^\top$, variational gradient flow conditions $B = \pm V$, and asymmetric perturbations) in Appendix C.

| Ablation Config | Matrix Setup ($B, V$) | Spectral Characteristics | Early Concentration ($E$) | Long-Time Terminal Dynamic |
|---|---|---|---|---|
| Symmetric Baseline ($VB^\top$ sym) | $V=\mathrm{diag}(-1,1,-2), B=\mathrm{diag}(-1,-1,1)$ | Spectral gap $\gamma > 0$, real eigenvalues | Rapid exponential collapse to $e_1$ | Stable phase transition to $V$'s dominant axis $e_2$ |
| Asymmetric with real spectrum | $V_2 = \mathrm{diag}(-1,1,-2), B_2 \text{ asymmetric}$ | Real eigenvalues ($1\pm\sqrt{2}, -2$) | Preserves two-phase concentration | Drifts to dominant eigenspace of $V$ as predicted |
| Asymmetric with complex spectrum | $V_1 \text{ rotation block}, B_1 = \mathrm{diag}(-1,-1,1)$ | Complex conjugate pairs $\pm i$ | Trajectories rotate around sphere | Fails to stabilize or cluster, no stationary limit |
| Gradient flow maximization ($B = V$) | $B = V$ (positive definite) | Maximizes interaction energy $\mathcal{E}_B$ | Large $\beta$ forms symmetric/single Dirac | Matches optimal variational state, supporting Thm 1 |
| Gradient flow minimization ($B = -V$) | $B = -V$ (negative definite) | Minimizes interaction energy $\mathcal{E}_B$ | Aligns with $E$ first, then drifts to $F$ | Clarifies that second phase arises from $B$ vs $V$ mismatch |

### Key Findings
- **Interplay of Dual Timescales**: The derived upper bound $\sqrt{\frac{\log(\beta+1)}{\beta}} e^{C_1 t} + \exp(-ct)$ faithfully mirrors the empirical U-shaped error curve: negative exponential decay dominates when $t \lesssim \log \beta$, whereas exponential error growth takes over when $t \gtrsim \log \beta$.
- **Discovery of the Terminal Phase**: Token dynamics do not stay indefinitely at $VB^\top$'s eigenspace under positive temperature; instead, for $t \gg \log \beta$, tokens undergo an escaping transition and cluster along the dominant eigenspace $F$ (or $F^{\mathrm{abs}}$) of the value matrix $V$.
- **Symmetry Governs Convergence**: When $VB^\top$ exhibits complex eigenvalues, the system loses its Lyapunov dissipative property, inducing persistent oscillatory rotations on the sphere that prevent clustering.

## Highlights & Insights
- **Cross-Disciplinary Bridge via Laplace Principle**: Adopts quantitative Laplace tools from consensus-based optimization (CBO) to solve open convergence problems in continuous-depth deep learning dynamics.
- **Dispelling Total Collapse Misconceptions**: Disproves the naive belief that tokens simply collapse into an uninformative point mass; the zero-temperature stationary state is an exact push-forward projection $\Pi_\sharp \rho_0$ retaining initial geometric information.
- **Architectural Implications for Network Depth**: Shows that useful representation concentration operates strictly within a depth window $t \sim \mathcal{O}(\log \beta)$, warning that excessively deep encoder networks without non-linear MLP interventions risk falling into uninformative $V$-dominated attractors.

## Limitations & Future Work
- **Symmetry Assumption on $VB^\top$**: The explicit invariance of projection $\Pi$ relies on the symmetry of $VB^\top$, which is not generally guaranteed during unconstrained training.
- **Omission of Multi-Head and MLP Layers**: The theoretical model assumes single-head attention without Feed-Forward Network (FFN/MLP) blocks, which are crucial in practical architectures.
- **Conjectural Status of the Terminal Phase**: Convergence toward the dominant eigenspace of $V$ for $t \gg \log \beta$ remains an empirically supported conjecture without a full non-asymptotic proof.

## Related Work & Insights
- **vs Bruno et al. (2025a)**: Bruno et al. formulated the zero-temperature limit and qualitative multi-phase dynamics, but lacked quantitative convergence rates and temperature-time dependency. This work supplies the missing non-asymptotic bounds and identifies the push-forward stationary distribution.
- **vs Burger et al. (2025)**: Burger et al. analyzed stationary states strictly under the gradient flow assumption $B = \pm V$. This work generalizes beyond the variational setting to arbitrary symmetric $VB^\top$.
- **vs Altafini (2026)**: Altafini studied multistability and Oja-type flows of the value matrix. The terminal phase transition observed in this paper strongly resonates with Altafini's value-spectrum findings.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first quantitative convergence and Wasserstein stability theory for mean-field transformers in the low-temperature regime.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous theoretical proofs accompanied by targeted simulations on synthetic manifolds validating both early concentration and terminal transitions.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegantly combines Riemannian geometry, optimal transport, and dynamical systems with clean mathematical exposition.
- Value: ⭐⭐⭐⭐⭐ Delivers a seminal theoretical foundation for analyzing representation geometry and concentration phenomena in deep self-attention networks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Training-Induced Escape from Token Clustering in a Mean-Field Formulation of Transformers](https://en.papernotes.org/NeurIPS2026/optimization/training-induced_escape_from_token_clustering_in_a_mean-field_formulation_of_tra/)
- [\[NeurIPS 2026\] Quantitative Local Convergence of Mean-Field Stein Variational Gradient Flow](https://en.papernotes.org/NeurIPS2026/optimization/quantitative_local_convergence_of_mean-field_stein_variational_gradient_flow/)
- [\[NeurIPS 2026\] Mirror Descent-Ascent for mean-field min-max problems](mirror_descent-ascent_for_mean-field_min-max_problems.md)
- [\[ICML 2026\] Mirror Mean-Field Langevin Dynamics](../../ICML2026/optimization/mirror_mean-field_langevin_dynamics.md)
- [\[ICLR 2026\] High-dimensional Mean-Field Games by Particle-based Flow Matching](../../ICLR2026/optimization/high-dimensional_mean-field_games_by_particle-based_flow_matching.md)

</div>

<!-- RELATED:END -->
