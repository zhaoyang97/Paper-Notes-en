---
title: >-
  [Paper Note] Gaussian Flow Dynamics: Simulation-Free Neural SDE Learning Beyond One-Time Marginals
description: >-
  [ICLR 2027][Time Series][Neural SDE] Factorizes covariance square roots to expose marginal-preserving gauge freedom as a learnable skew-symmetric generator, enabling O(d^2) simulation-free latent SDE learning with state-dependent noise.
tags:
  - ICLR 2027
  - Time Series
  - Neural SDE
  - Simulation-Free Variational Inference
  - Gauge Matching
date: 2026-12-19
content_hash: 47e35133c1fa7cfe
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/time_series/gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/time_series/gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi/) for clean math rendering, diagrams, and cross-venue search.

# Gaussian Flow Dynamics: Simulation-Free Neural SDE Learning Beyond One-Time Marginals

**Conference**: ICLR 2027  
**arXiv**: [2610.04390](https://arxiv.org/abs/2610.04390)  
**OpenReview**: [https://openreview.net/forum?id=3sHJQANwy7](https://openreview.net/forum?id=3sHJQANwy7)  
**Area**: Time Series  
**Keywords**: Neural SDE, Simulation-Free Variational Inference, Gaussian Flow Dynamics, Gauge Matching, Latent Dynamics  
**Web**: [https://en.papernotes.org/ICLR2027/time_series/gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi/](https://en.papernotes.org/ICLR2027/time_series/gaussian_flow_dynamics_simulation-free_neural_sde_learning_beyond_one-time_margi/)  

## TL;DR
This paper introduces Gaussian Flow Dynamics, which decomposes the covariance square root into a Cholesky factor and an orthogonal matrix to expose marginal-preserving gauge degrees of freedom as a learnable skew-symmetric generator, yielding Gauge Matching—an $\mathcal{O}(d^2)$ simulation-free latent SDE training method that supports state-dependent noise and matches or outperforms $\mathcal{O}(d^3)$ Helmholtz-SDE across linear and nonlinear dynamical systems.

## Background & Motivation
Latent Stochastic Differential Equations (latent or neural SDEs) model irregularly sampled, inherently stochastic time series as noisy observations of a continuous-time unobserved state, making them natural for neuroscience, physical systems, and scientific time series. Training them via variational inference (VI) requires a data-dependent posterior stochastic process. Traditional simulation-based methods numerically integrate the posterior SDE at every gradient step, scaling linearly with sequence length; simulation-free methods such as Amortized Reparametrization (Course & Nair, 2023) and SDE Matching (Bartosh et al., 2025) instead parameterize the posterior's one-time Gaussian marginals directly, rewriting the ELBO as an expectation over a random time and state so that each update costs the same regardless of series length.

The core tension behind this efficiency is that one-time marginals severely underdetermine the underlying stochastic dynamics: infinitely many processes with distinct cross-time correlations (such as different rotational speeds) share the exact same Gaussian marginals. Existing simulation-free methods implicitly lock in one arbitrary marginal-preserving drift component—the "gauge"—such as Course & Nair's symmetric affine drift or SDE Matching's square-root gauge. Smith et al. (2026) showed that a fixed gauge restricts the variational family to a strict subset of processes, degrading both posterior inference and the learned prior dynamics whenever posterior uncertainty is non-negligible. Their remedy, Helmholtz-SDE, adds a post-hoc marginal-preserving correction by linearizing the prior-posterior drift residual and solving a Sylvester equation, but it requires computing the Jacobian of the prior drift network, incurs $\mathcal{O}(d^3)$ cost per step, and cannot handle state-dependent diffusion coefficients.

This paper approaches the problem from the flow-map perspective: the square root $S(t)$ of the marginal covariance carries strictly more dynamical information than the covariance $S(t)S(t)^\top$ itself. Factorizing $S(t) = L(t)O(t)$ into a Cholesky factor $L(t)$ and an orthogonal factor $O(t)$ cleanly separates the marginals from the gauge, which enters the drift solely through a skew-symmetric generator $\Omega(t) = \dot{O}(t)O(t)^\top$. **Core idea: parameterize the marginal-preserving gauge directly as a learnable skew-symmetric generator $\Omega_\phi(t, X)$ alongside $(m_\phi, L_\phi)$ and optimize all parameters end-to-end under the simulation-free SDE Matching objective (Gauge Matching), avoiding both explicit construction of $O(t)$ and prior-drift Jacobians while maintaining $\mathcal{O}(d^2)$ cost and supporting state-dependent noise.**

## Method

### Overall Architecture
Given an irregularly sampled observation sequence $X = (x_{t_1}, \dots, x_{t_N})$, Gauge Matching models the variational posterior as a Gaussian Flow Diffusion that shares the prior's diffusion coefficient $g_\theta(t, z)$. A sequence encoder (a GRU followed by time-centered softmax attention pooling) summarizes $X$ into a query-time embedding, and a shared MLP with dedicated heads outputs three quantities: the Gaussian mean $m_\phi(t, X)$, the lower-triangular Cholesky factor $L_\phi(t, X)$, and the upper-triangular free entries of the skew-symmetric gauge generator $\Omega_\phi(t, X)$. During training, no numerical SDE integration is needed: sampling a random time $t$ and standard Gaussian noise $\varepsilon$ directly yields a latent sample $Z_t$, one forward-mode derivative gives $\dot{m}_\phi$ and $\dot{L}_\phi$, and a closed-form drift formula evaluates the path-space KL residual alongside the reconstruction and initial KL terms to jointly update $(\theta, \phi)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Irregular Observations X + Random Time t"] --> B["Sequence Encoder + MLP<br/>Predict Marginals m, L and Gauge Ω"]
    B --> C["Gaussian Flow Diffusion & Gauge Decomposition<br/>Sample Z_t = m + Lε and Compute ṁ, L̇ via JVP"]
    C --> D["Closed-Form Whitened Drift<br/>Assemble Posterior Drift f(t, Z_t) with LΩε"]
    D --> E["Simulation-Free ELBO & Gauge Matching<br/>Path-Space KL Drives Ω Toward Optimal Ω⋆"]
    E -->|Joint Gradient Update on θ, φ| F["Learned Prior SDE & Posterior Process"]
```

### Key Designs

**1. Gaussian Flow Diffusion & Gauge Decomposition: decoupling one-time marginals from cross-time rotation**

Prior simulation-free methods derive the posterior drift directly from marginal means and covariances, implicitly fixing the temporal correlation structure. Starting from a time-dependent affine flow map of standard Gaussian noise $\Psi(t, \varepsilon) = m(t) + S(t)\varepsilon$, the authors obtain the deterministic ODE vector field $\bar{f}(t, z) = \dot{m}(t) + \dot{S}(t)S(t)^{-1}(z - m(t))$ and convert it via the Fokker-Planck-Kolmogorov (FPK) marginal-preserving transformation into a "Gaussian Flow Diffusion" with diffusion coefficient $g(t, z)$ (where $\Sigma = gg^\top$). Theorem 1 establishes completeness: every linear SDE with state-independent noise and a non-degenerate Gaussian initial distribution is uniquely represented (up to initial orthogonal relabeling) as a Gaussian Flow Diffusion.

Consequently, distinct linear SDEs sharing the same covariance trajectory $P(t) = S(t)S(t)^\top$ differ exclusively in their choice of square root $S(t)$. Factorizing $S(t) = L(t)O(t)$ into the unique lower-triangular Cholesky factor $L(t)$ (positive diagonal, completely fixing the marginals) and a time-varying orthogonal matrix $O(t)$ (leaving marginals invariant) yields $\dot{S}S^{-1} = \dot{L}L^{-1} + L\Omega L^{-1}$, where $\Omega(t) = \dot{O}(t)O(t)^\top$ is a skew-symmetric matrix termed the gauge generator. Thus $O(t)$ enters the SDE drift solely through the additive affine field $v(t, z) = L(t)\Omega(t)L(t)^{-1}(z - m(t))$. Proposition 2 proves that an affine vector field is $q$-divergence-free ($\nabla \cdot [vq] = 0$, i.e., marginal-preserving) for Gaussian $q$ if and only if it takes this exact form with skew-symmetric $\Omega$. This unifies existing fixed-gauge parameterizations (SDE Matching's square-root gauge, Course & Nair's symmetric gauge, and the $\Omega \equiv 0$ Cholesky gauge) and turns the gauge into an explicit learnable coordinate.

**2. Closed-Form Whitened Drift: avoiding orthogonal matrix construction at $\mathcal{O}(d^2)$ cost with state-dependent noise**

Parameterizing $O(t)$ explicitly (e.g., via Householder flows) and differentiating it in time adds unnecessary matrix multiplications and orthogonality constraints. Because sampling from the marginals requires only $(m, L)$ and the drift depends on $O(t)$ exclusively through $\Omega(t)$, the orthogonal factor never needs to be formed. The posterior network simply outputs $d^2 + d$ numbers: $d$ entries for $m$, $d(d+1)/2$ entries for $L$ (with softplus on the diagonal), and $d(d-1)/2$ strictly upper-triangular entries for $\Omega$.

In whitened coordinates $\eta = L(t)^{-1}(z - m(t))$—which simplifies directly to the sampled noise $\eta = \varepsilon$ when drawing $Z_t = m + L\varepsilon$—the posterior drift reduces to:

$$f(t, z) = \dot{m}(t) + \dot{L}(t)\eta + L(t)\Omega(t)\eta - \frac{1}{2}\Sigma(t, z)L(t)^{-\top}\eta + \frac{1}{2}\nabla \cdot \Sigma(t, z)$$

Computing $\dot{m}$ and $\dot{L}$ requires only a single forward-mode derivative (JVP) with respect to scalar time $t$, followed by two triangular solves and matrix-vector products. Whenever $\Sigma(t, z)w$ and its column-wise divergence $\nabla \cdot \Sigma(t, z)$ can be evaluated in $\mathcal{O}(d^2)$ time (as in the diagonal multiplicative noise structures standard in latent SDEs), the entire drift evaluation costs $\mathcal{O}(d^2)$, bypassing Helmholtz-SDE's $d$ forward-mode passes through the prior drift and $\mathcal{O}(d^3)$ linear system solve.

**3. Simulation-Free ELBO & Gauge Matching: strictly convex selection of the optimal gauge via path-space KL**

Because $\Omega$ preserves all one-time marginals $q_\phi(t, z \mid X)$, it affects neither the initial KL term nor the observation reconstruction term in the negative ELBO; it enters solely through the path-space KL term. Proposition 3 proves that at any fixed time $t$ and fixed marginals, the path-space KL integrand $\mathcal{J}(\Omega)$ is a strictly convex quadratic function on the space of skew-symmetric matrices, guaranteeing a unique global minimizer $\Omega^\star$ even for state-dependent diffusion coefficients $\Sigma(t, z)$.

For state-independent $\Sigma$, Stein's lemma shows that $\Omega^\star$ is the unique solution to the closed-form Sylvester equation:

$$G\Omega^\star + \Omega^\star G = L^\top (\Sigma^{-1}\bar{J} - \bar{J}^\top \Sigma^{-1}) L, \quad G = L^\top \Sigma^{-1} L, \quad \bar{J} = \mathbb{E}_{q(t,z)}[\nabla_z h(t, Z_t)] - \dot{L}L^{-1}$$

This characterization provides two key insights. First, the optimal gauge explicitly captures the rotational (skew-symmetric) component of the prior dynamics averaged over the posterior marginal—information invisible to one-time marginals alone. Second, first-order Helmholtz-SDE solves the exact same Sylvester equation but replaces the expected Jacobian $\mathbb{E}_q[\nabla_z h(t, Z_t)]$ with the point Jacobian at the mean $\nabla_z h(t, m)$, meaning it only finds the optimal gauge of the linearized prior. When the prior drift is strongly nonlinear, Gauge Matching directly minimizes the exact expectation and outperforms first-order Helmholtz-SDE. Moreover, in the conjugate linear-Gaussian setting (Corollary 4), the true Kalman-Bucy smoother is a Gaussian Flow Diffusion between observation times, so the infimum of the KL divergence from Gauge Matching posteriors to the true posterior is zero. Appendix B.1 further generalizes the construction to state-dependent generators $\tilde{\Omega}(t, \eta)$, spanning arbitrary higher-order polynomial Helmholtz corrections while remaining simulation-free.

### Loss & Training
Gauge Matching minimizes the standard simulation-free negative ELBO of SDE Matching (Eq. 6):

$$\mathcal{L}(\theta, \phi) = D_{\mathrm{KL}}\bigl(q_\phi(0, z \mid X) \,\|\, p_\theta(0, z)\bigr) + \frac{1}{2}\int_0^T \mathbb{E}_{q_\phi(t, z \mid X)}\bigl[\|r_{\theta,\phi}(t, Z_t, X)\|_2^2\bigr]\mathrm{d}t - \sum_{i=1}^N \mathbb{E}_{q_\phi(t_i, z \mid X)}\bigl[\log p_\theta(x_{t_i} \mid Z_{t_i})\bigr]$$

where the drift residual satisfies $g_\theta(t, z) r_{\theta,\phi} = h_\theta(t, z) - f_{\phi,\theta}(t, z, X)$. Each iteration samples one random time $t \sim \mathcal{U}[0, T]$, one observation index $i \sim \mathcal{U}\{1, \dots, N\}$, and standard Gaussian draws $\varepsilon, \varepsilon'$ per trial, jointly optimizing $(\theta, \phi)$ via Adam (default learning rate $10^{-3}$, gradient norm clipped at 5). In conjugate settings with kinks at observation times, Fourier time features $(\sin(2\pi k t/T), \cos(2\pi k t/T))_{k \le 160}$ are concatenated to $t$ so the smooth MLP can resolve derivative jumps.

## Key Experimental Results

### Main Results
Main comparison on the noisy Lorenz attractor ($d=4$, jointly learning prior drift and observation model, 5 seeds) and an 8D rotating Ornstein-Uhlenbeck process with state-dependent multiplicative noise ($d=8$, where Helmholtz-SDE and the symmetric gauge do not apply):

| Task & Setting | Posterior Process | Negative ELBO $\downarrow$ | Latent LL $\uparrow$ | Autocorr. error $\downarrow$ | Gauge excess $\downarrow$ |
|----------------|-------------------|----------------------------|----------------------|------------------------------|---------------------------|
| Lorenz ($d=4$, learned) | SDE Matching (square root) | $77.9 \pm 0.6$ | $-0.22 \pm 0.01$ | $0.134 \pm 0.009$ | $2.84 \pm 0.08$ |
| Lorenz ($d=4$, learned) | Cholesky gauge ($\Omega \equiv 0$) | $75.5 \pm 0.8$ | $-0.20 \pm 0.01$ | $0.111 \pm 0.007$ | $2.52 \pm 0.09$ |
| Lorenz ($d=4$, learned) | Symmetric gauge | $76.9 \pm 0.8$ | $-0.22 \pm 0.01$ | $0.111 \pm 0.006$ | $2.61 \pm 0.11$ |
| Lorenz ($d=4$, learned) | Helmholtz-SDE ($\ell=1$) | $53.0 \pm 0.6$ | $-0.06 \pm 0.01$ | $0.052 \pm 0.006$ | $0.001 \pm 0.000$ |
| Lorenz ($d=4$, learned) | **Gauge Matching (Ours)** | **$53.2 \pm 0.7$** | **$-0.06 \pm 0.01$** | **$0.056 \pm 0.009$** | **$0.044 \pm 0.003$** |
| 8D Mult.-Noise OU (known) | SDE Matching (square root) | $154.8 \pm 0.8$ | $-1.03 \pm 0.04$ | — | $1.40 \pm 0.02$ |
| 8D Mult.-Noise OU (known) | **Gauge Matching (Ours)** | **$148.2 \pm 0.8$** | $-1.09 \pm 0.03$ | — | **$0.049 \pm 0.002$** |
| 8D Mult.-Noise OU (learned) | SDE Matching (square root) | $150.5 \pm 0.5$ | $-1.05 \pm 0.02$ | $0.072 \pm 0.003$ | $0.88 \pm 0.02$ |
| 8D Mult.-Noise OU (learned) | **Gauge Matching (Ours)** | **$145.7 \pm 0.3$** | $-1.06 \pm 0.01$ | **$0.040 \pm 0.002$** | **$0.046 \pm 0.001$** |

In addition, on the conjugate 2D OU spiral ($\omega = 2\pi$), fixed gauges incur a KL gap of 14–26 nats to the exact Kalman-Bucy smoother, whereas Gauge Matching cuts the gap to 0.8–3.9 nats (within 0.2–1 nat of exact Helmholtz-SDE at 0.5–2.8 nats). On the Stuart-Landau oscillator with known cubic drift ($\kappa = 3$), Gauge Matching beats Helmholtz-SDE by $1.6 \pm 0.3$ nats ($52.5$ vs. $54.1$) with $10\times$ lower gauge excess ($0.014$ vs. $0.135$). On stochastic Lotka-Volterra in original coordinates (multiplicative noise), Gauge Matching reduces period error from 22% to 13% and predator-prey lag error from 42% to 34%.

### Ablation Study
A $2 \times 2$ ablation separates the contribution of full Cholesky covariance $L_\phi$ from that of the learned gauge $\Omega_\phi$ (Tables 2, 4, 5, and 6):

| Config | Lorenz Neg. ELBO $\downarrow$ | Stuart-Landau Neg. ELBO $\downarrow$ | Lotka-Volterra Orig. Period Err. $\downarrow$ | Note |
|--------|-------------------------------|--------------------------------------|-----------------------------------------------|------|
| SDE Matching (diag. $L_\phi$, $\Omega \equiv 0$) | $77.9 \pm 0.6$ | $64.5 \pm 0.1$ | $0.22 \pm 0.05$ | Baseline: fixed gauge, diagonal covariance |
| Cholesky gauge (full $L_\phi$, $\Omega \equiv 0$) | $75.5 \pm 0.8$ | $64.3 \pm 0.1$ | $0.22 \pm 0.05$ | Full covariance alone yields minimal gain |
| Gauge Matching (diag. $L_\phi$, learned $\Omega_\phi$) | $55.3 \pm 1.9$ | $52.9 \pm 0.2$ | $0.13 \pm 0.05$ | Learning the gauge recovers nearly the entire gain |
| Gauge Matching (full $L_\phi$, learned $\Omega_\phi$) | $53.2 \pm 0.7$ | $52.5 \pm 0.3$ | $0.13 \pm 0.03$ | Full model; full $L_\phi$ helps under strong anisotropy |

### Key Findings
- **The gauge, not covariance shape, drives the gain**: On the Lorenz system, 22.5 of the 24.7 nat improvement from SDE Matching to Gauge Matching comes from learning $\Omega_\phi$, and only 2.2 nats from upgrading $L_\phi$ from diagonal to full. Only when observations are dense in the conjugate setting ($N=50$) does full $L_\phi$ substantially matter (3.9 vs. 8.6 nats) due to strong posterior covariance anisotropy.
- **Scalability and runtime advantage**: On rotating OU systems up to $d=64$ (where $\Omega_\phi$ has 2016 outputs), SGD still removes 89%–97% of the fixed gauges' covariance KL gap. On GPU ($d \le 128$), Gauge Matching takes $1.05\text{--}1.5\times$ the per-iteration time of SDE Matching, compared to $1.3\text{--}3.2\times$ for Helmholtz-SDE (and $6.4\text{--}7.3\times$ on CPU for $d \ge 32$).
- **Numerical robustness and dense-data behavior**: On rare held-out trials where an amortized posterior eigenvalue collapses to $10^{-9}$, Helmholtz-SDE's Sylvester solve becomes nearly singular and explodes to norms of $10^6\text{--}10^{12}$, whereas Gauge Matching's bounded network head stays stable. On dense, nearly noiseless 50D Motion Capture sequences, the posterior concentrates tightly on observations so the gauge has little effect; Gauge Matching (MSE $4.52 \pm 0.29$) matches SDE Matching ($4.50 \pm 0.32$) without degradation.
- **Hyperparameter insensitivity**: Changing the gauge head's initialization (zero vs. default) or scaling its learning rate by $0.3\times$ or $3\times$ on Lorenz shifts the negative ELBO by at most $+0.6$ nats (within 2 standard errors) and keeps gauge excess steady at 0.045–0.049.

## Highlights & Insights
- **Clean geometric separation via $S(t) = L(t)O(t)$**: While the orthogonal factor $O(t)$ cancels out completely from one-time covariances $SS^\top = LL^\top$, its angular velocity $\Omega = \dot{O}O^\top$ precisely parameterizes all $q$-divergence-free affine drift fields, making hidden cross-time rotational dynamics explicit and learnable without ever instantiating $O(t)$.
- **Theoretical bridge to Helmholtz-SDE**: By showing that $\mathcal{J}(\Omega)$ is strictly convex quadratic and applying Stein's lemma, the paper proves that first-order Helmholtz-SDE is simply an analytic solver using the point Jacobian at the mean instead of the expected Jacobian—explaining both why they agree on smooth learned drifts and why Gauge Matching wins under strongly nonlinear known drifts or multiplicative noise.
- **Diagonal $L_\phi$ + learned $\Omega_\phi$ as a practical high-dimensional sweet spot**: In high dimensions ($d \ge 32$) with jointly learned observation matrices, full-covariance posteriors suffer from rank-deficient observation collapse, whereas combining diagonal $L_\phi$ with a learned gauge preserves fast convergence while capturing almost all gauge-correction benefits.

## Limitations & Future Work
- **Restricted to Gaussian marginals and affine gauges in experiments**: All empirical evaluations use Gaussian one-time marginals and state-independent $\Omega_\phi(t, X)$. Although Appendix B.1 derives a simulation-free state-dependent generator $\tilde{\Omega}(t, \eta)$ using a single-JVP Hutchinson-style divergence estimator, that estimator introduces variance-induced upward bias in the quadratic KL term and remains empirically untested alongside non-Gaussian marginals.
- **High-dimensional full-covariance optimization collapse**: For $d \ge 32$ when the observation matrix $C$ is learned jointly, all full-covariance posteriors (including Gauge Matching and Helmholtz-SDE) settle into rank-deficient local optima where subsets of latent dimensions revert to the prior; additionally, the diagonal-$L_\phi$ gauge head showed mild divergence near the interval boundary on one seed at $d=32$ under extended training.
- **Smooth approximation of observation kinks**: True posteriors exhibit derivative jumps at discrete observation times, which smooth neural networks can only approximate asymptotically; designing amortized architectures that natively represent piecewise-smooth marginals and jumping gauges remains an open direction.

## Related Work & Insights
- **vs SDE Matching (Bartosh et al., 2025)**: SDE Matching achieves $\mathcal{O}(d^2)$ simulation-free latent SDE learning with state-dependent noise via affine flow maps, but implicitly fixes the square-root gauge ($\Omega \equiv 0$ for diagonal $L$). Gauge Matching generalizes it by freeing $\Omega_\phi$, removing fixed-gauge inference and dynamical bias at the same asymptotic complexity.
- **vs Helmholtz-SDE (Smith et al., 2026)**: Helmholtz-SDE identified the fixed-gauge approximation gap and introduced a post-hoc $q$-weighted Helmholtz correction via a Sylvester solve, but requires prior-drift Jacobians, $\mathcal{O}(d^3)$ compute, and state-independent noise, and can blow up numerically under near-singular covariances. Gauge Matching replaces the analytic solve with end-to-end SGD at $\mathcal{O}(d^2)$ cost, supports multiplicative noise, and is exact for nonlinear expected Jacobians.
- **vs Simulation-Based Latent SDEs (Li et al., 2020) & Amortized Reparametrization (Course & Nair, 2023)**: Simulation-based VI implicitly optimizes all gauges through numerical SDE integration at cost linear in sequence length, while Course & Nair's symmetric gauge is simulation-free but $\mathcal{O}(d^3)$, restricted to additive noise, and unable to represent non-gradient rotational dynamics. Gauge Matching closes the expressivity gap within the scalable simulation-free family.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Deriving an explicit skew-symmetric gauge generator from the Cholesky-orthogonal factorization of covariance square roots is mathematically clean, complete, and unifying.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly tested across conjugate linear, Lorenz, strongly nonlinear Stuart-Landau, multiplicative-noise Lotka-Volterra and 8D OU, Motion Capture, and scaling up to $d=128$, with sharp $2 \times 2$ ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, rigorous exposition where every theorem directly illuminates empirical behavior, with transparent appendix reporting of failure modes like rank-deficient collapse and singular Sylvester solves.
- Value: ⭐⭐⭐⭐⭐ Provides a drop-in, $\mathcal{O}(d^2)$, state-dependent-noise-capable posterior parameterization for simulation-free neural SDEs with broader conceptual value for continuous-time generative flows.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning Collective Dynamics with Differentiable Gaussian Representations](learning_collective_dynamics_with_differentiable_gaussian_representations.md)
- [\[NeurIPS 2025\] Neural Stochastic Flows: Solver-Free Modelling and Inference for SDE Solutions](../../NeurIPS2025/time_series/neural_stochastic_flows_solver-free_modelling_and_inference_for_sde_solutions.md)
- [\[NeurIPS 2026\] Tyche: One Step Flow for Efficient Probabilistic Weather Forecasting](../../NeurIPS2026/time_series/tyche_one_step_flow_for_efficient_probabilistic_weather_forecasting.md)
- [\[ICLR 2027\] Learning Continuous Patient Trajectories from Electronic Health Records](learning_continuous_patient_trajectories_from_electronic_health_records.md)
- [\[ICML 2026\] Learning Manifold and Itô Dynamics with Branched Neural Rough Differential Equations](../../ICML2026/time_series/learning_manifold_and_itô_dynamics_with_branched_neural_rough_differential_equat.md)

</div>

<!-- RELATED:END -->
