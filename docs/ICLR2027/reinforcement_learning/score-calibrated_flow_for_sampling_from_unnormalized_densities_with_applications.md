---
title: >-
  [Paper Note] Score-Calibrated Flow for Sampling from Unnormalized Densities with Applications to Generative Online Reinforcement Learning
description: >-
  [ICLR 2027][Reinforcement Learning][Flow Matching] Score-Calibrated Flow enforces a velocity fixed-point condition via stop-gradient regression on self-generated endpoints, matching or outperforming generative online RL baselines at near-SAC training speed without importance sampling or trajectory backpropagation.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Flow Matching
  - Unnormalized Density Sampling
  - Maximum-Entropy RL
date: 2026-12-19
content_hash: 561dcdd63013c42c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/) for clean math rendering, diagrams, and cross-venue search.

# Score-Calibrated Flow for Sampling from Unnormalized Densities with Applications to Generative Online Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.04696](https://arxiv.org/abs/2610.04696)  
**OpenReview**: [https://openreview.net/forum?id=RSjldMHjsr](https://openreview.net/forum?id=RSjldMHjsr)  
**Area**: Reinforcement Learning  
**Keywords**: Score-Calibrated Flow, Flow Matching, Unnormalized Density Sampling, Generative Online RL, Maximum-Entropy RL  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/](https://en.papernotes.org/ICLR2027/reinforcement_learning/score-calibrated_flow_for_sampling_from_unnormalized_densities_with_applications/)  

## TL;DR
This paper introduces Score-Calibrated Flow (SCF), which trains a deterministic flow model to sample from unnormalized Boltzmann densities by enforcing a score-calibrated velocity fixed-point condition via stop-gradient regression on self-generated samples, matching or outperforming state-of-the-art generative online RL baselines while substantially cutting wall-clock training time.

## Background & Motivation
Diffusion and flow models can represent rich multimodal action distributions, making them attractive policy classes in imitation learning and offline reinforcement learning (RL). In online maximum-entropy RL, however, soft policy improvement asks the actor to match the critic-prescribed Boltzmann policy $\pi^Q(a|s) \propto \exp(\tau Q(s,a))$, where the critic provides only evaluations of $Q(s,a)$ and action gradients $\nabla_a Q(s,a)$ rather than direct target samples. Because conditional flow matching (CFM) requires target samples to construct its sample–interpolate–regress supervision, standard generative training cannot be applied directly.

Existing generative online RL methods fall into four groups, each facing a core bottleneck. Direct backpropagation through the sampling trajectory (e.g., DACER, FlowRL, DIME) incurs heavy compute and memory overhead and risks instability. Value-guided sampling (e.g., QSM, QFlex) relies on iterative action refinement or querying critics on noisy actions without an exact uniqueness characterization of the Boltzmann flow. Weighted regression (e.g., QVPO) depends on proposal distributions and weighting rules whose induced targets generally deviate from $\pi^Q$. Boltzmann-targeting methods (e.g., MaxEntDP, SDAC, DQS, RFM) recover $\pi^Q$ at the population optimum, yet their practical estimators rely on multi-particle importance sampling to approximate target posterior means, suffering from high variance and per-step overhead when weights concentrate. Meanwhile, recent matching-based unnormalized density samplers (e.g., AS, ASBS, BMS, FS) learn SDE drifts requiring stochastic simulation and higher NFEs; in Flow Sampling (FS), setting the diffusion noise to zero removes the target-score correction altogether.

This paper reframes flow matching as a one-to-one correspondence between terminal densities and their ideal CFM velocity fields. Instead of estimating the unknown target posterior mean, the flow can be trained so that the velocity field induced by its own terminal density agrees with the velocity reconstructed from the prescribed target score $\tau\nabla Q$. **Core idea: formulate unnormalized density sampling as a score-calibrated fixed-point equation on the trainable velocity field and enforce it via stop-gradient regression using a single self-generated endpoint and one target-score evaluation per sample, paired with singularity-canceling coefficient schedules and an exact $\tanh$ change of variables for bounded RL action spaces.**

## Method

### Overall Architecture
Given access only to the target score $\tau\nabla Q(x)$ (or the twin-critic gradient in online RL), SCF learns a deterministic ODE velocity field $v^\theta_t(x_t)$ (conditioned on state $s$ in RL) that pushes a standard Gaussian source $p_0=\mathcal{N}(0,I)$ to the Boltzmann target $\pi$. At each update, the current flow integrates an ODE to produce a single self-generated latent endpoint $X_1$, interpolates it linearly with independent source noise $X_0$ at a random time $t\sim\operatorname{U}(0,1)$ to form $X_t$, evaluates the Jacobian-corrected latent target score at $X_1$, and assembles a singularity-free sample-wise regression target for a stop-gradient MSE update.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: state s, critic Q, and Gaussian source noise"] --> B["Integrate current flow ODE to get latent endpoint X1"]
    B --> C["Linearly interpolate with fresh noise X0 to form Xt"]
    B --> D["Exact Bounded-Domain Change of Variables<br/>compute latent target score ∇log π̃(X1)"]
    C --> E["Generalized Score-Calibrated Fixed-Point Target<br/>combine conditional velocity, current velocity, and target score"]
    D --> E
    E --> F["Singularity-Canceling Coefficient Schedule<br/>λt and ζt cancel t→0 singularities and keep uniqueness"]
    F --> G["Stop-Gradient Velocity Regression<br/>update flow actor vθ alongside twin critics"]
    G --> H["Output: ODE sampling + tanh map to bounded action"]
```

### Key Designs

**1. Score-Calibrated Optimality Conditions: Turning Posterior-Mean Estimation into Velocity Self-Consistency**

The bottleneck in CFM without target samples is that the ideal velocity $v^\pi_t(x_t)$ is an expectation under the unknown target posterior $p^\pi_{1|t}(\cdot|x_t)$. Under standard linear interpolation $X_t=\alpha_t X_1+\beta_t X_0$ with strictly increasing signal-to-noise ratio ($\kappa_t := \frac{\beta_t}{\alpha_t}(\dot{\alpha}_t\beta_t - \alpha_t\dot{\beta}_t) > 0$), the authors first derive an identity linking any smooth terminal density $\rho$'s ideal CFM velocity to its score (Proposition 3.1): $v^\rho_t(x_t) = \frac{\dot{\alpha}_t}{\alpha_t}x_t + \frac{\kappa_t}{\alpha_t}\mathbb{E}_{X_1\sim p^\rho_{1|t}(\cdot|x_t)}[\nabla\log\rho(X_1)]$.

Replacing $\nabla\log\rho$ with the prescribed target score $\tau\nabla Q$ yields a density optimality condition (Theorem 3.2) whose satisfaction across all $x_t$ at even a single interior time $t\in(0,1)$ is necessary and sufficient for $\rho=\pi$. To move from densities to the trainable velocity field $v$, the authors let $v$ determine its own terminal density via pushforward, $\rho^v := (\Phi^v_{0\to 1})_\# p_0$, and define the score-calibration operator $\mathcal{I}v$. Theorem 3.4 proves that under mild growth and exponential-moment conditions, the fixed-point equation $v=\mathcal{I}v$ holds if and only if both $\rho^v=\pi$ and $v=v^\pi$. Unlike prior analyses that presuppose density–flow consistency or rely on SDE diffusion noise, this rules out spurious fixed points directly for deterministic ODE flows.

**2. Generalized Score-Calibrated Fixed-Point Target and Stop-Gradient Regression on Self-Generated Samples**

To gain flexibility over the numerical weighting of the regression signal without altering the unique solution, the authors introduce two schedules $\lambda_t > 0$ and $\zeta_t \ge 0$ to form the generalized operator $\mathcal{I}_{\lambda,\zeta}v$, blending the current velocity prediction, the conditional-velocity expectation, and the target-score term. Theorem 3.5 establishes that whenever $\int_0^{t_0}\frac{\lambda_t}{\lambda_t+\zeta_t}\frac{\kappa_t}{\beta_t^2}\,\mathrm{d}t=\infty$, the generalized equation $v=\mathcal{I}_{\lambda,\zeta}v$ still uniquely identifies $v=v^\pi$ and $\rho^v=\pi$.

Crucially, $\mathcal{I}_{\lambda,\zeta}v$ is a conditional expectation under $p^{\rho^v}_{1|t}(\cdot|x_t)$. By sampling an endpoint $X_1\sim\rho^\theta$ from the current flow $v^\theta$, drawing fresh source noise $X_0\sim p_0$ and $t\sim\operatorname{U}(0,1)$, and forming $X_t=\alpha_t X_1+\beta_t X_0$, Bayes' rule guarantees that the conditional law of $X_1$ given $(t,X_t)$ is exactly $p^{\rho^\theta}_{1|t}(\cdot|X_t)$. Consequently, the sample-wise target

$$
\mathcal{Y}_{v,\lambda,\zeta}(t,x_t,x_1) := \zeta_t v_{t|1}(x_t|x_1) + (1-\lambda_t-\zeta_t)v_t(x_t) + \lambda_t\left(\frac{\dot{\alpha}_t}{\alpha_t}x_t + \frac{\kappa_t}{\alpha_t}\tau\nabla Q(x_1)\right)
$$

has conditional mean $(\mathcal{I}_{\lambda,\zeta}v)_t(x_t)$. Regressing $v^\theta_t(X_t)$ toward $\operatorname{sg}(\mathcal{Y}_{v^\theta,\lambda,\zeta}(t,X_t,X_1))$ requires only one self-generated endpoint and one score evaluation per sample, eliminating both multi-particle importance sampling and backpropagation through the ODE trajectory.

**3. Singularity-Canceling Coefficient Schedule: Removing $t\to 0$ Blow-Up While Preserving Uniqueness**

In the score-based term of $\mathcal{Y}_{v,\lambda,\zeta}$, the factor $\kappa_t/\alpha_t$ contains $1/\alpha_t^2$, which diverges as $t\to 0$ since $\alpha_0=0$. Using the naive setting $\lambda_t=1,\zeta_t=0$ therefore destabilizes training. The authors resolve this with an explicit schedule (Propositions B.6 and B.7):

$$
\lambda_t = \eta\alpha_t^2, \qquad \zeta_t = \eta\min\{C\alpha_t^2, \beta_t^2\}, \qquad \eta > 0.
$$

Choosing $\lambda_t=\eta\alpha_t^2$ simplifies the two score-term coefficients to $\eta\alpha_t\dot{\alpha}_t$ and $\eta\beta_t(\dot{\alpha}_t\beta_t-\alpha_t\dot{\beta}_t)$, both continuous and bounded on $[0,1]$. At the same time, enforcing $\zeta_t \le C\lambda_t$ near $t=0$ keeps $\lambda_t/(\lambda_t+\zeta_t) \ge 1/(1+C) > 0$, so the divergence condition of Theorem 3.5 holds automatically and fixed-point uniqueness is preserved without compromise.

**4. Exact Bounded-Domain Change of Variables: Preserving the Boltzmann Target in Unconstrained Latent Space**

Continuous-control action spaces are bounded and can be rescaled to $\mathcal{A}=(-1,1)^d$. Simply squashing flow outputs with $\tanh$ without adjusting the target density distorts the induced action distribution away from $\pi^Q(a|s)$. SCF instead operates in an unconstrained latent space $x\in\mathbb{R}^d$ with $a=\tanh x$ and pulls the target density back via the Jacobian determinant $\prod_{i=1}^d(1-\tanh^2 x_i)$, yielding the exact latent score (Proposition 3.6):

$$
\nabla_x\log\widetilde{\pi}(x) = \tau\nabla_x Q(\tanh x) - 2\tanh x.
$$

Notably, the Jacobian correction $-2\tanh x$ is independent of the inverse temperature $\tau$, and $Y_1\sim\widetilde{\pi}$ if and only if $\tanh Y_1\sim\pi$. Thus, interpolation, ODE integration, and velocity regression all run unchanged in latent space using $Q(s,a):=\min_{i\in\{1,2\}} Q^{\omega_i}(s,a)$, with $\tanh$ applied only at action execution.

### Loss & Training
SCF is embedded in an off-policy actor–critic loop (Algorithm 1). Twin critics $Q^{\omega_1},Q^{\omega_2}$ and target networks $Q^{\bar{\omega}_1},Q^{\bar{\omega}_2}$ minimize the standard TD loss:

$$
\mathcal{L}_Q(\omega_i) := \mathbb{E}_{(s,a,r,s')\sim\mathcal{D},\,a'\sim\pi^\theta(\cdot|s')}\left[\left(Q^{\omega_i}(s,a)-\operatorname{sg}\left(r+\gamma\min_{j\in\{1,2\}}Q^{\bar{\omega}_j}(s',a')\right)\right)^2\right].
$$

The flow actor uses linear schedules $\alpha_t=t,\beta_t=1-t$ with $\eta=1,C=10^4$ and minimizes the stop-gradient score-calibrated objective:

$$
\mathcal{L}_{\lambda,\zeta}^{\mathrm{actor}}(\theta) := \mathbb{E}_{s\sim\mathcal{D},\,t\sim\operatorname{U}(0,1),\,X_1\sim\widetilde{\pi}^{\operatorname{sg}(\theta)}(\cdot|s),\,X_t\sim p_{t|1}(\cdot|X_1)}\left[\left\|v_t^\theta(X_t,s)-\operatorname{sg}\left(\mathcal{Y}_{v^\theta,\lambda,\zeta}(t,X_t,X_1;s)\right)\right\|_2^2\right].
$$

Experiments share a unified JAX codebase per benchmark with batch size 256, Adam, $\gamma=0.99$, and target smoothing $\nu=0.005$ (DeepMind Control Suite: $2\times 256$ MLP, actor lr $3\times 10^{-4}$, critic lr $10^{-3}$; HumanoidBench: $3\times 256$ MLP with batch renormalization, lr $3\times 10^{-4}$ for both). SCF uses 10 ODE NFEs for sampling, with best-of-32 evaluation on DMC and single-sample ($n=1$) evaluation on HumanoidBench.

## Key Experimental Results

### Main Results
SCF is evaluated on a 2D eight-Gaussian mixture toy target (against AS, ASBS, BMS, and FS), 8 DeepMind Control Suite tasks, and 6 HumanoidBench tasks (against SAC and 8 generative-policy baselines across 5 seeds). Because the paper presents return curves and toy metrics in figures (Figures 1–3) without full tabular final-score summaries, the table below reports the exact wall-clock iteration times from Table 2 (single NVIDIA RTX 5090, batch size 256, averaged over 1000 steps) alongside the qualitative benchmark takeaways.

| Algorithm | Category | walker-run (ms/iter) | h1-run (ms/iter) | Performance Summary |
|-----------|----------|----------------------|------------------|---------------------|
| SAC | Gaussian MaxEnt baseline | 0.47 | 1.02 | Fastest, but limited by unimodal Gaussian expressiveness |
| **SCF (Ours)** | **Score-calibrated ODE flow** | **0.87** | **1.12** | **Fastest generative RL method; consistently top-ranked on DMC & HumanoidBench** |
| QSM | Value-guided sampling | 1.08 | 1.21 | Close runtime to SCF, but lacks exact Boltzmann fixed-point guarantee |
| QFlex | Value-guided sampling | 1.94 | 2.99 | Multi-step critic-gradient ascent guidance; 2.67× slower than SCF on h1-run |
| RFM | Boltzmann targeting | 2.67 | 2.08 | Variance-reduced via Stein control variates, still relies on importance sampling (1.86–3.07× slower) |
| SDAC | Boltzmann targeting | 2.43 | 3.15 | Q-weighted noise estimation; ~2.8× slower |
| DIME | Trajectory backprop | 3.24 | 3.33 | Differentiates through sampling chain; ~3.0–3.7× slower |
| QVPO | Weighted regression | 4.40 | 4.58 | Multi-candidate action evaluation overhead; ~4.1–5.1× slower |
| MaxEntDP | Boltzmann targeting | 6.11 | 6.28 | Multi-particle estimation cost; ~5.6–7.0× slower |
| DQS | Boltzmann targeting | 7.51 | 11.66 | Iterated denoising energy matching; 8.6–10.4× slower |

On the 2D eight-Gaussian mixture (Section 5.1 & Appendix C.1), SCF uses only 50 NFEs versus 100 NFEs for all four SDE baselines, yet achieves the lowest mode TVD, the lowest 2-Wasserstein distance ($W_2$, reference floor 0.719), and the fastest wall-clock training time.

### Ablation Study
Ablations on HumanoidBench `h1-run` (5 seeds, Appendix D & Figure 4) examine ODE sampling steps (NFEs) and the regression coefficient schedule:

| Config | Setup | Outcome |
|--------|-------|---------|
| Default SCF | 10 NFEs, $\lambda_t=\eta\alpha_t^2,\ \zeta_t=\eta\min\{C\alpha_t^2,\beta_t^2\}$ | Stable convergence and strong return |
| Fewer NFEs | 6 NFEs (default coefficients) | Nearly identical learning curve to 10 NFEs |
| More NFEs | 20 NFEs (default coefficients) | Nearly identical learning curve to 10 NFEs |
| w/o singularity cancellation | $\lambda_t=1,\ \zeta_t=0$, even with $t\sim\operatorname{U}(0.05,1)$ | Loss exceeds $10^{24}$ within $2\times 10^6$ env steps on all 5 seeds; fails to learn |

### Key Findings
- **Singularity cancellation is essential for stability**: Even when truncating $t$ to $[0.05,1]$, dropping $\lambda_t=\eta\alpha_t^2$ causes catastrophic divergence ($>10^{24}$ loss) across every seed, validating the theoretical coefficient design.
- **Near-SAC training speed for an expressive flow policy**: At 1.12 ms/iter on `h1-run`, SCF nearly matches Gaussian SAC (1.02 ms/iter) and runs 1.9×–10.4× faster than importance-sampled Boltzmann-targeting baselines.
- **Robustness to sampling NFEs**: Performance barely changes across 6, 10, and 20 ODE steps, confirming that deterministic flow sampling works reliably in the low-NFE regime.

## Highlights & Insights
- **Self-consistency bypasses target posterior-mean estimation**: Instead of paying high variance and multi-particle overhead to estimate expectations under an unknown target posterior, SCF exploits the closed loop between a flow and its pushforward density to build an unbiased conditional-expectation target from a single self-generated endpoint.
- **Score supervision without SDE diffusion noise**: Whereas Flow Sampling loses target-score supervision when its diffusion coefficient vanishes, SCF derives its velocity fixed-point condition directly from flow-matching identities, preserving exact uniqueness for deterministic ODE sampling.
- **Theory-backed schedule engineering**: Pairing $\lambda_t=\eta\alpha_t^2$ with $\zeta_t=\eta\min\{C\alpha_t^2,\beta_t^2\}$ simultaneously removes the $1/\alpha_t^2$ singularity at $t=0$ and satisfies the integral divergence condition required for uniqueness—a clean template transferable to other flow-based energy sampling problems.

## Limitations & Future Work
- **Uniqueness of fixed point, not convergence of stop-gradient SGD**: The theory guarantees that $v^\pi$ is the unique fixed point of $\mathcal{I}_{\lambda,\zeta}$, but does not prove global convergence or contraction of finite-step stop-gradient optimization under neural function approximation.
- **Requires differentiable potentials and reliable critic gradients**: SCF relies on $\tau\nabla Q(x_1)$ at every update, which excludes non-differentiable energies and makes early online RL sensitive to critic gradient noise.
- **Limited tabular reporting and high-dimensional density benchmarks**: Return and toy metrics are only shown visually in plots without complete numerical tables, and unnormalized-density evaluation beyond RL is limited to a 2D eight-Gaussian toy problem rather than high-dimensional physical/molecular Boltzmann benchmarks.

## Related Work & Insights
- **vs RFM / MaxEntDP / SDAC / DQS (Boltzmann targeting)**: All target $\pi^Q$ at the population optimum, but estimate posterior means with multi-particle importance sampling; SCF avoids importance sampling entirely via self-generated single-endpoint regression, cutting runtime by 1.9×–10.4× on `h1-run`.
- **vs AS / ASBS / BMS / FS (matching-based unnormalized density samplers)**: Prior samplers learn SDE drifts and generally lack unconditional velocity fixed-point uniqueness (with FS losing score supervision in the ODE limit); SCF learns a deterministic ODE flow with a stronger uniqueness guarantee and lower sampling NFEs.
- **vs DIME / DACER / FlowRL (direct trajectory backpropagation)**: Differentiating through the sampling chain incurs heavy compute and stability risks; SCF's stop-gradient objective requires only one endpoint score evaluation per update.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing unnormalized density sampling as a score-calibrated velocity fixed point with provable uniqueness and single-sample regression is conceptually clean and original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 14 RL tasks, 8 generative baselines, runtime profiling, and targeted ablations, though missing tabular final-return summaries and high-dimensional non-RL sampling benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from density optimality to velocity optimality, generalized schedules, and bounded domains, backed by rigorous proofs.
- Value: ⭐⭐⭐⭐⭐ Closes most of the wall-clock gap between expressive flow policies and Gaussian SAC, offering a practical drop-in actor for online RL and energy-based flow sampling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] A Theory of Multi-Agent Generative Flow Networks](../../NeurIPS2025/reinforcement_learning/a_theory_of_multi-agent_generative_flow_networks.md)
- [\[ICML 2026\] Reverse Flow Matching: A Unified Framework for Online Reinforcement Learning with Diffusion and Flow Policies](../../ICML2026/reinforcement_learning/reverse_flow_matching_a_unified_framework_for_online_reinforcement_learning_with.md)
- [\[ICLR 2026\] Bridging Successor Measure and Online Policy Learning with Flow Matching-Based Representations](../../ICLR2026/reinforcement_learning/bridging_successor_measure_and_online_policy_learning_with_flow_matching-based_r.md)
- [\[ICLR 2027\] Nonstationary Generalized Linear Bandits with Discounted Online Mirror Descent](nonstationary_generalized_linear_bandits_with_discounted_online_mirror_descent.md)
- [\[ICML 2026\] Offline Reinforcement Learning with Generative Trajectory Policies](../../ICML2026/reinforcement_learning/offline_reinforcement_learning_with_generative_trajectory_policies.md)

</div>

<!-- RELATED:END -->
