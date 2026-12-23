---
title: >-
  [Paper Note] FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies
description: >-
  [ICLR 2027][Reinforcement Learning][Formal Robustness Certification] FoSeRL certifies unchanged deployed RL policies against temporally sparse action attacks via synchronously coupled augmented dynamics, neural barrier synthesis, and episode-level conformal verification.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Formal Robustness Certification
  - Stochastic Barrier Certificate
  - Conformal Calibration
date: 2026-12-19
content_hash: 19883636f32e501a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/) for clean math rendering, diagrams, and cross-venue search.

# FoSeRL: Formal Sequential Robustness Certification for Reinforcement Learning Policies

**Conference**: ICLR 2027  
**arXiv**: [2610.04754](https://arxiv.org/abs/2610.04754)  
**OpenReview**: [https://openreview.net/forum?id=w2r3YhsbXj](https://openreview.net/forum?id=w2r3YhsbXj)  
**Area**: Reinforcement Learning  
**Keywords**: Formal Robustness Certification, Reinforcement Learning, Stochastic Barrier Certificate, Conformal Calibration, Temporally Sparse Action Attacks  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/](https://en.papernotes.org/ICLR2027/reinforcement_learning/foserl_formal_sequential_robustness_certification_for_reinforcement_learning_pol/)  

## TL;DR
FoSeRL is a post-hoc formal robustness certification framework for unchanged deployed RL policies against temporally sparse action attacks, combining synchronously coupled augmented dynamics, time-dependent neural barrier certificates, and finite-sample episode-level conformal verification to certify substantially larger budgets than policy smoothing across six continuous-control benchmarks.

## Background & Motivation
Deep reinforcement learning policies increasingly control physical systems such as tokamak plasmas, stratospheric balloons, and racing drones. Once deployed, however, action commands traverse communication links and actuation software before reaching physical actuators, allowing an adversary with modest resources to perturb executed actions at a small subset of critical time steps. Because closed-loop control is a dynamical system, even isolated perturbations shift the state trajectory and compound into persistent return collapse. In stochastic environments, nominal returns already fluctuate across episodes due to initial-state and transition randomness; comparing an attacked trajectory against the policy's average return conflates natural episode variance with adversarial damage.

Existing robust RL approaches leave a clear gap. Robust training methods such as RARL, ATLA, and WocaR harden policies through retraining but emit no formal certificate. Existing certification frameworks—including policy smoothing, CROP, ReCePS, and CAROL—typically bound expected return under global $\ell_p$ norm balls (often on observations) and certify a smoothed, retrained, or robust-argmax surrogate rather than the policy as deployed. Moreover, while empirical attack literature has long characterized sparse adversaries jointly by attack cardinality $K$ and per-step magnitude $b$, no prior formal certificate captures the joint cardinality–magnitude robustness frontier on executed actions with a high-confidence tail bound on episode-level return degradation.

This paper approaches the problem by pairing each attacked execution with the exact nominal execution of the same episode under shared initial state and random inputs, and lifting the running discounted return gap into an augmented state coordinate so that trajectory-level performance robustness reduces to finite-horizon terminal safety. **Core idea: construct a synchronously coupled augmented stochastic dynamical system whose terminal coordinate equals the paired return degradation, synthesize a time-dependent neural barrier witness from sampled rollouts, and verify it via independent one-step successor bounds and episode-level conformal calibration for a decoupled high-confidence operational guarantee.**

## Method

### Overall Architecture
FoSeRL takes a fixed deployed policy $\pi$, a resettable simulator supporting shared randomness and independent one-step successor queries, an attack budget $(K, b)$, a degradation tolerance $\alpha$, a target reliability $\rho$, and confidence parameters $(\beta, \beta_0)$; it outputs a formal operational robustness verdict, a certified reliability lower bound $\rho_{\mathrm{cert}}$, and a state–time barrier witness $B_{\phi}^*$ with condition-specific diagnostics. The pipeline proceeds in three stages: first, synchronous coupling and return-gap state augmentation recast trajectory-level degradation as a terminal safety specification; second, neural barrier synthesis jointly trains a bounded time-dependent MLP and barrier constants from sampled trajectories and freezes them; third, independent verification estimates one-step drift residuals with fresh successor batches and applies episode-level conformal calibration to select the optimal slack rank and test $\bar{q}_4 \le 0$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Fixed Policy +<br/>Budget (K, b) + (α, ρ, β)"] --> B["Synchronously Coupled Augmented System<br/>Shared randomness, return gap as state"]
    B --> C["Neural Barrier Synthesis<br/>Jointly optimize witness & constants, then freeze"]
    C --> D["Independent Conformal Verification<br/>M fresh successors + episode-level calibration"]
    D -->|q̄4 ≤ 0| E["Accepted: Output ρ_cert &<br/>State-Time Barrier Witness"]
    D -->|q̄4 > 0| F["Inconclusive (not non-robustness)"]
```

### Key Designs

**1. Synchronously Coupled Augmented System: Isolating Attack Loss and Reducing Trajectory Robustness to Terminal Safety**

Measuring return degradation against an independently randomized baseline charges environmental variance to the adversary, and trajectory-level cumulative return is not directly a state-space safety property. For a precommitted, temporally sparse action attack $\upsilon = (\mathcal{T}_{\mathrm{atk}}, \Delta)$ satisfying $|\mathcal{T}_{\mathrm{atk}}| \le K$ and $\|\Delta_t\|_p \le b$, FoSeRL runs the nominal and attacked branches from the same initial state $x(0)$ with the identical sequence of fresh policy and transition randomness $w(t) \sim P_w$, perturbing only the attacked branch's actions at $t \in \mathcal{T}_{\mathrm{atk}}$ before Euclidean projection onto the convex action set $\mathcal{A}$. The paired degradation $D_{\mathrm{traj}}(\upsilon, \omega) = R_{\mathrm{nom}}(\omega) - R_{\mathrm{att}}(\upsilon, \omega)$ is pathwise identically zero when $K=0$ or $b=0$.

To convert the tail criterion $\mathbb{P}_\omega(D_{\mathrm{traj}}(\upsilon, \omega) \le \alpha) \ge \rho$ into a terminal safety problem, FoSeRL defines the augmented state $\hat{x}(t) = (x^0(t), x^a(t), z(t))$ initialized at $(x(0), x(0), 0)$, where the scalar coordinate $z(t)$ accumulates the discounted single-step reward gap:

$$z(t+1) = z(t) + \gamma^t \bigl[r(x^0(t), u^0(t)) - r(x^a(t), \bar{u}^a(t; \upsilon))\bigr]$$

At horizon $T$, $z(T) = D_{\mathrm{traj}}(\upsilon, \omega)$ holds exactly, defining the unsafe terminal set $\mathcal{X}_u^\alpha = \{\hat{x} : z > \alpha\}$ without imposing intermediate pathwise constraints (so transient mid-episode gaps can recover). On this augmented system, the authors derive four sufficient conditions for a nonnegative time-dependent barrier certificate $B(\hat{x}, t)$—initial bound $b_1$, unsafe-terminal lower bound $b_2$, expected one-step drift $\mathbb{E}_w[B(f(\hat{x}, \upsilon, w, t), t+1)] \le \kappa B(\hat{x}, t) + b_3$, and a scalar reliability inequality—and prove via supermartingale iteration and Markov's inequality that exact satisfaction certifies every admissible precommitted attack uniformly (Theorem 1). Retaining the geometric sum $\mathcal{G}_T(\kappa) = \sum_{j=0}^{T-1} \kappa^j$ with $\kappa \in (0, 1]$ avoids the linear $b_3 T$ accumulation of earlier barrier formulations that breaks down at long horizons like $T=1000$.

**2. Neural Barrier Synthesis: Data-Driven Witness Construction with Strict Freezing**

Because realistic continuous-control simulators lack analytical dynamics models for symbolic global verification, FoSeRL parameterizes the candidate barrier as a bounded scalar MLP $B_\phi(\hat{x}, t) = B_{\max}\operatorname{sigmoid}(h_\phi(\hat{x}, t))$ with SiLU activations, guaranteeing outputs strictly in $(0, B_{\max})$, and introduces an optimization-only headroom target $\rho_{\mathrm{syn}} = \rho + \eta_{\mathrm{syn}}$.

Synthesis draws $N_s$ coupled trajectories from a design attack–episode law $\mathbb{Q}^{\mathrm{syn}}_{K, b_{\mathrm{cnd}}}$, recording initial states, intermediate state–attack–time tuples, and unsafe terminal states. For each intermediate tuple, $M_s$ fresh conditionally i.i.d. random inputs estimate the expected next-step barrier value $\bar{E}_{it}$ plus a heuristic margin $\epsilon$. Minimizing the normalized weighted ReLU violation loss $\mathcal{L}/b_2$ jointly optimizes $\phi$ and $(b_1, b_2, b_3, \kappa)$. Once trained, the candidate network and all constants are frozen prior to independent verification; synthesis carries no formal validity claim, cleanly decoupling flexible neural representation learning from statistical assurance.

**3. Independent Conformal Verification: Finite-Sample End-to-End Certification Without a Time Union Bound**

Verification must account for both finite-sample estimation of the expected one-step drift residual $q_3$ and temporal dependence across steps within an episode. After freezing the candidate, FoSeRL draws $N$ fresh i.i.d. calibration episodes from the operational law $\mathbb{Q}_{K,b}$ and evaluates $M$ fresh conditionally i.i.d. successors at each visited tuple $(\hat{x}, \upsilon, t)$, adding a Hoeffding correction $\epsilon_M$ (requiring $M \ge \lceil \frac{B_{\max}^2}{2\epsilon_M^2}\ln\frac{1}{\beta_0}\rceil$) so that the empirical drift residual $\bar{q}_3$ upper-bounds the exact residual $q_3$ with probability at least $1-\beta_0$ (Lemma 1).

To handle within-episode dependence without step-independence assumptions, FoSeRL scores entire episodes rather than individual transitions while enforcing terminal separation as a hard condition: any episode with $\bar{q}_{2,i} > 0$ receives score $+\infty$, and otherwise $S_i = \max\{\bar{q}_{1,i}, \max_{t \in \mathbb{T}'}\bar{q}_3(\hat{x}_i(t), \upsilon_i, t)\}$. A simultaneous binomial-tail conformal bound (Lemma 2) yields out-of-sample exceedance bounds $\bar{v}_k$ across all ranks $k \in [N]$ jointly at confidence $1-\beta$, permitting data-dependent selection of the finite rank $k^*$ that maximizes the end-to-end reliability lower bound without an extra confidence penalty:

$$\rho_{\mathrm{cert}}(k) = 1 - \underbrace{\frac{b_1^*(\kappa^*)^T + b_3^* \mathcal{G}_T(\kappa^*)}{b_2^*}}_{\mathrm{Base}} - \underbrace{r_k \frac{(\kappa^*)^T + \mathcal{G}_T(\kappa^*)}{b_2^*}}_{\mathrm{Margin}_k} - \underbrace{\frac{\bar{v}_k}{1 - \beta_0}}_{\mathrm{Bridge}_k}$$

where $r_k = \max\{0, S_{(k)}\}$ relaxes the initial and drift constants to $\tilde{b}_1^* = b_1^* + r^*$ and $\tilde{b}_3^* = b_3^* + r^*$. Crucially, the proof transfers empirical violations to exact barrier violations via a first-exact-violation argument: conditioning on any episode that violates an exact adjusted condition, invoking Lemma 1 once at the first violating time $\tau$ guarantees detection with probability at least $1-\beta_0$, yielding the $\bar{v}_{k^*} / (1 - \beta_0)$ transfer factor **without any union bound over horizon $T$**. Acceptance occurs iff $\rho_{\mathrm{cert}}(k^*) \ge \rho$ (equivalently $\bar{q}_4 \le 0$, Theorem 2).

### Loss & Training
Synthesis minimizes the normalized objective $\mathcal{L}/b_2$ subject to $b_2 < B_{\max}$, where the four ReLU terms penalize violations of the scalar reliability inequality, initial-set bound, unsafe-terminal separation, and margin-tightened empirical drift:

$$\mathcal{L} = c_\rho \operatorname{ReLU}\!\left(b_1 \kappa^T + b_3 \mathcal{G}_T(\kappa) - b_2(1 - \rho_{\mathrm{syn}})\right) + c_I \sum_{i=1}^{N_s} \operatorname{ReLU}\!\left(B_\phi(\hat{x}_i(0), 0) - b_1\right) + c_U \sum_{i \in \mathcal{I}_u} \operatorname{ReLU}\!\left(b_2 - B_\phi(\hat{x}_i(T), T)\right) + c_f \sum_{i=1}^{N_s} \sum_{t=0}^{T-1} \operatorname{ReLU}\!\left(\bar{E}_{it} + \epsilon - \kappa B_\phi(\hat{x}_i(t), t) - b_3\right)$$

All formal runs across the six environments target $\rho = 0.90$ with $\beta = \beta_0 = 0.001$ (99.9% per-specification confidence). Synthesis uses $N_s \in [1000, 2000]$ episodes and $M_s \in [8, 40]$ successors; independent verification uses $N \in [1395, 3000]$ calibration episodes and $M \in [20000, 50000]$ fresh successor samples per step (Table 2 in the paper).

## Key Experimental Results

### Main Results
FoSeRL is evaluated across six stochastic continuous-control environments (Inverted Pendulum, ACC, Unicycle, Hopper-v5, HalfCheetah-v5, and Ant-v5) and three RL policy families (TD3, SAC, and PPO). The table below summarizes the formal comparison from Tables 6 and 3 against Gaussian Policy Smoothing (PS)—the only external formal baseline adaptable to the same action channel, paired terminal event, and $(\rho=0.90, \beta=0.001)$ targets (note the scope trade-off: FoSeRL certifies under the declared operational attack law, whereas PS certifies worst-case over the $\ell_2$ ball $\|\delta\|_2 \le b\sqrt{n_a K}$):

| Environment (Policy) | Attack Steps $K$ (Density) | Tolerance $\alpha_{\%}$ | Horizon $T$ | FoSeRL $b_{\mathrm{cert}}$ ($\rho_{\mathrm{cert}}$) | PS $b_{\mathrm{cert}}$ ($\rho_{\mathrm{cert}}$) | Certified Budget Ratio (Nonzero PS Rows) |
|---|---|---|---|---|---|---|
| Inverted Pendulum (SAC) | 27 (13.5%) | 2.5% | 200 | **1.50** (0.9174) | 0.0101 (0.9000) | 148.5× – 301.2× |
| Hopper-v5 (TD3) | 50 (5.0%) | 2.5% | 1000 | **1.64** (0.9724) | 0.0020 (0.9000) | 512.5× – 1100× |
| HalfCheetah-v5 (SAC) | 50 (10.0%) | 10.0% | 500 | **0.35** (0.9132) | 0.0017 (0.9000) | 140× – 1575× |
| Ant-v5 (TD3/SAC/PPO) | Multi-grid (5%–30%) | 5%–20% | 1000 | **Nonzero frontier** (e.g., SAC 0.70→0.23 at $\alpha_{\%}=20\%$) | 0 (all failed) | PS certifies zero |

In addition, against the internal reference of Direct terminal-event certification (one-sided Clopper–Pearson binomial bound under the same specification, Table 1), FoSeRL retains roughly **71%–99%** of the direct certified budget while additionally returning the state–time barrier witness and residual diagnostics.

### Ablation Study
Rather than component-removal ablations, the paper characterizes sensitivity across temporal attack density $K/T$, degradation tolerance $\alpha_{\%}$, and the retention gap between pre-verification empirical references $b_{\mathrm{emp}}$ and certified budgets $b_{\mathrm{cert}}$ (Table 3, Figs. 4–5). Representative configurations from Table 3 are listed below:

| Environment & Policy | Steps $K$ ($K/T$) | Tolerance $\alpha_{\%}$ | Empirical $b_{\mathrm{emp}}$ | FoSeRL $b_{\mathrm{cert}}$ | PS $b_{\mathrm{cert}}$ | Note |
|---|---|---|---|---|---|---|
| Inverted Pendulum (SAC) | 7 (3.5%) | 5% | 4.00 | 4.00 | 0.0198 | Zero retention loss at low attack density |
| Inverted Pendulum (SAC) | 27 (13.5%) | 1% | 1.02 | 0.65 | 0.0000 | PS collapses under tight tolerance; FoSeRL holds |
| Hopper-v5 (SAC) | 50 (5%) | 5% | 1.84 | 1.64 | 0.0032 | High retention maintained at horizon $T=1000$ |
| Hopper-v5 (SAC) | 300 (30%) | 5% | 1.05 | 1.02 | 0.0013 | Denser attacks contract the certified magnitude |
| HalfCheetah-v5 (SAC) | 25 (5%) | 20% | 0.82 | 0.72 | 0.0032 | Larger tolerance expands certified magnitude |
| HalfCheetah-v5 (SAC) | 150 (30%) | 5% | 0.17 | 0.13 | 0.0000 | Nonzero certificate where PS fails under high density |

### Key Findings
- **Pronounced cardinality–magnitude trade-off**: Relaxing $\alpha_{\%}$ widens certified budgets while denser attacks contract them (e.g., Unicycle–TD3 at $\alpha_{\%}=5\%$ drops from ~1.0 at $K/T=5\%$ to ~0.30 at $K/T=30\%$; Ant–SAC at $\alpha_{\%}=20\%$ drops from ~0.70 to ~0.23), confirming that resilience to isolated perturbations does not extrapolate to frequent attacks.
- **Setting-dependent verification conservatism and policy differences**: The certified-to-empirical retention ratio $b_{\mathrm{cert}}/b_{\mathrm{emp}}$ stays stable across low-to-high density bins before dipping at very high density, and policies with comparable nominal performance (TD3 vs. SAC vs. PPO) display markedly different certified robustness frontiers.
- **Policy smoothing degrades sharply in high-dimensional long-horizon tasks**: PS's trajectory radius scales as $b\sqrt{n_a K}$ and requires noise on the attacked channel (excluding ACC) plus sufficient nominal return concentration in an $\alpha$-window (excluding Unicycle), causing near-zero or zero budgets on MuJoCo locomotion where FoSeRL certifies non-trivial frontiers across all six tasks.
- **Actionable reliability decomposition**: Splitting $\rho_{\mathrm{cert}}$ into $\mathrm{Base}$, $\mathrm{Margin}_k$, and $\mathrm{Bridge}_k$ cleanly separates witness representational quality, successor estimation/drift slack (controlled via $M$ and $\kappa$), and calibration sample resolution (controlled via $N$).

## Highlights & Insights
- **Synchronous coupling turns return degradation into a verifiable terminal state**: Sharing the initial state and complete randomness sequence anchors zero-attack degradation at exactly zero, removing episode variance while preserving closed-loop stochasticity after divergence—a clean formulation transferable to general sequential decision auditing.
- **First-exact-violation detection eliminates the horizon union bound**: Conditioning on a violating episode and applying Hoeffding's inequality only once at the first exact drift violation time $\tau$, paired with geometric drift accumulation $\mathcal{G}_T(\kappa)$, prevents sample complexity from exploding at $T=1000$.
- **Strict synthesis–verification decoupling**: Any neural architecture, heuristic margin, or even surrogate-assisted rollout generator can be used to synthesize the barrier witness, as long as it is frozen before independent verification on the true simulator—a broadly reusable "black-box witness synthesis + white-box statistical certification" paradigm for safe RL.

## Limitations & Future Work
- **Distributional rather than worst-case coverage for finite-sample certificates**: While Theorem 1 covers all admissible precommitted attacks uniformly, the practical data-driven certificate (Theorem 2) holds under a declared operational attack law $\mathbb{Q}_{K,b}$ and assumes oblivious (precommitted) adversaries rather than state-adaptive attackers.
- **High simulator query cost and strong resettable-simulator requirements**: Verification requires $N$ paired episodes and up to $NTM$ conditional one-step successor queries (e.g., $N=2000, T=1000, M=30000$) with exact state restoration and shared randomness, limiting direct deployment on physical hardware or non-resettable black-box simulators.
- **Per-specification confidence and common-witness conservatism**: Each $(K, b, \alpha)$ point carries an independent confidence guarantee (frontier curves do not certify interpolation or family-wise validity without budget splitting as in Appendix B.7), and using a single attack-independent barrier introduces structural conservatism (Appendix B.4). Promising directions include surrogate-assisted synthesis, certificate-aware policy improvement guided by residual diagnostics, and extensions to state-adaptive adversaries and pathwise safety constraints.

## Related Work & Insights
- **vs Policy Smoothing (Kumar et al., 2022) / ReCePS (Mu et al., 2024)**: Smoothing methods inject Gaussian noise and certify a smoothed surrogate over an $\ell_2$ ball (worst-case or expected return), which shrinks rapidly as $b\sqrt{n_a K}$ in multi-actuator long-horizon tasks; FoSeRL leaves the deployed policy untouched and certifies 140×–1575× larger budgets under explicit $(K, b)$ constraints, trading worst-case coverage for an operational guarantee under the declared attack law.
- **vs Direct Terminal-Event Certification (Clopper–Pearson)**: Direct testing bounds the same paired terminal event with lower compute and often tighter scalar budgets by bypassing barrier conditions; FoSeRL retains 71%–99% of that budget while additionally providing a state–time dynamical witness and condition-level diagnostics for targeted refinement.
- **vs Taheri & Zamani (2026) (Data-Poisoning Certificates)**: The parent framework models supervised training as a stochastic dynamical system with time-dependent barriers to certify terminal parameter accuracy without a closed-loop decision axis; FoSeRL extends this machinery to fixed-policy action attacks via synchronous coupling, geometric drift sums $\mathcal{G}_T(\kappa)$, and union-bound-free episode-level conformal calibration.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First formal sequential robustness certificate for unchanged deployed RL policies under joint cardinality–magnitude action budgets, with elegant synchronous coupling and union-bound-free calibration.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers six continuous-control benchmarks (including high-dimensional MuJoCo) and three RL policy families with full parameter transparency; external baseline comparisons are inherently limited by baseline applicability, and runtime/surrogate ablations are left for future work.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous definitions, proofs, and boundary analyses, with transparent distinction between operational vs. worst-case guarantees and per-point vs. collection-level confidence.
- Value: ⭐⭐⭐⭐☆ Establishes a general post-hoc auditing paradigm for safety-critical RL controllers, though lowering simulator query overhead and supporting state-adaptive adversaries remain important next steps.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] SAC Flow: Sample-Efficient Reinforcement Learning of Flow-Based Policies via Velocity-Reparameterized Sequential Modeling](../../ICLR2026/reinforcement_learning/sac_flow_sample-efficient_reinforcement_learning_of_flow-based_policies_via_velo.md)
- [\[ICLR 2027\] Hidden States as Value Gradients: The Pontryagin Structure of Recurrent Policies](hidden_states_as_value_gradients_the_pontryagin_structure_of_recurrent_policies.md)
- [\[ICLR 2026\] GAR: Generative Adversarial Reinforcement Learning for Formal Theorem Proving](../../ICLR2026/reinforcement_learning/gar_generative_adversarial_reinforcement_learning_for_formal_theorem_proving.md)
- [\[AAAI 2026\] Formal Verification of Diffusion Auctions](../../AAAI2026/reinforcement_learning/formal_verification_of_diffusion_auctions.md)
- [\[ICLR 2027\] Tropical Reinforcement Learning](tropical_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
