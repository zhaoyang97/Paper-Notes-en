---
title: >-
  [Paper Note] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling
description: >-
  [ICLR 2027][Physics & Scientific Computing][Langevin Flow Maps] Trajectory-free pathwise stochastic flow maps for Langevin dynamics achieving 10x faster large-timestep molecular dynamics and transferable transition path sampling.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Langevin Flow Maps
  - Molecular Dynamics
  - Transition Path Sampling
date: 2026-12-19
content_hash: f8bf3b127affd971
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/) for clean math rendering, diagrams, and cross-venue search.

# Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling

**Conference**: ICLR 2027  
**arXiv**: [2610.05998](https://arxiv.org/abs/2610.05998)  
**OpenReview**: [https://openreview.net/forum?id=x3Cf7xNaiQ](https://openreview.net/forum?id=x3Cf7xNaiQ)  
**Code**: [https://github.com/sammccallum/lfm](https://github.com/sammccallum/lfm)  
**Area**: Physics & Scientific Computing  
**Keywords**: Langevin Flow Maps, Molecular Dynamics, Transition Path Sampling, Stochastic Differential Equations, Machine-Learned Force Fields  
**Web**: [https://en.papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/](https://en.papernotes.org/ICLR2027/physics/langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling/)  

## TL;DR
This paper introduces Langevin Flow Maps (LFMs), a trajectory-free framework that extends machine-learned force fields to directly learn the pathwise stochastic solution map of Langevin dynamics, enabling ~10 fs large-timestep molecular dynamics an order of magnitude faster than standard MLFFs while accurately recovering equilibrium distributions and transferable transition pathways.

## Background & Motivation
Molecular dynamics (MD) computes equilibrium and kinetic properties of molecular systems by numerically integrating equations of motion. While machine-learned force fields (MLFFs) have dramatically reduced the cost of quantum-mechanical (QM) force evaluation, computing instantaneous forces is only half of the simulation bottleneck. To resolve fast atomic vibrations, classical stochastic integrators such as BAOAB still require tiny ~1 fs timesteps, whereas conformational transitions and equilibration unfold over nanoseconds or longer, leaving overall throughput constrained by sequential integration steps.

Existing attempts to enable large-timestep MD face a clear trade-off. Transfer operator (TO) methods such as Timewarp, ITO, and FlashMD train generative models to approximate conditional transition densities $p_{\Delta t}(x_{t+\Delta t} \mid x_t)$; they capture both equilibrium and transition dynamics, but require expensive classical MD trajectories for training and are locked to the saved temporal resolution of the dataset. Conversely, trajectory-free flow map approaches such as Hamiltonian Flow Maps (HFMs) learn the deterministic integral of Hamilton's equations from static configurations and forces alone, then alternate this learned update with a Langevin thermostat step at inference. Because the Hamiltonian and stochastic thermostat generators do not commute, this operator splitting incurs an $O(\Delta t^3)$ local weak error, biasing transition dynamics at large timesteps even if the Hamiltonian flow is learned perfectly.

This paper approaches Langevin dynamics directly as a coupled additive-noise stochastic differential equation (SDE): conditioned on a realization of the Brownian path $W_{[s,t]}$ over $[s, t]$, the pathwise solution map becomes a deterministic function of the initial state and that random path. **Core idea: represent Brownian paths with shifted Legendre polynomial expansions and exact sub-interval Chen composition, then train a neural solution map end-to-end without MD trajectories using instantaneous force/velocity matching and a semigroup EMA self-distillation objective.**

## Method

### Overall Architecture
Langevin Flow Maps (LFMs) extend a standard force network that predicts instantaneous forces $f(x)$ into a pathwise stochastic integrator that predicts time-averaged velocities and forces over an arbitrary interval $[s, t]$. During training, the model consumes only time-uncorrelated configurations and forces $(x, f(x))$, draws thermal velocities $v$ from the Maxwell-Boltzmann distribution, and samples timesteps $h = t - s$ together with Brownian polynomial coefficients to jointly minimize instantaneous matching and semigroup self-distillation losses. At inference, the model samples polynomial coefficients directly and rolls out $(x_t, v_t)$ autoregressively at 4–10 fs timesteps, paired with an analytic kinetic temperature corrector for long-horizon transferable peptide simulations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Trajectory-Free Data (x, f(x))<br/>+ Sampled Thermal v and Timestep h"] --> B["Brownian Polynomial Expansion & Chen Composition<br/>Sample I(n) and Combine Sub-Interval Paths"]
    B --> C["Brownian-Conditioned Translation-Invariant Transformer<br/>AdaLN Conditioning on h, v, Mass, and I(n)"]
    C --> D["Pathwise Solution Map Parameterization<br/>Predict Time-Averaged v_s,t and f_s,t"]
    D -->|Training| E["Trajectory-Free Consistency & EMA Self-Distillation<br/>h=0 Matching + Two-Step EMA Teacher"]
    D -->|Inference| F["Temperature Corrector & Large-Timestep Rollout<br/>MD Trajectories and Transition Paths"]
```

### Key Designs

**1. Brownian Polynomial Expansion & Chen Composition: encoding continuous stochastic paths without fine discretization**

Over a large interval $[s, t]$, the Langevin trajectory depends not only on the total Brownian increment $W_t - W_s$ but also on how the path curves inside the interval. Simulating a fine Brownian path first would reintroduce the small-timestep bottleneck. LFM adopts an optimal degree-$N$ shifted Legendre polynomial expansion (with $N = 4$) that compresses $W_{[s,t]}$ into $N$ independent Gaussian coefficients $I^{(n)}_{s,t} \sim \mathcal{N}\!\left(0, \frac{t-s}{2n+1}\right)$, where the zeroth coefficient is the total increment $W_t - W_s$ and higher-order terms capture deviations from a straight line.

Crucially, these coefficients obey exact Chen composition rules $I^{(n)}_{s,t} = I^{(n)}_{s,u} \oplus I^{(n)}_{u,t}$ across sub-intervals $[s, u]$ and $[u, t]$—for instance, $I^{(0)}_{s,t} = I^{(0)}_{s,u} + I^{(0)}_{u,t}$ and $I^{(1)}_{s,t} = \frac{1}{2}(I^{(1)}_{s,u} + I^{(1)}_{u,t}) + \frac{1}{2}(I^{(0)}_{u,t} - I^{(0)}_{s,u})$. During training, LFM simply samples independent Gaussian coefficients on the two half-intervals and analytically combines them into the full-interval coefficients, providing exact pathwise alignment for semigroup consistency without ever constructing a fine-grained Wiener trajectory.

**2. Brownian-Conditioned Translation-Invariant Transformer & Temperature Corrector: transferable modeling with long-horizon thermal stability**

To generalize across molecules of varying sizes and compositions using only atomic numbers and masses, LFM builds on a pairwise-distance translation-invariant Transformer. Atom tokens are initialized from atomic numbers, while cosine-basis interatomic distances and unit displacement vectors modulate attention logits and value projections. The timestep $h$ (via learnable Gaussian Fourier features), initial velocity $v_i$, mass $m_i$, and per-atom Brownian coefficients $I^{(n)}_{s,t,i} \in \mathbb{R}^3$ are embedded and fused into a conditioning vector that modulates every Transformer block and both output heads via Adaptive Layer Normalization (AdaLN) scale, shift, and gating parameters.

Over long rollouts ($10^7$ steps) on unseen peptides, small residual regression errors can accumulate into kinetic temperature drift. The authors introduce an analytic inference-time temperature corrector: for atoms of mass $m$, predicted velocities are adjusted as $\hat{v}_i = v_i + \alpha n_i$ using the explicit noise update $n_i = \sigma I^{(0)}_{s,t,i}$, solving a scalar quadratic equation so that $\mathbb{E}[\|\hat{v}_i\|^2] = 3k_BT/m$. Because this simply rescales the stochastic thermostat noise to $(1+\alpha)\sigma I^{(0)}_{s,t,i}$, it preserves the Langevin update structure and falls back to velocity rescaling only if no permissible real root exists.

**3. Pathwise Solution Map Parameterization: recasting SDE integration as mean-velocity and mean-force regression**

Rather than splitting deterministic and stochastic steps like HFM, LFM parameterizes the integral form of the full Langevin SDE directly with an explicit $(t - s)$ pre-factor and the zeroth Brownian increment:

$$
x_t = x_s + (t-s)\,v^{\theta}_{s,t}(z_s, I^N_{s,t}), \qquad
v_t = v_s - (t-s)\!\left[\gamma\, v^{\theta}_{s,t}(z_s, I^N_{s,t}) - \frac{1}{m} f^{\theta}_{s,t}(z_s, I^N_{s,t})\right] + \sigma\, I^{(0)}_{s,t}
$$

The $(t-s)$ pre-factor forces the two neural heads $v^{\theta}_{s,t}$ and $f^{\theta}_{s,t}$ to represent the time-averaged velocity $\frac{1}{t-s}\int_s^t v_u\,\mathrm{d}u$ and time-averaged force $\frac{1}{t-s}\int_s^t f(x_u)\,\mathrm{d}u$. As $s \to t$ (where $I^N_{t,t} = 0$), these averages reduce cleanly to the instantaneous velocity $v_t$ and force $f(x_t)$, allowing one network to act simultaneously as a zero-timestep MLFF and an arbitrary-timestep stochastic integrator.

**4. Trajectory-Free Consistency & EMA Self-Distillation: uniquely identifying the stochastic flow map from static force data**

Proposition 3.1 proves that a candidate map $\Psi_{s,t}$ is the unique pathwise solution map of Langevin dynamics if and only if it matches the exact instantaneous velocity and force at $s = t$ and satisfies the semigroup property $\Psi_{s,t}(z_s, W_{[s,t]}) = \Psi_{u,t}(\Psi_{s,u}(z_s, W_{[s,u]}), W_{[u,t]})$ for $u = (s+t)/2$. Because Langevin dynamics is time-homogeneous, neither condition requires time-ordered trajectories—static $(x, f(x))$ pairs plus i.i.d. Maxwell-Boltzmann velocities suffice.

To stabilize optimization of the semigroup condition, LFM adopts an EMA self-distillation scheme: a teacher network with exponential moving average weights $\hat{\theta}$ evaluates the two-step composition under `stopgrad`, while the student predicts the single large step using the Chen-composed Brownian coefficients and minimizes the timestep-normalized squared error. This bootstraps accurate infinitesimal physics up to 10 fs steps without numerical ODE/SDE solvers in the training loop.

### Loss & Training
The total training objective sums the instantaneous matching loss and the timestep-normalized semigroup self-distillation loss:

$$
\mathcal{L}(\theta) = \mathbb{E}\!\left[\|v^{\theta}_{0}(z, 0) - v\|^2 + \|f^{\theta}_{0}(z, 0) - f(x)\|^2\right] + \mathbb{E}\!\left[\frac{1}{h}\,\big\|\Psi^{\theta}_{h}(z, I^N_{s,t}) - \operatorname{stopgrad}\!\big[\Psi^{\hat{\theta}}_{h/2}(\Psi^{\hat{\theta}}_{h/2}(z, I^N_{s,u}), I^N_{u,t})\big]\big\|^2\right]
$$

Each mini-batch of size 512 allocates $\eta = 0.25$ to the matching loss and $0.75$ to the semigroup loss, with timesteps drawn from $\log\mathcal{U}(0.01\text{ fs}, 10\text{ fs})$ and configurations augmented by centering and random 3D rotations. The 9M-parameter model uses 6 Transformer blocks (8 heads, hidden dim 256, FFN width 1024, $N = 4$ Brownian coefficients), trained with Adam ($\beta_1 = 0.9, \beta_2 = 0.95$), 2,000-step linear warmup to $10^{-3}$ followed by cosine decay to $10^{-7}$, EMA decay 0.99, and gradient norm clipping at 10. Single-molecule MD17 models train for 100k steps (500 K, $\gamma = 10\text{ ps}^{-1}$), alanine dipeptide for 200k steps (300 K), and the transferable LFM trains on Many Peptides Forces (434M configurations across 21,700 peptides of length 2–8) at 100, 200, and 480 atoms-per-parameter budgets.

## Key Experimental Results

### Main Results

**1. Single-Molecule MD17 Force Error and Alanine Dipeptide Throughput**

On four MD17 organic molecules, LFM's $h = 0$ force MAE is slightly higher than a pure MLFF, yet over 300 ps MD simulations it achieves lower interatomic distance distribution $h(r)$ MAE than both HFM and the 0.5 fs reference MLFF across all molecules and timesteps (Figure 3), with 10 fs ethanol pathwise integration RMSE matching 1 fs BAOAB. On alanine dipeptide, 10 fs LFM reproduces the MFPTs, committor probabilities, and pathway fluxes of 1 fs MLFF and classical Amber99SB MD while achieving **1726 ps/min** on a single RTX A6000—**10.0x** faster than MLFF (173 ps/min) and slightly faster than classical MD (1523 ps/min).

| Molecule / Task | Metric | MLFF | HFM | LFM (Ours) |
|-----------------|--------|------|-----|------------|
| Aspirin (MD17) | Force MAE (meV/Å) ↓ | **3.8** | 7.0 | 5.9 |
| Ethanol (MD17) | Force MAE (meV/Å) ↓ | **1.5** | 2.8 | 2.9 |
| Naphthalene (MD17) | Force MAE (meV/Å) ↓ | **1.5** | 3.0 | 2.8 |
| Salicylic acid (MD17) | Force MAE (meV/Å) ↓ | **2.2** | 4.7 | 4.3 |
| Alanine dipeptide | Throughput (ps/min) ↑ | 173 | — | **1726** (Ref. MD 1523) |

**2. Transferable LFM Equilibrium and Transition Dynamics on Unseen Peptides (Many Peptides)**

Evaluated over $10^7$ function evaluations on nine held-out peptides of lengths 2, 4, and 8 (mean of three peptides per length), reporting energy 2-Wasserstein distance (E-W2), backbone torsion 2-Wasserstein distance (T-W2), TICA metastable state occupancy total variation ($\pi$-TV), and MSM transition probability total variation ($P$-TV):

| Forces | Integrator | Timestep | 2AA E-W2 ↓ | 2AA T-W2 ↓ | 2AA $\pi$-TV ↓ | 2AA $P$-TV ↓ | 4AA E-W2 ↓ | 4AA T-W2 ↓ | 4AA $\pi$-TV ↓ | 4AA $P$-TV ↓ | 8AA E-W2 ↓ | 8AA T-W2 ↓ | 8AA $\pi$-TV ↓ | 8AA $P$-TV ↓ |
|--------|------------|----------|-----------|-----------|--------------|------------|-----------|-----------|--------------|------------|-----------|-----------|--------------|------------|
| LFM | LFM | 8 fs | 3.64 | 0.81 | 0.13 | 0.10 | 11.75 | 2.31 | 0.26 | 0.19 | 25.91 | 4.17 | **0.03** | **0.45** |
| LFM | LFM | 4 fs | 2.73 | 0.61 | **0.07** | **0.04** | 8.76 | 2.10 | **0.08** | **0.18** | 20.90 | 4.08 | **0.03** | 0.49 |
| LFM | LFM | 2 fs | 1.81 | 0.62 | 0.28 | 0.06 | 7.45 | 1.95 | 0.14 | 0.32 | 18.57 | 4.27 | 0.19 | 0.48 |
| LFM | LFM | 1 fs | 1.20 | 0.73 | 0.21 | 0.07 | 5.08 | 1.70 | 0.15 | 0.43 | 11.45 | 4.26 | 0.05 | 0.47 |
| LFM | BAOAB | 1 fs | 0.49 | 0.44 | 0.21 | 0.13 | 1.22 | 1.42 | 0.34 | 0.31 | 6.10 | **3.18** | 0.07 | 0.49 |
| Amber14 | BAOAB | 1 fs | **0.30** | **0.35** | 0.15 | 0.12 | **1.04** | **1.13** | 0.18 | 0.27 | **4.04** | 3.41 | 0.07 | 0.47 |

### Ablation Study

| Ablation Axis | Config | Key Result | Note |
|---------------|--------|------------|------|
| Brownian polynomial degree (Ethanol, 5/10 fs) | $W^{(1)}$ (increment only) | Highest integration RMSE and $h(r)$ MAE | Lacks intra-step path shape; error grows sharply at large timesteps |
| Brownian polynomial degree (Ethanol, 5/10 fs) | $W^{(2)} \to W^{(4)}$ | Monotonic error reduction; largest drop at $W^{(1)} \to W^{(2)}$ | Adding the first curvature term removes most path-discretization error; $N=4$ performs best |
| Timestep trade-off (unseen 4AA peptides) | LFM 1 fs vs 4 fs vs 8 fs | E-W2: 5.08 / 8.76 / 11.75; $\pi$-TV: 0.15 / 0.08 / 0.26; $P$-TV: 0.43 / 0.18 / 0.19 | Small timesteps preserve equilibrium energies better, while 4–8 fs steps markedly improve metastable exploration and transition statistics under fixed NFE |
| Training compute scaling (92 unseen peptides) | 100 / 200 / 480 A/N | Integration RMSE across 1–10 fs steadily improves and stays well below BAOAB | Transferable integration accuracy scales cleanly with atoms-per-parameter budget |

### Key Findings
- **Empirical confirmation that forces alone are not enough**: Although LFM incurs slightly higher static force MAE than pure MLFF on MD17, its dynamic interatomic distance distribution $h(r)$ MAE beats 0.5 fs BAOAB-integrated MLFF across all molecules, showing that semigroup trajectory consistency matters more for stable MD than minimizing instantaneous force error alone.
- **10x faster Boltzmann convergence and novel metastable state discovery**: On ethanol, naphthalene, and salicylic acid, 9 fs LFM converges in torsion 2-Wasserstein distance in ~100 network evaluations versus ~1,000 for 0.5 fs MLFF. On the unseen octapeptide ANKSMIEA, large-timestep LFM discovers a metastable mode absent from the long reference MD trajectory; three independent Amber14 validation runs confirm its stability for 11.5, 6.8, and 15.8 ns.
- **Complementary large-step exploration and small-step relaxation**: Table 3 reveals a clean split—large-timestep LFM outperforms Amber14 on metastable occupancy and transition probabilities ($\pi$-TV, $P$-TV) at matched function evaluations, while smaller steps or $h = 0$ BAOAB yield much tighter energy distributions (E-W2), motivating a two-stage explore-then-relax workflow.

## Highlights & Insights
- **Pathwise determinism unlocks trajectory-free SDE flow learning**: Treating the Langevin SDE solution as a deterministic map conditioned on a shifted-Legendre polynomial representation of $W_{[s,t]}$ with exact Chen composition cleanly sidesteps the need for fine-grained reference trajectories.
- **One model unifies zero-step force field and large-step stochastic integrator**: The $(t-s)$ pre-factor and $h=0$ matching loss ensure the same weights serve as a standard MLFF at $h=0$ and a stochastic integrator at $h>0$, enabling seamless switching between fast conformational exploration and fine-step relaxation.
- **Broad transferability to additive-noise SDEs**: The polynomial expansion + Chen composition + EMA semigroup self-distillation recipe applies to any additive-noise SDE whose drift can be queried directly, making it transferable to accelerated diffusion sampling, stochastic control simulation, and stochastic continuum physics.

## Limitations & Future Work
- **No hard physical symmetry or energy-conservation constraints**: The unconstrained Euler-Maruyama-like update does not enforce equipartition or time reversibility, and the direct force head is non-conservative even at $h=0$; the authors note a hybrid conservative head $f^\theta_{s,t} = -\nabla U^\theta(x_s) + (t-s)\bar{f}^\theta_{s,t}$ as a promising direction.
- **Equilibrium energy bias at large timesteps on unseen systems**: On unseen 8AA peptides, 8 fs LFM exhibits an E-W2 of 25.91 compared to 4.04 for Amber14, indicating that high-frequency conformational and energy distributions still drift under large-step transferable rollouts and currently rely on temperature correction or small-step relaxation.
- **Quadratic $O(N^2)$ backbone scaling**: Because the translation-invariant Transformer computes all-pairs interatomic distances, scaling directly to large proteins or explicit-solvent systems with tens of thousands of atoms will require local cutoff message passing paired with long-range decomposition.

## Related Work & Insights
- **vs Hamiltonian Flow Maps (HFM, Ripken et al., 2026)**: HFM is also trajectory-free but learns only deterministic Hamiltonian dynamics and splits the Langevin O-step at inference, leaving an $O(\Delta t^3)$ non-commutativity bias in transition dynamics; LFM learns the coupled stochastic flow directly and achieves lower structural error across all MD17 molecules and timesteps.
- **vs Transfer Operators (Timewarp / ITO / FlashMD)**: Transfer operators can jump across much larger nanosecond-scale strides via generative conditional modeling, but require costly MD trajectories and are restricted to fixed lag times; LFM needs no trajectories and supports continuous timesteps up to ~10 fs, making the two paradigms complementary.
- **vs Boltzmann Generators**: Boltzmann generators sample i.i.d. equilibrium conformations with importance reweighting but do not produce physical time evolution; LFM preserves real-time kinetics and pathwise observables (MFPTs, committors, transition barriers) needed for mechanistic transition path analysis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly combines Brownian polynomial expansions, Chen composition, and semigroup EMA self-distillation to realize the first trajectory-free pathwise flow map for Langevin dynamics.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers MD17 single molecules, alanine dipeptide kinetics, and large-scale unseen peptide transfer, though larger explicit-solvent systems and direct comparisons against transfer operators remain open.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical formulation with complete proofs, architecture details, temperature corrector derivation, and public code/dataset artifacts.
- Value: ⭐⭐⭐⭐⭐ Opens a trajectory-free path toward foundation molecular dynamics integrators with an order-of-magnitude speedup over standard MLFF rollouts.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] Speculative Sampling for Faster Molecular Dynamics](../../ICML2026/physics/speculative_sampling_for_faster_molecular_dynamics.md)
- [\[ICLR 2027\] Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems](backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem.md)
- [\[ICLR 2027\] VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective](vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object.md)
- [\[ICLR 2027\] LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs](lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips.md)
- [\[ICLR 2027\] Identifiability Guarantees for Drivers and Dynamics of Delayed Physical Systems](identifiability_guarantees_for_drivers_and_dynamics_of_delayed_physical_systems.md)

</div>

<!-- RELATED:END -->
