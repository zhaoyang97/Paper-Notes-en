---
title: >-
  [Paper Note] Grand Canonical Generators
description: >-
  [ICLR 2027][Physics & Scientific Computing][Grand Canonical Ensemble] Extends Boltzmann generators to off-lattice open systems via a factorized chemical-potential-tilted particle-number model and periodic conditional flow matching, enabling tractable joint likelihoods, chemical-potential extrapolation, and 25-92x fewer energy evaluations than GCMC under SNIS.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Grand Canonical Ensemble
  - Boltzmann Generators
  - Flow Matching
  - Importance Sampling
date: 2026-12-19
content_hash: 8ab649eb51a4ba01
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/grand_canonical_generators/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/grand_canonical_generators/) for clean math rendering, diagrams, and cross-venue search.

# Grand Canonical Generators

**Conference**: ICLR 2027  
**arXiv**: [2610.00683](https://arxiv.org/abs/2610.00683)  
**OpenReview**: [https://openreview.net/forum?id=1rjUGTgKvy](https://openreview.net/forum?id=1rjUGTgKvy)  
**Area**: Physics & Scientific Computing  
**Keywords**: grand canonical ensemble, Boltzmann generators, flow matching, importance sampling, molecular simulation  
**Web**: [https://en.papernotes.org/ICLR2027/physics/grand_canonical_generators/](https://en.papernotes.org/ICLR2027/physics/grand_canonical_generators/)  

## TL;DR
This paper introduces Grand Canonical Generators (GCG), the first off-lattice Boltzmann generator framework with a tractable joint likelihood for the grand canonical ensemble, factorizing the distribution into an analytically chemical-potential-tilted particle-number model and a periodic conditional flow matching generator to accurately reproduce Lennard-Jones and MFI zeolite methane adsorption observables while reducing target-energy evaluations by 25-92x over GCMC via importance sampling.

## Background & Motivation
Simulating open molecular systems that exchange particles with an external reservoir is central to gas adsorption in porous materials for carbon capture and solvation free-energy estimation in drug design. Such systems follow the grand canonical ($\mu VT$) ensemble, whose equilibrium density spans both a variable particle number $N$ and a continuous coordinate space $X \in \mathbb{R}^{3N}$ for each $N$. The standard workhorse, grand canonical Monte Carlo (GCMC), augments local moves with particle insertion and deletion trials; however, trial insertions in dense fluids or confined pores frequently clash with existing particles, causing low acceptance rates, long correlation times, and poor coverage across wide particle-number ranges.

Boltzmann generators offer an amortized alternative that draws independent near-equilibrium samples, and when paired with a tractable likelihood, importance reweighting eliminates residual model bias without retraining. Existing Boltzmann generators, however, are restricted to the fixed-$N$ canonical ($NVT$) ensemble. Moving to the grand canonical ensemble introduces two fundamental obstacles: the state space becomes a union of variable-dimensional configuration spaces, and the marginal probability of each particle number depends on the intractable canonical partition function $Z_N$ while shifting exponentially with the chemical potential $\mu$. Whereas $Z_N$ cancels out in canonical reweighting, a grand canonical sampler must implicitly or explicitly capture free-energy differences across particle numbers.

Extending Boltzmann generators to open systems therefore requires three capabilities simultaneously: variable-size generation, a particle-number distribution that respects the exact chemical-potential dependence, and a tractable joint likelihood for inference-time correction. This paper's key angle exploits the exact probabilistic structure of the $\mu VT$ ensemble: conditioned on a fixed particle number $N$, the configuration distribution reduces to the $\mu$-independent canonical Boltzmann distribution. **Core idea: factorize grand canonical generation into a particle-number model that encodes $\beta\mu N - \log(N!)$ analytically and any conditional canonical Boltzmann generator, enabling off-lattice variable-size sampling, chemical-potential transfer, and exact joint likelihoods for stratified self-normalized importance sampling (SNIS).**

## Method

### Overall Architecture
Grand Canonical Generators (GCG) aim to sample particle numbers $N$ and continuous periodic coordinates $X$ from the unnormalized grand canonical density $\gamma_\mu(N, X; c) = \exp[-\beta U_N(X; c) + \beta\mu N] / (N!\,\Lambda^{3N})$ given inverse temperature $\beta$, chemical potential $\mu$, and environment context $c$ (such as box geometry or a zeolite host). Built on a shared periodic Diffusion Transformer backbone, the framework offers two instantiations: Joint GCG evolves particle count and coordinates within a single trans-dimensional Markov process, whereas Factorized GCG first samples or stratifies $N$ using an analytically tilted particle-number model and then generates $X$ through a $\mu$-independent periodic conditional continuous normalizing flow. The factorized path provides exact joint log-likelihoods for stratified importance sampling or Bennett acceptance ratio (BAR) correction, while samples from either path can warm-start conventional GCMC chains near equilibrium.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Conditioning Inputs<br/>(β, μ, context c)"] --> Arch["Dual-Path Construction<br/>Factorized GCG / Joint GCG"]
    Arch -->|Factorized path| NModel["Analytically Tilted Particle-Number Model<br/>βμN - log(N!) + r_ϕ(N,β,c)"]
    NModel -->|Sampled or stratified N| Torus["Periodic Torus Flow Matching Backbone<br/>Minimum-Image Offsets + Periodic OT"]
    Arch -->|Joint path: graph insertion + drift| Torus
    Torus -->|Exact joint likelihood / seed states| Corr["Stratified SNIS & GCMC Correction<br/>Stratified SNIS / Cond. SNIS / BAR / Seeding"]
    Corr --> Out["Grand Canonical Equilibrium Samples<br/>& Unbiased Observables"]
```

### Key Designs

**1. Dual-Path Construction: Trading Structural Flexibility Against Tractable Likelihoods**

To systematically evaluate the role of ensemble structure, the authors formulate both Joint GCG and Factorized GCG. Joint GCG builds on Generator Matching and Morph to evolve continuous coordinates and discrete particle insertions or deletions inside a single trans-dimensional Markov process. While this imposes minimal structural constraints, it must learn the $\mu$-dependence purely from data and lacks a tractable endpoint likelihood because evaluating the density of a jump process requires integrating over all possible jump histories.

Factorized GCG instead leverages the exact decomposition of the grand canonical ensemble:

$$
q_{\phi,\theta}(N, X \mid \beta, \mu, c) = q_\phi(N \mid \beta, \mu, c)\,q_\theta(X \mid N, \beta, c)
$$

At fixed $N$, the conditional target $\pi(X \mid N, \beta, c) = \exp[-\beta U_N(X; c)] / Z_N(\beta, c)$ is simply the canonical Boltzmann distribution and is completely independent of $\mu$. This yields three immediate advantages: any canonical Boltzmann generator can serve as $q_\theta$ once conditioned on $N$, training samples across multiple chemical potentials share statistical strength in $q_\theta$, and combining exact likelihoods from $q_\phi$ and $q_\theta$ directly produces a tractable grand canonical joint likelihood.

**2. Analytically Tilted Particle-Number Model: Zero-Retraining Chemical-Potential Transfer**

Marginalizing out coordinates gives $\pi(N \mid \beta, \mu, c) \propto e^{\beta\mu N} Z_N(\beta, c) / (N!\,\Lambda^{3N})$, which shifts exponentially with $\mu$. A naive categorical network that takes $\mu$ as an unconstrained input collapses rapidly outside the training $\mu$ range. Absorbing the thermal wavelength $\Lambda^3$ into the activity $e^{\beta\mu}$ and taking logarithms separates the analytically known factors from $\log Z_N$, leaving a small MLP to model only a $\mu$-independent residual $r_\phi$:

$$
q_\phi(N \mid \beta, \mu, c) = \operatorname{softmax}_N \bigl[\beta\mu N - \log(N!) + r_\phi(N, \beta, c)\bigr]
$$

Fixing the additive gauge via $r_\phi(0, \beta, c) = 0$ ensures the network learns only the partition-function ratios $\log(Z_N / Z_0)$. Mathematically, maximum-likelihood estimation of $r_\phi$ across pooled chemical potentials coincides with multiple-histogram reweighting (WHAM/MBAR): changing $\mu$ at inference applies the exact exponential tilt $\beta\mu N$ without retraining, reducing extrapolation to extending the smooth function $\log Z_N$ to unseen particle counts. In Appendix A.1.2, adding an analytic single-particle reference $N \log q_1(\beta, c)$ (such as $N \log V$ for a homogeneous ideal gas) with a zero-initialized final layer anchors initialization at the exact Poisson ideal-gas distribution so $r_\phi$ learns only interaction deviations, further reducing extrapolation error.

**3. Periodic Torus Flow Matching Backbone: Removing Molecular-Design Spatial Bias**

Off-the-shelf variable-size molecular generators such as Morph introduce severe spatial artifacts in periodic fluids because they rely on Gaussian priors, non-periodic coordinates, center-of-mass removal, and parent-based local insertions, which artificially crowd particles toward the box center and shift radial distribution peaks. To make the shared Diffusion Transformer backbone physically faithful on periodic domains, the authors place coordinates on a periodic torus with a uniform source distribution and wrap coordinates back into the simulation cell after every ODE step; aggregate relative offsets within a cutoff $r_c < L/2$ using the minimum-image convention multiplied by a smooth envelope to prevent boundary and cutoff discontinuities that degrade divergence-based likelihoods; and construct flow-matching couplings via periodic optimal transport (OT) using minimum-image Hungarian assignment without Kabsch alignment (which is invalid in a fixed periodic box).

Within this backbone, Joint GCG replaces parent-based insertions with a graph-level insertion intensity and a lightweight conditional flow matching insertion head so it can handle empty states ($N=0$) and homogeneous fluids. Factorized GCG instantiates $q_\theta(X \mid N, \beta, c)$ as a conditional continuous normalizing flow receiving $(N, \beta, c, t)$ without $\mu$. For methane adsorption in MFI zeolite, where the crystalline framework breaks translational symmetry, the model adds torus Fourier features for absolute positions, disables translation and cubic-rotation augmentations, and replaces OT coupling and global attention biases with independent coupling and local message passing to scale up to 140 adsorbed molecules.

**4. Stratified SNIS & GCMC Correction: Eliminating Residual Bias at Inference**

Factorized GCG provides the exact joint log-density $\log q_{\phi,\theta}(N, X) = \log q_\phi(N) + \log q_\theta(X \mid N)$ (with $\log q_\theta$ computed via the continuous normalizing flow divergence integral), allowing the unknown grand partition function $\Xi$ to cancel in self-normalized importance sampling (SNIS). Because direct sampling from $q_\phi(N)$ can miss low-proposal sectors that carry non-negligible target mass, the authors introduce stratified grand canonical SNIS: allocating $n_N$ samples to each particle number $N$ ($\alpha_N = n_N / K$, $K = \sum_N n_N$) and drawing $X_{N,i} \sim q_\theta(\cdot \mid N, \beta, c)$ yields

$$
w_{N,i}^{\mathrm{strat}} = \frac{\gamma_\mu(N, X_{N,i}; c)}{\alpha_N\,q_\theta(X_{N,i} \mid N, \beta, c)}, \qquad \widehat{\mathbb{E}}_{\pi}^{\mathrm{strat}}[\mathcal{O}] = \frac{\sum_N \sum_{i=1}^{n_N} w_{N,i}^{\mathrm{strat}}\,\mathcal{O}(N, X_{N,i})}{\sum_N \sum_{i=1}^{n_N} w_{N,i}^{\mathrm{strat}}}
$$

When $q_\phi(N)$ is already highly accurate and global grand canonical weight variance introduces finite-sample noise, one can instead apply conditional SNIS within each fixed-$N$ sector, or pair it with the Bennett acceptance ratio (BAR) using insertion/deletion energy differences between $N$ and $N+1$ (with 99th-percentile weight capping) to robustly estimate $Z_{N+1}/Z_N$. When likelihood evaluation is unavailable or undesired (including for Joint GCG), generated configurations can directly initialize GCMC chains, preserving exact target invariance while eliminating cold-start burn-in.

### Loss & Training
Factorized GCG is trained jointly on equilibrium GCMC reference datasets by combining the conditional flow matching regression loss $\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t, X_0, X_1, X_t}\|v_\theta(X_t, t; N, \beta, c) - u_t(X_t \mid X_0, X_1)\|^2$ with the maximum-likelihood particle-number loss $\mathcal{L}_N(\phi) = -\mathbb{E}[\log q_\phi(N \mid \beta, \mu, c)]$. Joint GCG uses the Generator Matching objective to fit continuous drift and discrete jump rates together. Each model is trained for 10-20 GPU hours on an NVIDIA A100 using a Muon/AdamW optimizer setup: the Lennard-Jones models use an 8x512 backbone (batch size 1024, 60k steps, EMA 0.999), while the MFI zeolite model uses an 8x768 backbone (batch size 128, 200k steps, EMA disabled), all sampled with 200 ODE integration steps.

## Key Experimental Results

### Main Results
The authors evaluate GCG across three progressively realistic systems: an analytic periodic ideal gas, a periodic Lennard-Jones fluid ($L=6.5\sigma, T^*=1.5$, trained on $\beta\mu \in \{-3.75, -3.25, -3.00, -2.75\}$ and interpolated at $\beta\mu=-3.5$), and methane adsorption in a rigid all-silica MFI zeolite ($T=298\text{ K}$, trained on 7 pressures from $0.1$ to $70\text{ bar}$ and tested up to $150\text{ bar}$):

| System & Task | Metric | Morph Baseline | Joint GCG | Factorized GCG | Reference / Note |
|---|---|---|---|---|---|
| Ideal gas (activity $e^{\beta\mu}=4$) | Particle-number $W_1$ ($\downarrow$) | 1.15 | 0.034 | **0.005** | Exact Poisson; at activity 1 Morph overestimates center density by $\sim 13\times$ |
| Ideal gas (activity $e^{\beta\mu}=4$) | Coord. marginal $\mathrm{TV}_{\mathrm{coord}}$ ($\downarrow$) | 0.143 | **0.0036** | 0.0041 | Exact uniform marginal |
| Ideal gas (activity $e^{\beta\mu}=4$) | Radial dist. $\mathrm{MAE}_g$ ($\downarrow$) | 0.509 | 0.216 | **0.052** | Finite-sample noise floor is 0.021 |
| LJ fluid ($\beta\mu=-3.5$ interp.) | First $g(r)$ peak / mean $\langle U \rangle$ | $1.5\sigma$ / $-1.9\epsilon$ | $1.1\sigma$ / matches ref. | **$1.1\sigma$ / matches ref.** | Ref.: $1.1\sigma$ / $-2.7\epsilon$; Joint GCG slightly overestimates $\langle N \rangle$ (10.4 vs. 9.9) |
| LJ inference correction ($1.6\times 10^4$ energy evals) | Energy $W_1$ / Pair-dist. $W_1$ ($\downarrow$) | — | — | **0.3 / $9\times 10^{-4}$** (Cond. SNIS) | Raw model: 0.6 / $1.6\times 10^{-3}$; GCMC needs $92\times$ / $25\times$ more evals for same error |
| MFI zeolite methane ($50$-$150\text{ bar}$, $2\times$ extrap.) | Mean isotherm particle-number error ($\downarrow$) | — | — | **$\le 0.5$ molecules ($<0.4\%$)** | Mean over 3 seeds; up to ~130-140 methane molecules per cell |

### Ablation Study
The table below isolates the effect of factorization and analytic chemical-potential tilting on Lennard-Jones particle-number relative error across held-out interpolation and extrapolation states ($\beta\mu \in \{-2.6, -2.5, -2.4\}$, where reference $\langle N \rangle$ rises from 28.4 to 65.4):

| Config | Held-Out Interp. Error | Extrap. $\beta\mu=-2.6$ | Extrap. $\beta\mu=-2.5$ | Extrap. $\beta\mu=-2.4$ | Note |
|---|---|---|---|---|---|
| Joint GCG | $\le 8\%$ | $21\%$ | $38\%$ | $55\%$ | Learns $\mu$-dependence implicitly; degrades quickly outside training range |
| Factorized GCG (unstructured $q_\phi(N)$) | $\le 6\%$ | Collapses ($\langle N \rangle \approx 1$) | Collapses ($\langle N \rangle \approx 1$) | Collapses ($\langle N \rangle \approx 1$) | Feeds $\mu$ directly into MLP; fails completely on extrapolation |
| Factorized GCG ($\beta\mu$-tilted $q_\phi(N)$) | **$\le 1.1\%$** | **$0.6\%$** | $6\%$ ($5\%$ in App. Fig. 8) | $20\%$ ($19\%$ in App. Fig. 8) | Analytic $\beta\mu N - \log(N!)$ markedly extends accurate transfer |
| Factorized GCG ($\beta\mu$-tilted + ideal-gas ref. $q_1=V$) | Very low | $<1\%$ | **$3\%$** | **$14\%$** | Separating linear $N\log V$ term further lowers extrapolation error (App. A.1.2) |

In the inference-time correction study on the LJ fluid (400 samples per sector for $N \in [10, 50]$, 16,400 total covering 99.7% of model mass), pooled normalized effective sample size ($\mathrm{ESS}/M$) is 13% for conditional SNIS and 12% for grand canonical SNIS (30%-50% per sector for $N \le 20$, dropping to 10%-20% for $N \ge 35$). Because $q_\phi(N)$ is already accurate, finite-sample weight variance in grand canonical SNIS increases particle-number $W_1$ from 0.08 to 0.2, which can be mitigated via 99th-percentile weight-capped BAR. For likelihood-free GCMC warm-starting (64 chains), seeded chains start with a $23\times$ lower particle-number $W_1$ than cold-start GCMC after just two trial moves per chain (1.2 vs. 28), staying ahead in particle-number and energy accuracy up to $\sim 4\times 10^6$ evaluations.

### Key Findings
- **Factorization plus analytic tilting drives the largest gains**: Combining exact $\mu VT$ factorization with the $\beta\mu N - \log(N!)$ tilt cuts held-out interpolation error from 6%-8% to under 1.1% and prevents the catastrophic extrapolation collapse seen in unstructured $q_\phi(N)$.
- **Accurate one-body marginals do not guarantee correct pair structure**: On the ideal gas, Joint GCG slightly edges out Factorized GCG in one-coordinate marginal $\mathrm{TV}_{\mathrm{coord}}$ (0.0036 vs. 0.0041), yet suffers a $4\times$ worse radial distribution error $\mathrm{MAE}_g$ (0.216 vs. 0.052), showing that trans-dimensional jump dynamics can inject spurious pair correlations.
- **Weight variance limits global grand canonical SNIS at higher $N$**: As configuration dimension $3N$ grows, per-sector $\mathrm{ESS}/M$ falls to ~2% at $N=45, 50$; consequently, conditional SNIS is often preferable to global grand canonical SNIS when $q_\phi(N)$ is already well-calibrated.
- **Strong extrapolation in confined adsorption**: On MFI zeolite methane adsorption, Factorized GCG trained up to 70 bar extrapolates cleanly to 150 bar ($2\times$ pressure) with $<0.4\%$ mean error while accurately reproducing channel-level spatial distributions.

## Highlights & Insights
- **Embedding exact statistical-mechanics structure into neural parameterizations**: Separating $\beta\mu N - \log(N!)$ from a $\mu$-independent residual $r_\phi(N, \beta, c)$ turns neural particle-number modeling into a smooth, neuralized counterpart of WHAM/MBAR while remaining completely agnostic to the choice of canonical Boltzmann generator.
- **A pragmatic spectrum of inference-time correction tools**: Rather than overselling global importance reweighting, the authors candidly diagnose weight variance in grand canonical SNIS and assemble a complementary toolkit spanning conditional SNIS, weight-capped BAR, and likelihood-free GCMC warm-starting.
- **Using the ideal gas as a spatial-bias diagnostic**: Testing on an interaction-free analytic system cleanly exposes architectural flaws—Morph's $13\times$ central density spike and Joint GCG's residual pair correlations—that can otherwise be masked by interparticle potentials.
- **Transferable design pattern**: The decomposition of analytic thermodynamic tilt + single-particle reference + neural free-energy residual + conditional flow matching generalizes directly to isothermal-isobaric ($NPT$) volume sampling, multi-component gas mixture adsorption (vector chemical potentials), and constant-potential electrochemical interfaces.

## Limitations & Future Work
- **Reliance on pre-collected GCMC training trajectories**: All experiments train on offline GCMC equilibrium samples; eliminating this dependence via energy-based training objectives and amortizing across diverse porous host frameworks remain open problems.
- **Simplified physical modeling assumptions**: Methane is modeled as a single-site point particle inside a rigid zeolite crystal; extending GCG to polar multi-atom adsorbates like water, multi-component mixtures, or flexible hosts such as proteins will require orientational degrees of freedom and host-guest coupling.
- **Likelihood evaluation cost and high-dimensional ESS decay**: Evaluating continuous normalizing flow log-densities via Jacobian divergence integration is computationally expensive per sample, and $\mathrm{ESS}/M$ decays with system size ($3N$); promising remedies noted by the authors include likelihood flow maps, ESS-adaptive sector allocation, and autoregressive Boltzmann generators that unify variable-size generation with exact likelihoods.

## Related Work & Insights
- **vs Canonical Boltzmann Generators (Noé et al., 2019; Klein et al., 2023; Hoffmann et al., 2026)**: Prior equilibrium samplers advanced equivariant and periodic Riemannian flow matching at fixed $N$, but cannot sample particle-number fluctuations or estimate partition-function ratios; Factorized GCG wraps any canonical generator into a grand canonical sampler so architectural advances transfer directly.
- **vs Lattice-Based Grand Canonical Neural Samplers (Damewood et al., 2022; Du et al., 2026; Blessing et al., 2026; Lee et al., 2026)**: Existing learned open-ensemble samplers—such as semi-grand canonical autoregressive lattice models, exponentially tilted thermodynamic maps, and JANUS—are tied to discrete lattice sites; GCG operates directly in continuous off-lattice periodic space with a normalized joint proposal.
- **vs Variable-Size Molecular Generators (Holderrieth et al., 2025; Franke et al., 2026)**: Generator Matching and Morph enable flexible-size molecular design via jump processes and unbalanced OT, but lack periodic uniform priors, analytic $\mu$-dependence, and tractable endpoint likelihoods; this work adapts Morph into a periodic Joint GCG and demonstrates why Factorized GCG is decisively stronger for equilibrium thermodynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First off-lattice grand canonical Boltzmann generator with a tractable joint likelihood, cleanly fusing WHAM/MBAR physics with conditional flow matching.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers analytic ideal gas, LJ fluid, chemical-potential extrapolation, SNIS/BAR/GCMC correction, and MFI zeolite adsorption, lacking only multi-component or flexible-host tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear physical derivations, well-controlled comparisons, and candid analysis of grand canonical SNIS weight variance and limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes a clean, plug-and-play generative sampling foundation for porous-material adsorption and open-ensemble molecular simulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Few-Step Boltzmann Generators via Scalable Likelihood Flow Maps](../../NeurIPS2026/physics/few_step_boltzmann_generators_via_scalable_likelihood_flow_maps.md)
- [\[ICLR 2026\] Learning Boltzmann Generators via Constrained Mass Transport](../../ICLR2026/physics/learning_boltzmann_generators_via_constrained_mass_transport.md)
- [\[ICLR 2026\] Efficient Regression-based Training of Normalizing Flows for Boltzmann Generators](../../ICLR2026/physics/efficient_regression-based_training_of_normalizing_flows_for_boltzmann_generator.md)
- [\[ICLR 2027\] Continuous-Time Trajectory Generation from Discrete Observations with Stochasticity](continuous-time_trajectory_generation_from_discrete_observations_with_stochastic.md)
- [\[ICLR 2027\] Backward-Consistent Diffusion Sampling for Sparsely Observed PDE Inverse Problems](backward-consistent_diffusion_sampling_for_sparsely_observed_pde_inverse_problem.md)

</div>

<!-- RELATED:END -->
