---
title: >-
  [Paper Note] VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective
description: >-
  [ICLR 2027][Physics & Scientific Computing][Free-Energy Learning] VESPER couples biased molecular dynamics and persistent auxiliary CV walkers under a convex multi-tempered variational objective with a common physical minimizer, achieving strong reconstruction and 17-CV exploration without cross-level reweighting.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Free-Energy Learning
  - Enhanced Sampling
  - Molecular Dynamics
date: 2026-12-19
content_hash: b540c550f1b59f53
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/) for clean math rendering, diagrams, and cross-venue search.

# VESPER: Online Learning of Free Energies with a Multi-Tempered Variational Objective

**Conference**: ICLR 2027  
**arXiv**: [2611.00401](https://arxiv.org/abs/2611.00401)  
**OpenReview**: [https://openreview.net/forum?id=0zKvHiBU5l](https://openreview.net/forum?id=0zKvHiBU5l)  
**Code**: [https://github.com/JayLKap/vesper](https://github.com/JayLKap/vesper)  
**Area**: Physics & Scientific Computing  
**Keywords**: Free-Energy Learning, Enhanced Sampling, Molecular Dynamics, Variational Objective, Multi-Tempered Sampling  
**Web**: [https://en.papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/](https://en.papernotes.org/ICLR2027/physics/vesper_online_learning_of_free_energies_with_a_multi-tempered_variational_object/)  

## TL;DR
VESPER casts molecular free-energy learning and enhanced sampling as a single convex multi-tempered variational optimization problem whose levels all share the physical free energy as their minimizer, enabling biased MD and persistent auxiliary CV walkers to train one shared neural model online across peptides, surface catalysis, and 17-CV chignolin folding.

## Background & Motivation
Computing free-energy landscapes over low-dimensional collective variables (CVs) is central to characterizing conformational transitions and chemical reaction mechanisms across physics, chemistry, and biology. Unlike standard supervised or density-estimation tasks, molecular dynamics (MD) provides the exact microscopic potential $U(x)$ but no pre-existing equilibrium dataset of the CV marginal: direct MD trajectories are trapped in metastable basins because barrier-crossing events occur on microsecond-to-millisecond timescales while integration requires femtosecond steps. Free-energy estimation is therefore intrinsically coupled to sampling, requiring the evolving model to bias the simulation and generate its own training data on the fly.

Existing enhanced-sampling and neural free-energy frameworks encounter distinct structural bottlenecks in this coupled regime. Extended-variable schemes such as TAMD and d-AFED tether the CVs to hot auxiliary variables through stiff springs and rely on adiabatic timescale separation between microscopic and auxiliary coordinates to identify the physical free energy. Variationally enhanced sampling (VES) and its neural extensions optimize a bias potential toward a recursively updated target distribution, requiring a separate free-energy recursion and numerical integration or Monte Carlo evaluation of target averages. Meanwhile, classical parallel tempering and replica-exchange ladders accelerate barrier crossing at high temperatures, yet in standard energy-based training only the untempered chain supplies the gradient unless high-variance importance reweighting is introduced across levels, making it difficult to simultaneously achieve sharp basin accuracy and broad barrier coverage.

VESPER approaches this problem from the structure of the variational functional itself, showing that a convex free-energy objective can be constructed for any tempering factor $\alpha \in [0, 1]$ such that every level achieves its global minimum at the exact same physical free energy $G_\star$ up to an additive constant. **Core idea: train a single neural free-energy model $G_\theta$ online by minimizing a positively weighted sum of convex multi-tempered variational objectives that share the physical free energy as their common minimizer, estimating gradients from coupled biased MD and persistent auxiliary CV walkers while accelerating exploration via CV-space replica exchange without cross-level reweighting or an adiabatic limit.**

## Method

### Overall Architecture
VESPER represents the physical free-energy landscape with a differentiable neural network $G_\theta(s)$ (implemented as a periodic-embedding SIREN or MLP) shared across $K$ tempering levels $0 \le \alpha_1 < \dots < \alpha_K \le 1$. Each level maintains two coupled populations: physical walkers evolve in atomic configuration space under the microscopic potential minus a model-derived bias, while persistent auxiliary walkers evolve directly in the low-dimensional CV space under a tempered version of $G_\theta$. Between parameter updates, adjacent levels optionally swap configurations using only learned free-energy differences in CV space, after which every level contributes its native two-population gradient difference—optionally reused over multiple inner steps via self-normalized importance weighting—to update the shared parameters $\theta$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: microscopic potential U(x), CV map s(x)<br/>and tempering ladder α_1 < ... < α_K"] --> B["Coupled Two-Population Online Sampling<br/>Biased MD walkers + persistent auxiliary CV walkers"]
    B --> C["Replica Exchange on Learned Free Energy<br/>Metropolis swaps using only G_θ differences in CV space"]
    C --> D["Multi-Tempered Variational Objective<br/>Native per-level gradients summed without cross-level reweighting"]
    D --> E["Importance-Reweighted Batch Reuse & Stability Controls<br/>Trust-region / ESS guards + multi-step parameter updates"]
    E -->|Updated G_θ sets MD bias and auxiliary potential| B
    E -->|Converged SWA / EMA readout| F["Output: shared physical free-energy surface G_θ(s)"]
```

### Key Designs

**1. Multi-Tempered Variational Objective: unifying all tempering levels around a single physical minimizer without reweighting**

In standard multi-temperature sampling, strongly flattened levels cross barriers easily but sample a tempered density $p^\alpha$ that cannot be directly pooled with physical data without reweighting. For each auxiliary inverse temperature $\hat{\beta}_k = \alpha_k \beta$, VESPER introduces the functional:

$$\mathcal{L}_{\hat{\beta}}[G] = \frac{1}{\hat{\beta}}\log\int_{\mathcal{S}} e^{-\hat{\beta} G(s)}\,\mathrm{d}s + \frac{1}{\beta - \hat{\beta}}\log\int_{\mathcal{X}} e^{(\beta - \hat{\beta}) G(s(x))}\varrho(x)\,\mathrm{d}x$$

The first term is the log-partition function of the tempered auxiliary CV law $P_{G,\hat{\beta}}(s) \propto e^{-\hat{\beta}G(s)}$, and the second is the log-partition function of the biased microscopic law $\nu_{G,\hat{\beta}}(x) \propto e^{(\beta-\hat{\beta})G(s(x))}\varrho(x)$. Setting the first variation to zero forces the two CV marginals to coincide, at which point $\hat{\beta}$ cancels identically and leaves the physical free energy $G_\star(s) = -\beta^{-1}\log p(s) + C$ as the unique stationary solution. Because the second variation is a positive combination of variances under both laws, the functional is convex in $G$, and at the optimum both populations sample the same flattened landscape $\pi_\alpha \propto p^\alpha$ with barriers scaled down by $\alpha$.

Since every interior level $\alpha_k \in (0, 1)$ as well as the physical maximum-likelihood endpoint ($\alpha = 1$) and compact-domain uniform endpoint ($\alpha = 0$) share the exact same minimizer set $\{G_\star + C\}$, their positively weighted sum $\mathcal{L}_{\mathrm{VESPER}}[G] = \sum_{k=1}^K c_k \mathcal{L}_{\hat{\beta}_k}[G]$ remains convex with the same global minimizer. Near the optimum, the excess objective behaves as $\frac{\beta}{2}\sum_k c_k \mathrm{Var}_{\pi_{\alpha_k}}(G - G_\star)$: level weights and exponents change only where errors are emphasized rather than shifting the target, allowing strongly tempered levels to constrain barriers and transition regions while weakly tempered or physical levels anchor low-energy basins and bound the KL divergence.

**2. Coupled Two-Population Online Sampling: estimating variational gradients without prior datasets or adiabatic separation**

Differentiating a single level with respect to the network parameters yields a contrastive-divergence-style gradient that never requires evaluating the unknown CV density $p(s)$:

$$\nabla_\theta \mathcal{L}_{\hat{\beta}_k}[G_\theta] = \mathbb{E}_{\nu_{G_\theta,k}}\!\left[\nabla_\theta G_\theta(s(x))\right] - \mathbb{E}_{P_{G_\theta,k}}\!\left[\nabla_\theta G_\theta(s)\right]$$

VESPER estimates both expectations online by co-evolving two Langevin populations per level. Physical walkers advance in atomic coordinates under $U(x) - (1-\alpha_k)G_\theta(s(x))$, pulling back $\nabla_s G_\theta$ through the CV Jacobian to obtain atomic biasing forces; auxiliary walkers advance directly in the $D$-dimensional CV domain under $\alpha_k G_\theta(s)$ and persist across parameter updates as in persistent contrastive divergence. Because auxiliary walkers require only one lightweight neural-network evaluation per step in low-dimensional CV space, each level can easily run $10^4$–$10^5$ auxiliary walkers while total cost remains dominated by MD.

Unlike TAMD or d-AFED, the physical and auxiliary walkers are not connected by a harmonic spring and communicate solely through the shared parameters $\theta$, eliminating the need for an adiabatic separation of timescales. Under overdamped continuous-time population dynamics without exchange, the authors prove conditional exponential convergence: whenever uniform log-Sobolev inequalities (LSI) and a Polyak–Łojasiewicz (PL) condition hold and the learning rate lies below a threshold set by the LSI constants and gradient norm bound, the sum of objective error and weighted KL sampling lag decays exponentially together.

**3. Replica Exchange on Learned Free Energy: transporting barrier-crossing configurations across levels with zero extra microscopic force evaluations**

Although the common-minimizer property does not require communication across levels, weakly tempered levels (especially $\alpha=1$) can still remain trapped in initial basins on their own. Between parameter updates with $G_\theta$ held fixed, VESPER proposes symmetric swaps between adjacent levels $i$ and $j$ with Metropolis acceptance probability:

$$A_x(x^i, x^j) = \min\!\left\{1,\; \exp\!\left[(\hat{\beta}_i - \hat{\beta}_j)\bigl(G_\theta(s(x^i)) - G_\theta(s(x^j))\bigr)\right]\right\}$$

Because all physical replicas share the same microscopic potential $U(x)$ and thermostat inverse temperature $\beta$, both the microscopic potential energy and momentum Maxwell factors cancel completely from the acceptance ratio. Evaluating a swap therefore requires only two forward passes of the low-dimensional network $G_\theta$—avoiding any extra evaluation of the atomistic force field or machine-learned interatomic potential—while preserving the fixed-model product law $\prod_k \nu_{G_\theta,k}$ and leaving the population gradient unbiased.

**4. Importance-Reweighted Batch Reuse & Stability Controls: maximizing MD sample efficiency while preventing online drift**

Because advancing MD is far more expensive than neural-network backpropagation, taking a single gradient step per MD epoch underutilizes simulation data. VESPER freezes the physical and auxiliary batches generated under $G_{\theta_0}$ within each epoch and executes multiple inner optimizer steps (up to 80–100), correcting for distribution shift at every step with self-normalized within-pool importance weights $w^{(x)} = e^{(\beta-\hat{\beta}_k)(G_\theta - G_{\theta_0})\circ s}$ and $w^{(s)} = e^{-\hat{\beta}_k(G_\theta - G_{\theta_0})}$.

To guard against weight collapse when parameters move too far from $G_{\theta_0}$, the inner loop enforces a trust region on the log-weights: a soft threshold $\delta = 5$ on the 95th percentile (scaling the step size by $1/q^2$ when exceeded), a hard threshold $\delta_{\mathrm{hard}} = 8$ on the maximum, and a floor of $0.2$ on normalized effective sample size (ESS), terminating the epoch to collect fresh samples if either hard guard is triggered. Training uses AdamW with decoupled weight decay (augmented with the cautious update mask on peptides) and reads out final surfaces via trailing stochastic weight averaging (SWA) or exponential moving averages (EMA).

### Loss & Training
The overall objective is the positively weighted sum $\mathcal{L}_{\mathrm{VESPER}}[G_\theta] = \sum_{k=1}^K c_k \mathcal{L}_{\hat{\beta}_k}[G_\theta]$ with $\sum_k c_k = 1$ (equal weights in all molecular runs), optimized by alternating sampling epochs, adjacent-level replica exchange, and reweighted inner updates. When pre-existing equilibrium configurations $x^* \sim \varrho$ are available, the physical expectation can alternatively be computed from them via self-normalized exponential importance weights, unifying offline and online data.

Per-system architectures and key settings are compact and tailored to CV dimension: alanine dipeptide (ADP) uses a single-hidden-layer periodic SIREN of width 32 ($\omega_0=16$), a 4-level ladder $\alpha=(0.1, 0.05, 0.02, 0.01)$ with $10^4$ auxiliary walkers per level, a sample-driven learning-rate/inner-iteration decay controller, and SWA over the trailing 8 checkpoints; alanine tetrapeptide (ATP, 3 and 6 CVs) uses a $(14, 4)$ SIREN (163 / 247 parameters) with constant step size and SWA10; methane dehydrogenation on Ni(511) (3 CVs, Allegro MLIP) uses a single level at $\alpha=0.05$ with $6.5\times 10^4$ auxiliary walkers and EMA decay 0.9; chignolin (17 CVs, explicit water) uses a $(48, 24)$ SIREN (2,881 parameters) with a 12-level geometric ladder $\alpha \in [1, 1/18]$, $10^5$ auxiliary walkers per level, and fresh-sample-only updates.

## Key Experimental Results

### Main Results
The table below summarizes quantitative comparisons on the analytic benchmarks (Müller–Brown and 2–100D four-well landscapes) and the standard explicit-solvent molecular benchmark (alanine dipeptide, ADP).

| Benchmark & Metric | VESPER (L-RE) | VESPER (Best Single / Control) | Prev. SOTA / Key Baselines | Note |
|---|---|---|---|---|
| Müller–Brown $D_{\mathrm{KL}}$ ($t=80$) | $0.017 \pm 0.013$ | $0.010 \pm 0.008$ ($\alpha=0.5$) | $0.82 \pm 1.14$ ($\alpha=1$ unbiased) | Ladder balances basin KL and full-domain RMSE ($240.0 \pm 1.2$, within 1% of best) |
| 4-Well $d=50$ NRMSE / $D_{\mathrm{KL}}$ | $0.19 \pm 0.01$ / $0.41 \pm 0.04$ | $0.24 \pm 0.04$ / $0.60 \pm 0.09$ ($\alpha=0.5$) | — | Fixed 4-level ladder outperforms best single level at matched total walker budget |
| 4-Well $d=100$ NRMSE / $D_{\mathrm{KL}}$ | **$0.32 \pm 0.21$** / **$2.30 \pm 2.40$** | $0.42 \pm 0.05$ / $2.40 \pm 0.23$ ($\alpha=0.5$) | $0.40 \pm 0.19$ / $3.49 \pm 2.41$ (L-NRE) | Exchange ladder achieves lowest mean error in the hardest 100D setting |
| ADP 10 ns RMSE (kJ/mol) | **$2.02 \pm 0.24$** | $2.19 \pm 0.02$ ($\alpha=0.01$) | $2.04 \pm 0.51$ (S-CFF) / $2.61 \pm 0.22$ (MetaD) / $4.72 \pm 0.25$ (VES) | Matches strongest baseline (S-CFF) with lower variance; $\alpha=1$ yields $13.27 \pm 0.26$ |
| ADP time to sustained $<1$ kcal/mol | 1.8–1.9 ns | ~2.0 ns ($\alpha=0.01$) | 1.3–1.4 ns (MetaD / S-CFF) | Rapid practical convergence below chemical accuracy within ~2 ns |

On higher-dimensional and reactive molecular systems:
- **Alanine tetrapeptide (ATP, 3 CVs vs. 6 CVs)**: The 4-level exchange ladder achieves squared Pearson correlations $r^2$ of **0.951, 0.895, and 0.890** (RMSEs of 5.5, 8.1, and 7.5 kJ/mol) between 3-CV and 6-CV physical Boltzmann marginals across the $(\phi_1,\phi_2)$, $(\phi_1,\phi_3)$, and $(\phi_2,\phi_3)$ planes, demonstrating dimensional self-consistency.
- **Methane dehydrogenation on Ni(511) (3 CVs, Allegro MLIP, 700 K)**: A single tempered level ($\alpha=0.05$, 7.5 ns) learns a joint 3-CV reactive landscape whose 2-CV Boltzmann marginals recover the physisorbed basin, dissociated basin, and transition region of the 2-CV reference. Post hoc string-method path optimization with constrained gradient-flow refinement on the differentiable neural surface yields a reactant-to-saddle free-energy barrier of **$1.12 \pm 0.25$ eV**, consistent with the reference and locating the saddle near step-edge atoms ($S_1 \approx 0.65$ vs. step edge at $S_1 \approx 0.70$).
- **Chignolin folding in explicit water (17 CVs, 12-level ladder, 26.2 ns/replica)**: Across four independent runs (first 25 ns), VESPER drives **48 unfolding and 9 refolding events** with 30%–93% adjacent-level exchange acceptance, while the unbiased physical level remains 99.3% folded and unbiased auxiliary-walker marginals in $(\psi_3, \psi_4)$ match the unbiased MD minimum within 0.07 rad.

### Ablation Study
The table below isolates the effects of tempering strength, replica exchange (L-RE vs. L-NRE), and walker population size across representative benchmarks.

| System & Config | Metric | Note |
|---|---|---|
| ADP — VESPER L-RE (4 levels + exchange) | RMSE $2.02 \pm 0.24$ kJ/mol | Best endpoint accuracy; reaches chemical accuracy in 1.8–1.9 ns |
| ADP — VESPER L-NRE (4 levels, no exchange) | RMSE $2.05 \pm 0.09$ kJ/mol | Nearly identical mean accuracy with lowest variance on low-D ADP |
| ADP — VESPER single level ($\alpha=0.01$) | RMSE $2.19 \pm 0.02$ kJ/mol | Single strongly tempered level already reconstructs well |
| ADP — VESPER single level ($\alpha=1$, unbiased) | RMSE $13.27 \pm 0.26$ kJ/mol | Walkers remain trapped in initial basin without tempering |
| ATP 6-CV — L-RE / L-NRE / single ($\alpha=0.01$) | 5 vs. 10 ns $r$: $0.913\pm 0.012$ / $0.941\pm 0.028$ / $0.804\pm 0.179$ | Multi-level learning substantially improves temporal stability in 6D |
| Müller–Brown walkers ($1 \to 10^4$, $\alpha=0.25$) | Boltzmann-weighted RMSE: $1.948 \to 0.377 \to 0.169 \to 0.104 \to 0.070\,k_BT$ | Error decreases monotonically with population size (flat baseline: 1.281) |
| 4-Well $d=100$ — L-RE vs. L-NRE (primary budget) | NRMSE $0.32 \pm 0.21$ vs. $0.40 \pm 0.19$; $D_{\mathrm{KL}}$ $2.30$ vs. $3.49$ | Replica exchange yields its clearest advantage in the hardest 100D regime |

### Key Findings
- **Tempering enables exploration, while the ladder resolves the basin-vs.-barrier trade-off**: On Müller–Brown, $\alpha=1$ gets trapped ($D_{\mathrm{KL}}=0.82$), whereas extreme tempering ($\alpha=0.05$) minimizes full-domain RMSE at the cost of higher basin $D_{\mathrm{KL}}$ ($0.102$). A fixed multi-level ladder achieves strong accuracy on both metrics without dimension-specific tuning of $\alpha$.
- **Multi-level joint training stabilizes high-dimensional learning even without exchange**: On 6-CV ATP and intermediate-dimension four-well potentials ($d=25, 50$), L-NRE matches or slightly exceeds L-RE in temporal correlation and error, showing that combining native gradients from multiple tempering levels acts as a strong stabilizer on its own; replica exchange becomes most valuable when barrier crossing is severely difficult ($d=100$ four-well and 17-CV chignolin).
- **Aggregate MD cost scales linearly with ladder size**: At the same per-replica horizon, a $K$-level ladder consumes $K\times$ aggregate MD (e.g., 40 ns aggregate for 4-level ADP and 314.4 ns for 12-level chignolin). A single tempered level is therefore cost-effective on simple low-D systems, while ladders pay off in high-D or untuned landscapes.

## Highlights & Insights
- **An elegant common-minimizer multi-tempered objective**: Pairing the two log-partition terms with coefficients $1/\hat{\beta}$ and $1/(\beta-\hat{\beta})$ makes the tempering exponent cancel at stationarity, turning multi-temperature sampling from an exploration heuristic into a single convex objective that trains one physical free energy across all levels without cross-level reweighting.
- **Theoretical unification of VES, negative-$\gamma$ PS-CD, and Rényi variational principles**: Appendix D proves that the single-level VESPER gradient matches the fixed-target well-tempered VES update up to scale, continues pseudo-spherical contrastive divergence (PS-CD) to the negative branch $\gamma = \alpha - 1 \in (-1, 0)$, and provides a dynamical sampling realization of the Rényi variational identity—bridging energy-based machine learning and statistical-physics enhanced sampling.
- **Zero-force-evaluation replica exchange and differentiable post hoc pathway analysis**: Because all physical replicas share $U(x)$, exchange ratios depend solely on low-dimensional $G_\theta$ evaluations—critical when paired with expensive machine-learned interatomic potentials like Allegro—and the resulting smooth neural surface supports direct string-method and gradient-flow saddle finding without grid discretization.
- **Transferable paradigm**: The combination of a shared-minimizer multi-tempered loss and persistent low-dimensional auxiliary walkers transfers directly to any setting with an unnormalized energy/potential and no pre-collected equilibrium data, such as marginal Bayesian posterior estimation or continuous energy-based generative modeling.

## Limitations & Future Work
- **Dependence on prescribed CVs and orthogonal slow modes**: VESPER directly flattens barriers only along the chosen CVs; slow degrees of freedom orthogonal to $s(x)$ can still impede exploration by the physical walkers.
- **Gap between theoretical assumptions and practical implementation**: The conditional convergence proof assumes overdamped continuous dynamics, uniform log-Sobolev inequalities, and a Polyak–Łojasiewicz condition, and omits replica exchange, importance-reweighted batch reuse, and practical optimizers such as AdamW with SWA/EMA.
- **Absence of converged ground-truth references for high-dimensional molecules**: The 6-CV ATP and 17-CV chignolin experiments establish dimensional/temporal self-consistency and repeated unfolding-refolding exploration rather than absolute RMSE against an independent converged free-energy reference.
- **System-specific stability hyperparameters and aggregate compute**: Trust-region thresholds for batch reuse and the ADP decay controller introduce per-system hyperparameters, while $K$-level ladders multiply aggregate MD cost by $K$. Promising future directions include joint CV discovery, adaptive level weighting $c_k$, and hybrid training that combines online sampling with existing trajectories.

## Related Work & Insights
- **vs Well-Tempered / Neural VES [Valsson & Parrinello 2015, Bonati et al. 2019]**: Neural VES optimizes a bias $V_\theta$ against a recursively updated target $t_n$ and evaluates target expectations via grids or Monte Carlo; VESPER directly parameterizes the physical free energy $G_\theta$ under an explicit convex objective, replaces grid integration with persistent auxiliary CV walkers, and natively combines multiple tempering levels—cutting ADP RMSE from $4.72$ to $2.02$ kJ/mol.
- **vs TAMD / d-AFED [Maragliano & Vanden-Eijnden 2006, Abrams & Tuckerman 2008]**: Extended-variable methods couple CVs to hot auxiliary variables via stiff springs and require an adiabatic limit; VESPER decouples auxiliary and physical dynamics in coordinate space and couples them only through shared parameters $\theta$, removing spring-stiffness tuning and adiabatic bias.
- **vs PS-CD / Parallel-Tempering EBMs [Yu et al. 2021, Desjardins et al. 2010]**: PS-CD assumes a fixed offline dataset and reweights model samples for the tempered term, while parallel-tempering RBMs compute gradients only from the untempered chain; VESPER extends negative-$\gamma$ PS-CD to online molecular simulation where both tilted laws are sampled dynamically and every level contributes its native gradient.
- **vs S-CFF / Metadynamics / OPES**: S-CFF achieves comparable accuracy on 2-CV ADP ($2.04$ kJ/mol) and crosses chemical accuracy slightly earlier (1.3–1.4 ns), but relies on combined force-frequency estimation; VESPER scales cleanly via a single variational gradient difference to 17-CV protein exploration with one differentiable neural surface.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a convex multi-tempered variational objective with a common physical minimizer that cleanly unifies multi-temperature enhanced sampling and online energy-based learning.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans analytic landscapes up to 100D, explicit-solvent peptides, MLIP surface catalysis, and 17-CV protein folding, though high-D molecular systems lack independent ground-truth references.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous and lucid mathematical exposition with transparent protocols, compute accounting, and complete proofs.
- Value: ⭐⭐⭐⭐⭐ Combines strong theoretical unification with practical PySAGES integration, offering a compelling framework for high-dimensional free-energy reconstruction and MLIP-driven simulations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] MōLe-Λ: Learning the Coupled-Cluster Response State for Energies, Gradients, and Properties](../../ICML2026/physics/mōle-λ_learning_the_coupled-cluster_response_state_for_energies_gradients_and_pr.md)
- [\[NeurIPS 2026\] Optimal Ansatz-Free Hamiltonian Learning in Situ](../../NeurIPS2026/physics/optimal_ansatz-free_hamiltonian_learning_in_situ.md)
- [\[AAAI 2027\] TIDE: Trajectory-Informed Distillation with Hierarchical Multi-Scale Alignment for Electrolyte Property Prediction](../../AAAI2027/physics/tide_trajectory-informed_distillation_with_hierarchical_multi-scale_alignment_fo.md)
- [\[ICLR 2026\] Learning Escorted Protocols For Multistate Free-Energy Estimation](../../ICLR2026/physics/learning_escorted_protocols_for_multistate_free-energy_estimation.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)

</div>

<!-- RELATED:END -->
