---
title: >-
  [Paper Note] Counterfactual Predictions in Scientific Emulators Without Controlled Experiments
description: >-
  [ICLR 2027][Causal Inference][Counterfactual Prediction] ReRoute clamps a queried driver in a pretrained scientific emulator to a reference value, reintroduces its variation through a known first-level mechanistic pathway, and fine-tunes on factual data alone, cutting severe-shift climate error by 18.2-31.8%.
tags:
  - ICLR 2027
  - Causal Inference
  - Counterfactual Prediction
  - Scientific Emulators
  - Causal Identification
date: 2026-12-19
content_hash: cd736a6b5e88c4a3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/) for clean math rendering, diagrams, and cross-venue search.

# Counterfactual Predictions in Scientific Emulators Without Controlled Experiments

**Conference**: ICLR 2027  
**arXiv**: [2610.02252](https://arxiv.org/abs/2610.02252)  
**OpenReview**: [https://openreview.net/forum?id=4WswWFZt6y](https://openreview.net/forum?id=4WswWFZt6y)  
**Area**: Causal Inference  
**Keywords**: Counterfactual Prediction, Scientific Emulators, Causal Identification, Mechanism-Guided Fine-Tuning, Climate Emulation  
**Web**: [https://en.papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/](https://en.papernotes.org/ICLR2027/causal_inference/counterfactual_predictions_in_scientific_emulators_without_controlled_experiment/)  

## TL;DR
This paper introduces ReRoute, a framework that clamps a queried input variable in a pretrained scientific emulator to a fixed reference value, reintroduces its variation exclusively through a known first-level mechanistic pathway, and fine-tunes on the original factual data alone, reducing severe-shift climate counterfactual error by 18.2%–31.8% without controlled intervention experiments.

## Background & Motivation
Data-driven scientific emulators—such as Fourier Neural Operators (FNO) and spherical weather/climate models like FourCastNet and the ACE2 family—can approximate complex physical systems at a fraction of numerical simulation cost. Scientific inquiry, however, routinely requires counterfactual (what-if) reasoning beyond the observed distribution: how would the atmosphere evolve if historical $\mathrm{CO}_2$ had never risen, or how would a transport field respond if diffusivity and advection speed were varied independently? Because external drivers in historical observations or standard simulations strongly co-vary (for example, rising sea surface temperature (SST), sea-ice retreat, and increasing $\mathrm{CO}_2$ occur together in the historical climate record), high-capacity neural emulators readily use one driver as a proxy for another. Such shortcuts remain invisible on in-distribution validation sets and only surface when a what-if query breaks the historical correlation.

The core tension is that the direct remedy—generating controlled perturbation simulations in which drivers vary independently (e.g., random-$\mathrm{CO}_2$ runs in Clark et al. 2026)—requires simulator access, incurs heavy computational cost, and inherits the simulator's own modeling biases. Worse still, for real-world historical reanalyses such as ERA5, controlled counterfactual trajectories do not exist at all. Meanwhile, physics-informed neural networks and traditional hybrid models typically require complete governing equations or global dynamical structure, making them ill-suited as lightweight adapters for large pretrained emulators.

This paper takes advantage of partial mechanistic knowledge that is widely available across scientific domains: even when downstream feedbacks are too complex to model analytically, domain physics often specifies how a targeted driver first enters the system (such as the instantaneous radiative heating response to a $\mathrm{CO}_2$ perturbation). **Core idea: ReRoute fixes the targeted input seen by a pretrained backbone to a reference value, routes all variation of that variable through a known first-level mechanistic pathway, and lightly fine-tunes the backbone on the original factual data to handle downstream dynamics, achieving causally identifiable counterfactual predictions without controlled intervention data.**

## Method

### Overall Architecture
ReRoute adapts a pretrained scientific emulator $G_{\theta_0}$ to answer targeted what-if queries $f^*(\mathbf{x}, \mathbf{s}', \mathbf{z})$ for an intervened driver $\mathbf{s}'$, given system state $\mathbf{x}$ and remaining external conditions $\mathbf{z}$, without requiring any new interventional training data. During adaptation, ReRoute clamps the targeted input passed to the backbone to a fixed reference $\mathbf{s}_0$, injects the first-level direct effect of the factual value $\mathbf{s}$ through a known deterministic pathway $\Gamma(\mathbf{s}_0, \mathbf{s})$ as an additive residual, and fine-tunes the backbone parameters $\theta$ on the original factual dataset. At counterfactual inference time, the backbone stays conditioned on $\mathbf{s}_0$ while only the pathway receives the queried value $\mathbf{s}'$, allowing downstream interactions and long-horizon feedbacks to emerge autoregressively through the adapted backbone.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: current state x<br/>target driver s or s', other conditions z"] --> B["Reference Clamping & Known Pathway Rerouting<br/>clamp backbone at s0, compute Γ(s0, s)"]
    B --> C["Domain-Specific Pathway Construction<br/>exact PDE 1-step diff / offline RRTMG scaling"]
    C --> D["Reference-Conditioned Fine-Tuning & Rollout<br/>factual MSE fine-tuning, feed state back"]
    D -->|training: s = factual value| E["Update backbone weights θ"]
    D -->|what-if query: s = queried s'| F["Predicted counterfactual trajectory"]
```

### Key Designs

**1. Reference Clamping & Known Pathway Rerouting: Severing spurious proxy reliance on the queried driver**

Pretrained emulators fail under what-if queries because the flexible backbone $G_\theta(\mathbf{x}, \mathbf{s}, \mathbf{z})$ can freely entangle $\mathbf{s}$ with co-varying conditions $\mathbf{z}$, causing direct manipulation of the $\mathbf{s}$ input channel to trigger unrealistic responses. ReRoute removes the backbone's ability to observe variations in $\mathbf{s}$ altogether: it selects a fixed reference value $\mathbf{s}_0$, always feeds $(\mathbf{x}, \mathbf{s}_0, \mathbf{z})$ to the backbone, and introduces a fixed known pathway $\Gamma(\mathbf{s}_0, \mathbf{s})$ normalized so that $\Gamma(\mathbf{s}_0, \mathbf{s}_0) = 0$:

$$
f_\theta(\mathbf{x}, \mathbf{s}, \mathbf{z}) = G_\theta(\mathbf{x}, \mathbf{s}_0, \mathbf{z}) + \Gamma(\mathbf{s}_0, \mathbf{s})
$$

Crucially, $\Gamma$ only needs to encode the immediate first-level impact of moving $\mathbf{s}$ away from $\mathbf{s}_0$, not the full downstream system dynamics. Because the backbone no longer sees changes in $\mathbf{s}$, it is forced to attribute all remaining variability back to the system state $\mathbf{x}$ and other boundary conditions $\mathbf{z}$, structurally eliminating the proxy shortcut.

**2. Domain-Specific Pathway Construction: Supporting both offline radiative transfer and state-dependent physical operators**

Because first-level entry mechanisms differ across domains, the paper demonstrates two concrete pathway constructions. For the ACE2 climate emulators, the authors compute a climatological-mean atmospheric state from training data and run the RRTMG radiative-transfer scheme (via CliMT) offline at the reference concentration $\mathbf{s}_0$ and perturbed concentrations. Normalizing the heating difference by the logarithmic concentration ratio produces fixed spatial response fields $q_k^{\log}$ stored once offline. For any requested $\mathrm{CO}_2$ concentration $\mathbf{s}_t$, the 6-hour atmospheric temperature increment at level $k$ (and analogously the top-of-atmosphere and surface longwave fluxes) is obtained by simple logarithmic scaling without invoking a radiative solver online:

$$
\Delta T_k = \frac{g\,\Delta t}{c_p\,\Delta p_k} q_k^{\log} \log\!\left(\frac{\mathbf{s}_t}{\mathbf{s}_0}\right)
$$

In the 2D advection-diffusion benchmark, the authors further test two extensions beyond the core theory: state-dependent pathways and joint multi-control rerouting. Using the exact Fourier one-step evolution operator $\Phi^h_{c,D}(u_t)$, the pathway dynamically computes $\Gamma(u_t; c, D) = \Phi^h_{c,D}(u_t) - \Phi^h_{c_0, D_0}(u_t)$ at every rollout step from the current predicted field $u_t$, enabling either single-variable rerouting of diffusivity $D$ or joint clamping and rerouting of $(c, D)$.

**3. Reference-Conditioned Fine-Tuning & Rollout: Recovering downstream dynamics and multi-step feedbacks from factual data alone**

Initialized from the pretrained checkpoint $\theta_0$, the rerouted model is fine-tuned directly on the original observational training distribution $P_{\mathrm{train}}$ against factual targets. Since $\Gamma$ is frozen, gradients update only the backbone $G_\theta$, recalibrating it to predict the residual dynamics at reference condition $\mathbf{s}_0$ once the known first-level effect is accounted for.

For autoregressive emulators (such as 6-hour ACE2 rollouts or PDE neural operators), each step computes $\widehat{\mathbf{x}}_{t+1} = G_\theta(\widehat{\mathbf{x}}_t, \mathbf{s}_0, \mathbf{z}_t) + \Gamma(\mathbf{s}_0, \mathbf{s}'_t)$ and feeds $\widehat{\mathbf{x}}_{t+1}$ back as the next input. Even though $\Gamma$ injects only the instantaneous one-step perturbation, the altered state propagates through the adapted backbone $G_\theta$, allowing moisture, circulation, surface fluxes, and coupled slab-ocean feedbacks to evolve naturally over long horizons.

**4. Formal Causal Identifiability and Lean 4 Verification: Characterizing when observational data plus a local mechanism identify interventions**

Appendix A formalizes ReRoute within an acyclic structural causal model (SCM) and proves causal identifiability of the targeted intervention (Theorem 3.1 / Theorem A.1). Identification rests on four explicit structural assumptions: the complete set of direct children $D$ of source $S$ and their interface response $\Gamma(s_0, \cdot)$ are known; each direct child satisfies a source-additive mechanism $X_j = r_j(X_{\mathbf{pa}(j)\setminus S}, U_j) + \Gamma_j(s_0, S)$ (while allowing arbitrary latent confounding and nonlinear interactions downstream); source exogeneity $U_s \perp U_X$; and a target-determination condition requiring that any two admissible downstream response kernels agreeing $\mu$-almost everywhere under the observed pathway law $\mu$ also agree at the target point $\Gamma_\star = \Gamma(s_0, \bar{s})$.

Under these assumptions, $P(X \mid \operatorname{do}(S = \bar{s}))$ is uniquely identified from $(P_{S,X}, \Gamma(s_0, \cdot))$. The analysis separates target determination into three regimes: positive-mass targets (automatic), in-support $\mu$-null targets (ensured by continuity), and out-of-support targets (requiring structural extrapolation from the admissible response class $\mathfrak{C}$). The entire core identification argument is formalized and machine-checked in Lean 4 (~900 lines across four modules) using mathlib and Causalean.

### Loss & Training
ReRoute fine-tunes the backbone with the standard factual MSE objective:

$$
\mathcal{L}_{\mathrm{train}}(\theta) = \mathbb{E}_{P_{\mathrm{train}}}\!\left[\left\|G_\theta(\mathbf{X}, \mathbf{s}_0, \mathbf{Z}) + \Gamma(\mathbf{s}_0, \mathbf{S}) - \mathbf{Y}\right\|^2\right]
$$

For advection-diffusion, the FNO backbone (4 FNO blocks, 64 hidden channels, 16 Fourier modes per spatial dimension) is fine-tuned with a 10-step autoregressive objective and evaluated over 100-step rollouts (10× the fine-tuning horizon). For climate emulation, both pretrained ACE2 backbones (ACE2S-SHiELD+$_{\text{no-RC}}$ and ACE2-ERA5) are fine-tuned on two NVIDIA A100 GPUs in under 24 hours of wall-clock time; ACE2-ERA5 uses 2-step autoregressive MSE, AdamW (learning rate $2\times 10^{-6}$, zero weight decay, linear warmup from 0.1× to 1× over 60 steps, batch size 4), and exponential moving average (EMA) weights for validation. On the controlled SHiELD benchmark, ReRoute cuts adaptation compute by 18× compared to retraining ACE2S-SHiELD+ on additional random-$\mathrm{CO}_2$ simulations (excluding the substantial cost of generating those simulations).

## Key Experimental Results

### Main Results
Table 1 summarizes channel-averaged normalized spatial RMSE ($\alpha$, lower is better) for ACE2S-SHiELD+$_{\text{no-RC}}$ across four forcing regimes, together with held-out 2001–2010 tropical cyclone frequency for ACE2-ERA5 tracked with TempestExtremes v2.1 (closer to ERA5's 40.3 cyclones/yr is better).

| Benchmark & Regime | Metric | Ours (ReRoute) | Baseline (Pretrained) | Gain / Change |
|---|---|---|---|---|
| ACE2S-SHiELD+ AMIP factual (2012–2020, 5 runs) | Aggregate error $\alpha$ ↓ | **0.0327** | 0.0359 | ↓ 8.9% |
| ACE2S-SHiELD+ Fixed-$\mathrm{CO}_2$ mild shift (1979–2020, 5 runs) | Aggregate error $\alpha$ ↓ | 0.0330 | **0.0311** | Comparable (+0.0019) |
| ACE2S-SHiELD+ Abrupt-$4\times\mathrm{CO}_2$ coupled shift (36 members) | Aggregate error $\alpha$ ↓ | **0.1324 ± 0.0101** | 0.1619 ± 0.0116 | **↓ 18.2%** |
| ACE2S-SHiELD+ Held-out random-$\mathrm{CO}_2$ shift (5 runs) | Aggregate error $\alpha$ ↓ | **0.0775** | 0.1135 | **↓ 31.8%** |
| ACE2-ERA5 Tropical cyclone climatology (2001–2010) | Cyclones / yr (ERA5=40.3) | **43.6 / yr** | 49.8 / yr | 65.3% less bias |

Table 2 reports 100-step counterfactual-response RMSE ($\mathcal{E}_{\mathrm{cf}}$, which subtracts shared factual/counterfactual errors to directly measure intervention accuracy) on the controlled 2D advection-diffusion system ($r = 0.989$ training correlation).

| Evaluation Subset (100-step rollout) | Metric | ReRoute Joint $(c,D)$ | ReRoute $D$-only | Pretrained FNO | Best Reduction |
|---|---|---|---|---|---|
| Mean over 380 far-from-diagonal parameter pairs | $\mathcal{E}_{\mathrm{cf}}$ ↓ | **0.0082** | 0.0130 | 0.0784 | **↓ 89.6%** |
| Representative OOD point ($c=0.5, D=0.018$) | $\mathcal{E}_{\mathrm{cf}}$ ↓ | **0.0079** | 0.0108 | 0.1182 | **↓ 93.3%** |

### Ablation Study
Table 3 compares single-variable versus joint multi-variable rerouting in advection-diffusion alongside the qualitative fixed-$\mathrm{CO}_2$ diagnostic on real-world ERA5 reanalysis.

| Config / Variant | Key Metric | Note |
|---|---|---|
| FNO Baseline (no rerouting) | 100-step mean $\mathcal{E}_{\mathrm{cf}} = 0.0784$ | Large spatially coherent errors off the training diagonal |
| ReRoute on diffusivity $D$ only | 100-step mean $\mathcal{E}_{\mathrm{cf}} = 0.0130$ | 83.4% error drop, but backbone still extrapolates advection $c$ |
| ReRoute jointly on $(c, D)$ | 100-step mean $\mathcal{E}_{\mathrm{cf}} = 0.0082$ | 89.6% error drop; lowest error across the full parameter grid |
| ACE2-ERA5 fixed-1940 $\mathrm{CO}_2$ (81-yr rollout) | Global $\Delta T_{2m}$ response | Baseline shows widespread spurious cooling; ReRoute restores SST/sea-ice-driven warming |

### Key Findings
- **Gains grow monotonically with distribution shift severity**: ReRoute preserves or slightly improves skill under standard AMIP and mild fixed-$\mathrm{CO}_2$ shifts, while delivering 18.2% and 31.8% error reductions under severe abrupt-$4\times\mathrm{CO}_2$ and random-$\mathrm{CO}_2$ interventions that break historical SST–$\mathrm{CO}_2$ correlations.
- **Improvements reflect field-level accuracy and persist far past the training horizon**: Local spatial residuals shrink by over an order of magnitude rather than canceling across space, and 10-step fine-tuning sustains low error across 100-step rollouts (10× longer).
- **Joint multi-control rerouting outperforms single-variable rerouting**: Rerouting $D$ alone already cuts error by 83.4%, yet leaving $c$ in the backbone still forces correlated extrapolation; jointly rerouting $(c, D)$ reduces error further to 0.0082.
- **Effective disentanglement on real-world reanalysis without counterfactual labels**: On ERA5, where randomized $\mathrm{CO}_2$ simulations cannot exist, ReRoute substantially eliminates spurious land and high-latitude cooling under fixed $\mathrm{CO}_2$ and simultaneously brings held-out tropical cyclone climatology closer to ERA5.

## Highlights & Insights
- **Lightweight adaptation using only a local first-level interface**: Rather than requiring full governing equations (like PINNs) or expensive controlled simulations, ReRoute injects only the well-understood entry pathway of the queried driver and lets the pretrained backbone retain all complex downstream feedbacks from factual data.
- **End-to-end rigor from SCM theory to Lean 4 verification**: Instead of treating residual pathway injection as a heuristic, the paper establishes explicit causal identification conditions and machine-checks the core proof (~900 lines of Lean 4 with mathlib and Causalean), making the extrapolation assumptions transparent.
- **Broad cross-domain transferability**: Any scientific emulator with correlated drivers and a known first-level entry law—such as separating catalyst-to-reactant ratios in chemistry or macronutrient composition in nutrition—can adopt the same clamp-reroute-finetune recipe without collecting new interventional datasets.

## Limitations & Future Work
- **Theory lags behind empirical extensions**: The formal identifiability proof currently covers a single targeted variable with a state-independent additive pathway, leaving state-dependent pathways and jointly rerouted multi-variable controls theoretically open despite strong empirical performance in advection-diffusion.
- **Sensitivity to pathway misspecification**: ReRoute assumes near-exact knowledge of the first-level entry pathway and completeness of its direct children; in domains where the entry mechanism is only roughly known, pathway bias could limit or distort adaptation.
- **Missing quantitative robustness analysis under noisy pathways**: The experiments use either an exact analytical PDE update or a well-established offline RRTMG linearization; systematically testing controlled perturbations to $\Gamma$ and extending the formal theory to state-dependent multi-control pathways are natural next steps.

## Related Work & Insights
- **vs Controlled-Simulation Augmentation (Clark et al. 2026, ACE2-SOM)**: Controlled augmentation generates random-$\mathrm{CO}_2$ physics runs to decorrelate SST and $\mathrm{CO}_2$ in data, requiring simulator access and heavy compute while remaining unusable on ERA5 reanalysis. ReRoute substitutes an offline radiative pathway for controlled runs, cutting fine-tuning compute by 18× and working directly on historical reanalysis.
- **vs Physics-Informed & Hybrid Modeling (Raissi et al. 2019, PINO, hard-constrained climate models)**: Hybrid and physics-informed approaches typically encode full PDEs or global conservation laws into architectures or losses. ReRoute adopts a localized, query-specific form of mechanistic extrapolation that plugs into existing pretrained emulators with minimal architectural change.
- **vs Causal Representation Learning & Invariance (Schölkopf et al. 2021, Yao et al. 2025)**: Invariance-based causal methods aim to learn general representations that transfer across arbitrary distribution shifts, often demanding multi-environment data. ReRoute trades broad shift-invariance assumptions for a narrower, testable domain assumption about how a specific queried driver enters the system.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Combines reference clamping, first-level mechanistic rerouting, and Lean 4 machine-checked causal identification to address a core bottleneck in scientific emulators.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Spans exact-truth PDE rollouts, coupled climate interventions, and real-world ERA5 reanalysis; adding a pathway-misspecification sensitivity study would make it even stronger.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, restrained notation, tight alignment between theory and experiments, and thorough reproducibility appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers an 18× compute reduction with zero controlled intervention data, offering an immediately practical tool for climate and broader AI-for-Science emulators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Matching without Group Barrier for Heterogeneous Treatment Effect Estimation](../../ICLR2026/causal_inference/matching_without_group_barrier_for_heterogeneous_treatment_effect_estimation.md)
- [\[ICLR 2026\] Designing Time Series Experiments in A/B Testing with Transformer Reinforcement Learning](../../ICLR2026/causal_inference/designing_time_series_experiments_in_ab_testing_with_transformer_reinforcement_l.md)
- [\[ICLR 2026\] CaTs and DAGs: Integrating Directed Acyclic Graphs with Transformers for Causally Constrained Predictions](../../ICLR2026/causal_inference/cats_and_dags_integrating_directed_acyclic_graphs_with_transformers_for_causally.md)
- [\[AAAI 2026\] Learning Subgroups with Maximum Treatment Effects without Causal Heuristics](../../AAAI2026/causal_inference/learning_subgroups_with_maximum_treatment_effects_without_causal_heuristics.md)
- [\[ICML 2025\] Position: Causal Machine Learning Requires Rigorous Synthetic Experiments for Broader Adoption](../../ICML2025/causal_inference/position_causal_machine_learning_requires_rigorous_synthetic_experiments_for_bro.md)

</div>

<!-- RELATED:END -->
