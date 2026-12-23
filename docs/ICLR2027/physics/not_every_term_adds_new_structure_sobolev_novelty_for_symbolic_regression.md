---
title: >-
  [Paper Note] Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression
description: >-
  [ICLR 2027][Physics & Scientific Computing][Symbolic Regression] Introduces Sobolev Novelty, a candidate-internal term-level structural independence metric with a tuning-free threshold that consistently improves search-based, LLM-guided, and generative symbolic regression as well as turbulence closure discovery.
tags:
  - ICLR 2027
  - "Physics & Scientific Computing"
  - Symbolic Regression
  - Sobolev Space
  - Scientific Discovery
date: 2026-12-19
content_hash: d9fe985e352a8300
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression/) for clean math rendering, diagrams, and cross-venue search.

# Not Every Term Adds New Structure: Sobolev Novelty for Symbolic Regression

**Conference**: ICLR 2027  
**arXiv**: [2609.32597](https://arxiv.org/abs/2609.32597)  
**OpenReview**: [https://openreview.net/forum?id=ZHTY2bR0ee](https://openreview.net/forum?id=ZHTY2bR0ee)  
**Area**: Physics & Scientific Computing  
**Keywords**: Symbolic Regression, Sobolev Space, Structural Independence, Scientific Discovery, Turbulence Modeling  
**Web**: [https://en.papernotes.org/ICLR2027/physics/not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression/](https://en.papernotes.org/ICLR2027/physics/not_every_term_adds_new_structure_sobolev_novelty_for_symbolic_regression/)  

## TL;DR
This paper introduces **Sobolev Novelty**, a candidate-internal measure of term-level structural independence based on leave-one-term-out reconstruction residuals over function values and exact first-order derivatives, along with a tuning-free threshold $\tau_{\mathrm{id}}=1/\sqrt{10}$ that acts as a lightweight plug-in to boost GP, MCTS, LLM-guided search, generative pretraining, and coupled turbulence closure discovery.

## Background & Motivation
Symbolic regression (SR) searches jointly over discrete symbolic expressions and continuous numerical constants to uncover compact, interpretable equations from data. Across evolutionary search (GP), Monte Carlo tree search (MCTS), reinforcement learning (e.g., DSR), pretrained generative Transformers (e.g., E2ESR), and LLM-driven search (e.g., LLM-SR, IGSR), existing pipelines rely almost exclusively on **expression-level** objectives such as fitting error and tree complexity. While these global criteria indicate how accurately and concisely a candidate fits the observations, they reveal little about whether an individual additive term contributes genuinely distinct structure or merely overlaps with what the remaining terms can already represent.

For scientific discovery, overlapping terms pose a deeper issue than syntactic bloat. When multiple terms exhibit similar values and local variation over the observed domain, their coefficients can compensate for one another without noticeably altering the overall output, rendering the physical attribution of individual terms unstable and poorly identifiable. An empirical audit on 133 SRBench white-box scientific equations exposes a stark divide: at the paper's theory-calibrated threshold, 92.6% of terms in ground-truth equations exhibit sufficient structural independence, whereas expressions discovered by 15 representative SR methods (even when restricted to high-accuracy solutions with $R^2 \ge 0.8$) average only 38.3%—a 54.3 percentage-point gap.

The key opportunity lies in the analytic form of symbolic terms: exact first-order input derivatives can be evaluated directly on observed inputs without knowing the ground truth or differentiating noisy target labels. **Core idea: represent each additive term by an empirical first-order Sobolev signature combining its values and exact input gradients, define Sobolev Novelty as the normalized leave-one-term-out reconstruction residual, and derive a tuning-free threshold $\tau_{\mathrm{id}}=1/\sqrt{10}$ from attribution-stability bounds to guide search, LLM feedback, and pretraining data curation.**

## Method

### Overall Architecture
Given a candidate equation decomposed into additive terms $s(x)=\sum_{i=1}^{m} b_i \phi_i(x)$ and observed inputs $X$, the method first evaluates each term's function values and exact first-order input gradients to form an empirical Sobolev signature. It then solves a leave-one-term-out least-squares reconstruction for every term to obtain a bounded novelty score $\nu_i \in [0,1]$, flags redundant terms via the theory-calibrated threshold $\tau_{\mathrm{id}}=1/\sqrt{10}$, and feeds this term-level structural signal into diverse SR workflows—ranging from evolutionary archive screening and MCTS reranking to natural-language LLM feedback and pretraining rejection sampling.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Candidate equation & inputs X"] --> B["Empirical Sobolev Signature<br/>stack values & exact 1st-order gradients"]
    B --> C["Leave-One-Term-Out Novelty<br/>normalized projection residual ν_i"]
    C --> D["Theory-Calibrated Threshold<br/>tuning-free τ_id = 1/√10 criterion"]
    D -->|GP / MCTS / IGSR / E2ESR| E["Multi-Paradigm Plug-In Integration<br/>archive·reranking·LLM feedback·filtering"]
    E --> F["Structurally identifiable equations"]
```

### Key Designs

**1. Empirical Sobolev Signature: jointly encoding function values and exact first-order gradients**

Relying solely on function values at sampled points can fail to separate terms that agree pointwise yet differ in local variation. Because candidate terms are explicit symbolic expressions, their exact gradients with respect to the inputs can be computed analytically via the chain rule without estimating derivatives of the unknown target. For $N$ observed inputs of dimension $d$, the method concatenates each term's value vector and vectorized gradient matrix, scaled by the candidate's own root-mean-square output $\sigma_s = (N^{-1}\sum_{n=1}^{N} s(x_n)^2)^{1/2}$:

$$\Psi_X(\phi_i) = \frac{1}{\sigma_s} \left[ \sqrt{\frac{\lambda_0}{N}}\,\phi_i(X),\; \sqrt{\frac{\lambda_1}{Nd}}\,\operatorname{vec}\!\left(\nabla_x \phi_i(X)\right) \right]$$

with default weights $\lambda_0 = \lambda_1 = 1$. This $N(d+1)$-dimensional representation induces an empirical first-order Sobolev inner product and seminorm, enforcing a strict notion of redundancy: a term is deemed reconstructible only when a single linear combination of the remaining terms simultaneously matches both its observed values and its local slopes.

**2. Leave-One-Term-Out Novelty: quantifying the residual behavior outside the remaining span**

If term $\phi_i$ is removed and the outer linear coefficients of the remaining terms are refitted, any behavior reproducible by their span can be absorbed through coefficient adjustment. Sobolev Novelty therefore measures the normalized component of $\phi_i$ that lies orthogonal to the span of the remaining term signatures $\Psi_{-i}$:

$$\nu_i = \min_{c \in \mathbb{R}^{m-1}} \frac{\|\Psi_X(\phi_i) - \Psi_{-i} c\|_2}{\|\Psi_X(\phi_i)\|_2} = \frac{\|(I - P_{-i})\Psi_X(\phi_i)\|_2}{\|\Psi_X(\phi_i)\|_2}$$

Computed via rank-revealing least squares without forming the projection matrix $P_{-i}$ explicitly, the score satisfies $0 \le \nu_i \le 1$, where values near zero indicate near-complete overlap and $\nu_i = 1$ denotes orthogonality (with single-term expressions assigned $\nu_1=1$). Crucially, the metric is entirely candidate-internal and requires neither target labels nor ground-truth equations. The authors also prove that the exact Sobolev deletion-and-refit cost of removing term $i$ equals $|b_i|\|\phi_i\|_{S,X}\nu_i$, cleanly separating relative reconstructibility from absolute deletion magnitude.

**3. Theory-Calibrated Threshold: anchoring a tuning-free criterion via projection energy and attribution stability**

To turn the continuous score into a principled decision rule without dataset- or algorithm-specific tuning, the authors normalize each nonzero signature into $u_i$ and form the normalized Gram matrix $G = U^\top U$. Under full column rank, they establish an exact identity linking two complementary viewpoints:

$$\nu_i^2 = \|u_i\|_2^2 - \|P_{-i} u_i\|_2^2 = (G^{-1})_{ii}^{-1}$$

From the **projection perspective**, $\nu_i^2$ is the fraction of term $i$'s empirical Sobolev energy lying outside the remaining span. From the **explanation stability perspective**, the authors prove that the worst-case amplification factor $\kappa_i$ of term $i$'s attributed contribution under small perturbations to the equation's values and gradients satisfies $\kappa_i^2 = (G^{-1})_{ii} = 1/\nu_i^2$. Requiring the squared attribution sensitivity to stay within one order of magnitude of the orthogonal baseline ($\kappa_i^2 \le 10$) immediately yields $\tau_{\mathrm{id}} = 1/\sqrt{10} \approx 0.3162$, which equivalently ensures that every qualified term retains at least 10% independent Sobolev energy.

**4. Multi-Paradigm Plug-In Integration: guiding search, LLM generation, pretraining, and physical closure discovery**

Sobolev Novelty integrates lightly into diverse SR pipelines while preserving each backbone's original predictive objective. In **GP (SN-GP)**, a cross-generation structural archive prioritizes terms by their Sobolev projection residuals relative to retained terms and merges Sobolev-guided and fit-guided recombinations. In **MCTS (SN-MCTS)**, up to 64 candidates selected by the base accuracy-complexity score $R_{\mathrm{base}}$ are reranked using $R_{\mathrm{SN}}(s) = R_{\mathrm{base}}(s) - \frac{0.01}{m}\sum_{i=1}^{m}[\max(0, 1 - \nu_i/\tau_{\mathrm{id}})]^2$, paired with at most one conservative deletion of the low-novelty term ($\nu_i < \tau_{\mathrm{id}}$) having the smallest independent contribution $|b_i|\nu_i\|\Psi_X(\phi_i)\|_2$ when $R_{\mathrm{base}}$ does not decrease. In **IGSR (SN-IGSR)**, the validation objective and tree scoring remain untouched; instead, up to three low-novelty terms and two high-novelty reference terms are translated into natural-language prompt feedback before the LLM proposes new terms. In **E2ESR (SN-filtered)**, formula-level rejection sampling accepts single-term formulas directly and retains multi-term formulas only if $\min_i \nu_i > \tau_{\mathrm{id}}$, leaving architecture, loss, and inference unchanged. In tensor-basis turbulence closure search (**SN-DSRRANS**), among candidate terms achieving at least 94% of the best step-wise squared-error reduction, the one with the highest conditional Sobolev Novelty is selected.

## Key Experimental Results

### Main Results

Across the 133 white-box scientific equation tasks (119 Feynman + 14 Strogatz) and 122 black-box regression tasks in SRBench, Sobolev Novelty improves mean $R^2$ across all three search paradigms (IGSR is evaluated only on black-box tasks to avoid LLM pretraining contamination):

| Benchmark | Method | Mean $R^2$ $\uparrow$ | Complexity $\downarrow$ | Mean SN $\uparrow$ | Rel. Change ($R^2$ / Complexity) |
|-----------|--------|-----------------------|-------------------------|--------------------|----------------------------------|
| SRBench White-Box (133) | GP | 0.9652 | 18.421 | 0.6647 | — |
| SRBench White-Box (133) | **SN-GP** | **0.9960** | **16.485** | **0.7790** | **+3.19% / -10.51%** |
| SRBench White-Box (133) | MCTS | 0.9229 | 18.109 | 0.7790 | — |
| SRBench White-Box (133) | **SN-MCTS** | **0.9356** | **17.549** | **0.7845** | **+1.38% / -3.09%** |
| SRBench Black-Box (122) | GP | 0.7194 | 33.733 | 0.5269 | — |
| SRBench Black-Box (122) | **SN-GP** | **0.7298** | 35.440 | **0.5907** | **+1.45% / +5.06%** |
| SRBench Black-Box (122) | MCTS | 0.5457 | 38.301 | 0.5677 | — |
| SRBench Black-Box (122) | **SN-MCTS** | **0.5833** | **37.060** | **0.5796** | **+6.89% / -3.24%** |
| SRBench Black-Box (122) | IGSR | 0.5640 | 6.000 | 0.1908 | — |
| SRBench Black-Box (122) | **SN-IGSR** | **0.6474** | **5.992** | **0.4218** | **+14.79% / -0.13%** |

For generative pretraining with E2ESR (35M accepted-sample budget, averaged over 3 runs on the 133 white-box tasks), applying Sobolev Novelty rejection sampling (`SN-filtered`) alone lifts final mean $R^2$ from **0.497** (`Random`) to **0.712** (+0.215 absolute, **+43.3%** relative), far ahead of `PhyE2E` (**0.350**).

In periodic-hill turbulence modeling ($Re_H=5600, \alpha=0.8$), embedding discovered constitutive closures into a coupled RANS solver yields substantially lower a posteriori errors ($\Delta$ relative to DNS):

| Method | Reattachment Point $x/H$ ($\Delta$) | Max Recirculation Vel. $U_x$ ($10^{-3}\,\mathrm{m/s}$, $\Delta$) | Error Reduction vs. Base |
|--------|-------------------------------------|--------------------------------------------------------------------|--------------------------|
| DNS (Reference) | 5.28 | 7.39 | — |
| Standard RANS | 7.36 ($\Delta\,2.08$) | 5.81 ($\Delta\,1.58$) | — |
| DSRRANS | 7.19 ($\Delta\,1.91$) | 9.91 ($\Delta\,2.52$) | — |
| **SN-DSRRANS** | **4.75 ($\Delta\,0.53$)** | **7.01 ($\Delta\,0.38$)** | **-72.3% / -84.9%** |
| MCTS | 4.43 ($\Delta\,0.85$) | 9.20 ($\Delta\,1.81$) | — |
| **SN-MCTS** | **4.49 ($\Delta\,0.79$)** | **8.10 ($\Delta\,0.71$)** | **-7.1% / -60.8%** |

### Ablation Study

Appendix F ablates the first-order gradient block in `SN-MCTS` under an identical wall-clock search budget, comparing full `SN-MCTS` against value-only projection guidance (`w/o first derivatives`):

| Config | Mean Test NMSE $\downarrow$ | Mean SN Calls / Run $\uparrow$ | Note |
|--------|-----------------------------|--------------------------------|------|
| Full SN-MCTS (values + 1st derivatives) | **0.0644** | 5229.4 | retains 90.7% throughput with lower error |
| w/o first derivatives (values only) | 0.0723 | **5766.5** | NMSE increases by 12.3% without gradients |

### Key Findings
- **A wide structural novelty gap across existing SR methods**: On the 133 white-box tasks, 87 of 94 (92.6%) multi-term ground-truth terms pass $\nu_i > \tau_{\mathrm{id}}$, compared to a 38.3% macro-average across 15 SR methods; accurate methods like Operon (10.5%), SBP-GP (8.0%), and AIFeynman2 (7.3%) still exhibit severe term-level redundancy.
- **First-order derivatives pay off at modest compute cost**: Removing analytic gradients raises mean test NMSE by 12.3% (0.0644 to 0.0723), while computing them reduces fixed-budget SN call throughput by only 9.3% (5766.5 to 5229.4).
- **Natural-language structural feedback works without numeric rewards**: Translating novelty profiles into prompt diagnostics in SN-IGSR improves black-box mean $R^2$ by 14.79% and more than doubles mean SN (0.1908 to 0.4218) while keeping expression complexity virtually unchanged (6.000 to 5.992).
- **Stronger system-level physical fidelity in coupled simulation**: Even domain-agnostic SN-MCTS outperforms both standard RANS and the turbulence-specific DSRRANS on both periodic-hill observables, while SN-DSRRANS eliminates the spurious upper-channel high-velocity band produced by DSRRANS.

## Highlights & Insights
- **Candidate-internal analytic differentiation avoids noisy target derivatives**: Unlike derivative-based training schemes that require ground-truth target slopes, Sobolev Novelty differentiates only the explicit symbolic candidate terms, making it completely self-contained and applicable to arbitrary regression datasets.
- **Unifying projection geometry and coefficient identifiability**: Connecting $\nu_i^2$ directly to $(G^{-1})_{ii}^{-1}$ turns term redundancy into a crisp worst-case perturbation bound, yielding the tuning-free threshold $\tau_{\mathrm{id}}=1/\sqrt{10}$ that aligns with 92.6% of benchmark scientific equation terms.
- **Transferable data-curation signal for synthetic pretraining**: Filtering random formulas solely by $\min_i \nu_i > \tau_{\mathrm{id}}$ delivers a +43.3% relative $R^2$ gain for E2ESR without modifying architecture or inference, suggesting a direct recipe for cleaning synthetic corpora in neural operators and symbolic foundation models.

## Limitations & Future Work
- **Restricted to top-level additive decompositions**: Terms are extracted by distributing multiplication over addition without expanding powers, nested nonlinear functions, or trigonometric identities, leaving inner structural redundancy unmeasured.
- **First-order scope and weight sensitivity**: The study fixes $\lambda_0=\lambda_1=1$ with first-order derivatives only; higher-order Sobolev extensions for curvature-sensitive physical laws and sensitivity to value-versus-gradient weighting remain unexplored.
- **Noise robustness and complexity trade-offs**: White-box search benchmarks are evaluated under noise-free settings without a systematic sweep across observation noise levels, and SN-GP incurs a slight complexity increase (+5.06%) on black-box tasks.

## Related Work & Insights
- **vs IGSR (Saveliev et al., 2026)**: IGSR scores terms by validation error drop ($\Delta\mathrm{MSE}$) upon deletion to measure predictive usefulness; Sobolev Novelty measures whether a term's value-and-gradient behavior is already spanned by the rest of the expression, providing an orthogonal signal that boosts IGSR when combined.
- **vs EIC (Yu et al., 2025b) & PiT-PO (Wang et al., 2026)**: EIC gauges numerical stability via rounding-error propagation and PiT-PO penalizes tokens based on small fitted coefficients; Sobolev Novelty directly quantifies joint value-gradient linear reconstructibility with an explicit attribution-sensitivity guarantee.
- **vs Sobolev Training (Czarnecki et al., 2017)**: Sobolev Training supervises neural networks using target or teacher derivatives; this work repurposes empirical Sobolev geometry as an unsupervised, candidate-internal diagnostic for symbolic expressions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces a clean geometric perspective on term-level identifiability in symbolic regression, rigorously linking projection residuals to attribution sensitivity and a tuning-free threshold.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers a 15-method structural audit, three search paradigms, generative pretraining curation, a fixed-budget derivative ablation, and coupled RANS turbulence discovery.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, intuitive explanations backed by self-contained proofs, and transparent implementation details across all appendices.
- Value: ⭐⭐⭐⭐⭐ A lightweight, label-derivative-free plug-in that delivers consistent gains across search-based, LLM-driven, and pretrained SR pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SCENT: Aligning Mass Spectra with Molecular Structure for Olfactory Perception](scent_aligning_mass_spectra_with_molecular_structure_for_olfactory_perception.md)
- [\[CVPR 2026\] EHETM: High-Quality and Efficient Turbulence Mitigation with Events](../../CVPR2026/physics/high-quality_and_efficient_turbulence_mitigation_with_events.md)
- [\[CVPR 2026\] Continuous Exposure-Time Modeling for Realistic Atmospheric Turbulence Synthesis](../../CVPR2026/physics/continuous_exposure-time_modeling_for_realistic_atmospheric_turbulence_synthesis.md)
- [\[CVPR 2026\] NESTOR: A Nested MOE-based Neural Operator for Large-Scale PDE Pre-Training](../../CVPR2026/physics/nestor_a_nested_moe-based_neural_operator_for_large-scale_pde_pre-training.md)

</div>

<!-- RELATED:END -->
