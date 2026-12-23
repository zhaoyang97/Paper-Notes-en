---
title: >-
  [Paper Note] Understanding Mamba-3 through Oscillatory Dynamics
description: >-
  [ICLR 2027][Interpretability][Oscillatory Dynamics] Interprets Mamba-3's input-dependent rotations as underdamped second-order dynamics, showing via damping-regime ablations, from-scratch pretraining, and phase interventions how oscillation improves state tracking and long-context language modeling.
tags:
  - ICLR 2027
  - Interpretability
  - State Space Models
  - Mamba-3
  - Oscillatory Dynamics
date: 2026-12-19
content_hash: 333a757f5af63a26
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/) for clean math rendering, diagrams, and cross-venue search.

# Understanding Mamba-3 through Oscillatory Dynamics

**Conference**: ICLR 2027  
**arXiv**: [2610.13341](https://arxiv.org/abs/2610.13341)  
**OpenReview**: [https://openreview.net/forum?id=UYCXBMnJQj](https://openreview.net/forum?id=UYCXBMnJQj)  
**Code**: [https://shutian-liang.github.io/oscillationmamba/](https://shutian-liang.github.io/oscillationmamba/)  
**Area**: Interpretability  
**Keywords**: State Space Models, Mamba-3, Oscillatory Dynamics, Underdamped Systems, Long-Context Modeling  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/](https://en.papernotes.org/ICLR2027/interpretability/understanding_mamba-3_through_oscillatory_dynamics/)  

## TL;DR
This paper interprets Mamba-3's input-dependent rotary state transitions as underdamped second-order oscillatory dynamics, demonstrating through controlled damping-regime comparisons, from-scratch pretraining, and causal phase interventions that learned phase drives state tracking and improves long-context language modeling by moderating constructive state accumulation and maintaining write-read phase consistency.

## Background & Motivation
Selective state-space models (SSMs) process sequences in linear time with constant-memory autoregressive inference, offering an efficient alternative to Transformer attention. In Mamba-1 and Mamba-2, state evolution is governed by input-dependent multiplicative decay—diagonal per-coordinate decay in Mamba-1 and head-shared scalar decay in Mamba-2—so homogeneous propagation scales state magnitude while leaving its direction unchanged. Mamba-3 introduces complex-valued transitions with input-dependent rotations (implemented via data-dependent rotary embeddings), rotating two-dimensional state pairs alongside decay so that homogeneous trajectories spiral rather than purely shrink.

Yet what these learned rotations actually contribute beyond state retention—especially over long contexts—has remained unclear. Simply attributing Mamba-3's gains to extra parameterization or two-dimensional state coupling cannot separate the computational role of oscillation from non-oscillatory second-order coupling, nor does it explain how learned phase shapes hidden-state computation inside pretrained language models.

This paper takes a dynamical-systems approach, mapping Mamba-3's discrete decay-rotation update exactly onto a continuous-time second-order linear system that naturally lies in the underdamped oscillatory regime. Placing underdamped, critically damped, and overdamped dynamics inside a single controlled parameterization—paired with from-scratch language-model pretraining and causal phase interventions on pretrained checkpoints—allows the authors to isolate the functional role of oscillation. **Core idea: interpret Mamba-3's input-dependent rotations as underdamped second-order oscillatory dynamics, showing that learned phase preserves non-collapsing 2D state geometry for state tracking while moderating constructive history-update accumulation and enforcing write-read phase consistency for long-context language modeling.**

## Method

### Overall Architecture
Rather than proposing a new sequence architecture, the paper builds a four-stage analytical and empirical pipeline: mapping Mamba-3's decay-rotation recurrence to second-order underdamped dynamics, performing controlled spectral and state-tracking comparisons across damping regimes, executing causal phase interventions on pretrained language models, and diagnosing hidden-state accumulation alongside write-read phase alignment. The same homogeneous dynamical lens is then extended to linear-attention models such as DeltaNet, Gated DeltaNet, KDA, Complex KDA, and Momentum DeltaNet (MDN).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Mamba-3 Discrete Transition<br/>Decay ρ_t × Input-Dependent Rotation R(θ_t)"] --> B["Underdamped Second-Order Reparameterization<br/>Continuous-time 2nd-order ODE with ω_0 and ζ"]
    B --> C["Damping-Regime Spectral Geometry & Controlled Comparison<br/>Unify under/critical/overdamped via κ_t on state tracking"]
    C --> D["Causal Phase Interventions in Pretrained Models<br/>Layer-window ablation & phase removal/reversal/shuffle"]
    D --> E["Recurrent State Accumulation & Write-Read Phase Consistency Analysis<br/>Measure cosine alignment, RMS norm & B/C phase matching"]
    E --> F["Dynamical Insights & Linear-Attention Extension"]
```

### Key Designs

**1. Underdamped Second-Order Reparameterization: casting Mamba-3's decay-rotation transition into canonical damped oscillator theory**

To clarify the dynamical role of complex rotations, the authors analyze homogeneous propagation of a two-dimensional rotary state pair over a step $\Delta_t$, $z_{t+1}=\rho_t R(\theta_t)z_t$. Defining the decay rate $a_t=-\log\rho_t/\Delta_t$ and angular frequency $\nu_t=\theta_t/\Delta_t$, this discrete update is the exact matrix exponential flow of the continuous generator $A_t^{\mathrm{rot}}=-a_t I+\nu_t J$ (where $J^2=-I$). Eliminating the auxiliary coordinate from the coupled first-order system yields a canonical damped second-order ODE for the primary state coordinate:

$$\ddot{H}+2a\dot{H}+(a^2+\nu^2)H=0,\qquad \omega_0=\sqrt{a^2+\nu^2},\quad \zeta=\frac{a}{\sqrt{a^2+\nu^2}}$$

Whenever $a>0$ and $\nu\neq 0$, the damping ratio strictly satisfies $0<\zeta<1$, placing Mamba-3 squarely in the underdamped oscillatory regime: decay sets the damping envelope while learned phase governs oscillation frequency $|\nu|$ and rotation direction. In Appendix A, the authors apply the same frozen-interval analysis to Linear Attention, DeltaNet, Gated DeltaNet, KDA, Complex KDA, and MDN, showing that the first four exhibit purely non-oscillatory decay whereas Complex KDA and MDN can admit underdamped oscillatory modes under appropriate gating.

**2. Damping-Regime Spectral Geometry & Controlled Comparison: isolating oscillation from generic second-order state coupling**

Simply removing rotation from Mamba-3 confounds oscillatory dynamics with two-dimensional state coupling. To separate the two, the authors introduce a modal control parameter $\kappa_t$ around the shared spectral center $-a_t$:

$$A_t(\kappa_t)=\begin{bmatrix}0 & 1 \\ -(a_t^2-\kappa_t) & -2a_t\end{bmatrix},\qquad \lambda_\pm = -a_t \pm \sqrt{\kappa_t}$$

Holding state dimension, step sizes, and input-readout projections identical, $\kappa_t=-\nu_t^2<0$ recovers Mamba-3's underdamped regime, $\kappa_t=0$ yields critical damping, and $0<\kappa_t<a_t^2$ yields overdamping. Spectral persistence analysis at fixed natural frequency $\omega_0$ reveals why these regimes behave so differently: overdamped propagation suffers asymptotic mode collapse as the fast real mode vanishes relative to the slow one; critical damping exhibits the fastest exponential attenuation and collapses asymptotically to a rank-one operator; only underdamped dynamics maintain two equally decaying conjugate modes ($|\mu_+|=|\mu_-|=e^{-a\Delta}$), preserving relative 2D lengths and angles under a shared radial decay.

**3. Causal Phase Interventions in Pretrained Models: probing task sensitivity and long-context reliance on learned phase**

To test which language capabilities genuinely depend on learned rotations, the authors design two suites of causal interventions on official pretrained 1.5B Mamba-3 SISO and MIMO models. First, following layer-window ablation protocols, they zero out rotation angles across contiguous layer windows of varying depth and width, contrasting factual recall on Relation against discourse-dependent prediction on LAMBADA to establish whether oscillation is preferentially recruited for contextual integration.

Second, on long-context PG-19 windows up to 64K tokens, they perturb phase while holding radial decay fixed via three interventions: phase shuffle (permuting phase increments across rotary pairs per head and token), phase removal (zeroing all angles), and phase reversal (negating all phase increments), benchmarked against decay permutation (cyclically permuting decay coefficients across heads within each layer while preserving phases). This disentangles the necessity of phase presence, pair-specific phase assignment, and rotation sign.

**4. Recurrent State Accumulation & Write-Read Phase Consistency Analysis: uncovering how rotation regulates memory writing and retrieval**

To explain why phase removal triggers severe long-context perplexity collapse, the authors examine how rotation shapes the combination of retained history and incoming updates in $S_t=\alpha_t S_{t-1}+U_t$. They measure the Frobenius cosine similarity between propagated history and incoming writes alongside the recurrent state's RMS norm. Under constant forcing, a rotating scalar recurrence converges to $\|z_\infty\|=\|u\|/|1-\rho e^{i\theta}|$ instead of $\|u\|/(1-\rho)$: even when radial retention $\rho\approx 1$, nonzero phase prevents repeated collinear addition and bounds state growth through the complex gap $|1-\rho e^{i\theta}|$.

Finally, to test whether writing ($B$) and readout ($C$) require compatible phase coordinates, the authors run 64K PG-19 windows with native phase up to the final 100 tokens, and then selectively remove rotary transformations from $B$ alone, $C$ alone, or both $B$ and $C$ during those final 100 prediction steps. Comparing single-sided versus joint removal directly isolates the role of write-read phase alignment.

### Loss & Training
The empirical study follows three controlled protocols. For state tracking (Parity, Mod 3, Arithmetic without Brackets), models train for $10^4$ AdamW steps (batch size 256, $d_{\mathrm{model}}=d_{\mathrm{state}}=64$, 1 layer for Parity/Mod 3 and 3 layers for modular arithmetic) with a sequence-length curriculum ramping max length from 40 to 160 and evaluating at length 224; the overdamped variant enforces $0\le\kappa_t<a_t^2$ via $r_t=ca_t\tanh(\nu_t)$. For from-scratch pretraining, Mamba-3 MIMO models at 187M (12 layers, $d_{\mathrm{model}}=768$) and 444M (24 layers, $d_{\mathrm{model}}=1024$) with $d_{\mathrm{state}}=128$, MIMO rank 4, and the Llama-3.1 tokenizer are trained on 100B FineWeb-Edu tokens at 2K context length (BF16 mixed precision, cosine LR schedule), toggling only the rotary channel fraction between $0$ (non-oscillatory) and $0.5$ (oscillatory). Pretrained interventions use official 1.5B SISO/MIMO checkpoints under a windowed PG-19 protocol scoring the final 100 tokens per window (excluding the first 2,000 tokens when computing state statistics).

## Key Experimental Results

### Main Results
On controlled state-tracking benchmarks (evaluated at length 224), underdamped dynamics (Mamba-3) decisively outperform both non-oscillatory second-order regimes and static/absent-rotation baselines:

| Model / Regime | Parity (Scaled Acc %) | Mod 3 (Scaled Acc %) | Arith. w/o Brackets (Scaled Acc %) |
|----------------|-----------------------|----------------------|------------------------------------|
| Mamba-2 | 3.91 | 0.04 | 36.76 |
| Mamba-3 w/o rotation | 3.03 | 0.78 | 48.95 |
| Mamba-3 w/ Static rotation | 4.05 | 0.85 | 25.49 |
| Overdamped | 3.27 | 0.58 | 81.60 |
| Critically Damped | 3.22 | 0.32 | 1.97 |
| **Underdamped (Mamba-3)** | **100.0** | **95.26** | **95.68** |

In from-scratch pretraining on 100B FineWeb-Edu tokens (2K training context), oscillatory models achieve lower validation and LAMBADA perplexity at both scales, with clear downstream improvements on both LongBench-E and standard benchmarks emerging at 444M:

| Params | Dynamics | FW-Edu PPL ↓ | LAMBADA PPL ↓ | LAMBADA Acc ↑ | Standard Avg. ↑ | LongBench-E Avg. ↑ |
|--------|----------|--------------|---------------|---------------|-----------------|--------------------|
| 187M | w/o oscillation | 16.32 | 38.04 | 31.73 | 43.63 | 9.76 |
| 187M | **w/ oscillation** | **16.18** | **32.97** | **33.59** | 43.43 | 9.53 |
| 444M | w/o oscillation | 12.68 | 18.38 | 41.01 | 50.18 | 10.61 |
| 444M | **w/ oscillation** | **12.60** | **17.19** | **42.83** | **51.08** | **13.22** |

On PG-19 length generalization up to 64K tokens, oscillatory models consistently attain lower perplexity at both 187M and 444M, with the gap widening markedly at 16K–64K for 444M. Across four additional datasets evaluated up to 4K context (CodeParrot, MATH-Hard, TriviaQA, SlimPajama), the 444M oscillatory model achieves lower perplexity on all four (and the 187M model on three of four, excluding MATH-Hard).

### Ablation Study
Phase interventions on pretrained 1.5B Mamba-3 SISO and MIMO models on PG-19 show heavy reliance on learned phase structure, with SISO degradation escalating sharply with context length:

| Model | Intervention | 2K PPL | 16K PPL | 64K PPL |
|-------|--------------|--------|---------|---------|
| SISO | Native | 21.09 | 21.41 | 20.60 |
| SISO | Decay permutation | 114.52 (5.43×) | 126.51 (5.91×) | 125.27 (6.08×) |
| SISO | Phase shuffle | 50.24 (2.38×) | 96.05 (4.49×) | 149.37 (7.25×) |
| SISO | Phase removal | 67.99 (3.22×) | 285.66 (13.34×) | 851.49 (41.33×) |
| SISO | Phase reversal | 152.27 (7.22×) | 597.91 (27.93×) | 1526.52 (74.10×) |
| MIMO | Native | 21.12 | 21.47 | 20.52 |
| MIMO | Decay permutation | 25.87 (1.22×) | 25.94 (1.21×) | 24.89 (1.21×) |
| MIMO | Phase shuffle | 64.43 (3.05×) | 70.44 (3.28×) | 65.72 (3.20×) |
| MIMO | Phase removal | 197.17 (9.34×) | 320.40 (14.92×) | 309.36 (15.08×) |
| MIMO | Phase reversal | 74.34 (3.52×) | 78.76 (3.67×) | 73.89 (3.60×) |

Hidden-state diagnostics and final-100-token write-read ($B$/$C$) phase removal on PG-19 further expose the mechanism:

| Diagnostic | SISO (Native → Intervened) | MIMO (Native → Intervened) | Note |
|------------|----------------------------|----------------------------|------|
| History-update cosine sim. (16K / 64K) | 0.293 → 0.429 / 0.294 → 0.474 | 0.241 → 0.488 / 0.242 → 0.499 | Phase removal increases constructive alignment |
| State RMS norm (16K / 64K) | 7.635 → 8.899 / 7.621 → 9.437 | 10.073 → 12.022 / 10.078 → 12.047 | State magnitude grows without rotation |
| Remove write $B$ phase only (64K PPL) | 20.60 → 186.28 (9.04×) | 20.52 → 100.41 (4.89×) | Breaks write-read phase compatibility |
| Remove read $C$ phase only (64K PPL) | 20.60 → 250.90 (12.18×) | 20.52 → 117.68 (5.74×) | Breaks write-read phase compatibility |
| Remove both $B$ & $C$ phase (64K PPL) | 20.60 → 42.79 (2.08×) | 20.52 → 59.46 (2.90×) | Joint removal substantially recovers PPL |

### Key Findings
- **Both underdamping and input dependence are essential**: Under identical second-order state coupling, overdamping reaches 81.60% on Arithmetic without Brackets but collapses on Parity (3.27%) and Mod 3 (0.58%), while critical damping fails across all three tasks. Static rotation also fails; Appendix state-pair inspections confirm that Mamba-3 learns near-ideal modular phase codes—almost zero rotation on input 0 ($0.50^\circ$ for Parity, $0.21^\circ$ for Mod 3) and nearly $180^\circ$ ($179.51^\circ$) or $120^\circ$ ($119.78^\circ$) on input 1.
- **Phase sensitivity is strongly task-dependent**: Contiguous layer-window phase removal causes substantial accuracy drops on context-heavy LAMBADA (worsening as more layers are ablated), whereas factual recall on Relation changes minimally and occasionally improves slightly when middle-layer phase is removed.
- **Downstream long-context gains scale with model size**: At 187M, oscillation improves perplexity and length extrapolation while matching the baseline on LongBench-E (9.53 vs. 9.76); at 444M, LongBench-E rises from 10.61 to 13.22, led by large gains on SAMSum (10.36→19.61), TREC (11.00→18.33), LCC (19.58→28.58), and RepoBench-P (17.19→24.31).
- **Rotation moderates constructive accumulation without being the sole path to stability**: Removing phase from pretrained models boosts history-update cosine similarity and RMS norms, matching the complex-gap analysis. However, non-oscillatory models trained from scratch still extrapolate stably to 64K without catastrophic blow-up, indicating that oscillation improves long-context quality rather than being strictly required for stability.

## Highlights & Insights
- **Clean dynamical unification**: Expressing Mamba-3's complex transitions as an underdamped second-order ODE with a single spectral parameter $\kappa_t$ turns "oscillation vs. non-oscillation" into a strictly matched architectural ablation rather than a confounded cross-model comparison.
- **Sharp write-read counterfactual test**: Selectively stripping rotation from $B$, $C$, or both over just the final 100 tokens of a 64K window provides crisp causal evidence that learned phase acts as an active coordinate frame shared by memory writing and retrieval, not merely an implicit regularizer.
- **Transferable architectural design axis**: Extending the homogeneous second-order analysis to DeltaNet, Gated DeltaNet, KDA, Complex KDA, and MDN clarifies a clean division of labor—decay governs how much information persists while phase governs how it combines and is addressed—pointing directly to controllable underdamped modes as a design primitive for linear-attention models.

## Limitations & Future Work
- **Frozen-interval homogeneous theory**: The second-order equivalence and spectral persistence proofs hold coefficients fixed within each step and omit external forcing $U_t$, leaving multi-step time-varying input-phase interactions uncharacterized.
- **Pretraining scale and context ceiling**: From-scratch controlled runs are limited to 187M and 444M parameters on 100B tokens at 2K training length; whether the emerging 444M LongBench-E advantage persists or widens at multi-billion scales and native long-context training remains to be tested.
- **Stability of non-oscillatory models remains open**: Because non-oscillatory models trained from scratch still maintain stable perplexity up to 64K (unlike phase-ablated pretrained models), understanding what compensatory mechanisms prevent state-norm growth without rotation is an open question.
- **Future direction**: Designing lightweight, explicitly damped oscillatory transitions (e.g., parameterized damping ratios $\zeta_t$) directly inside linear-attention architectures like Complex KDA or MDN and validating them on long-context retrieval and reasoning benchmarks.

## Related Work & Insights
- **vs LinOSS / D-LinOSS / CoRNN**: Those works build new recurrent or SSM architectures directly from forced or dissipative harmonic oscillators; this paper works in reverse, casting an established large-scale architecture (Mamba-3) into the underdamped second-order framework and validating oscillatory mechanisms in 1.5B pretrained language models.
- **vs Selective RoPE & Negative-Eigenvalue Linear RNNs (Grazzi et al., 2025)**: Prior work established that complex or negative eigenvalues unlock state tracking and length generalization beyond positive-spectrum recurrences; this paper further separates real-spectrum second-order coupling (overdamped/critically damped) from complex-spectrum underdamped oscillation and quantifies phase regulation of hidden-state accumulation in natural language.
- **vs Mamba Length-Extrapolation Studies (Lu et al., 2025; Shen et al., 2026)**: Earlier analyses linked length-extrapolation failure in Mamba to unbounded recurrent state-norm growth; this work identifies input-dependent phase rotation as an intrinsic mechanism that bounds accumulation via the complex gap $|1-\rho e^{i\theta}|$ without sacrificing radial retention $\rho$.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifies Mamba-3's learned rotations and linear-attention dynamics under underdamped second-order systems with a crisp analytical lens.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Combines controlled damping-regime state tracking, 187M/444M 100B-token pretraining, and multi-angle 1.5B causal interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, restrained derivations tightly aligned with well-chosen empirical diagnostics.
- Value: ⭐⭐⭐⭐☆ Establishes oscillatory phase as a first-class design dimension alongside decay for SSMs and linear-attention models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICML 2026\] Is One Layer Enough? Understanding Inference Dynamics in Tabular Foundation Models](../../ICML2026/interpretability/is_one_layer_enough_understanding_inference_dynamics_in_tabular_foundation_model.md)
- [\[ICLR 2027\] Subliminal Learning Through Mechanism Reuse: How Models Can Transmit Hidden Traits In Unrelated Data](subliminal_learning_through_mechanism_reuse_how_models_can_transmit_hidden_trait.md)
- [\[ICLR 2026\] Concept-TRAK: Understanding how diffusion models learn concepts through concept attribution](../../ICLR2026/interpretability/concept-trak_understanding_how_diffusion_models_learn_concepts_through_concept_a.md)
- [\[ICML 2026\] Memorization Dynamics of Fill-in-the-Middle Pretraining](../../ICML2026/interpretability/memorization_dynamics_of_fill-in-the-middle_pretraining.md)

</div>

<!-- RELATED:END -->
