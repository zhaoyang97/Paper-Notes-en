---
title: >-
  [Paper Note] SPLICE: Sparse Physics Library Identification and Compositional Expansion
description: >-
  [ICLR 2027][Physics & Scientific Computing][Neural Operator Splitting] SPLICE adapts and grows a pretrained neural operator library from unlabeled multi-mechanism trajectories via alternating convex assignment and residual-driven reseeding, paired with post-hoc probe-displacement identification, recovering 5/5 1D mechanisms (95.0% selection accuracy) and composing 2D coupled Navier-Stokes at 0.139 NRMSE.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Neural Operator Splitting
  - Mechanism Discovery
  - Convex Optimization
  - Compositional Generalization
date: 2026-12-19
content_hash: a4ee53ad4ba536c6
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/splice_sparse_physics_library_identification_and_compositional_expansion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/splice_sparse_physics_library_identification_and_compositional_expansion/) for clean math rendering, diagrams, and cross-venue search.

# SPLICE: Sparse Physics Library Identification and Compositional Expansion

**Conference**: ICLR 2027  
**arXiv**: [2610.17029](https://arxiv.org/abs/2610.17029)  
**OpenReview**: [https://openreview.net/forum?id=5T8G04HDYa](https://openreview.net/forum?id=5T8G04HDYa)  
**Code**: [https://github.com/LucasStill/SPLICE](https://github.com/LucasStill/SPLICE)  
**Area**: Physics & Scientific Computing  
**Keywords**: Neural Operator Splitting, Physics Mechanism Discovery, Sparse Convex Optimization, Compositional Generalization, PDE Simulation  
**Web**: [https://en.papernotes.org/ICLR2027/physics/splice_sparse_physics_library_identification_and_compositional_expansion/](https://en.papernotes.org/ICLR2027/physics/splice_sparse_physics_library_identification_and_compositional_expansion/)  

## TL;DR
This paper introduces SPLICE, a label-free framework that adapts and grows a pretrained neural operator library from unlabeled multi-mechanism trajectories via alternating exact convex assignment and multi-horizon latent-code refinement, then identifies each operator's physical mechanism post hoc against independent reference solvers, recovering 5/5 hidden 1D mechanisms (95.0% active-mechanism selection accuracy) and composing 2D coupled Navier-Stokes at 0.139 NRMSE (beating the 0.159 supervised pure-mechanism baseline).

## Background & Motivation
Numerical simulation of physical systems has long suffered from a one-equation-one-solver or one-system-one-model bottleneck. Yet diverse partial differential equations (PDEs) share compositional structure: many are governed by a sum of a small set of primitive physical mechanisms such as advection, diffusion, dispersion, nonlinear self-advection, and decay. Neural Operator Splitting (NOS) exploits this structure by learning one reusable neural time-stepping operator per mechanism and combining them via test-time beam search under Strang splitting, enabling zero-shot simulation of equations never seen during training.

Existing operator libraries, however, require every mechanism and its per-trajectory labels to be specified in advance. Each operator must be trained on isolated, labeled single-mechanism trajectories, so adding a new effect requires collecting new single-mechanism labeled data. Real physical trajectories rarely appear in isolation: in coupled Navier-Stokes flows, Euler advection and viscous diffusion act simultaneously at every step, leaving no natural labeled single-mechanism data. Conversely, unsupervised dynamics-decomposition approaches such as LEADS, CoDA, or independent-mechanism learning separate unlabeled dynamics into latent modules without assigning verifiable physical identities, making failures impossible to attribute and preventing reuse as an interpretable physics library.

To resolve the tension between unlabeled multi-mechanism observations and the need for physically identifiable, composable operators, SPLICE decouples label-free discovery from post-hoc physical identification. It starts from a shared operator backbone pretrained on synthetic single-mechanism trajectories (where labels are free by construction), adapts operator latent codes on unlabeled mixture or coupled trajectories, regrows missing operators from high-residual windows, and only afterward grades each discovered operator against reference solvers withheld from training. **Core idea: replace amortized selectors with exact convex nonnegative least squares to alternate per-trajectory mixture assignment and multi-horizon operator-code refinement, paired with residual-driven dead-operator reseeding and a calibrated probe-displacement identification protocol, enabling label-free adaptation, growth, and zero-shot compositional simulation of neural physics libraries.**

## Method

### Overall Architecture
SPLICE builds on the shared DISCO / NOS neural operator backbone: an encoder reads a length-$L$ context window of fields and emits a latent code, a hypernetwork maps that code to the weights of a continuous vector field, and a fourth-order Runge-Kutta (RK4) integrator advances the field by one step. All operators in a library share one jointly trained backbone whose latent code space is partitioned into per-mechanism regions.

Starting from a pretrained single-mechanism library (Build), SPLICE adds three stages on unlabeled mixture or coupled trajectories. In Adapt, the pretrained hypernetwork is frozen and only the learnable latent codes of the discovered operators are updated by alternating an exact convex assignment ($w$-step) with multi-horizon rollout refinement ($\phi$-step). When held-out reconstruction residuals remain high and an operator's assignment weight stays near zero, Grow re-initializes that dead operator by encoding the worst-reconstructed unlabeled windows and keeping the best restart. Finally, Identify freezes the discovered library and compares each operator's one-step displacement on a fixed synthetic probe set against exact reference solvers to assign a calibrated physical identity (or report that none applies). At test time, NOS beam search composes Strang-split sequences of library operators to simulate unseen equations zero-shot.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Single-Mechanism Library<br/>Build: Shared Hypernetwork + RK4"] --> B["Unlabeled Mixture / Coupled Trajectories"]
    B --> C["Exact Convex Assignment & Multi-Horizon Adaptation<br/>w-step Convex Fit <-> phi-step Refinement"]
    C -->|High Held-Out Residual & Dead Operator| D["Residual-Driven Dead-Operator Reseeding<br/>Best-of-R Worst-Window Restart"]
    D --> C
    C -->|Converge & Merge via Held-Out Prediction| E["Label-Free Discovered Library L_SSL"]
    E --> F["Post-Hoc Probe-Displacement Identification<br/>Reference Solvers + Null Calibration"]
    E --> G["Strang-Splitting Beam Search<br/>Zero-Shot Unseen PDE Simulation"]
    F -->|Assign Mechanism Identity or Flag Failure| G
```

### Key Designs

**1. Exact Convex Assignment & Multi-Horizon Adaptation: eliminating selector-operator co-adaptation collapse on unlabeled mixtures**

When unlabeled trajectories combine one or two unknown mechanisms, joint amortized inference—such as an end-to-end weight-predicting encoder or softmax / Gumbel-softmax / sparsemax selection heads—fails because selector error and operator error compensate for each other: training loss drops while no operator sharpens into a distinct physical mechanism (the best of four amortized formulations recovers only 0/5 under discriminative grading and 2/5 under full-response grading in 1D).

SPLICE exploits additive dynamics $\partial_t u = \sum_m c_m A_m(u)$ to remove the learned selector altogether and solve per-trajectory assignment to global optimality. Each frame is standardized by its window mean and scale into $z_t$, and the one-step increment $\Delta z_t = z_{t+1} - z_t$ estimates the time derivative. Holding the discovered vector fields $\hat{f}_k$ fixed, the $w$-step solves a nonnegative least-squares problem with a total-weight penalty:

$$w^{\star} = \arg\min_{w \ge 0} \left\| \sum_{k=1}^{K} w_k \hat{f}_k(z_t) - \Delta z_t \right\|_2^2 + \lambda \left(\sum_{k=1}^{K} w_k\right)^2$$

Nonnegativity naturally induces sparsity in $w$ (with $\lambda = 10^{-3}$ fixed throughout). Holding $w^\star$ fixed, the $\phi$-step updates only the operator codes $\hat{\phi}$ by gradient descent over multi-horizon rollouts $h \in \{1, 4\}$ of the weight-mixed field:

$$\min_{\hat{\phi}} \sum_{h \in \{1, 4\}} \left\| \hat{\Phi}^{(h)}_{\hat{\phi}, w^\star}(u_t) - u_{t+h} \right\|_2^2$$

This mirrors SINDy's sparse regression while replacing hand-crafted symbolic terms with learnable neural operator codes, and the $h=4$ rollout term exposes slower mechanisms whose one-step signal is weak. When pooling operators across multiple random runs and merging duplicates, both the cluster count $K$ and the best run are selected solely by held-out prediction error on unlabeled trajectories, keeping model selection completely label-free and avoiding structural clustering heuristics (eigengap, silhouette) that under-select $K$.

**2. Residual-Driven Dead-Operator Reseeding: regrowing missing physics without mechanism labels**

Pure latent-code adaptation cannot introduce a mechanism that no trajectory currently assigns weight to: duplicate or near-identity operators receive near-zero weights in the $w$-step, so the $\phi$-step never receives gradients to move them.

Borrowing dead-atom replacement from dictionary learning (K-SVD and online sparse coding), SPLICE monitors the held-out reconstruction residual of the $w$-step. Whenever high residuals persist alongside a dead operator whose assignment weight remains near zero, SPLICE ranks unlabeled windows by held-out residual, encodes each of the top-$R$ worst windows through the pretrained encoder to initialize a candidate replacement code, refines each candidate with the same self-supervised alternating objective, and keeps the restart with the lowest held-out residual (best-of-$R$). This plants the new operator directly where unexplained dynamics live without requiring labels. At the same time, because the pretrained hypernetwork stays frozen, reseeding can only recover mechanisms already representable by the pretrained backbone; a mechanism excluded from pretraining cannot be expressed under any code.

**3. Post-Hoc Probe-Displacement Identification: turning unsupervised decomposition into a falsifiable physical test**

A central weakness of unsupervised dynamics decomposition is that low reconstruction error does not prove what physical mechanism any module implements. SPLICE keeps the mechanism basis completely outside training and evaluates each discovered operator $\hat{\Phi}$ post hoc on a fixed, deterministically generated synthetic probe set $\mathcal{B}$ (pure Fourier modes, localized Gaussian bumps, and band-limited random fields in 1D; three 25-mode band-limited random vorticity fields in 2D). Agreement with each exact reference solver $\mathcal{S}_m$ is measured via normalized one-step displacement disagreement:

$$d_m(\hat{\Phi}) = \operatorname{mean}_{p \in \mathcal{B}} \frac{\|(\hat{\Phi}(p) - p) - (\mathcal{S}_m(p) - p)\|_2}{\|\mathcal{S}_m(p) - p\|_2}$$

Normalizing by displacement rather than full response is critical: for small-step operators, the input state $p$ dominates the output, causing near-identity operators to score ~0.01 against every mechanism under full-response grading. Displacement grading isolates the actual action of the operator. An operator is assigned to mechanism $m$ only if $m$ is closest by a predefined margin ratio, $d_m(\hat{\Phi})$ falls below a per-mechanism null threshold (the 5th percentile of distances produced by trained operators of other mechanisms or random initialized codes through the same network), and an absolute cap ($d_m < 1.5$) rejects diverged operators. Identification, held-out active-mechanism selection, and compositional rollout utility are scored independently; the authors also show this identifier can serve as an online "identity gate" that rolls back continued-adaptation updates that cause an operator to drift away from its mechanism.

### Loss & Training
The 1D pretrained library (Prim-1D, 16.30M parameters, grid $n_x=256$, $\Delta t=0.04$) covers eight primitive mechanisms (advection, diffusion, dispersion, nonlinear advection, decay, hyperdiffusion, cubic advection, and bistable reaction) generated with exact spectral solvers and trained for $10^5$ iterations (batch size 32, cosine learning rate $3\times 10^{-4}$, weight decay $10^{-4}$). The 2D pretrained library (NS-2D, 23.61M parameters, pseudo-spectral vorticity solver, 2048 pure Euler and pure diffusion trajectories) uses the NOS RelativeL2 loss, 4 integration substeps, and a $1\to 16$ rollout-horizon curriculum (ablated at $128^2$, main Navier-Stokes benchmarks at native $256^2$). During unlabeled adaptation, the encoder and hypernetwork remain frozen and only operator codes are optimized with $\lambda=10^{-3}$ and rollout horizons $h\in\{1,4\}$.

## Key Experimental Results

### Main Results

**1. 1D Unlabeled Mechanism Discovery on Mix-1D (5 hidden mechanisms)**

| Method | Recovery (Discriminative) | Held-Out Selection Acc. (Perm. Chance) | Composed Rollout NRMSE (lower is better) | Labels / Priors |
|---|---|---|---|---|
| Amortized assignment (best of 4 variants) | 0/5 (2/5 full-response) | — | 0.377 | None |
| SPLICE single run (Control arch) | 4/5 | 57.9% ± 7.7% (51%) | 0.147 | None |
| SPLICE full (NOS+Codebook, ensemble + predictive $K$) | **5/5** | **95.0%** (46%) | 0.154 (Control arch: 0.124) | None |
| PDE-FIND (true symbolic terms given) | 5/5 | — | 0.056 | Symbolic prior |
| LEADS-style (environment IDs given) | 4/5 | — | — | Environment IDs |

**2. 2D Coupled Navier-Stokes Zero-Shot Composition (native $256^2$, 12 held-out viscosities, 16-step NRMSE, lower is better)**

| Training Data | NOS per-viscosity (supervised upper bound) | Supervised (Ours, encoded codes) | Label-Free SPLICE (Ours, 10 seeds) | Both Mechanisms Identified |
|---|---|---|---|---|
| Persistence baseline | 0.741 | 0.741 | 0.741 | — |
| Pure mechanisms / unlabeled pure mixtures | 0.059 | 0.159 ± 0.015 | 0.177 ± 0.010 | **10/10** |
| Coupled Navier-Stokes flows (no pure labels) | n/a | n/a | **0.139 ± 0.017** | **10/10** |

On the 1D zero-shot suite Eval-9 (nine unseen 2- to 4-term PDEs including Burgers, KdV, mKdV, Allen-Cahn, and four-term KdV-Burgers-decay), expanding the supervised library from 2 to 8 mechanisms cuts composed NRMSE from 0.190 to **0.096 ± 0.001** (0.096 ± 0.005 for the NOS operator), outperforming both a 2.2M monolithic FNO (0.117) and a 16.4M parameter-matched FNO (0.113). On external real-world fluid data (`shear_flow` from The Well), label-free adaptation on 32 disjoint unlabeled realizations recovers the previously missed Euler mechanism on 3/3 seeds and reduces composed transfer VRMSE from 0.868 to 0.818.

### Ablation Study

| Config / Ablation Dimension | Metric | Note |
|---|---|---|
| Generating solver fidelity (NS-2D vs Abl-2D, matched 256 traj., $128^2$) | One-step NRMSE: 0.0007 vs 0.155 | High-fidelity solver drives ~200x error drop, far outweighing data volume (256 traj. matches full set) and resolution ($128^2 \to 64^2$ is ~2x) |
| Initialization (2D pure mixtures, warm start vs random init) | Recovery: 2/2 vs 1/2 or 0/2 | Random initialization collapses onto diffusion and never recovers Euler; warm start preserves both |
| Dead-operator reseeding (missing Euler, with vs without best-of-$R$) | Recovery: 3/3 vs 0/3 | Missing mechanism never emerges without reseeding; best-of-$R$ high-residual restart regrows Euler on 3/3 seeds |
| Leave-one-family-out backbone (Euler excluded from pretraining) | Recovery: 0/1 (labeled code fit still grades as diffusion) | Confirms growth is bounded by what the frozen pretrained backbone can represent |
| Robustness under 10% additive noise (SPLICE vs PDE-FIND) | NRMSE: 0.124→0.150 (1.2x) vs 0.056→0.134 (2.4x) | Learned library degrades half as much as symbolic regression under strong noise, narrowing the gap |
| Cluster-count $K$ selection (held-out prediction vs eigengap/silhouette) | 1D recovery: 5/5 ($K=15$) vs 2/5 ($K=4$) | Structural heuristics severely under-estimate $K$; held-out unlabeled prediction selects inside the 5/5 plateau |

### Key Findings
- **Removing labels costs little and adapting directly on coupled flows wins**: On $256^2$ Navier-Stokes, label-free discovery from pure mixtures (0.177) stays close to the supervised baseline (0.159), while label-free adaptation on coupled flows achieves 0.139—the strongest result among the authors' libraries—because operators adapt directly in the coupled regime where supervised single-mechanism data cannot exist.
- **Library breadth and solver fidelity dominate architecture choice**: On Eval-9, the control architecture and NOS operator match within run variance (~0.096), whereas expanding from 2 to 8 mechanisms halves the error; in 2D, solver fidelity alone explains a ~200x gap in one-step accuracy.
- **Physical identity does not guarantee compositional improvement**: On a 60-step 2D coupled rollout, forcing an accurately identified diffusion operator (correlation +0.955 with $\nabla^2\omega$) into the beam composition by replacing an advection step worsens error from 0.243 to 0.675, whereas appending it as a third substep is benign (0.2413), highlighting sensitivity to how operators enter the splitting sequence.
- **Separability and window normalization set clear boundaries**: In 2D, diffusion, hyperdiffusion, and drag overlap strongly in probe-displacement space, causing drag to alias to diffusion on 3/3 seeds. Moreover, because each operator standardizes input windows by mean and scale, mechanism identity is recovered while physical coefficient magnitude is not (pooled correlation $r=0.17$, only tracking advection at $r=0.82$).

## Highlights & Insights
- The exact convex $w$-step cleanly breaks the classic "router-expert co-adaptation" trap in unsupervised modular learning. Turning additive physics into a nonnegative least-squares problem removes selector parameters and reduces seed-to-seed identification variance by ~50x, a recipe directly transferable to multi-task neural ODEs, hybrid dynamical system identification, and scientific MoE routing.
- The probe-displacement identification protocol with wrong-mechanism null calibration is unusually rigorous. It turns subjective latent-space clustering into a falsifiable hypothesis test that stays invariant to independent finite-difference reference solvers (5/5 recovery unchanged) and even doubles as an online identity gate to prevent drift during continued adaptation.
- The paper's empirical honesty stands out: Section 5.5 systematically maps five failure modes (mechanism aliasing, identified-but-non-composable operators, amplitude loss from window normalization, backbone-bounded growth, and splitting breakdown in developed turbulence), giving the community concrete diagnostic targets.

## Limitations & Future Work
- **Growth is bounded by the pretrained backbone**: Because the hypernetwork stays frozen during Grow, reseeding only recovers mechanisms already representable by the pretrained network; learning genuinely novel physics absent from pretraining will require expanding network parameters or adding dedicated operator modules.
- **Amplitude-dependent mechanisms and coefficient recovery**: Per-window mean/scale standardization suits shift- and scale-equivariant differential operators, but limits amplitude-dependent reaction terms like $\rho u(1-u)$ and prevents mixture weights from recovering true PDE coefficients.
- **Train-test mismatch between additive adaptation and Strang composition**: Adapt optimizes a weighted sum of vector fields whereas inference composes operators sequentially via Strang splitting, allowing accurate single-step operators to hurt specific compositions; composition-aware training is a natural next step.
- **Strongly coupled turbulence and out-of-library boundary physics**: On developed turbulence and `rayleigh_benard` (with buoyancy and walls) from The Well, weak-coupling Strang splitting ($O(\Delta t^3)$ local error) breaks down or required terms lie outside the library; learning dedicated interaction-correction operators and extending to second-order wave systems remain open directions.

## Related Work & Insights
- **vs NOS (Serrano et al., 2026) & DISCO (Morel et al., 2025)**: NOS established zero-shot PDE simulation by composing single-mechanism neural operators via Strang-splitting beam search, but required labeled pure-mechanism training data for every entry; SPLICE keeps the shared hypernetwork+RK4 backbone and beam-search harness while enabling label-free adaptation, residual-driven growth, and post-hoc identification on coupled mixtures.
- **vs SINDy / PDE-FIND (Rudy et al., 2017)**: Sparse symbolic regression reaches near-oracle utility (0.056) on clean data when the exact candidate differential basis is known, but relies on hand-crafted symbolic priors and degrades 2.4x under 10% noise; SPLICE learns neural operator codes without symbolic priors and degrades only 1.2x under the same noise.
- **vs LEADS (Yin et al., 2021) & CoDA**: Multi-environment decomposition methods separate shared dynamics from environment-specific residuals, but require environment IDs and leave learned components unnamed (LEADS mixes advection/diffusion, misses dispersion, and recovers 4/5 in 1D); SPLICE requires no environment labels, recovers 5/5, and verifies each operator's physical identity externally.
- **vs HyCOP (Zhao et al., 2026)**: Concurrent work HyCOP also builds a dictionary of composable PDE primitives, but learns from supervised residuals with a learned composition schedule, whereas SPLICE discovers operators without mechanism labels under fixed beam-searched Strang splitting.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly closes the loop between label-free neural operator discovery, residual-driven library growth, and falsifiable post-hoc physical identification, directly addressing the main barrier to deploying neural operator splitting on real coupled data.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 1D mixtures, Eval-9 zero-shot PDEs, native $256^2$ coupled Navier-Stokes, and external transfer to The Well, backed by leave-one-mechanism-out negative tests, independent reference-solver checks, noise sweeps, and five explicit failure-mode analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear notation, tight experimental controls, and rare candor in reporting negative results and scope limits alongside headline gains.
- Value: ⭐⭐⭐⭐☆ Offers a reusable paradigm and evaluation protocol for moving scientific ML from monolithic black-box emulators toward verifiable, extensible physics operator libraries, even with current bounds from frozen backbones and weak-coupling assumptions.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Toward Complete Merger Identification at Cosmic Noon with Deep Learning](../../NeurIPS2025/physics/toward_complete_merger_identification_at_cosmic_noon_with_deep_learning.md)
- [\[NeurIPS 2025\] Why Is Attention Sparse in Particle Transformer?](../../NeurIPS2025/physics/why_is_attention_sparse_in_particle_transformer.md)
- [\[ICML 2026\] From Geometry to Dynamics: Learning Overdamped Langevin Dynamics from Sparse Observations with Geometric Constraints](../../ICML2026/physics/from_geometry_to_dynamics_learning_overdamped_langevin_dynamics_from_sparse_obse.md)
- [\[AAAI 2026\] Just Few States are Enough: Randomized Sparse Feedback for Stability of Dynamical Systems](../../AAAI2026/physics/just_few_states_are_enough_randomized_sparse_feedback_for_stability_of_dynamical.md)
- [\[ICLR 2026\] LD-EnSF: Synergizing Latent Dynamics with Ensemble Score Filters for Fast Data Assimilation with Sparse Observations](../../ICLR2026/physics/ld-ensf_synergizing_latent_dynamics_with_ensemble_score_filters_for_fast_data_as.md)

</div>

<!-- RELATED:END -->
