---
title: >-
  [Paper Note] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots
description: >-
  [ICLR 2027][Computational Biology][Koopman Operator] KoopCell and KoopCell-M learn linear latent single-cell dynamics and non-Markovian branching from unpaired distribution snapshots via weak continuity equations and Mori-Zwanzig memory embeddings, reducing extrapolation W2 error by 2.0%-7.3%.
tags:
  - ICLR 2027
  - Computational Biology
  - Koopman Operator
  - Single-Cell Dynamics
  - Mori-Zwanzig Formalism
  - Developmental Branching
date: 2026-12-19
content_hash: 4547dd1b46883895
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/) for clean math rendering, diagrams, and cross-venue search.

# KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots

**Conference**: ICLR 2027  
**arXiv**: [2609.33350](https://arxiv.org/abs/2609.33350)  
**OpenReview**: [https://openreview.net/forum?id=foEizau8LN](https://openreview.net/forum?id=foEizau8LN)  
**Area**: Computational Biology  
**Keywords**: Koopman operator, single-cell dynamics, Mori-Zwanzig formalism, distribution snapshots, developmental branching  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/](https://en.papernotes.org/ICLR2027/computational_biology/koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d/)  

## TL;DR
KoopCell and its memory-augmented extension KoopCell-M form a Koopman-Mori-Zwanzig generative framework that alternates closed-form linear generator estimation from unpaired single-cell snapshots with VAE representation learning while modeling lineage branching through non-Markovian memory, reducing average extrapolation $W_2$ error by 2.0%–7.3% over the strongest baselines on three scRNA-seq benchmarks.

## Background & Motivation
High-throughput single-cell RNA sequencing (scRNA-seq) profiles gene expression across developmental stages, offering a window into cell-fate decisions, driver genes, and future population states. Because sequencing destroys each measured cell, however, experiments yield only temporally sparse, unpaired cross-sectional snapshots without cell-level correspondence across time. Existing generative dynamics models—such as neural ODEs (MIOFlow, scNODE), neural SDEs (PRESCIENT, PI-SDE), and unbalanced optimal-transport flow matching (VGFM)—interpolate reliably within the training window, yet their predictions frequently drift when extrapolating beyond the last observed time point.

Two structural tensions underlie this gap. First, unconstrained neural vector fields lack global spectral structure and can diverge outside the training horizon; Koopman theory resolves nonlinearity by lifting states into an observable space governed by a linear operator, but standard neural Koopman models and extended dynamic mode decomposition (EDMD) assume paired state transitions or trajectories rather than unpaired population snapshots. Second, a single Markovian linear flow—or any ODE with a Lipschitz vector field—cannot split a connected, unimodal progenitor population into multiple separated fate clusters, leaving developmental branching unmodeled unless an explicit mechanism separates cells with similar initial expression.

This paper addresses both issues by combining the weak continuity equation in Wasserstein space with the Mori-Zwanzig projection formalism from statistical mechanics. Formulating linear flow mismatch through dual test functions turns unpaired snapshot estimation into a closed-form weighted least-squares regression, while accounting for unobserved fate biases as non-Markovian memory naturally yields multi-modal branching in an augmented linear system. **Core idea: jointly learn a VAE observable representation and its linear Koopman generator from unpaired distribution snapshots via alternating weak-residual least squares (KoopCell), and augment the latent state with a Mori-Zwanzig Markovian memory embedding conditioned on developmental paths to model cellular branching (KoopCell-M).**

## Method

### Overall Architecture
Both KoopCell and KoopCell-M build on a time-conditioned variational autoencoder (VAE) that maps high-dimensional gene-expression profiles and sampling times into a low-dimensional latent space, propagates latent populations analytically via matrix exponentials, and decodes predicted populations back to gene-expression space at arbitrary query times. Training proceeds in two stages: Stage 1 pretrains the VAE under a standard Gaussian prior (jointly with a latent cell-state classifier in KoopCell-M), and Stage 2 alternates between closed-form estimation of the linear generator with fixed latent coordinates and gradient-based updates of the VAE and memory parameters under transported priors, population matching, and weak-residual regularization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unpaired Snapshots<br/>(expression x, time t)"] --> B["Time-Conditioned VAE Encoder<br/>visible latent state Z"]
    B --> C["Weak-Continuity Closed-Form Estimator<br/>Fourier tests + weighted least squares"]
    C -->|update generator A, b_z| D["Transported Prior & Population Matching<br/>matrix exponential + Sinkhorn loss"]
    B --> E["Mori-Zwanzig Memory & Branching<br/>augmented (Z, H) + path mixture R"]
    E -->|subtract memory drift| C
    E --> F["Analytic Variational Inference & Path Loss<br/>Gaussian memory posterior + classifier DP"]
    D --> G["VAE Decoder<br/>predicted population at any time"]
    F --> G
```

### Key Designs

**1. Weak-Continuity Closed-Form Estimator: EDMD-style linear generator identification without paired trajectories**

Standard EDMD regresses paired transitions $(x_i, y_i)$, which are unavailable in destructive scRNA-seq measurements. Given fixed encoder-induced latent distributions $\mu_t$, KoopCell measures how well a linear velocity field $\bm{A}\bm{z}$ tracks the empirical density curve using the weak continuity residual $r_{\bm{A}}(t) = \partial_t \mu_t + \nabla_{\bm{z}} \cdot (\bm{A}\bm{z}\mu_t)$ under a negative Sobolev norm. By casting this residual into its dual test-space min-max form, Theorem 3.1 proves that minimizing the residual finds the optimal $L^2(\mathrm{d}t\,\mathrm{d}\mu_t)$ approximation to the canonical Wasserstein velocity by projected linear fields. Restricting the dual space to a finite basis of multiscale random Fourier test functions eliminates time derivatives of $\mu_t$ altogether and yields a ridge-regularized weighted least-squares closed form:

$$\operatorname{vec}(\widehat{\bm{A}}_{D,m}) = (\bm{G}^\top \bm{M}^{-1} \bm{G} + \lambda \bm{I})^{-1} \bm{G}^\top \bm{M}^{-1} \bm{y}$$

In practice, time integrals over irregular intervals $[t_k, t_{k+1}]$ are discretized via the trapezoidal rule, expectations are replaced by empirical averages over encoded cells, and the linear system is solved by preconditioned conjugate gradients (PCG) with exponential moving average (EMA) smoothing across alternating iterations. In Appendix A, the authors further show that within a Koopman-invariant RKHS, the minimum weak residual vanishes as observable dimension $D \to \infty$, and under finite-time stability and linear determinacy assumptions, the learned propagators achieve locally uniform strong semigroup convergence—providing theoretical grounding for extrapolation beyond the training horizon.

**2. Transported Gaussian Prior & Alternating Representation Learning: shaping latent geometry around linear flow**

Estimating a linear matrix in a fixed coordinate system such as PCA rarely yields a Koopman-invariant subspace. KoopCell therefore alternates generator estimation with VAE representation updates while holding the latest affine flow $\mathcal{F}_t(\bm{z}) = \bm{F}_t \bm{z} + \bm{c}_t$ fixed. Instead of regularizing all snapshots toward a static isotropic prior, the encoder posterior at time $t$ is penalized against the linearly transported Gaussian prior $p_t = \mathcal{N}(\bm{c}_t, \bm{F}_t \bm{F}_t^\top)$, directly aligning the latent manifold's temporal geometry with the linear semigroup.

To ensure both multi-step distributional fidelity and latent linearity, representation updates jointly optimize two additional terms: a pairwise forward population-matching loss $\mathcal{L}_{\mathrm{pop}}$ that pushes encoded snapshots from $s$ to $t$ ($s < t$) via matrix exponentials and aligns predicted and observed populations in both latent and gene-expression spaces with debiased Sinkhorn divergence, plus a minibatch weak-residual loss $\mathcal{L}_{\mathrm{weak}}$ that backpropagates into the encoder to suppress nonlinearity. Because propagation relies purely on matrix exponentials rather than numerical ODE solvers, KoopCell evaluates arbitrary future horizons in one step without solver step-size accumulation.

**3. Mori-Zwanzig Memory & Developmental Branching: breaking unimodal linear-flow constraints via Markovian embedding**

A single linear latent flow preserves Gaussianity and cannot split a connected unimodal progenitor distribution into separated cell fates, especially when the decoder Lipschitz constant is bounded. Drawing on the Mori-Zwanzig formalism, the authors interpret unmeasured fate-relevant factors (such as heritable epigenetic biases absent from scRNA-seq) as unresolved observables that induce non-Markovian memory and forcing in the visible coordinates $\bm{Z}_t \in \mathbb{R}^D$. Approximating the memory kernel exponentially yields a tractable Markovian embedding with auxiliary hidden memory variables $\bm{H}_t \in \mathbb{R}^{d_h}$:

$$\mathrm{d}\bm{Z}_t = (\bm{A}\bm{Z}_t + \bm{B}\bm{H}_t + \bm{b}_z)\,\mathrm{d}t, \qquad \mathrm{d}\bm{H}_t = (\bm{C}\bm{Z}_t + \bm{\Lambda}\bm{H}_t + \bm{b}_h(r))\,\mathrm{d}t + \bm{\Sigma}_h\,\mathrm{d}\bm{W}_t$$

Here $\bm{\Lambda}$ is parameterized to be dissipative for decaying memory, while the decoder reconstructs gene expression solely from $\bm{Z}_t$. To enable branching, a discrete path variable $R \in \mathscr{R}$ indexes root-to-terminal pathways in a coarse biological state DAG: all paths share the same initial visible law $\bm{Z}_0 \mid R=r \sim \mathcal{N}(\bm{0}, \bm{I}_D)$, but differ in their conditional hidden initial distribution $\bm{H}_0 \mid \bm{Z}_0, R=r$ and hidden drift $\bm{b}_h(r)$. Through coupling $\bm{B}\bm{H}_t$ and feedback $\bm{C}\bm{Z}_t$, hidden heterogeneity transforms a unimodal initial population into a multi-modal Gaussian mixture of visible fates while preserving closed-form linear transitions.

**4. Analytic Variational Inference & Path Consistency: tractable memory inference with biological ordering**

Propagating from an observed snapshot at source time $s$ in KoopCell-M requires inferring each cell's path probabilities and hidden memory state. Because the augmented process is jointly Gaussian conditional on $R=r$ and the observation likelihood depends only on $\bm{Z}_t$, the exact memory posterior satisfies $p(\bm{H}_t \mid \bm{Z}_t, R, \bm{X}_t) = p(\bm{H}_t \mid \bm{Z}_t, R)$ and is computed analytically from matrix-exponential Gaussian moments without a separate inference network. During the closed-form generator update for $(\bm{A}, \bm{b}_z)$, subtracting the inferred memory drift $\bm{B}\bar{\bm{h}}_t$ from the right-hand side of the weak continuity equations directly reuses KoopCell's weighted least-squares solver.

To keep discrete branches biologically grounded rather than arbitrary clusters, KoopCell-M co-trains a latent state classifier $c_{\bm{\omega}}(c \mid \bm{z})$ on coarse biological annotations and applies a path-consistency loss $\mathcal{L}_{\mathrm{path}}$ to rollouts conditioned on each pathway $r = (c_1, \ldots, c_{\ell_r})$. Adapting connectionist temporal classification (CTC) without a blank token, forward dynamic programming marginalizes over all monotonic, single-step state alignments ($i_m - i_{m-1} \in \{0,1\}$) along the rollout grid, encouraging trajectories to traverse developmental stages in the prescribed biological order.

### Loss & Training

Both models undergo 500 epochs of standard-Gaussian VAE pretraining (visible latent dimension $D=50$, batch size 256 for scRNA-seq), followed by 4,000 alternating epochs (batch size 128, $m=2,048$ multiscale random Fourier test functions, $\beta=0.01$). KoopCell minimizes:

$$\mathcal{L}_{\mathrm{KC}} = \mathcal{L}_{\mathrm{VAE}} + \mathcal{L}_{\mathrm{pop}} + \lambda_{\mathrm{weak}}\mathcal{L}_{\mathrm{weak}}$$

using AdamW, where $\mathcal{L}_{\mathrm{pop}}$ computes latent and gene-space debiased Sinkhorn divergences across all forward snapshot pairs $s < t$. KoopCell-M augments $\mathcal{L}_{\mathrm{VAE}}$ with supervised state classification into $\mathcal{L}_{\mathrm{snap}} = \mathcal{L}_{\mathrm{rec}} + \beta\mathrm{KL} + \lambda_c \mathcal{L}_{\mathrm{state}}$ and adds the path-consistency objective $\lambda_R \mathcal{L}_{\mathrm{path}}$ ($\lambda_R = 0.1$) plus the memory-adjusted weak residual loss $\lambda_{\mathrm{weak}}\mathcal{L}_{\mathrm{weak}}$ to jointly update the VAE, memory dynamics, and state classifier.

## Key Experimental Results

### Main Results

Evaluation spans three high-dimensional scRNA-seq benchmarks (2,000 highly variable genes each): zebrafish embryogenesis (ZB, 38,731 cells, 12 snapshots), Drosophila embryogenesis (DR, 27,386 cells, 11 snapshots), and mouse iPSC reprogramming (SC, 23,619 cells, 19 snapshots). The table below summarizes gene-space Wasserstein-2 distances ($W_2 \downarrow$, three-seed means) on the **Hard task** (withholding both intermediate interpolation and terminal extrapolation snapshots, aggregated from Table 1):

| Dataset | Horizon Split | scNODE | LGP-OT | MIOFlow | PRESCIENT | PI-SDE | VGFM | KoopCell | KoopCell-M |
|---------|---------------|--------|--------|---------|-----------|--------|------|----------|------------|
| ZB | Interp. (avg $t=3,5,7,9$) | 511.05 | 492.30 | 526.56 | 535.50 | **487.74** | 508.28 | 489.51 | 488.77 |
| ZB | Extrap. ($t=11$) | 653.56 | 605.14 | 654.64 | 656.41 | 612.74 | 635.96 | 595.82 | **588.73** |
| ZB | Extrap. ($t=12$) | 719.28 | 665.78 | 720.67 | 700.68 | 679.61 | 720.54 | 648.91 | **639.78** |
| DR | Interp. (avg $t=3,5,7$) | 482.16 | 472.50 | 482.54 | 503.09 | **469.64** | 482.90 | 471.84 | 471.65 |
| DR | Extrap. (avg $t=9,10$) | 598.02 | 568.89 | 645.07 | 584.89 | 590.92 | 622.71 | 561.38 | **557.24** |
| DR | Extrap. ($t=11$) | 726.16 | 713.37 | 860.26 | 716.82 | 751.16 | 851.07 | **694.53** | 699.49 |
| SC | Interp. (avg $t=6,8,10,12,16$) | 97.33 | 86.94 | 108.96 | 105.03 | 91.74 | 107.42 | 87.63 | **86.57** |
| SC | Extrap. (avg $t=17,18,19$) | 140.03 | 122.05 | 214.30 | 136.74 | 149.39 | 170.89 | 116.77 | **112.57** |

On the extrapolation-only **Medium task** (Appendix Table 11), KoopCell-M likewise leads across all three datasets: ZB ($t=11,12$) achieves `548.66` / `603.10` vs. strongest baseline LGP-OT `570.90` / `642.06`; DR ($t=9,10,11$) achieves `495.08` / `496.61` / `643.43` vs. LGP-OT `514.14` / `520.71` / `661.35`; SC ($t=17,18,19$) achieves `114.75` / `109.09` / `113.48` vs. LGP-OT `115.15` / `122.09` / `126.47`. Overall, relative to the best baseline per dataset, KoopCell-M reduces average $W_2$ error by **3.6%–7.3%** on the Medium task and **2.0%–6.6%** on the extrapolation portion of the Hard task.

### Ablation Study

Two controlled synthetic studies isolate the impact of Koopman spectral learning (Toy I slow-manifold flow and Toy II damped Duffing system) and Mori-Zwanzig memory (64D noisy pitchfork bifurcation, comparing KoopCell vs. KoopCell-M from the exact same pretrained autoencoder, Lipschitz-bounded decoder, and training protocol):

| Config | Metric 1 | Metric 2 | Note |
|--------|----------|----------|------|
| Toy I 2D / 64D — scNODE | Extrap. SWD = 0.1936 (2D) | Extrap. SWD = 0.2011 (64D) | Neural ODE error accumulates beyond training horizon |
| Toy I 2D / 64D — KoopCell | Extrap. SWD = **0.0665** (2D) | Extrap. SWD = **0.0641** (64D) | Recovers eigenvalues `{-0.195, -0.423, -0.977}` (true: `-0.2, -0.4, -1.0`) |
| Toy II 2D / 64D — scNODE | Extrap. SWD = 0.1076 (2D) | Extrap. SWD = 0.0277 (64D) | Bistable damped Duffing oscillator |
| Toy II 2D / 64D — KoopCell | Extrap. SWD = **0.0592** (2D) | Extrap. SWD = **0.0175** (64D) | Recovers oscillatory pair `-0.298±1.481i` and basin mode `0.0105` |
| Pitchfork (all held-out) — KoopCell | SWD = 0.1557±0.0146 | Branch $W_1$ = 0.2245±0.0069 | Linear flow leaves excess central mass (extrap. mass error 0.0951) |
| Pitchfork (all held-out) — KoopCell-M | SWD = **0.1124±0.0046** | Branch $W_1$ = **0.0866±0.0026** | Extrap. Branch $W_1$ drops from 0.344 to **0.106**; mass error to **0.0016** |

### Key Findings
- **Spectral Koopman structure drives stable extrapolation**: Even without memory, linear KoopCell outperforms all neural ODE, SDE, and flow-matching baselines on Medium and Hard extrapolation across ZB, DR, and SC—whereas fixed-space flow methods like MIOFlow and VGFM degrade severely at distant horizons (e.g., SC Hard $t=19$ $W_2$ reaches 243.97 and 181.55 vs. KoopCell's 121.87).
- **Memory embedding sharpens both branching accuracy and latent structure**: In the controlled pitchfork test, memory cuts extrapolation energy distance from $10.790 \times 10^{-3}$ to $2.393 \times 10^{-3}$ and lowers Branch $W_1$ by over 60%. On SC, UMAP projections of learned latent spaces show KoopCell-M cleanly separating stromal and iPSC reprogramming branches, whereas late populations overlap substantially in KoopCell.
- **Learned dynamics support biological downstream interpretation**: Using CellRank fate-probability correlations on full-snapshot ZB KoopCell-M, the model recovers canonical Presomitic Mesoderm drivers `MSGN1` ($r=0.665$) and `TBX16` ($r=0.500$) and Hindbrain drivers `SOX19A` ($r=0.568$) and `SOX3` ($r=0.540$). Jacobian-vector-product expression rates over 8–12 hpf cluster into modules significantly enriched for muscle and neural development GO terms.

## Highlights & Insights
- **Weak continuity equations bridge unpaired snapshots and closed-form EDMD**: Casting continuity-equation residuals into a negative Sobolev dual space with random Fourier tests eliminates intractable density time derivatives and enables fast, theoretically grounded closed-form linear generator updates.
- **Mori-Zwanzig memory reconciles linear extrapolation with multi-modal branching**: Rather than sacrificing linear semigroup stability for a black-box nonlinear vector field, KoopCell-M lifts branching into hidden initial heterogeneity and linear feedback, producing multi-modal Gaussian mixtures while preserving analytic matrix-exponential rollouts and closed-form memory posteriors.
- **Broad transferability beyond single-cell transcriptomics**: The same weak-residual closed-form estimator and Markovian memory embedding can transfer directly to ecological population shifts, epidemic wave forecasting, or unlabeled particle/agent swarms where only cross-sectional snapshots are observed and bifurcations occur.

## Limitations & Future Work
- **Theoretical convergence scope**: As acknowledged in Appendix A.4.4, strong semigroup convergence is proved for exact weak-residual minimizers over nested projections of a fixed Koopman-invariant RKHS, without accounting for finite-sample variance, trapezoidal quadrature error, ridge/EMA alternating updates, jointly trained neural encoders, or spectral convergence rates.
- **Reliance on coarse biological annotations and candidate DAGs**: On scRNA-seq datasets, KoopCell-M requires coarse cell-state annotations (augmented by logistic regression) and a biological prior DAG to enumerate candidate paths $R$; discovering discrete branching pathways fully unsupervised in unannotated systems remains open.
- **Mass conservation and stochastic Koopman operators**: The continuity formulation assumes conserved probability mass rather than explicitly modeling cell proliferation and death (unlike unbalanced OT methods such as VGFM or WFR-FM); extending the framework to unbalanced growth, multi-omics integration, and stochastic Koopman operators is a natural next step.

## Related Work & Insights
- **vs scNODE (Zhang et al., 2024)**: Both jointly learn a VAE and latent dynamics, but scNODE relies on an unconstrained neural ODE whose rollout error grows beyond the training window; KoopCell replaces it with a spectrally structured linear Koopman generator evaluated via matrix exponentials.
- **vs LGP-OT (Balik & Lähdesmäki, 2026) / PI-SDE (Jiang & Wan, 2024)**: LGP-OT and PI-SDE achieve strong short-range interpolation via latent Gaussian processes and physics-informed SDEs, yet lack explicit branching mechanisms and linear semigroup extrapolation structure, trailing KoopCell-M across all three datasets on Medium and Hard extrapolation.
- **vs VGFM (Wang et al., 2025) / MIOFlow (Huguet et al., 2022)**: These methods fit dynamics in fixed PCA or geodesic embeddings and can handle unbalanced growth, but fixed coordinates are not shaped for linear predictability and suffer larger extrapolation drift than KoopCell's jointly learned representations.
- **vs Delay Flow Matching (Zhao et al., 2026)**: Both recognize that Lipschitz ODEs cannot split connected populations and invoke non-Markovian dynamics for branching; however, KoopCell-M compresses history into a linear Gaussian Markovian embedding via Mori-Zwanzig reduction, enabling analytic conditional inference and closed-form generator estimation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unifies weak-continuity closed-form Koopman estimation with Mori-Zwanzig memory embeddings to solve unpaired snapshot learning and developmental branching together.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong theoretical proofs, spectral/branching toy controls, three high-dimensional scRNA-seq benchmarks, and biological driver/GO validation, though systematic ablations over hyperparameters ($m$, $d_h$, $\lambda_{\mathrm{weak}}$) and DAG noise are missing.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition, clean narrative flow, and candid discussion of theoretical assumptions and boundaries.
- Value: ⭐⭐⭐⭐⭐ Provides a principled, scalable framework for single-cell trajectory extrapolation and general population dynamics from unpaired snapshots.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems](supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems.md)
- [\[ICLR 2026\] Learning Explicit Single-Cell Dynamics Using ODE Representations](../../ICLR2026/computational_biology/learning_explicit_single-cell_dynamics_using_ode_representations.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[NeurIPS 2025\] Generative Distribution Embeddings: Lifting Autoencoders to the Space of Distributions for Multiscale Representation Learning](../../NeurIPS2025/computational_biology/generative_distribution_embeddings_lifting_autoencoders_to_the_space_of_distribu.md)
- [\[ICLR 2026\] BioMD: All-atom Generative Model for Biomolecular Dynamics Simulation](../../ICLR2026/computational_biology/biomd_all-atom_generative_model_for_biomolecular_dynamics_simulation.md)

</div>

<!-- RELATED:END -->
