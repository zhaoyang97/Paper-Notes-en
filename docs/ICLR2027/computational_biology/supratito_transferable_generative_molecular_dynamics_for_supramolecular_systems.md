---
title: >-
  [Paper Note] SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems
description: >-
  [ICLR 2027][Computational Biology][Generative Molecular Dynamics] SupraTITO learns transferable implicit transfer operators via periodic conditional flow matching to generate multi-molecule peptide self-assembly trajectories across unseen sequences and concentrations.
tags:
  - ICLR 2027
  - Computational Biology
  - Generative Molecular Dynamics
  - Implicit Transfer Operator
  - Supramolecular Assembly
  - Conditional Flow Matching
date: 2026-12-19
content_hash: 1364c01d551944b3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/) for clean math rendering, diagrams, and cross-venue search.

# SupraTITO: Transferable Generative Molecular Dynamics for Supramolecular Systems

**Conference**: ICLR 2027  
**arXiv**: [2610.01381](https://arxiv.org/abs/2610.01381)  
**OpenReview**: [https://openreview.net/forum?id=k8ijbuQ0VT](https://openreview.net/forum?id=k8ijbuQ0VT)  
**Area**: Computational Biology  
**Keywords**: Generative Molecular Dynamics, Implicit Transfer Operator, Supramolecular Assembly, Peptide Self-Assembly, Conditional Flow Matching  
**Web**: [https://en.papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/](https://en.papernotes.org/ICLR2027/computational_biology/supratito_transferable_generative_molecular_dynamics_for_supramolecular_systems/)  

## TL;DR
SupraTITO introduces a transferable generative molecular dynamics framework for periodic multi-molecule supramolecular systems, using molecule-consistent minimum-image displacements and periodic geometry-aware conditional flow matching to generalize peptide self-assembly structures and dynamics to unseen sequences and out-of-distribution concentrations.

## Background & Motivation
Peptide self-assembly is a canonical collective supramolecular phenomenon in which amino-acid sequence governs not only single-molecule geometry but also the intermolecular interactions that organize many chains into fibers, nanotubes, or sheets. Because environmental variables such as concentration, solvent, and temperature can redirect assembly pathways, exploring the combined space of sequences and physical conditions experimentally is prohibitive. Molecular dynamics (MD) offers microscopic resolution, yet self-assembly unfolds through slow association and reorganization across many interacting molecules. Even with coarse-grained force fields such as Martini 2.1, microsecond-scale trajectories must be simulated separately for every sequence and thermodynamic condition.

Generative molecular dynamics (GenMD) addresses this bottleneck by learning probabilistic surrogates of MD trajectories. In particular, implicit transfer operator (ITO) learning models finite-lag transition densities so that recursive sampling leaps across physical intervals orders of magnitude longer than an MD integration step. However, existing dynamical GenMD models—including Timewarp, EquiJump, TITO, and PLaTITO—target conformational dynamics of isolated molecules. Extending ITO learning to periodic supramolecular systems introduces distinct challenges: many molecules continuously form and break intermolecular contacts, naive per-site periodic displacements can tear covalent bonds across periodic boundaries, and long autoregressive rollouts must preserve both intramolecular integrity and collective assembly kinetics.

To bridge single-molecule GenMD and periodic many-body assembly, this work formulates finite-lag supramolecular evolution over a shared residue-level and topological representation rather than sequence-specific labels, enabling learned intermolecular physics to transfer across residue combinations and simulation box volumes. **Core idea: formulate finite-lag periodic peptide dynamics as conditional flow matching over molecule-consistent minimum-image displacements, pairing a translation-invariant condition encoder with a velocity network that recomputes periodic pair geometry from the intermediate flow configuration at every ODE step, achieving accurate long-rollout assembly trajectories across unseen sequences and concentrations without force supervision or auxiliary bond losses.**

## Method

### Overall Architecture
SupraTITO approximates the finite-lag periodic displacement distribution $p_\theta(\mathbf{d}_{t,\tau}\mid \mathbf{x}_t, \mathcal{S}, \mathcal{G}, \tau, \mathbf{L})$ conditioned on the current wrapped coordinates $\mathbf{x}_t$, peptide sequences $\mathcal{S}$, covalent molecular graph $\mathcal{G}$, physical time lag $\tau$, and orthorhombic box dimensions $\mathbf{L}$. Sampling a displacement $\widehat{\mathbf{d}}_{t,\tau}$, adding it to $\mathbf{x}_t$, and wrapping back into the box yields the next configuration $\widehat{\mathbf{x}}_{t+\tau}=\operatorname{wrap}_{\mathbf{L}}(\mathbf{x}_t+\widehat{\mathbf{d}}_{t,\tau})$. The model separates a condition network from a velocity network: for each physical transition, the condition network runs once on the observed periodic geometry and lag to produce per-site context vectors, while the velocity network integrates a flow ODE from Gaussian noise over flow time $u\in[0,1]$, recomputing periodic pair distances at every intermediate configuration implied by $\mathbf{x}_t+\mathbf{z}_u$. Repeating this transition with fresh Gaussian noise generates stochastic microsecond-scale assembly trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current State x_t + Sequences S<br/>Topology G + Lag τ + Box L"] --> B["Periodic Geometry & Directed Topology<br/>Nonuniform MIC Bins + Directed Bond Labels"]
    B --> C["Condition Encoder f_cond<br/>Single Pass, Translation-Invariant Context c_{t,τ}"]
    C --> D["Flow-Time Intermediate Geometry Recomputation<br/>v_θ(z_u, u; c_{t,τ}) Updates x_u^flow Pairs"]
    D --> E["Molecule-Consistent MIC Displacement Target<br/>Euler Integration to d̂_{t,τ} + Periodic Wrap"]
    E -->|Recursive Rollout for Next Physical Lag| A
```

### Key Designs

**1. Molecule-Consistent Minimum-Image Displacement Target: preventing covalent bond tearing across periodic boundaries**

Under periodic boundary conditions (PBC), predicting independent per-site minimum-image displacements risks splitting a molecule when its two bonded sites cross opposite periodic faces within a long physical lag $\tau$. For each dipeptide $m$ represented by two backbone sites $2m-1$ and $2m$, SupraTITO first extracts the periodic intramolecular bond vector $\mathbf{b}_t^{(m)}$ and geometric center $\mathbf{g}_t^{(m)}$ under the minimum-image convention (MIC), and then decomposes the lag-$\tau$ transition into a shared molecular center translation and an internal bond-vector change:

$$\Delta\mathbf{g}_{t,\tau}^{(m)}=\operatorname{MIC}_{\mathbf{L}}\left(\mathbf{g}_{t+\tau}^{(m)}-\mathbf{g}_{t}^{(m)}\right),\qquad \Delta\mathbf{b}_{t,\tau}^{(m)}=\mathbf{b}_{t+\tau}^{(m)}-\mathbf{b}_{t}^{(m)}$$

$$\mathbf{d}_{t,\tau,2m-1}=\Delta\mathbf{g}_{t,\tau}^{(m)}-\frac{1}{2}\Delta\mathbf{b}_{t,\tau}^{(m)},\qquad \mathbf{d}_{t,\tau,2m}=\Delta\mathbf{g}_{t,\tau}^{(m)}+\frac{1}{2}\Delta\mathbf{b}_{t,\tau}^{(m)}$$

Because bonded sites share a single molecular translation, this target reconstructs the wrapped future configuration exactly without adding any model parameters. Even without force targets or explicit bond-length regularizers, generated trajectories preserve intramolecular bond distributions over hundreds of recursive steps.

**2. Periodic Geometry and Directed Topology Representation: shared inductive bias for sequence and concentration transfer**

Rather than assigning a categorical ID to each full peptide sequence, SupraTITO represents every retained site by concatenating a learned amino-acid embedding with a molecular role embedding (distinguishing N-terminal and C-terminal positions in dipeptides). For every ordered pair $(i,j)$, the model computes the minimum-image relative vector, Euclidean distance, and unit direction, discretizing distances into 64 nonuniform bins (0.025 nm resolution across 0.1–0.6 nm for bonded and short-range contacts, widening out to 10.5 nm) and concatenating a 3-class directed bond indicator (nonbonded and the two intramolecular bond directions).

This representation unlocks two forms of generalization simultaneously. Unseen peptide sequences—including reverse-order pairs held out together—are naturally expressed as compositions of learned residue types, terminal roles, and directed covalent connectivity. Meanwhile, because no explicit concentration variable is fed into the network, changes in simulation box volume enter directly through minimum-image pair distances and local encounter geometry, allowing the learned operator to react to the physical environment rather than memorizing a fixed aggregate state per sequence.

**3. Condition Encoder and Flow-Time Intermediate Geometry Recomputation: balancing rollout efficiency with physical consistency**

Adapted from the Proteína transformer, SupraTITO uses a 4-layer condition network and a 6-layer velocity network totaling roughly 3 million parameters. The condition network never receives absolute Cartesian coordinates; it processes translation-invariant periodic pair features and a sinusoidal lag embedding once per physical transition to yield fixed per-site contexts $\mathbf{c}_{t,\tau}$. Pair features modulate both attention logits and value updates inside every transformer layer, omitting costly triangle attention and iterative pair updates.

At each ODE evaluation over flow time $u\in[0,1]$, the velocity network forms the implied intermediate configuration $\mathbf{x}_u^{\mathrm{flow}}=\operatorname{wrap}_{\mathbf{L}}(\mathbf{x}_t+\mathbf{z}_u)$, recomputes its periodic pair geometry on the fly, and modulates that pair representation with the flow-time embedding via adaptive layer normalization. Giving the vector field live access to intermediate bond lengths and intermolecular contacts acts as continuous geometric feedback along the generative path, stabilizing long recursive rollouts.

### Loss & Training
SupraTITO is trained with linear-path conditional flow matching plus a small Gaussian perturbation ($\sigma=0.01$). Given a time-lagged MD pair $(\mathbf{x}_t, \mathbf{x}_{t+\tau})$, noise samples $\mathbf{z}_0,\bm{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_{3N})$, and $u\sim\mathcal{U}(0,1)$, the interpolated displacement $\mathbf{z}_u=(1-u)\mathbf{z}_0+u\mathbf{d}_{t,\tau}+\sigma\bm{\epsilon}$ is regressed via masked mean squared error:

$$\mathcal{L}_{\mathrm{SupraTITO}}=\mathbb{E}\!\left[\frac{1}{3\sum_{i}w_{i}}\sum_{i=1}^{N}w_{i}\left\|\mathbf{v}_{\theta,i}(\mathbf{z}_{u},u;\mathbf{c}_{t,\tau})-(\mathbf{d}_{t,\tau,i}-\mathbf{z}_{0,i})\right\|_{2}^{2}\right]$$

where $w_i$ masks padded sites. Training draws from 320 coarse-grained Martini 2.1 MD trajectories ($1.25\,\mu\mathrm{s}$ each, 100 dipeptides / 200 backbone sites at ~100 mM, saved every 2.5 ps), uniformly sampling physical lags between 1 and 1000 frames (2.5 ps–2.5 ns) with shared random periodic translations for augmentation. Optimization uses AdamW (learning rate $10^{-4}$, zero weight decay, gradient clipping 0.1, global batch size 768) for 1,000 epochs on 32 NVIDIA H100 GPUs in bfloat16 (~1,300 GPU-hours). At inference, applying lag $\tau=1000$ frames (2.5 ns) with 100 explicit Euler steps per transition generates a full $1.25\,\mu\mathrm{s}$ trajectory (500 transitions) in ~2 minutes on one H100 GPU, compared to ~2 hours for reference MD.

## Key Experimental Results

### Main Results
On the exhaustive 400-dipeptide benchmark with a reverse-pair-grouped split (320 training / 80 held-out sequences, ensuring both XY and YX lie in the same partition), SupraTITO is evaluated against a direct ensemble prediction (DEP) baseline trained on the exact same trajectory corpus and molecular/periodic representations to sample late-window (final 125 ns) configurations directly. Parentheses indicate standard deviations in the final reported digits across five stochastic ensembles:

| Observable / Metric (Late 125 ns) | SupraTITO MAE/Dist ↓ | DEP MAE/Dist ↓ | SupraTITO Pearson $r$ ↑ | DEP Pearson $r$ ↑ |
|---|---|---|---|---|
| SASA ($\mathrm{nm}^2$) | **5.733(429)** | 15.167(125) | **0.990(1)** | 0.924(1) |
| Peptide Contacts | **7.720(606)** | 18.802(231) | **0.991(1)** | 0.921(1) |
| Largest-Cluster Fraction | **0.0343(27)** | 0.0779(10) | **0.982(1)** | 0.917(2) |
| Cluster $R_g$ (nm) | **0.0405(36)** | 0.1032(28) | **0.981(2)** | 0.897(5) |
| Nematic Order | **0.0132(11)** | 0.0311(10) | **0.989(2)** | 0.903(5) |
| Shape Anisotropy ($\kappa^2$) | **0.0231(3)** | 0.0404(6) | **0.983(2)** | 0.929(3) |
| SASA Wasserstein $W_1$ ($\mathrm{nm}^2$) | **6.03(32)** | 15.55(15) | – | – |
| SASA KS Distance | **0.340(14)** | 0.507(5) | – | – |

### Ablation Study
Additional experiments probe training-sequence coverage, out-of-distribution concentration transfer (fixed 100 peptides, varying box volume), finite-size scaling (varying peptide count), and inference throughput:

| Config / Transfer Axis | Key Result | Note |
|---|---|---|
| Training-sequence coverage (40 → 80 → 160 → 320 sequences) | Range-normalized MAE drops and Pearson $r$ rises monotonically across all 6 observables | Transfer keeps improving well after all 20 amino acids appear in training; 160-sequence SupraTITO nearly matches full-data 320-sequence DEP |
| Concentration transfer (50–150 mM, 22 fixed-$M$ systems, 6 sequences) | Reproduces dispersed (AG/KR), strongly assembling (FF/FH), and concentration-sensitive (IK/QI) responses | Includes dilute 50 mM conditions and held-out sequence QI, tracking both late cluster fraction and full SASA trajectories |
| System-size transfer ($M\in\{50, 150, 200\}$, 6 new-size conditions) | Architecture runs cleanly on variable site counts, but FF stays too dispersed at $M=50$ and QI fails to recover partial assembly at $M=200$ | Variable-size architectural compatibility does not guarantee physical finite-size transfer without multi-size training data |
| Compute cost (1.25 $\mu$s trajectory) | ~2 min per system on 1×H100 (~0.25 s/step single, ~6.4 s/step for batch of 80) vs. ~2 h for MD | ~60× speedup over single-system CG-MD with strong batch parallelism |

### Key Findings
- **Finite-lag transition learning substantially outperforms direct static ensemble prediction**: Because DEP must infer the entire late many-body distribution from sequence alone, while SupraTITO learns local configuration changes from overlapping trajectory pairs conditioned on the current assembly state, SupraTITO cuts MAE by ~43%–63% across all six structural observables and reduces SASA Wasserstein distance from 15.55 to 6.03 $\mathrm{nm}^2$, while also resolving temporal assembly kinetics.
- **Deviations concentrate in dynamic intermediate regimes**: Across the 80 held-out sequences, dispersed (e.g., AT) and strongly aggregated (e.g., YP) systems match MD closely, whereas larger discrepancies and rollout variance arise mainly in intermediate sequences (e.g., LQ) that continuously associate and dissociate over the averaging window.
- **Joint preservation of contact memory and intramolecular fidelity**: Using baseline-corrected intermittent contact persistence integrated over 0–25 ns, SupraTITO captures sequence-dependent peptide-pair contact memory (with modest underestimation for the longest-lived contacts) while keeping intramolecular bond-length distributions closely aligned with MD throughout 500-step recursive rollouts.

## Highlights & Insights
- **Zero-parameter periodic integrity via center-plus-bond displacement targets**: Reparameterizing periodic displacements into shared molecular center translation plus internal bond change ($\Delta\mathbf{g} \pm \tfrac{1}{2}\Delta\mathbf{b}$) eliminates boundary-induced bond tearing without auxiliary losses or extra parameters. This construction transfers directly to other coarse-grained multi-molecule systems such as lipid bilayers and surfactant micelles.
- **Emergent concentration sensitivity from periodic pair geometry alone**: Despite training solely at 100 mM, SupraTITO generalizes down to 50 mM—including for the unseen sequence QI—without receiving an explicit concentration feature. Encoding box geometry strictly through translation-invariant minimum-image distances forces the operator to learn local physical interactions rather than memorizing sequence-level outcomes.
- **Live pair-geometry recomputation along the generative ODE**: Rewrapping $\mathbf{x}_t+\mathbf{z}_u$ and rebuilding pair features at every flow step allows the velocity network to observe nascent steric clashes and bond stretches during integration, explaining why long recursive rollouts remain stable without post-hoc correction.

## Limitations & Future Work
- **Single peptide length, composition, concentration, and system size in training**: All training trajectories consist of 100 homogeneous dipeptides (two backbone beads per molecule) at 100 mM. Extending to longer peptides, multi-component co-assembly, and arbitrary system sizes will require training across diverse lengths, compositions, and box sizes—as underscored by the inconsistent finite-size transfer results.
- **Single reference trajectory per condition and coarse-grained resolution**: Having one MD replicate per sequence limits evaluation of multi-pathway kinetics and polymorphic metastable states. Moreover, retaining only Martini 2.1 backbone beads inherits coarse-grained force-field limitations and omits atomistic hydrogen bonding or side-chain packing; future work can couple SupraTITO with backmapping or partially latent atomistic flow models (e.g., La-Proteina).
- **Euclidean displacement interpolation and quadratic attention scaling**: Interpolating periodic displacements in Euclidean space before wrapping could be replaced by native flow matching on the periodic torus. Scaling beyond 200 sites to larger supramolecular assemblies will also require replacing global $O(N^2)$ self-attention with local geometric message passing paired with efficient periodic long-range interactions.

## Related Work & Insights
- **vs TITO / PLaTITO (Diez et al., 2026; Antoniadis et al., 2026)**: Both learn transferable implicit transfer operators for finite-lag trajectory generation, but focus on single-protein conformational dynamics; SupraTITO generalizes this paradigm to periodic multi-molecule collective assembly via molecule-consistent minimum-image displacements and directed covalent topology.
- **vs Direct Ensemble Prediction (e.g., Boltzmann Generators / BioEmu)**: Equilibrium or direct ensemble models target static distributions without temporal ordering; SupraTITO's controlled comparison on identical data and representations demonstrates that finite-lag dynamical learning yields both higher late-ensemble accuracy and full temporal dynamics.
- **vs ML-guided Peptide Assembly Screening (Batra et al., 2022; Shmilovich et al., 2020)**: Prior supervised and active-learning methods predict scalar aggregation propensities or static morphology descriptors to prioritize candidates, whereas SupraTITO directly generates microscopic 3D trajectories capturing assembly pathways, cluster morphology, and contact persistence.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic extension of transferable implicit transfer operators to periodic multi-molecule supramolecular assembly, backed by clean molecule-consistent MIC targets and flow-time geometry recomputation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 400-dipeptide benchmark with reverse-pair grouping, structural/distributional/dynamical/bond-fidelity metrics, coverage sweeps, matched DEP baseline, and candid concentration and finite-size transfer tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulation of periodic boundary handling, transparent metric definitions, and honest reporting of failure modes such as finite-size transfer.
- Value: ⭐⭐⭐⭐☆ Establishes a strong methodological blueprint and benchmark for transferable generative molecular dynamics in soft matter and supramolecular engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] KoopCell: Koopman-Based Generative Model for Learning Single-Cell Dynamics from Distribution Snapshots](koopcell_koopman-based_generative_model_for_learning_single-cell_dynamics_from_d.md)
- [\[ICLR 2026\] MarS-FM: Generative Modeling of Molecular Dynamics via Markov State Models](../../ICLR2026/computational_biology/mars-fm_generative_modeling_of_molecular_dynamics_via_markov_state_models.md)
- [\[ICLR 2027\] Finsler Flow Matching: Dynamics-Aware Geodesic Interpolation for Single-Snapshot Trajectory Inference](finsler_flow_matching_dynamics-aware_geodesic_interpolation_for_single-snapshot_.md)
- [\[ICLR 2027\] SIGMA: Semantic Identifier Grouping for Molecular Autoregression](sigma_semantic_identifier_grouping_for_molecular_autoregression.md)
- [\[ICLR 2027\] CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](calibhyper_chance-corrected_relational_hypergraphs_for_few-shot_molecular_proper.md)

</div>

<!-- RELATED:END -->
