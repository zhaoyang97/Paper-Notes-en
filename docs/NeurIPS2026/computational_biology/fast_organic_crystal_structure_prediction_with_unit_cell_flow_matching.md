---
title: >-
  [Paper Note] Fast Organic Crystal Structure Prediction with Unit Cell Flow Matching
description: >-
  [NeurIPS 2026][computational_biology][Crystal Structure Prediction] Clari introduces a unit cell flow matching model that generates redundancy-free crystals via pair-bias attention, accelerating sampling by 15-30x and enabling all-atom energy re-ranking without relaxation.
tags:
  - Computational Biology
  - computational_biology
  - Crystal Structure Prediction
  - Flow Matching
  - Unit Cell Modeling
date: 2026-10-27
content_hash: 8d02f05937287a02
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# Fast Organic Crystal Structure Prediction with Unit Cell Flow Matching

**Conference**: NeurIPS 2026  
**arXiv**: [2606.03199](https://arxiv.org/abs/2606.03199)  
**OpenReview**: [https://openreview.net/forum?id=KD4i8hE0Rc](https://openreview.net/forum?id=KD4i8hE0Rc)  
**Code**: [https://github.com/aspuru-guzik-group/clari](https://github.com/aspuru-guzik-group/clari)  
**Area**: Computational Biology  
**Keywords**: crystal structure prediction, flow matching, unit cell modeling, pair-bias attention, virtual screening  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching/](https://en.papernotes.org/NeurIPS2026/computational_biology/fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching/)  

## TL;DR
Clari proposes a flow matching model that jointly models atomic Cartesian coordinates and lattice vectors directly on a single unit cell, discarding expensive bulk supercell crops and triangle-update layers to achieve a 15–30× sampling speedup over OXtal while enabling seconds-scale organic crystal structure prediction and practical high-throughput solid-state screening.

## Background & Motivation
The physicochemical properties of organic solids (such as solubility, thermodynamic stability, and optoelectronic behavior) are critically governed by the packing arrangements of molecules in the crystalline solid state. Consequently, crystal structure prediction (CSP) is indispensable across drug polymorph screening, agrochemicals, organic semiconductors, and energetic materials. However, because the potential energy landscapes of molecular crystals are notoriously rugged, traditional CSP relies on an exhaustive computational funnel: candidate structures are first generated via quasi-random search or evolutionary algorithms, followed by iterative filtering and expensive density functional theory (DFT) geometry relaxations. This conventional paradigm typically consumes several CPU-years per molecule, confining CSP to a handful of high-value pharmaceutical pipelines and rendering the screening of ultra-large virtual libraries computationally intractable.

Recent generative frameworks such as OXtal represented a major milestone by formulating CSP as an end-to-end conditional generation problem. However, OXtal inherited costly architectural choices from biomolecular foundation models like AlphaFold3: to bypass explicit lattice parameterization and avoid unphysical distortions, it constructs large crops of the bulk material consisting of multiple symmetry-related molecular copies, and propagates pairwise geometric interactions through cubic-complexity triangle-update layers. Consequently, sampling remains slow—taking tens of seconds to minutes per molecule—which continues to pose a formidable bottleneck for million-scale screening campaigns.

Addressing the core tension between generative expressiveness and sampling throughput, this paper argues that the central bottleneck in generative CSP does not lie in geometric representation capacity, but in the redundancy of modeling bulk supercell crops and unneeded triangular updates. By treating primitive lattice vectors as virtual atomic tokens and incorporating physically informed priors into a flow matching framework, accurate crystal generation can be accomplished directly within a single unit cell. **The core idea is to represent lattice vectors as virtual atomic tokens within a single unit cell flow matching framework (Clari), replace expensive triangle layers with pure pair-bias attention, and jointly model all atoms (including explicit hydrogens) to enable relaxation-free energy re-ranking and seconds-scale crystal prediction.**

## Method

### Overall Architecture
Clari takes as input exclusively the 2D molecular graph of each constituent molecule in the unit cell (atom features such as atomic numbers, alongside bond adjacency matrices), without requiring pre-computed 3D conformers, space groups, or RDKit-sanitizable molecules. The model outputs the 3D Cartesian coordinates of all atoms within the unit cell and the $3 \times 3$ lattice matrix defining periodic boundary conditions.

The overall inference pipeline proceeds across three primary stages: first, initial unit cell parameters and atomic Gaussian noise are sampled from a data-informed prior distribution; second, the lattice vectors are concatenated with atomic coordinates as three virtual tokens, and a Diffusion Transformer (DiT) parameterized with pair-bias attention and self-conditioning predicts the joint velocity field along the linear interpolation trajectory; finally, a Heun ODE solver integrates the continuous velocity field over 20–50 steps to produce full all-atom unit cells, which can be directly scored and re-ranked using the Universal Model for Atoms (UMA) without intermediate hydrogen decoration or geometry optimization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: 2D Molecular Graph<br/>(atom features F + bond matrix E)"] --> B["Prior Sampling & Initialization<br/>Fitted lattice prior p0 + Gaussian noise"]
    B --> C["Virtual Lattice Token Augmentation<br/>L/2 concatenated with C as (3+N) sequence"]
    C --> D["Unit Cell Flow Matching DiT Trunk<br/>Pair-bias attention + endpoint self-conditioning"]
    D --> E["Continuous Velocity ODE Integration<br/>20-50 Heun steps yielding (L, C)"]
    E --> F["Test-Time Scaling & Energy Re-ranking<br/>Relaxation-free UMA scoring on all-atom crystals"]
    F --> G["Output: Ranked Stable Crystal Candidates"]
```

### Key Designs

**1. Virtual Lattice Tokens and Single Unit Cell Flow Matching: Eliminating Bulk Redundancy**

To overcome the heavy memory footprint and computational cost incurred by bulk crop expansions in prior work like OXtal, Clari formulates coordinate and lattice generation directly within a single, redundancy-free unit cell. For a crystal cell containing $N$ atoms, let the lattice matrix be $\bm{L} \in \mathbb{R}^{3 \times 3}$ (with primitive vectors as rows) and the zero-centered Cartesian atom coordinates be $\bm{C} \in \mathbb{R}^{N \times 3}$. Clari treats the scaled lattice vectors as three additional "virtual atom" nodes and stacks them row-wise to construct an augmented coordinate matrix:
$$\bm{x} = \frac{1}{\sigma}\begin{pmatrix} \frac{1}{2}\bm{L} \\ \bm{C} \end{pmatrix} \in \mathbb{R}^{(3+N) \times 3}$$
where $\sigma$ normalizes the components to unit variance across the dataset. Under the linear interpolant $\bm{x}_t = (1-t)\bm{x}_0 + t\bm{x}_1$, the network $v_\theta$ is trained via the flow matching objective:
$$\mathcal{L}_{\mathrm{FM}} = \mathbb{E}_{t, \bm{x}_0, \bm{x}_1} \left[ \|v_\theta(\bm{x}_t, t) - (\bm{x}_1 - \bm{x}_0)\|^2 \right]$$
By regressing lattice deformation and atomic translation jointly through a unified token stream, Clari dispenses with explicit supercell tiling, cutting dimensional redundancy at the root.

**2. Pair-Bias Attention Replacing Triangle Layers: Reducing Complexity from Cubic to Quadratic**

To eliminate the $O(N^3)$ computational and memory bottleneck of the triangle multiplicative update layers used in AlphaFold3 and OXtal, Clari implements a Diffusion Transformer (DiT) backbone driven by pair-bias attention. Pairwise geometric and topological features $\bm{z}_{ij}$—comprising bond orders, shortest-path graph distances, Euclidean coordinates, and minimum periodic image distances ($\min_{\bm{z} \in \{-1,0,1\}^3} \|\bm{p}_i - \bm{p}_j - \bm{L}^\top \bm{z}\|$)—are embedded into discrete distance bins. In each transformer block, these pair features are projected linearly and added directly as attention logit biases, bypassing heavy node-triplet updates. Combined with SwiGLU activations, QK-Norm, and AdaLN-Zero conditioning, Clari scales efficiently up to 173M parameters (Clari-L) and effortlessly handles unit cells with up to 512 atoms.

**3. Data-Informed Lattice Prior and Periodic Auxiliary Losses: Suppressing Degeneracies and Clashes**

In generative crystal modeling, an isotropic Gaussian prior $\bm{x}_0 \sim \mathcal{N}(\bm{0}, \bm{I})$ frequently samples degenerate lattices with near-zero densities, extreme aspect ratios, or collapsed angles. Clari instead constructs a data-informed prior $p_0$ by decomposing the lattice into atom number density $\rho = N/|\det \bm{L}|$, cell angles $(\alpha, \beta, \gamma)$, and sorted volume-normalized lengths $(a, b, c) = (\|\bm{l}_1\|, \|\bm{l}_2\|, \|\bm{l}_3\|) / V^{1/3}$, fitting independent Gaussian distributions to each from the Cambridge Structural Database (CSD). During sampling, initial lattice parameters are drawn from this fitted prior before applying random rotations and signed permutations. Furthermore, to prevent steric overlap along the flow trajectory, Clari enforces two auxiliary losses on the single-step estimated endpoint $\hat{\bm{x}}_1$: a relative lattice volume error loss $\mathcal{L}_{\mathrm{vol}}$ and a periodic pairwise distance and clash penalty:
$$\mathcal{L}_{\mathrm{pair}} = \sum_{(i,j) \in \Lambda} \left[ |\hat{d}_{ij} - d_{ij}| + 5 \cdot \max(0, \alpha_{ij} - \hat{d}_{ij}) \right]$$
This auxiliary guidance actively penalizes unphysical atomic collisions early during integration.

**4. All-Atom Modeling and Relaxation-Free Test-Time Compute: Seamless Energy Re-ranking**

Most molecular and crystal generative models generate only heavy-atom skeletons, requiring downstream post-processing with empirical hydrogen addition algorithms and force-field relaxations. Clari explicitly models all atoms, including hydrogen atoms, throughout training and inference. Because the generated crystals possess complete, physically coherent hydrogen bonding networks, candidate structures can be immediately evaluated with machine learning interatomic potentials such as UMA (Universal Model for Atoms). Adopting a best-of-$N$ test-time compute strategy (e.g., sampling $N=150$ candidates and selecting the top 30 by UMA energy), Clari achieves major gains in blind-test solve rates while adding only seconds of compute and bypassing expensive local DFT relaxations.

### Loss & Training
The complete training objective combines the lattice and coordinate flow matching losses with the geometric auxiliary penalties:
$$\mathcal{L}_{\mathrm{Clari}} = \mathcal{L}_{\mathrm{FM}}^{\bm{L}} + \mathcal{L}_{\mathrm{FM}}^{\bm{C}} + \mathcal{L}_{\mathrm{vol}} + \mathcal{L}_{\mathrm{pair}}$$
Training timesteps are drawn from a $\text{Beta}(1.8, 1)$ distribution to emphasize late-stage local refinement. Self-conditioning is enabled with 50% probability, recycling the model's own endpoint estimate $\hat{\bm{x}}_1$ from the prior step. Transformer weight matrices are optimized using the Muon optimizer, while remaining parameters are updated with Adam, achieving full convergence after 150,000 steps on 8 NVIDIA H100 GPUs.

## Key Experimental Results

### Main Results
On the OXtal held-out test suites (Rigid and Flexible subsets) and the Cambridge Crystallographic Data Centre (CCDC) Blind Tests (CSP5, CSP6, CSP7), models are evaluated using the standard COMPACK 15-molecule cluster match rate ($\text{Sol}@k$, requiring $\ge 8/15$ molecules matched with $\text{RMSD}_{15} < 2$ Å and no collisions). When $k < n_s$, candidates are filtered by UMA single-point energy.

| Dataset | Metric | Clari-L (150→30) | OXtal (30) | Relative Gain |
|---|---|---|---|---|
| Rigid (50) | Sol@30 (↑) | **0.772** | 0.300 | +0.472 (+157.3%) |
| Flexible (50) | Sol@30 (↑) | **0.346** | 0.220 | +0.126 (+57.3%) |
| CSP5 (6) | Sol@30 (↑) | **0.789** | 0.167 | +0.622 (+372.5%) |
| CSP6 (5) | Sol@30 (↑) | **0.480** | 0.200 | +0.280 (+140.0%) |
| CSP7 (8) | Sol@30 (↑) | **0.263** | 0.125 | +0.138 (+110.4%) |
| CSD Teaching (773) | Sol@30 (↑) | **0.484** | – | Strong new benchmark baseline |

In terms of wall-clock computational efficiency, sampling 150 crystal candidates per molecule and down-selecting to the top 30 via UMA energy ranking takes Clari-L only **6.0 seconds** on an H100 GPU (pure sampling takes only 2.2 seconds). This represents a **15–30× pure generation speedup** and a **5–8× end-to-end speedup** over OXtal on identical CSP Blind Test benchmarks.

### Ablation Study
On the CSD validation set, key architectural choices, priors, and training strategies were ablated (reporting bootstrap means over 5000 resamples):

| Config | Clash Rate (%, ↓) | PoseBusters Pass (%, ↑) | Vol. Error (%, ↓) | EMD PDD Error (↓) | Note |
|---|---|---|---|---|---|
| A (Base DiT) | 25.00 ± 0.50 | 78.14 ± 0.42 | 2.07 ± 0.05 | 11.01 ± 0.05 | Base DiT with mean-pooled lattice prediction |
| B (+ virtual lattice tokens) | 23.25 ± 0.49 | 79.04 ± 0.41 | 2.22 ± 0.05 | 11.09 ± 0.05 | Simplified single-stream tokenization |
| C (+ auxiliary losses) | 20.33 ± 0.47 | 80.11 ± 0.40 | 1.79 ± 0.04 | 10.37 ± 0.04 | Adds volume and pairwise clash losses |
| D (+ self-conditioning) | 9.79 ± 0.35 | 85.23 ± 0.35 | 1.55 ± 0.04 | 9.66 ± 0.03 | Endpoint recycling cuts clashes by over 50% |
| E (D + standard normal $p_0$) | 9.32 ± 0.33 | 84.89 ± 0.36 | 2.88 ± 0.06 | 10.71 ± 0.05 | Isotropic Gaussian severely degrades geometry |
| Clari-M (Final Medium model) | 9.56 ± 0.35 | **87.34 ± 0.34** | 1.59 ± 0.04 | 9.56 ± 0.03 | Incorporates Beta(1.8, 1) time schedule |
| Clari-L (Final Large model) | **7.69 ± 0.32** | 85.89 ± 0.39 | **1.50 ± 0.04** | **9.28 ± 0.03** | Scaled to 173M parameters, best across metrics |

### Key Findings
- **Self-Conditioning delivers the largest physical fidelity boost**: Introducing endpoint self-conditioning cuts the atomic clash rate from 20.33% to 9.79% and boosts PoseBusters validity by over 5%, proving that recycling endpoint predictions stabilizes early trajectory integration.
- **Fitted lattice priors prevent unphysical volume expansions**: Replacing the data-informed prior with a standard isotropic Gaussian (Model E) causes relative volume error to surge by 85% (from 1.55% to 2.88%), accompanied by worse EMD PDD distances, demonstrating that unconstrained Gaussian priors fail to represent periodic unit cell boundaries.
- **Broad chemical generality beyond RDKit constraints**: Clari generalizes robustly to non-RDKit-sanitizable systems, including $\text{C}_{60} \cdot \text{Co}_2(\text{CO})_8$ fullerene cocrystals, octaphenyl POSS cages, and transition-metal clusters like the $[(\text{CH}_3)_3\text{PtI}]_4$ cubane tetramer, expanding generative CSP beyond narrow drug-like chemical spaces.

## Highlights & Insights
- **Virtual lattice token formulation**: Concatenating lattice vectors directly into the coordinate matrix as virtual atom tokens provides an elegant, unified representation that eliminates the need for periodic supercell tiling.
- **Lightweight pair-bias attention over triangle updates**: Proves that expensive $O(N^3)$ triangle multiplication layers from protein folding are unnecessary for molecular crystals; additive periodic distance pair biases sufficiently capture intermolecular packing forces.
- **Explicit all-atom generation enables seamless test-time compute**: Jointly generating hydrogen coordinates removes the geometric artifacts of post-hoc hydrogen decoration, unlocking direct inference-time scaling via pre-trained ML interatomic potentials (UMA).

## Limitations & Future Work
- **Lack of stereochemical conditioning**: The 2D molecular graph input does not encode stereocenters or chiral tags, limiting fine-grained control over enantiopure versus racemic crystal forms in drug development.
- **Preset stoichiometric units ($Z$) required**: Clari requires specifying the number of molecules per unit cell ($Z$) at inference time. While common values ($Z \in \{1, 2, 4\}$) can be swept easily, joint prediction of $Z$ remains an open challenge.
- **Occasional steric clashes and voids**: The model occasionally generates packing arrangements with unphysical cavities or minor clashes, suggesting that reward alignment or conditioning on experimental powder X-ray diffraction (PXRD) patterns represents a promising future frontier.

## Related Work & Insights
- **vs OXtal**: OXtal models large supercell crops with AlphaFold3-inspired triangle updates, incurring runtime costs on the order of minutes; Clari operates on single unit cells with pair-bias DiT, delivering a 15–30× speedup with higher solve rates.
- **vs MolCrystalFlow / PackFlow**: MolCrystalFlow relies on rigid-body assumptions that limit conformational flexibility, while PackFlow requires reinforcement learning alignment; Clari provides a fully flexible, all-atom flow matching framework that natively supports organometallics and complex clusters.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant virtual-lattice tokenization and triangle-free pair-bias architecture unlock seconds-scale CSP.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning validation ablations, OXtal splits, CSP blind tests, and the newly curated CSD Teaching Subset.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding clarity, rigorous geometric formulations, and compelling motivation.
- Value: ⭐⭐⭐⭐⭐ Dramatically lowers the computational barrier of CSP from CPU-years to seconds, making high-throughput virtual screening practical for materials and pharmaceuticals.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] scDFM: Distributional Flow Matching for Robust Single-Cell Perturbation Prediction](../../ICLR2026/computational_biology/scdfm_distributional_flow_matching_model_for_robust_single-cell_perturbation_pre.md)
- [\[NeurIPS 2026\] Variable-Length Generative Protein Design via Generalized Poisson Flow](https://en.papernotes.org/NeurIPS2026/computational_biology/variable-length_generative_protein_design_via_generalized_poisson_flow/)
- [\[ICML 2025\] Flexibility-conditioned Protein Structure Design with Flow Matching](../../ICML2025/computational_biology/flexibility-conditioned_protein_structure_design_with_flow_matching.md)
- [\[NeurIPS 2026\] gfnx: Fast and Scalable Library for Generative Flow Networks in JAX](https://en.papernotes.org/NeurIPS2026/computational_biology/gfnx_fast_and_scalable_library_for_generative_flow_networks_in_jax/)
- [\[ICML 2025\] Improving Flow Matching by Aligning Flow Divergence](../../ICML2025/computational_biology/improving_flow_matching_by_aligning_flow_divergence.md)

</div>

<!-- RELATED:END -->
