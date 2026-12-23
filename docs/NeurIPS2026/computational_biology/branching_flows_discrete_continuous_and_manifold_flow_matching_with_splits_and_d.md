---
title: >-
  [Paper Note] Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions
description: >-
  [NeurIPS 2026][computational_biology][flow_matching] Generative modeling over variable-length multimodal sequences via branching tree forests and learned split/deletion rates.
tags:
  - NeurIPS 2026
  - computational_biology
  - flow_matching
  - variable_length_generation
  - protein_backbone_design
date: 2026-10-26
content_hash: 718828f1bad3c819
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/) for clean math rendering, diagrams, and cross-venue search.

# Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions

**Conference**: NeurIPS 2026  
**arXiv**: [2511.09465](https://arxiv.org/abs/2511.09465)  
**Code**: [https://github.com/MurrellGroup/Onion.jl](https://github.com/MurrellGroup/Onion.jl)  
**Area**: Computational Biology  
**Keywords**: Flow Matching, Variable-length Generation, Branching Processes, Protein Backbone Design, Molecule Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/](https://en.papernotes.org/NeurIPS2026/computational_biology/branching_flows_discrete_continuous_and_manifold_flow_matching_with_splits_and_d/)  

## TL;DR
Branching Flows introduces a generative framework based on Generator Matching that transports probability paths over forests of binary trees with learned splitting and deletion rates, enabling variable-length discrete, continuous, and manifold generation while solving the unknown-length infix sampling challenge in antibody and protein design.

## Background & Motivation
Diffusion and flow matching methodologies have become dominant generative paradigms across Euclidean grids and fixed-length discrete domains. However, real-world biological and molecular applications—such as determining the variable atom count of a drug candidate, sampling antibody heavy chains, or resolving multi-chain protein backbones—inherently feature states whose element cardinality cannot be prescribed in advance. While discrete autoregressive models naturally accommodate variable length through stop tokens, causal left-to-right processing struggles when extended to continuous Euclidean coordinates and Riemannian manifolds like $SO(3)$ rotations. Existing continuous approaches, such as transdimensional jump diffusion, rely heavily on tractable Gaussian approximations for newly inserted elements, leading to severe marginal distribution mismatch and poor scaling when moving to complex geometric assemblies.

This cardinality constraint manifests as a fundamental bottleneck in computational structural biology known as the "unknown-length infix sampling" problem. In practical antibody engineering, researchers are frequently tasked with designing the hypervariable complementarity-determining region 3 (CDR3) loops situated between structurally conserved framework regions. Standard fixed-length diffusion or flow models require users to explicitly specify the loop length prior to generation, forcing artificial combinatorial scans across candidate lengths. Even in the purely discrete sequence domain, recent insertions-and-deletions frameworks like Edit Flows fail to extend to continuous structural backbones and manifold orientations, as parameterizing arbitrary continuous insertion spaces remains intractable.

The angle of attack in this work is to bridge phylogenetic branching processes with the modern mathematics of Generator Matching. Rather than attempting ad-hoc dimensional adjustments, the framework couples initial simple distributions to data distributions via an evolving forest of binary rooted plane trees, where elements drift independently along branches and stochastically bifurcate or delete according to learned rates. **Core idea: formulate variable-length generative modeling as a branching flow process over binary tree forests, where auxiliary branch indicators are marginalized out and elements dynamically duplicate or delete under learned Poisson hazard rates across discrete, continuous, and Riemannian manifold spaces.**

## Method

### Overall Architecture
Branching Flows is formulated within the Generator Matching (GM) framework. At any time $t \in [0, 1]$, the system state is an ordered list $X_t = (X_t^{(1)}, \dots, X_t^{(L_t)})$ of variable length $L_t$, where each element resides in a compound space $\mathcal{E}$ (e.g., Euclidean coordinates $\mathbb{R}^3$, $SO(3)$ orientations, or categorical amino acid labels). The objective is to transport an initial prior distribution $p(x_0)$ with length $L_0$ to the data distribution $q(x_1)$ with length $L_1$, where $L_0$ and $L_1$ are generally unequal.

To define the conditional probability paths, an auxiliary variable tuple $Z = (X_1^{+ø}, X_0, \mathcal{T}, \mathcal{A})$ is constructed during training. The data sample $X_1$ is first augmented by inserting a stochastic number of "to-be-deleted" states $ø_1$, yielding an expanded sequence $X_1^{+ø}$ of length $L_1^{+ø} > L_0$. Next, an ordered forest of $L_0$ binary rooted planar trees $\mathcal{T} = (\mathcal{T}_1, \dots, \mathcal{T}_{L_0})$ is sampled, with tree roots assigned to $X_0$ elements and leaves matched in-order to $X_1^{+ø}$. Geometric anchors $\mathcal{A}$ are computed along the internal tree nodes to steer the trajectory. As elements evolve along branches, their dynamics follow an underlying base flow generator, while branching and deletion events are dictated by hazard rate multipliers. Crucially, during inference, the tree topology and branch indicators are marginalized out, allowing a neural network to take only the current state $X_t$ and directly predict the base vector field, expected future bifurcations, and deletion probabilities.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Prior State<br/>X0 with L0 root elements"] --> B["Binary Forest & Anchor Construction<br/>Coalescent tree sampling with internal anchors A"]
    B --> C["Base Flow Drift & Diffusion<br/>OU bridges, Riemannian geodesics, and DFM"]
    C --> D["Hazard-Driven Splits and Deletions<br/>Stochastic branching and terminal pruning"]
    D --> E["Auxiliary Generator Parameterization<br/>Predicting base field, remaining splits, and deletion probability"]
    E -->|Numerical Time Stepping| F["Target Data Distribution<br/>Variable-length X1 (molecules, sequences, backbones)"]
```

### Key Designs

**1. Binary Forest Topology and Hierarchical Geometric Anchors: Smooth Coupling Across Changing Dimensions**

To establish a well-defined bridge between states of differing lengths without creating severe velocity spikes, Branching Flows uses planar binary trees that restrict splits to adjacent locations along the sequence. Internal tree branches are guided by intermediate anchors $\mathcal{A}^{\mathcal{I}}$ rather than arbitrary endpoint projections. For Euclidean coordinates, internal anchors are computed recursively from leaves to roots via descendant-weighted centroids; for manifold coordinates like $SO(3)$, they are formed via descendant-weighted geodesic interpolations; and for discrete tokens, they are designated as mask tokens. This hierarchical anchor construction ensures that parent branches initially drift toward coarse structural centers before bifurcating, preventing large trajectory jumps when elements split.

**2. Counting Flows and Deletion Flows: Transforming Dimension Jumps into Endpoint Regressions**

Directly predicting instantaneous jump intensities in non-homogeneous jump processes is notoriously unstable. Branching Flows circumvents this by formalizing splits as "Counting Flows" and deletions as "Deletion Flows" under the concept of time-dependent linear parameterizations. By introducing hazard distributions $H_{\mathrm{split}}$ and $H_{\mathrm{del}}$ on $[0, 1]$ whose integrated hazards diverge at $t=1$, the framework guarantees that all predetermined topological events occur before the terminal time. The model is parameterized in an "$X_1$-prediction" manner: rather than learning unbounded instantaneous rates, the neural network outputs scalar heads for each element predicting the expected number of remaining splits $R_{t,i}^\theta(X_t) \in (0, \infty)$ and the marginal probability of being deleted by $t=1$, $\rho_{t,i}^\theta(X_t) \in (0, 1)$.

**3. Auxiliary Generator Matching: Eliminating Latent Tree Dependencies at Inference**

In the conditional training process, elements require branch tracking vectors $G_t$ to unambiguously specify their position within the tree forest. However, requiring explicit tree indices at inference would introduce severe architectural and combinatorial complexity. Through the Auxiliary Generator Matching theorem, the authors prove that because expectations commute with the left slot of Bregman divergences under gradients, training an unconditioned network $\mathcal{L}_t^\theta(X_t)$ over the joint paths $(X_t, G_t) \sim p_{t|Z}$ recovers the exact marginal infinitesimal generator where both $Z$ and $G_t$ are integrated out. Consequently, the network receives only the physical state $X_t$ and time $t$, executing independent element-wise Poisson sampling and in-place duplications during inference.

### A Worked Example
Consider designing a variable-length CDR3 loop between fixed framework anchors in a nanobody:
1. **Prior Initialization**: The designable infix between the framework boundaries is initialized with $L_0 = 1$ residue consisting of standard Gaussian noise for $C_\alpha$ coordinates and a discrete mask token.
2. **Early Expansion ($t \in [0, 0.3]$)**: Driven by the base Ornstein–Uhlenbeck drift, the single element migrates toward the approximate geometric center of the binding pocket. The split head detects insufficient length ($R_{t,i}^\theta > 4$), triggering an in-place bifurcation into two adjacent residues.
3. **Mid-trajectory Growth and Pruning ($t \in [0.3, 0.7]$)**: The two daughter elements propagate along the binding interface. Subsequent split events expand the chain from 2 to 18 residues. Concurrently, a locally compressed segment experiences high predicted deletion probability ($\rho_{t,i}^\theta \approx 0.92$), and the corresponding elements are removed, preventing steric clash.
4. **Late Refinement ($t \in [0.7, 1.0]$)**: Splitting hazards drop to zero as the chain stabilizes at 16 residues. Continuous backbone coordinates settle into stable loop conformations, and categorical discrete heads resolve from uniform distributions into specific amino acid identities, producing an unconstrained, clash-free CDR3 loop.

### Loss & Training
The Conditional Branching Flows loss $L_{\mathrm{CBF}}(\theta)$ decomposes into a sum of three Bregman divergences evaluated over stochastic draws of $t \sim \mathcal{D}[0, 1]$, $Z \sim p_Z$, and $(X_t, G_t) \sim p_{t|Z}$:
$$
L_{\mathrm{CBF}}(\theta) = \mathbb{E}_{t, Z, (X_t, G_t)} \left[ \mathcal{L}_{\mathrm{split}} + \mathcal{L}_{\mathrm{del}} + \mathcal{L}_{\mathrm{base}} \right]
$$
Specifically, for each element $i \in \{1, \dots, L_t\}$:
1. **Split Count Loss (Poisson negative log-likelihood)**:
$$
\mathcal{L}_{\mathrm{split}} = \sum_{i=1}^{L_t} \left( R_{t,i}^\theta(X_t) - R_{t,i}^{Z, G_t}(X_t) \log R_{t,i}^\theta(X_t) \right)
$$
2. **Deletion Loss (Binary cross-entropy)**:
$$
\mathcal{L}_{\mathrm{del}} = \sum_{i=1}^{L_t} \left( - \left[ \rho_{t,i}^{Z, G_t} \log \rho_{t,i}^\theta(X_t) + (1 - \rho_{t,i}^{Z, G_t}) \log (1 - \rho_{t,i}^\theta(X_t)) \right] \right)
$$
3. **Base Generator Loss**:
$$
\mathcal{L}_{\mathrm{base}} = \sum_{i=1}^{L_t} D_{t, X_t, i}^{\mathrm{base}} \left( F_{t,i}^{Z, G_t, \mathrm{base}}(X_t), F_{t,i}^{\theta, \mathrm{base}}(X_t) \right)
$$
Optimization is conducted via stochastic gradient descent using the Muon optimizer for 2D transformer weight matrices combined with AdamW for layer normalizations and output heads. Inference uses a cosine-spaced time grid $t = 1 - (\cos(\pi s) + 1)/2$.

## Key Experimental Results

### Main Results
On the Observed Antibody Space (OAS) heavy-chain sequence generation benchmark, Branching Flows was evaluated against an Oracle-length Discrete Flow Matching (DFM) model (which receives the ground-truth target length) and Edit Flows. Distribution matching is measured via the two-sample Kolmogorov–Smirnov statistic $1 - \mathrm{KS}_D \in [0, 1]$ (higher is better) across both unconditional generation and conditional segment completion.

| Setting | Method | Sequence Length | Diversity | Novelty | CDR3 Length | AbNatiV Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Unconditional** | Oracle length | 0.995 | 0.899 | 0.903 | 0.984 | 0.943 |
| | **Branching Flows** | **0.986** | **0.894** | **0.888** | **0.989** | **0.931** |
| | Edit Flows | 0.989 | 0.713 | 0.770 | 0.983 | 0.769 |
| **Conditional** | Oracle length | 0.986 | 0.972 | 0.956 | 0.987 | 0.988 |
| | **Branching Flows** | **0.976** | **0.942** | **0.917** | **0.978** | **0.981** |
| | Edit Flows | 0.931 | 0.885 | 0.869 | 0.968 | 0.886 |

### Protein Backbone & Latent Structure Fine-Tuning
To assess whether Branching Flows can upgrade large existing protein generation models without retraining from scratch, split and deletion heads were fine-tuned onto the 160M-parameter La Proteina (LD3) local-latents architecture ($N=500$ samples, evaluated with symmetric two-sigma Wald confidence intervals).

| Model Configuration | MPNN1 Designability | Co-designability | Diversity (Structure) | Diversity (Str + Seq) |
| :--- | :--- | :--- | :--- | :--- |
| **Branching Flows LD3** | **0.990 ± 0.009** | **0.966 ± 0.016** | **128** | **215** |
| Fixed-length LD3 (0.15, 0.05) | 0.972 ± 0.015 | 0.952 ± 0.019 | 110 | 173 |
| Fixed-length LD3 (0.10, 0.10) | 0.964 ± 0.017 | 0.950 ± 0.019 | 96 | 147 |

### Key Findings
- **Superiority over Discrete Insertion Models**: In antibody generation, Edit Flows exhibited noticeable distribution collapse in internal diversity (0.713) and nativeness (0.769). In contrast, Branching Flows maintained high diversity (0.894) and nativeness (0.931) on par with the Oracle model, attributable to in-place bifurcation preserving local sequence dependencies.
- **Efficient Adaptation of Pretrained Generative Models**: Adding branching heads to pretrained fixed-length models required only 1–3 days of fine-tuning on a single workstation GPU (RTX 6000 Ada / Blackwell). The fine-tuned Branching La Proteina surpassed the original fixed-length baseline in both designability (0.990 vs 0.972) and structural diversity clusters (128 vs 110).
- **Zero-Shot Clash-Free Infix Generation**: On the SARS-CoV-2 RBD-nanobody complex (PDB: 9IQP), Branching Flows generated CDR3 loops spanning lengths from 7 to 29 residues without any length conditioning. Despite lacking explicit side-chain positions of the target during generation, 15 out of 20 generated loops displayed zero steric clashes with target rotamers.

## Highlights & Insights
- **Phylogenetic Trees as Generative Priors**: Translating biological tree coalescent processes into probability path constructions provides a mathematically rigorous formulation for transdimensional flow matching.
- **Marginalization via Auxiliary Generator Matching**: Proving that tree indicators can be marginalized out during training allows standard sequence architectures (Transformers) to operate on variable-length trajectories without tracking topological graphs.
- **Unified Multimodal Infix Completion**: Demonstrates the first generative flow mechanism capable of resolving structural backbones and discrete sequences simultaneously within unconstrained variable-length inlays.

## Limitations & Future Work
- **Convergence Latency on Unordered Sets**: Imposing strict permutation equivariance for unordered molecular graphs leads to slower initial training dynamics compared to canonical sequence linearizations.
- **Occasional Early-Stage Chain Truncation**: Without explicit length priors or boundary constraints, premature deletions during early diffusion phases occasionally produce truncated oligopeptide fragments (length $<25$).
- **Future Directions**: Exploring generalized continuous birth-and-death mechanisms that spawn elements off-manifold without binary splitting, as well as applying branching flows to interleaved vision-language generative models.

## Related Work & Insights
- **vs Edit Flows**: Edit Flows is restricted to discrete categorical sequences and requires large alphabet-sized insertion projection matrices; Branching Flows unifies discrete, continuous, and manifold flows under single scalar split rate parameters per element.
- **vs Transdimensional Jump Diffusion**: Jump diffusion relies on tractable Gaussian approximations for newly inserted elements, distorting marginal distributions; Branching Flows spawns elements via in-place tree branching, avoiding external spatial approximation errors.
- **vs DrugFlow**: DrugFlow relies on pre-allocating virtual ghost atoms up to a rigid maximum size $N_{\mathrm{max}}$, retaining full computational overhead throughout; Branching Flows dynamically expands and contracts sequence length, significantly reducing quadratic attention costs during earlier stages.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first unified continuous, discrete, and manifold flow matching formulation over variable dimensions.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive verification across small molecules (QM9), discrete antibodies (OAS), full protein backbones (ChainStorm), and latent representations (La Proteina).
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary theoretical grounding with clean proofs connecting generator matching, Bregman divergences, and stochastic hazard processes.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational solution to unknown-length infix generation in computational biology, with massive implications for antibody and enzyme design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] pCoMole: Pareto-Constrained Molecule Editing with Discrete Flows](https://en.papernotes.org/NeurIPS2026/computational_biology/pcomole_pareto_constrained_molecule_editing_with_discrete_flows/)
- [\[NeurIPS 2026\] Fast Organic Crystal Structure Prediction with Unit Cell Flow Matching](fast_organic_crystal_structure_prediction_with_unit_cell_flow_matching.md)
- [\[ICLR 2026\] FragFM: Hierarchical Framework for Efficient Molecule Generation via Fragment-Level Discrete Flow Matching](../../ICLR2026/computational_biology/fragfm_hierarchical_framework_for_efficient_molecule_generation_via_fragment-lev.md)
- [\[NeurIPS 2026\] HELICS: Biobank-scale Conditional Synthetic Genome Generation via Latent Flow Matching](https://en.papernotes.org/NeurIPS2026/computational_biology/helics_biobank_scale_conditional_synthetic_genome_generation_via_latent_fl/)
- [\[NeurIPS 2026\] gfnx: Fast and Scalable Library for Generative Flow Networks in JAX](https://en.papernotes.org/NeurIPS2026/computational_biology/gfnx_fast_and_scalable_library_for_generative_flow_networks_in_jax/)

</div>

<!-- RELATED:END -->
