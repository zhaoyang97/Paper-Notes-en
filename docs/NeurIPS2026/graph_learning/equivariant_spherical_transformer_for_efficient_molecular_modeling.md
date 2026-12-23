---
title: >-
  [Paper Note] Equivariant Spherical Transformer for Efficient Molecular Modeling
description: >-
  [NeurIPS 2026][Graph Learning][Equivariant Graph Neural Networks] Addressing the limited non-linearity and steep computational costs of Clebsch-Gordan tensor product convolutions in equivariant GNNs, this paper proposes the Equivariant Spherical Transformer (EST), which maps group representations to the continuous spherical spatial domain via uniform Fibonacci lattice sampling, capturing cross-orientation interactions with spherical attention and hybrid experts while provably…
tags:
  - "NeurIPS 2026"
  - "Graph Learning"
  - "Equivariant Graph Neural Networks"
  - "Spherical Fourier Transform"
  - "Molecular Representation Learning"
  - "Spherical Attention"
  - "Mixture of Experts"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/graph_learning/equivariant_spherical_transformer_for_efficient_molecular_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/graph_learning/equivariant_spherical_transformer_for_efficient_molecular_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Equivariant Spherical Transformer for Efficient Molecular Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2505.23086](https://arxiv.org/abs/2505.23086)  
**Code**: [https://github.com/anjunyi/EST](https://github.com/anjunyi/EST)  
**Area**: Graph Learning  
**Keywords**: Equivariant Graph Neural Networks, Spherical Fourier Transform, Molecular Representation Learning, Spherical Attention, Mixture of Experts  
**Web**: [https://en.papernotes.org/NeurIPS2026/graph_learning/equivariant_spherical_transformer_for_efficient_molecular_modeling/](https://en.papernotes.org/NeurIPS2026/graph_learning/equivariant_spherical_transformer_for_efficient_molecular_modeling/)  

## TL;DR
Addressing the limited non-linearity and steep computational costs of Clebsch-Gordan tensor product convolutions in equivariant GNNs, this paper proposes the Equivariant Spherical Transformer (EST), which maps group representations to the continuous spherical spatial domain via uniform Fibonacci lattice sampling, capturing cross-orientation interactions with spherical attention and hybrid experts while provably maintaining strict SO(3) equivariance.

## Background & Motivation
Three-dimensional SE(3)-equivariant Graph Neural Networks (GNNs) have emerged as the foundational paradigm for modeling molecular physical interactions, accelerating quantum chemistry calculations, and enabling precision material design. Compared to early invariant architectures that rely solely on pairwise interatomic distances (such as SchNet), modern steerable equivariant networks incorporate higher-degree irreducible representations on nodes and edges, using Clebsch-Gordan (CG) tensor product convolutions to model equivariant atomic interactions directly in an end-to-end fashion.

However, conventional message-passing mechanisms grounded in CG tensor products face fundamental expressive bottlenecks. First, CG tensor product operations are inherently linear with respect to individual inputs, and non-linearities can typically only be introduced through Gate mechanisms or invariant scalings that act on scalar ($l=0$) invariants, leaving higher-degree ($l>0$) features modulated purely by uniform scaling. Furthermore, the tensor product expansion incurs an $\mathcal{O}(L^6)$ computational complexity with respect to the maximum representation degree $L$. An alternative line of work shifts to the spherical Fourier domain (such as SCN and eSCN), using spherical functions to represent atomic environments; nevertheless, these methods rely on point-wise MLPs operating independently on each orientation, missing cross-orientation geometric dependencies across the spherical surface. Moreover, conventional spherical Fourier implementations (e.g., in e3nn) employ latitude-longitude grids whose point densities vary drastically between poles and the equator, severely breaking rotation equivariance when cross-point non-linear operations are introduced.

The authors address this dilemma by asking: if spherical group representations are sampled with high spatial uniformity such that the discrete point set is approximately closed under SO(3) rotations, can a fully-connected Transformer be deployed in the spatial domain to capture inter-orientation dependencies while strictly preserving rotational equivariance? **The core idea is to introduce the plug-and-play Equivariant Spherical Transformer (EST), which discretizes spherical functions via Fibonacci lattice sampling refined by repulsion dynamics, captures cross-orientation non-linear dependencies via relative orientation-augmented spherical attention, and balances equivariance and capacity through a hybrid mixture of experts.**

## Method

### Overall Architecture
EST is designed as a modular, plug-and-play block that can directly replace standard message or update blocks within equivariant GNN pipelines. Its computational flow comprises three primary phases. First, steerable group representations spanning degrees $0 \to L$ are projected onto the spherical spatial domain via a truncated Spherical Fourier Transform (SFT) and sampled into $S$ points using a Fibonacci lattice refined by molecular dynamics-like repulsion. Second, the resulting sequence of spatial orientation tokens is processed by Spherical Attention augmented with Relative Orientation Embeddings, capturing cross-orientation dependencies while maintaining rotational symmetry. Third, features are routed through a Mixture of Hybrid Experts (MoE) combining steerable harmonic FFNs and spherical spatial FFNs, before being re-projected back to irreducible steerable representations via the inverse SFT.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input Irreducible Group Representations<br/>Type-(0→L) Steerable Node Embeddings"] --> B["Uniform Fibonacci Lattice Sampling<br/>Spatial Domain Discretization to S Points"]
    B --> C["Relative Orientation Embedding<br/>Q, K Augmented with 3D Spherical Vectors"]
    C --> D["Cross-Orientation Spherical Attention<br/>Softmax Interaction across All Orientations"]
    D --> E["Mixture of Hybrid Experts FFN<br/>Steerable FFN and Spherical FFN Gating"]
    E --> F["Inverse Spherical Fourier Transform<br/>Projection Back to Steerable Harmonics"]
```

### Key Designs

**1. Uniform Fibonacci Lattice Sampling with Repulsion Dynamics: Guaranteeing SO(3) Equivariance**
Standard spherical Fourier transforms implemented in libraries such as e3nn discretize the sphere using regular latitude-longitude grids, creating excessive point density near the poles and sparse coverage near the equator. When rotation acts on this non-uniform grid, the set of sampling points fails to remain invariant, leading to severe equivariance degradation. Theorem 1 establishes that the spatial Transformer is strictly SO(3)-equivariant if and only if the sampling point set $\mathcal{P} = \{\vec{\mathbf{p}}_1, \dots, \vec{\mathbf{p}}_S\}$ is closed under arbitrary rotations $\mathbf{R} \in \text{SO}(3)$. To approximate this closedness, EST adopts a Fibonacci Lattice (FL) parameterized by the golden ratio $\lambda = (1+\sqrt{5})/2$:
$$\vec{\mathbf{p}}_s = \left[\sqrt{1-z_s^2}\cos(2s\pi/\lambda),\; \sqrt{1-z_s^2}\sin(2s\pi/\lambda),\; z_s\right], \quad z_s = \frac{2s-1}{S-1}$$
To further eliminate local packing distortions, an offline molecular dynamics simulation is executed during model initialization, where points repel one another under distance-dependent forces before being re-projected to the unit sphere. The inverse transform uses updated conjugate weights $\lambda^{(l,m)} = 1/\sum_s |Y^{(l,m)}(\vec{\mathbf{p}}_s)|^2$. Once precomputed and fixed, this uniform sampling reduces numerical equivariance error by two orders of magnitude compared to e3nn grids at zero extra runtime cost.

**2. Relative Orientation-Aware Spherical Attention: Exceeding Tensor Product Expressiveness**
Unlike SCN, which processes each sampled orientation in isolation with point-wise layers, EST treats the $S$ sampled points as an input sequence of tokens with channel dimension $C$. To capture directional interdependencies across the sphere, a full multi-head attention mechanism is computed across all orientation pairs:
$$a_{s_i, s_j} = \frac{\exp\left((\mathbf{Q}_{s_i}\mathbf{K}_{s_j}^T + \vec{\mathbf{p}}_{s_i}^T \vec{\mathbf{p}}_{s_j})/\sqrt{C}\right)}{\sum_{s_k=1}^S \exp\left((\mathbf{Q}_{s_i}\mathbf{K}_{s_k}^T + \vec{\mathbf{p}}_{s_i}^T \vec{\mathbf{p}}_{s_k})/\sqrt{C}\right)}, \quad \tilde{\mathbf{f}}^{*}_{s_i} = \sum_{s_j=1}^S a_{s_i, s_j} \mathbf{V}_{s_j}$$
To ensure that attention distinguishes relative angular configurations without violating rotational symmetry, EST appends the 3D Cartesian coordinates of each orientation vector to its query and key representations. Under global 3D rotation $\mathbf{R}$, the geometric dot product $(\mathbf{R}\vec{\mathbf{p}}_{s_i})^T (\mathbf{R}\vec{\mathbf{p}}_{s_j}) = \vec{\mathbf{p}}_{s_i}^T \vec{\mathbf{p}}_{s_j}$ remains strictly invariant. Proposition 2 proves that under Nyquist sampling $S \ge (2L)^2$, the function space spanned by this spherical Transformer strictly subsumes that of CG tensor products, enabling low-degree configurations (e.g., $L=1$) to resolve high-order rotational symmetries that traditionally require $L \ge n$.

**3. Mixture of Hybrid Experts: Balancing Strict Equivariance and Non-Linear Expressiveness**
Pure spatial feed-forward networks provide high-capacity non-linear transformations but incur slight discrete sampling approximation errors; conversely, pure steerable tensor networks maintain exact analytical equivariance but suffer from constrained expressiveness. EST resolves this tension by deploying a Mixture of Hybrid Experts (MoE) in the feed-forward stage. Gating weights are calculated from the invariant scalar component $\mathbf{m}^{(0)}$ of the input message:
$$G(\mathbf{m}) = \text{Softmax}(\mathbf{m}^{(0)} \mathbf{W}_G)$$
The routing distributes signals across two structurally distinct classes of experts: Steerable FFNs operating on irreducible representations (composed of two depth-wise linear layers with intermediate Gate activation, ensuring strict symmetry preservation) and Spherical FFNs operating on spatial point representations (composed of two point-wise linear layers with SiLU non-linearities, maximizing feature capacity). By blending these two computational paths, the model flexibly trades off strict symmetry guarantees against expressive capacity.

### Loss & Training
For the Open Catalyst 2020 (OC20) S2EF task, models are trained on joint energy and force predictions using a combined objective:
$$\mathcal{L} = \lambda_E \cdot |\hat{E} - E| + \lambda_F \cdot \frac{1}{3N}\sum_{i=1}^N \|\hat{\mathbf{F}}_i - \mathbf{F}_i\|_1$$
with $\lambda_F = 100$ and $\lambda_E \in \{2, 4\}$. Optimization uses AdamW with a cosine learning rate schedule, a linear warmup phase (peak learning rate $4\times 10^{-4}$), batch size 256, weight decay $10^{-3}$, and an exponential moving average (EMA) decay of 0.999. For QM9 molecular property regression, training optimizes MAE loss over 300 to 700 epochs, tuning hyperparameter schedules separately for energy-related and geometry-related targets.

## Experimental Results

### Main Results

On the Open Catalyst 2020 (OC20) S2EF validation set (all structures, S2EF-All), an 8-layer EST trained strictly on S2EF-All outperforms much deeper 20-layer architectures and models trained with auxiliary molecular dynamics trajectories:

| Model | Parameters | Throughput (Samples/s) | Training Data | Energy MAE (meV) ↓ | Force MAE (meV/Å) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SchNet | 9.1M | - | S2EF-All | 548.5 | 56.8 |
| DimeNet++-L-F+E | 10.7M | 4.6 | S2EF-All | 515.5 | 32.8 |
| GemNet-OC | 39.0M | 18.3 | S2EF-All | 244.3 | 21.7 |
| SCN (20 layers) | 271.0M | - | S2EF-All | 244.0 | 17.7 |
| eSCN (20 layers) | 200.0M | 2.9 | S2EF-All | 242.0 | 17.1 |
| EScAIP-Small | 83.0M | - | All + MD | 229.0 | 15.1 |
| EquiformerV2 ($\lambda_E=2$, 20 layers) | 153.0M | 1.8 | S2EF-All | 236.0 | 15.7 |
| EquiformerV2 ($\lambda_E=4$, 8 layers) | 31.0M | 7.1 | All + MD | 232.0 | 16.26 |
| **EST ($\lambda_E=4$, 8 layers, Ours)** | **45.0M** | **6.8** | **S2EF-All** | **229.0** | **15.8** |
| **EST ($\lambda_E=2$, 8 layers, Ours)** | **45.0M** | **6.8** | **S2EF-All** | **232.0** | **15.0** |

On the QM9 benchmark across 12 quantum chemical properties, EST and EST with Graph Attention (GA) achieve state-of-the-art performance on 8 targets:

| Model | $\alpha$ (bohr$^3$) ↓ | $\Delta\varepsilon$ (meV) ↓ | $\varepsilon_{\text{HOMO}}$ (meV) ↓ | $\varepsilon_{\text{LUMO}}$ (meV) ↓ | $\mu$ (D) ↓ | $C_v$ (cal/mol K) ↓ | $G$ (meV) ↓ | $H$ (meV) ↓ | $U_0$ (meV) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DimeNet++ | 0.044 | 33 | 25 | 20 | 0.030 | 0.023 | 8.00 | 7.00 | 6.00 |
| PaiNN | 0.045 | 46 | 28 | 20 | 0.012 | 0.024 | 7.35 | 5.98 | 5.85 |
| SEGNN | 0.060 | 42 | 24 | 21 | 0.023 | 0.031 | 15.00 | 16.00 | 15.00 |
| Equiformer | 0.046 | 30 | 15 | 14 | 0.011 | 0.023 | 7.63 | 6.63 | 6.59 |
| EquiformerV2 | 0.050 | 29 | 14 | 13 | 0.010 | 0.023 | 7.57 | 6.22 | 6.17 |
| **EST (Ours)** | **0.042** | **28** | **13** | **12** | **0.011** | **0.022** | **7.03** | **5.94** | **5.64** |
| **EST with GA (Ours)** | **0.041** | **29** | **14** | **13** | **0.011** | **0.021** | **7.18** | **6.17** | **6.32** |

### Ablation Studies

Evaluation of numerical rotational equivariance error ($\times 10^{-3}$) on 1,000 randomly rotated QM9 molecules across untrained networks of varying depth highlights the impact of sampling strategy:

| Sampling Strategy & Sample Points | 1-Layer Error | 2-Layer Error | 4-Layer Error | 6-Layer Error | Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| e3nn Grid / $S=210$ (w/o optim.) | 8.4 | 100.6 | 59.3 | 19.9 | Irregular density causes large error spikes across layers |
| Fibonacci Lattice (FL) / $S=64$ (w/o optim.) | 1.0 | 1.1 | 1.8 | 4.0 | Spiral sampling drastically stabilizes equivariance |
| Fibonacci Lattice (FL) / $S=256$ (w/o optim.) | 0.2 | 0.2 | 0.2 | 0.3 | Increasing point count further reduces discretization error |
| **FL + Repulsion Dynamics / $S=64$** | **0.2** | **0.1** | **0.3** | **0.2** | **Optimized points achieve near-ideal symmetry with only 64 points** |

In expressiveness tests evaluating the ability to distinguish $n$-fold rotationally symmetric structures, conventional tensor product models (TFN, MACE) fail when $n > L$, dropping to 50.0% accuracy (e.g., $L=1$ models fail on all $n \ge 2$ folds). In contrast, EST achieves 100.0% accuracy across 2-fold, 3-fold, 10-fold, and 100-fold structures even at degree $L=1$, corroborating the theoretical proof that EST surpasses tensor product limits.

### Key Insights
- **Sampling uniformity is the decisive prerequisite for spatial equivariance**: Conventional latitude-longitude grids accumulate rotation errors up to $10^{-1}$ as layer depth increases; by contrast, Fibonacci sampling with repulsion dynamics stabilizes errors around $10^{-4}$, allowing deep spatial architectures to preserve physical inductive biases.
- **Superior throughput-accuracy Pareto frontier**: On OC20 S2EF, the 8-layer EST (45M parameters) processes 6.8 samples/s while achieving 15.0 meV/Å force MAE, outperforming the 20-layer EquiformerV2 (153M parameters, 1.8 samples/s) and eSCN (200M parameters, 2.9 samples/s).
- **Dense routing excels in molecular MoE**: MoE ablations on QM9 indicate that setting 10 experts with dense activation yields the lowest prediction error, as aggressive sparsity and load balancing degrade representations when training on smaller molecular datasets.

## Highlights & Insights
- **Seamless bridge between group representations and Transformers**: Utilizing spherical Fourier transforms allows standard self-attention mechanisms to model inter-orientation dependencies without experiencing combinatorial degree explosion.
- **Offline repulsion dynamics initialization**: Performing molecular dynamics relaxation on the sphere during initialization establishes high geometric uniformity with zero computational overhead during training and inference.
- **Hybrid dual-domain MoE formulation**: Partitioning experts into steerable harmonic and spatial point streams enables the architecture to preserve physical symmetry while maximizing non-linear expressive capacity.

## Limitations & Future Work
- **Residual discretization error in finite sampling**: Although numerical rotation error is suppressed below $10^{-4}$, finite sampling remains an approximation compared to exact analytical steerable tensor products. Continuous or closed-form spatial attention represents an intriguing next step.
- **Quadratic scaling with spherical sampling points**: Under the Nyquist condition $S \ge (2L)^2$, modeling very high angular frequencies requires larger point sets that increase self-attention memory overhead, motivating exploration into linear attention or multipole expansion schemes.

## Related Work & Comparison
- **vs. SCN / eSCN**: SCN and eSCN introduced spherical spatial channels but restricted processing to orientation-isolated point-wise MLPs on irregular grids; EST introduces cross-orientation attention on uniform Fibonacci points, capturing rich angular interactions with minimal symmetry loss.
- **vs. Equiformer / EquiformerV2**: Equiformer relies on Clebsch-Gordan tensor attention in the harmonic domain; EST substitutes complex harmonic updates with spatial attention, achieving higher throughput and superior accuracy with fewer parameters.
- **vs. MACE / TFN**: Standard tensor product architectures are fundamentally bounded by the maximum irreps degree $L$ in separating $n$-fold symmetries; EST breaks this theoretical bound, completely resolving high-order symmetries at $L=1$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant combination of spherical Fourier analysis, Fibonacci sampling, and spatial attention that breaks classical tensor product constraints.
- Experimental Quality: ⭐⭐⭐⭐⭐ Comprehensive benchmarks spanning OC20, QM9, expressiveness tests, and equivariance ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulations, clear motivation, and thorough architectural explanations.
- Impact: ⭐⭐⭐⭐⭐ Offers a versatile, plug-and-play building block with broad implications for molecular modeling, materials science, and geometric deep learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] Magnitude-Modulated Equivariant Adapter for Parameter-Efficient Fine-Tuning of Equivariant Graph Neural Networks](../../AAAI2026/graph_learning/magnitude-modulated_equivariant_adapter_for_parameter-efficient_fine-tuning_of_e.md)
- [\[NeurIPS 2026\] C_4-Equivariant Flow Matching on Anisotropic Power-Diagram Graphs for Microstructure Generation](https://en.papernotes.org/NeurIPS2026/graph_learning/c_4_equivariant_flow_matching_on_anisotropic_power_diagram_graphs_for_mic/)
- [\[ICLR 2026\] Relational Graph Transformer](../../ICLR2026/graph_learning/relational_graph_transformer.md)
- [\[NeurIPS 2026\] Orlicz–Sobolev with Musielak: An Efficient Regularization Approach for Graph-Based Semi-Supervised Learning](https://en.papernotes.org/NeurIPS2026/graph_learning/orliczsobolev_with_musielak_an_efficient_regularization_approach_for_graph-based/)
- [\[NeurIPS 2026\] Graph Energy Matching: Transport-Aligned Energy-Based Modeling for Graph Generation](https://en.papernotes.org/NeurIPS2026/graph_learning/graph_energy_matching_transport-aligned_energy-based_modeling_for_graph_generati/)

</div>

<!-- RELATED:END -->
