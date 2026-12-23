---
title: >-
  [Paper Note] HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations
description: >-
  [NeurIPS 2026][Graph Learning][Topological Deep Learning] HOPSE eliminates computationally expensive Higher-Order Message Passing (HOMP) layers by decomposing combinatorial complexes into Hasse graphs to extract expressive positional and structural encodings, achieving linear scalability with respect to cell counts while matching or surpassing state-of-the-art predictive performance.
tags:
  - "NeurIPS 2026"
  - "Graph Learning"
  - "Topological Deep Learning"
  - "Positional and Structural Encodings"
  - "Hasse Graph Decomposition"
  - "Combinatorial Complexes"
  - "Higher-Order Message Passing"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/) for clean math rendering, diagrams, and cross-venue search.

# HOPSE: Scalable Higher-Order Positional and Structural Encoder for Combinatorial Representations

**Conference**: NeurIPS 2026  
**arXiv**: [2505.15405](https://arxiv.org/abs/2505.15405)  
**Code**: [https://github.com/geometric-intelligence/topobench.git](https://github.com/geometric-intelligence/topobench.git)  
**Area**: Graph Learning  
**Keywords**: Topological Deep Learning, Positional and Structural Encodings, Hasse Graph Decomposition, Combinatorial Complexes, Higher-Order Message Passing  
**Web**: [https://en.papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/](https://en.papernotes.org/NeurIPS2026/graph_learning/hopse_scalable_higher-order_positional_and_structural_encoder_for_combinatorial_/)  

## TL;DR
HOPSE eliminates computationally expensive Higher-Order Message Passing (HOMP) layers by decomposing combinatorial complexes into Hasse graphs to extract expressive positional and structural encodings, achieving linear scalability with respect to cell counts while matching or surpassing state-of-the-art predictive performance.

## Background & Motivation
Graph Neural Networks (GNNs) have demonstrated remarkable efficacy in modeling relational systems, yet their reliance on pairwise connections inherently restricts them from capturing multi-way, higher-order relationships. Real-world systems—such as group dynamics in social networks or multi-body electrostatic interactions in protein structures—naturally extend beyond pairwise links. To address these fundamental limitations, Topological Deep Learning (TDL) introduces richer combinatorial domains (such as simplicial, cell, and combinatorial complexes) equipped with Higher-Order Message Passing (HOMP) schemes, enabling information flow across nodes, edges, faces, and higher-dimensional cells.

However, existing Topological Neural Networks (TNNs) face severe computational bottlenecks rooted in the HOMP paradigm. In higher-order domains, the interconnected hierarchy of multi-rank cells causes an explosive combinatorial growth in the number of potential message passing routes. Propagating messages across multi-rank topological neighborhoods during training and inference demands extensive memory and computation, severely constraining scalability on real-world or time-sensitive applications. While prior attempts like SaNN sought to bypass message passing via precomputed feature aggregations, they remain fundamentally confined to simplicial complexes and rigid, hand-crafted neighborhood pooling, failing to generalize to arbitrary combinatorial complexes or arbitrary structural descriptors.

To bridge the gap between higher-order expressivity and scalable computation, a message-passing-free formulation is urgently needed. This paper attacks the problem by recognizing that higher-order relational structures can be decoupled into simpler graph ensembles via Hasse graph expansions, allowing established graph positional and structural encodings to be computed offline. **Core idea: decompose arbitrary combinatorial complexes into strictly augmented Hasse graphs, extract multi-scale positional and structural encodings offline, and aggregate them across target ranks to achieve linear-complexity, cell permutation equivariant topological modeling without any higher-order message passing during training or inference.**

## Method

### Overall Architecture
The HOPSE framework processes an attributed combinatorial complex $\mathcal{T} = (\mathcal{V}, \mathcal{C}, \text{rk})$ without requiring online message passing across topological hierarchies. Given a collection of neighborhood functions of interest $\mathcal{N}_C$, the input complex is first decomposed into a set of multi-attributed Hasse graph expansions $\{\mathcal{J}_\mathcal{N}\}_{\mathcal{N} \in \mathcal{N}_C}$. Positional and structural encodings (PSEs) are precomputed on each Hasse graph and aggregated into unique higher-order descriptors $\mathbf{X}_{r,k}$ for each target cell rank $r$. During model training and inference, initial cell features $\mathbf{Z}_r$ and precomputed structural encodings $\mathbf{X}_{r,k}$ are transformed by independent MLPs and blended via rank-specific feature mixers $\Theta_r(\cdot)$ to produce representations $\mathbf{H}_r$. Finally, a global complex-level readout $\varphi(\cdot)$ aggregates embeddings across all ranks to produce task-specific predictions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Combinatorial Complex<br/>Cells and Initial Signals"] --> B["Hasse Graph Decomposition<br/>Decompose into Incidence & Adjacency Graphs"]
    B --> C["Positional & Structural Encoding<br/>Precompute LapPE / RWSE / GPSE Descriptors"]
    C --> D["Cross-Neighborhood Rank Aggregation<br/>Group Encodings by Target Cell Rank"]
    D --> E["Cell Feature Transformation & Mixing<br/>Residual MLPs on Features & Encodings"]
    E --> F["Downstream Readout<br/>Cross-Rank Global Aggregation"]
```

### Key Designs

**1. Hasse Graph Decomposition: Decoupling Complex Topologies into Modular Graphs**

Standard TNN architectures struggle with combinatorial routing search spaces and heavy tensor message passing over multi-rank elements. HOPSE resolves this by decomposing the complex $\mathcal{T}$ into strictly augmented Hasse graphs $\mathcal{G}_{\mathcal{N}} = (\mathcal{C}_{\mathcal{N}}, \mathcal{E}_{\mathcal{N}})$ induced by specific neighborhood functions $\mathcal{N}$. The node set $\mathcal{C}_{\mathcal{N}} = \{\sigma \in \mathcal{C} \mid \mathcal{N}(\sigma) \neq \emptyset\}$ strictly includes only cells with active neighbors, while directed edges represent neighborhood connectivity $\mathcal{E}_{\mathcal{N}} = \{(\tau, \sigma) \mid \tau \in \mathcal{N}(\sigma)\}$. Neighborhood functions capture intra-rank adjacencies (such as $\mathcal{A}_{0,1}$ connecting nodes via edges, or $\mathcal{A}_{1,2}$ connecting edges via faces) and inter-rank incidences (such as $\mathcal{I}_{0 \to 1}$ from nodes to edges, or $\mathcal{I}_{2 \to 1}$ from faces to edges). This modular decomposition projects higher-order relationships onto standard 1-graph topologies, allowing standard graph-theoretic tools to operate directly on higher-order entities.

**2. Flexible Dual-Track Topological Encodings: Pure Connectivity and Feature-Aware Descriptors**

Higher-order cells lack intrinsic canonical coordinates, necessitating expressive structural descriptors that reflect both local roles and global geometry. HOPSE provides two practical encoding realizations:
- **HOPSE-M (Manual Encodings)**: Divided into connectivity-only encodings $g_1 \sim g_4$ (Laplacian eigenvectors LapPE, random-walk structural encodings RWSE, heat kernel diagonal signatures HKdiagSE, and electrostatic potential encodings ElectrostaticPE) and feature-based encodings $g_5 \sim g_7$ (heat kernel feature diffusion HKFE, $K$-hop feature encodings KHopFE, and personalized PageRank feature encodings PPRFE).
- **HOPSE-GPSE (Neural Foundation Encodings)**: Utilizes a frozen Graph Positional and Structural Encoder (GPSE) pre-trained on large-scale molecular benchmarks (ZINC or MolPCBA). Fed with random Gaussian noise features on Hasse graphs, it extracts rich latent topological descriptors without requiring matrix decompositions.

For an encoding set $\mathbf{G} = \{g_k\}_{k=1}^K$, the extracted descriptor on Hasse component $\mathcal{J}_{\mathcal{N}}$ is:
$$g_k(\mathcal{J}_{\mathcal{N}}|_k) \in \mathbb{R}^{|\mathcal{C}_{\mathcal{N}}|_{\text{target}} \times D_k}$$

**3. Cross-Neighborhood Rank Aggregation and Message-Passing-Free Learning: Linear Complexity with Equivariance**

Cells often serve as targets across multiple distinct neighborhood relations (e.g., an edge participates in both face-to-edge incidence and edge-to-edge adjacency). HOPSE groups all neighborhoods targeting cells of rank $r$, denoted $\mathcal{N}^{\to r}$, and aggregates them using a non-parametric operator $\psi_k$ (such as channel concatenation CONCAT, summation, or averaging):
$$\mathbf{X}_{r,k} = \psi_k\left(\{g_k(\mathcal{J}_{\mathcal{N}}|_k) \mid \mathcal{N} \in \mathcal{N}^{\to r}\}\right) \in \mathbb{R}^{N_r \times D_{k'}}$$
Because $\psi_k$ requires no trainable parameters, $\mathbf{X}_{r,k}$ is computed once offline. During training, HOPSE executes zero message passing: initial cell features $\mathbf{Z}_r$ are transformed via MLP $\varepsilon_r(\cdot)$, structural encodings $\mathbf{X}_{r,k}$ via independent MLPs $f_{r,k}(\cdot)$, and combined via a structure mixer $\Theta_r(\cdot)$:
$$\mathbf{H}_r = \Theta_r(\hat{\mathbf{Z}}_r, \hat{\mathbf{X}}_{r,1}, \dots, \hat{\mathbf{X}}_{r,K})$$
Theoretically, under mild injectivity assumptions, HOPSE is provably strictly more expressive than the combinatorial complex Weisfeiler-Leman (CCWL) test in distinguishing non-isomorphic complexes (Theorem 4.1), while maintaining cell permutation equivariance (Theorem 4.2). Crucially, training time complexity scales strictly linearly with the number of cells $N_r$: $\mathcal{O}\left(\sum_{r=0}^R N_r D_r^2 (TK+1) L\right)$, completely independent of edge counts and graph diameter.

### Loss & Training
For graph- and complex-level classification and regression tasks, representations across all ranks are aggregated via a global readout: $\text{HOPSE}(\mathcal{T}) = \varphi(\mathbf{H}_0, \mathbf{H}_1, \dots, \mathbf{H}_R)$, using rank-level pooling followed by linear prediction layers. Optimization uses Adam with learning rates in $\{0.01, 0.001\}$, hidden dimensions in $\{128, 256\}$, backbone layers in $\{1, 2, 4\}$, batch sizes in $\{128, 256\}$, and dropout in $\{0.25, 0.5\}$. Classification tasks optimize cross-entropy loss, while regression tasks optimize mean squared error (MSE) or mean absolute error (MAE).

## Key Experimental Results

### Main Results
On standard molecular graph benchmarks (TUDataset and clinical drug property prediction) and the MANTRA manifold triangulation benchmark (predicting homeomorphism type NAME, orientability ORIENT, and Betti numbers $\beta_1, \beta_2$), HOPSE variants consistently match or outperform standard GNNs and competitive HOMP models.

| Model | Domain | MUTAG (↑) | PROTEINS (↑) | NCI1 (↑) | BBB (↑) | Cl.Hep. (↓) | Caco2 (↓) | NAME (↑) | ORIENT (↑) | $\beta_1$ (↑) | $\beta_2$ (↑) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GCN | Graph | 85.11±5.55 | 75.13±2.47 | 74.69±1.90 | 79.61±1.87 | 34.76±0.03 | 0.81±0.14 | 22.80±3.18 | 47.94±0.01 | 36.67±10.87 | 48.09±0.31 |
| GIN | Graph | 83.83±3.95 | 75.84±1.82 | 73.83±1.13 | 82.91±0.30 | 33.93±0.60 | 0.88±0.01 | 76.87±1.01 | 56.29±0.41 | 88.13±0.01 | 56.11±0.53 |
| TopoTune | Simplicial | 84.26±8.14 | 75.56±3.09 | 77.45±1.07 | 85.07±1.06 | 35.70±0.88 | 0.76±0.03 | 87.95±0.57 | 75.43±1.10 | 89.77±0.27 | 80.37±1.62 |
| SCCNN | Simplicial | 74.47±3.01 | 77.06±2.04 | 71.40±1.45 | 82.96±0.55 | 36.40±0.01 | 1.04±0.01 | **95.43±0.44** | **84.93±0.60** | 89.66±0.10 | 79.62±1.23 |
| SANN | Simplicial | 78.72±8.82 | 75.84±3.01 | 69.03±1.32 | 84.33±0.43 | 34.31±0.35 | **0.33±0.01** | 78.30±1.40 | 58.49±1.72 | 88.13±0.01 | 56.38±0.01 |
| TopoTune | Cell | 77.02±9.36 | 76.06±2.01 | 77.32±1.54 | 84.93±1.07 | 35.40±0.06 | 0.85±0.01 | - | - | - | - |
| CWN | Cell | 81.70±7.32 | 76.20±2.05 | 73.77±1.37 | 82.96±1.24 | 35.49±0.27 | 1.00±0.01 | - | - | - | - |
| **HOPSE-M-C** | Simplicial | 86.38±3.95 | 74.84±2.52 | 72.90±1.03 | 82.96±1.25 | 34.47±0.25 | 0.37±0.01 | 93.96±0.29 | 83.94±2.78 | **90.33±0.14** | **83.70±0.99** |
| **HOPSE-M-C** | Cell | **88.09±2.89** | 75.56±2.06 | 73.93±1.87 | 83.79±0.97 | 35.73±1.01 | 0.38±0.01 | - | - | - | - |
| **HOPSE-GPSE**| Cell | 85.53±4.13 | 76.06±2.02 | **78.64±1.31** | **86.11±0.86** | **33.07±0.43** | 0.36±0.01 | - | - | - | - |

### Training Efficiency Comparison
The table below compares mean per-epoch training runtime (in seconds) across representative datasets, highlighting the substantial speedup unlocked by eliminating iterative topological message passing.

| Model | Domain | PROTEINS (s) | NCI1 (s) | CYP3A4 (s) | NAME (s) | ORIENT (s) | $\beta_1$ (s) |
|---|---|---|---|---|---|---|---|
| TopoTune | Simplicial | 0.28±0.05 | 0.74±0.13 | 3.34±0.21 | 8.91±1.61 | 10.75±1.78 | 13.82±1.98 |
| SCCNN | Simplicial | 1.18±0.22 | 3.71±0.95 | 16.17±2.05 | 56.64±11.38 | 51.79±9.68 | 71.57±10.90 |
| SANN | Simplicial | 0.35±0.09 | 1.18±0.21 | 15.49±2.37 | 14.49±2.54 | 14.48±2.78 | 15.77±2.96 |
| CWN | Cell | 0.35±0.09 | 1.35±0.21 | 5.19±0.28 | - | - | - |
| **HOPSE-M-C** | Simplicial | 0.36±0.10 | 0.89±0.15 | 4.22±0.38 | 13.76±4.53 | 13.91±2.28 | 11.92±2.41 |
| **HOPSE-GPSE**| Simplicial | 0.38±0.08 | 0.60±0.14 | 2.38±0.27 | 6.74±1.11 | 6.67±1.33 | 8.94±1.37 |
| **HOPSE-GPSE**| Cell | **0.25±0.07** | **0.85±0.15** | **2.72±0.19** | - | - | - |

### Neighborhood Configuration Ablation
Ablation of different structural neighborhood functions $\mathcal{N}_C$ (Adj-1: $\mathcal{A}_{0,1}$; Adj-2: $\mathcal{A}_{0,1}, \mathcal{A}_{0,2}$; Adj-3: full adjacency covering rank-2 jumps; Inc-1 / Inc-2: inter-rank incidences) on simplicial HOPSE-M-C:

| Neighborhood | MUTAG (↑) | NCI1 (↑) | BBB (↑) | NAME (↑) | ORIENT (↑) | $\beta_1$ (↑) | $\beta_2$ (↑) |
|---|---|---|---|---|---|---|---|
| Adj-1 | 84.68±6.22 | 72.67±1.24 | 81.53±0.96 | 91.13±0.74 | 79.96±1.05 | 89.47±0.08 | 78.60±0.57 |
| Adj-2 | **86.38±3.95** | **72.90±1.03** | **82.96±1.25** | 90.98±0.66 | 80.43±1.07 | 89.59±0.44 | 82.62±0.55 |
| Adj-3 | 85.11±6.86 | 72.74±1.83 | 82.81±0.18 | **93.96±0.29** | **83.94±2.78** | **90.33±0.14** | **83.70±0.99** |
| Inc-1 | 77.02±4.13 | 67.30±1.72 | 82.66±1.03 | 76.08±0.08 | 56.26±0.41 | 88.13±0.01 | 56.37±0.01 |
| Inc-2 | 77.02±8.45 | 68.05±2.19 | 82.66±0.85 | 76.04±0.12 | 58.34±3.85 | 88.12±0.01 | 56.37±0.01 |

### Key Findings
- **Pure topological tasks demand expansive adjacency contexts**: Predicting algebraic topological invariants (homeomorphism and Betti numbers) strictly requires broad neighborhood topologies like Adj-3. Paired with spectral LapPE features, HOPSE-M-C achieves state-of-the-art accuracy of 90.33% on $\beta_1$ and 83.70% on $\beta_2$.
- **Molecular benchmarks benefit from compact topologies and pretrained representations**: Simpler neighborhoods like Adj-1/Adj-2 prevent overfitting on chemical graphs. HOPSE-GPSE (Cell) dominates molecular prediction tasks (NCI1, NCI109, BBB, Cl.Hep.), showing that pretrained graph foundation encodings translate effectively to higher-order cellular representations.
- **Substantial execution speedups**: On MANTRA, SCCNN requires 50–71 seconds per epoch, whereas HOPSE-GPSE completes each epoch in 6–9 seconds (a 6–10× speedup). Across total end-to-end training runtime, HOPSE consistently delivers the lowest computation times.

## Highlights & Insights
- **Dimensionality reduction from higher-order complexes to graph ensembles**: By leveraging strictly augmented Hasse graphs, HOPSE reduces intricate combinatorial relationships into independent 1-graphs, allowing any established graph positional or structural encoding technique to be directly applied to higher-order topological domains.
- **Decoupling structural extraction from optimization**: Offloading topological characterization to a one-time offline preprocessing phase eliminates the sparse tensor aggregation bottleneck, rendering training and inference purely linear in cell count.
- **Unifying theoretical expressivity with practical efficiency**: HOPSE is provably strictly more expressive than CCWL while enabling pretrained neural graph encoders (GPSE) to serve as plug-and-play higher-order feature extractors.

## Limitations & Future Work
- **Preprocessing overhead on large-scale graphs**: Exact spectral eigendecompositions (e.g. LapPE, $\mathcal{O}(V^3)$) can be demanding on massive complexes, necessitating Chebyshev polynomial expansions or neural encoders like GPSE.
- **Parameter capacity tradeoff**: Replacing topological message passing with independent residual MLPs per rank and feature stream slightly increases total parameter count relative to lightweight baseline GNNs.
- **Future directions**: Integrating HOPSE descriptors into higher-order topological Transformer architectures, and exploring end-to-end joint fine-tuning of GPSE within the combinatorial pipeline.

## Related Work & Comparison
- **vs TopoTune / CWN / SCCNN**: Conventional TNNs perform multi-round message passing across topological ranks (HOMP) at every layer, incurring heavy GPU memory footprints and slow per-epoch training. HOPSE precomputes all structural features on Hasse graphs, achieving training speedups of up to an order of magnitude.
- **vs SaNN**: SaNN avoids message passing via offline aggregation but is strictly confined to simplicial complexes and fixed multi-hop feature pooling. HOPSE operates on arbitrary combinatorial complexes and accommodates arbitrary graph structural and positional encoders.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering message-passing-free framework for arbitrary combinatorial complexes via Hasse graph decomposition and structural encodings]
- Empirical Rigor: ⭐⭐⭐⭐⭐ [Exhaustive evaluation across TUDatasets, clinical molecular properties, and MANTRA topological manifolds with runtime, parameter, and ablation analysis]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear theoretical derivations, sound motivation, and structured empirical validation]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical and theoretically grounded paradigm for scaling topological deep learning to large-scale real-world graphs]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Chaining 2-FWL GNNs for Combinatorial Graph Alignment](https://en.papernotes.org/NeurIPS2026/graph_learning/chaining_2-fwl_gnns_for_combinatorial_graph_alignment/)
- [\[NeurIPS 2025\] OCN: Effectively Utilizing Higher-Order Common Neighbors for Better Link Prediction](../../NeurIPS2025/graph_learning/ocn_effectively_utilizing_higher-order_common_neighbors_for_better_link_predicti.md)
- [\[ICLR 2026\] SAGA: Structural Aggregation Guided Alignment with Dynamic View and Neighborhood Order Selection for Multiview Graph Domain Adaptation](../../ICLR2026/graph_learning/saga_structural_aggregation_guided_alignment_with_dynamic_view_and_neighborhood_.md)
- [\[NeurIPS 2026\] DiPhon: Diffusion on Graphons for Scalable Graph Generation](https://en.papernotes.org/NeurIPS2026/graph_learning/diphon_diffusion_on_graphons_for_scalable_graph_generation/)
- [\[NeurIPS 2026\] Neural Structural Reasoner: A Brain-inspired Architecture for Reasoning over Structured Knowledge](https://en.papernotes.org/NeurIPS2026/graph_learning/neural_structural_reasoner_a_brain-inspired_architecture_for_reasoning_over_stru/)

</div>

<!-- RELATED:END -->
