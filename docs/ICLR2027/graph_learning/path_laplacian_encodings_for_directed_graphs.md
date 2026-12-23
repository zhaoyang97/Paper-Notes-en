---
title: >-
  [Paper Note] Path Laplacian Encodings for Directed Graphs
description: >-
  [ICLR 2027][Graph Learning][Path Laplacian] PathLapPE derives tuning-free real-valued node and edge spectral positional encodings from directed path complexes with EdgeSPE, matching or outperforming magnetic Laplacian PEs across directed node- and graph-level benchmarks.
tags:
  - ICLR 2027
  - Graph Learning
  - Directed Graphs
  - Positional Encoding
  - Path Laplacian
date: 2026-12-19
content_hash: 7105d983a5648602
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/) for clean math rendering, diagrams, and cross-venue search.

# Path Laplacian Encodings for Directed Graphs

**Conference**: ICLR 2027  
**arXiv**: [2610.04657](https://arxiv.org/abs/2610.04657)  
**OpenReview**: [https://openreview.net/forum?id=VqlLg2Hug1](https://openreview.net/forum?id=VqlLg2Hug1)  
**Area**: Graph Learning  
**Keywords**: directed graphs, path Laplacian, positional encoding, graph neural networks, spectral graph theory  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/](https://en.papernotes.org/ICLR2027/graph_learning/path_laplacian_encodings_for_directed_graphs/)  

## TL;DR
This paper introduces PathLapPE, a tuning-free real-valued spectral positional encoding derived from the path Laplacian of directed path complexes, together with EdgeSPE for sign- and basis-invariant edge encoding, consistently matching or outperforming magnetic Laplacian PEs across node- and graph-level directed graph benchmarks.

## Background & Motivation
Many real-world relational systems—citation networks, web hyperlinks, analog circuits, and compiler intermediate representation graphs—are inherently directed, where edge orientation carries essential semantics. Yet standard graph neural networks such as GCN, GAT, and GIN typically assume undirected inputs or naively symmetrize directed edges, erasing directional cues needed by downstream tasks. While recent advances have introduced bidirectional message passing (such as Dir-GNN) and directed positional or structural encodings (such as walk profiles and magnetic Laplacian positional encodings), direction-aware positional encodings remain comparatively underdeveloped.

The dominant spectral approach for directed graphs relies on the complex Hermitian magnetic Laplacian, which encodes edge direction through a phase parameter $q$. This creates a sharp practical tension: performance is sensitive to $q$, so achieving strong directional expressivity requires careful hyperparameter tuning or concatenating multiple complex eigendecompositions into Multi-$q$-MagLapPE, which inflates encoding dimensionality, adds repeated complex decompositions, and can suffer from training instabilities on graph-level tasks. Meanwhile, lifting a graph to a path complex and running higher-order message passing captures higher-order structure at the expense of heavy tensor computations and only modest practical gains.

This paper avoids both complex phase tuning and higher-order message passing by extracting real-valued spectral features directly from the algebraic topology of directed path complexes, allowing standard or bidirectional GNNs to exploit directional higher-order structure on the original graph. **Core idea: construct tuning-free real-valued node and edge positional encodings (PathLapPE) from the 0- and 1-path Laplacians using a closed-form orthonormal basis for $\Omega_2$, and pair them with EdgeSPE for sign- and basis-invariant edge-level spectral encoding.**

## Method

### Overall Architecture
PathLapPE takes a loopless directed graph $G=(V,\vec{E})$ and produces real-valued node and edge positional encodings that capture both edge orientation and directed 2-path structure for downstream GNNs. The pipeline proceeds in three stages: first, it builds the directed path complex up to order $p=2$ and uses a closed-form orthonormal basis to assemble the vertex Laplacian $\mathbf{L}_0$ and edge Laplacian $\mathbf{L}_1$; second, it performs one real symmetric eigendecomposition per operator and passes the leading $k$ eigenpairs through node-level SPE and the proposed EdgeSPE to eliminate sign and basis ambiguities; third, it concatenates node PEs to initial node features and feeds edge PEs into edge-aware bidirectional architectures (such as BiGINE or the proposed edge-gated BiGCNE) for node- or graph-level prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input directed graph G=(V, E)<br/>Remove self-loops"] --> B["Path Laplacian Construction<br/>Closed-form orthonormal basis for L0 & L1"]
    B --> C["Real Symmetric Eigendecomposition<br/>Top-k eigenpairs"]
    C -->|Node eigenpairs| D["Node-level SPE<br/>Node positional encodings"]
    C -->|Edge eigenpairs| E["EdgeSPE Invariant Edge Encoder<br/>Diagonal, successor & predecessor kernels"]
    D --> F["BiGCNE & Bidirectional GNNs<br/>Edge-gated in/out message passing"]
    E --> F
    F --> G["Node- / Graph-level Predictions"]
```

### Key Designs

**1. Path Laplacian Construction: Encoding edge orientation and directed 2-path motifs via 0/1-path operators**

Magnetic Laplacians rely on a hand-tuned complex phase $q$ and operate solely on vertices. PathLapPE instead builds on the directed path complex (Grigor'yan et al.): let $\mathcal{A}_p$ denote the space spanned by allowed $p$-paths (directed walks of length $p$). Because the boundary map $\partial_p(v_0\dots v_p)=\sum_{k=0}^{p}(-1)^k v_0\dots v_{k-1}v_{k+1}\dots v_p$ may map an allowed path outside $\mathcal{A}_{p-1}$, one restricts to the $\partial$-invariant subspace $\Omega_p=\{\sigma\in\mathcal{A}_p:\partial_p(\sigma)\in\mathcal{A}_{p-1}\}$ to form a valid chain complex. Truncating at $p\le 2$ yields two real symmetric operators—the 0-path vertex Laplacian $\mathbf{L}_0$ and the 1-path edge Laplacian $\mathbf{L}_1$:

$$\mathbf{L}_0 = \mathbf{D} - (\mathbf{A}+\mathbf{A}^\top), \qquad \mathbf{L}_1 = \mathbf{B}_2\mathbf{B}_2^\top + \mathbf{B}_1^\top\mathbf{B}_1$$

where $\mathbf{B}_p$ represents $\partial_p:\Omega_p\to\Omega_{p-1}$ in orthonormal bases. Without bidirectional edges, $\mathbf{L}_0$ reduces to the combinatorial Laplacian of the symmetrized graph, supplying global vertex geometry. Directional and higher-order structure resides in $\mathbf{L}_1$: its down-Laplacian $\mathbf{B}_1^\top\mathbf{B}_1$ encodes directed edge-vertex incidence, while its up-Laplacian $\mathbf{B}_2\mathbf{B}_2^\top$ captures incidence between edges and the three directed 2-path motifs spanning $\Omega_2$ (directed triangles, double arrows, and directed squares sharing endpoints). This captures higher-order directed motifs naturally without motif selection or phase parameters.

Computing a kernel basis for $\Omega_2=\ker\partial_2^{\mathcal{D}}$ via general linear algebra can be expensive on large graphs. Theorem 1 provides an explicit closed-form orthonormal basis for $\Omega_2$: for any allowed 2-path $v_0v_1v_2$, the non-allowed boundary term is at most $-v_0v_2$. If $(v_0,v_2)\in\vec{E}$ or $v_0=v_2$ (triangles and double arrows), the path itself is already a basis vector. Otherwise, grouping all allowed 2-paths $\sigma_1,\dots,\sigma_m$ that share the same non-allowed 1-path $\tau=v_0v_2$ yields $m-1$ orthonormal Helmert-style difference vectors whenever $m>1$:

$$\mathbf{h}_\ell = \frac{1}{\sqrt{\ell(\ell+1)}}\left(\sum_{q=1}^{\ell}\sigma_q - \ell\sigma_{\ell+1}\right), \quad \ell=1,\dots,m-1$$

Unlike the non-orthonormal spanning set of Grigor'yan et al. (2014), this orthonormal basis ensures the Gram matrix satisfies $\mathbf{M}_2=\mathbf{I}$, eliminating numerical orthogonalization or $\mathbf{M}_2^{-1}$ inversion so $\mathbf{L}_1$ can be assembled directly via sparse products.

**2. EdgeSPE Invariant Edge Encoder: Resolving sign and basis ambiguity for edge-level spectral features**

Just like vertex Laplacian eigenvectors, eigenvectors of $\mathbf{L}_1$ are only defined up to sign flips and rotations within repeated-eigenvalue subspaces. In inductive multi-graph tasks, passing raw edge eigenvectors through a linear layer produces inconsistent cross-graph representations. Existing Stable and Expressive Positional Encodings (SPE) are formulated exclusively for nodes and cannot be applied directly to edge-level operators.

EdgeSPE extends SPE to directed edges. Given the leading $d$ eigenvectors $\mathbf{U}\in\mathbb{R}^{|E|\times d}$ and eigenvalues $\lambda^{(1)}\in\mathbb{R}^d$ of $\mathbf{L}_1$, $m$ permutation-equivariant functions $\phi_i$ softly partition the spectrum to form edge-level kernels $\mathbf{K}_i = \mathbf{U}\,\mathrm{diag}(\phi_i(\lambda^{(1)}))\,\mathbf{U}^\top \in \mathbb{R}^{|E|\times|E|}$. For each directed edge $e$, defining its successor edges $\mathcal{S}(e)=\{f:\mathrm{tail}(f)=\mathrm{head}(e)\}$ and predecessor edges $\mathcal{P}(e)=\{f:\mathrm{head}(f)=\mathrm{tail}(e)\}$, EdgeSPE extracts diagonal, successor-aggregated, and predecessor-aggregated features:

$$\mathbf{h}_i^{\mathrm{diag}}(e)=\mathbf{K}_i(e,e),\quad \mathbf{h}_i^{\mathrm{succ}}(e)=\sum_{f\in\mathcal{S}(e)}\mathbf{K}_i(e,f),\quad \mathbf{h}_i^{\mathrm{pred}}(e)=\sum_{f\in\mathcal{P}(e)}\mathbf{K}_i(f,e)$$

Concatenating these three vectors and passing them through an MLP produces $\mathrm{EdgeSPE}(e)$. Because each $\mathbf{K}_i$ decomposes into a weighted sum of eigenspace projection matrices, EdgeSPE is strictly sign- and basis-invariant while preserving directed flow connectivity via separate predecessor and successor aggregations.

**3. BiGCNE Edge-Gated Bidirectional Network: Injecting edge-level PathLapPE into directed message passing**

Standard GCNs ignore directionality and native edge features, whereas classical Dir-GNN mixes incoming and outgoing aggregates with a single fixed scalar $\alpha$, underutilizing fine-grained per-edge structural encodings. To leverage edge-level PathLapPE while enabling fair comparisons against node-only PEs, the authors introduce BiGCNE.

Node-level PEs are concatenated to initial node features; at each layer, BiGCNE computes separate learned scalar gates $\gamma_{ji}^{\mathrm{in}}=\sigma((\mathbf{w}_{g,\mathrm{in}})^\top \mathbf{p}_{ji}^{\mathrm{edge}} + b_{g,\mathrm{in}})$ for incoming edges $(j,i)$ and $\gamma_{ij}^{\mathrm{out}}$ for outgoing edges $(i,j)$, modulates neighbor messages before mean aggregation, and concatenates the current node state with both directional aggregates through a linear projection, ReLU, Dropout, and a residual connection. Modulating information flow per edge allows the network to weight neighbors according to each edge's higher-order directional role rather than diluting edge PEs into pooled node attributes.

### Loss & Training
During precomputation, self-loops are removed and eigenvectors are zero-padded when $k$ exceeds $|V|$ or $|E|$; on large graphs such as Roman-Empire, sparse shift-invert eigensolvers (SciPy) keep memory overhead small. Downstream models follow standard benchmark objectives and training setups: cross-entropy loss for transductive node classification (WebKB, Roman-Empire) and MSE loss for inductive graph regression (OCB, HLS). All node-level spectral PEs are processed with generalized SPE, while edge-level PathLapPE is evaluated both with a plain linear projection and with EdgeSPE.

## Key Experimental Results

### Main Results
Across three heterophilic node classification benchmarks (WebKB: Cornell, Wisconsin, Texas; 10 splits), one large-scale directed node classification dataset (Roman-Empire, 22,662 nodes; Table 2), and two inductive graph-level regression benchmarks (OCB analog circuits and HLS program IR graphs; 5 seeds; Table 3), PathLapPE with EdgeSPE delivers the strongest overall performance. The table below summarizes key results on WebKB (BiGCNE), Roman-Empire (BiGINE / BiGINE-shared), and OCB/HLS (BiGINE):

| Dataset / Task | Metric | No PE | LapPE | Multi-$q$-MagLapPE (Best) | PathLapPE (w/ EdgeSPE) |
|---|---|---|---|---|---|
| WebKB-Cornell (BiGCNE) | Acc (%) ↑ | 60.27±5.98 | 76.75±4.45 | 77.30±3.17 | **78.65±4.50** |
| WebKB-Wisconsin (BiGCNE) | Acc (%) ↑ | 69.41±6.08 | 85.49±5.08 | 85.49±4.45 | **87.26±3.84** |
| WebKB-Texas (BiGCNE) | Acc (%) ↑ | 65.14±8.40 | 81.89±4.04 | **83.24±7.07** | 82.16±4.80 |
| Roman-Empire (BiGINE) | Acc (%) ↑ | 89.48±0.40 | 90.97±0.42 | 90.95±0.33 | **91.37±0.32** |
| Roman-Empire (BiGINE-shared) | Acc (%) ↑ | 83.03±0.63 | 87.68±0.42 | 87.66±0.24 | 89.17±0.56 (**89.50** w/o EdgeSPE) |
| OCB-Gain (BiGINE) | RMSE ↓ | 0.394±0.007 | 0.394±0.014 | 0.388±0.015 | **0.367±0.005** |
| OCB-BW (BiGINE) | RMSE ↓ | 4.497±0.111 | 4.223±0.077 | 4.156±0.143 | **4.036±0.092** |
| OCB-PM (BiGINE) | RMSE ↓ | 1.123±0.011 | 1.114±0.022 | 1.112±0.015 | **1.102±0.026** |
| HLS-DSP (BiGINE) | MSE ↓ | **2.254±0.068** | 2.445±0.216 | 2.325±0.103 | 2.322±0.083 |
| HLS-LUT (BiGINE) | MSE ↓ | 1.793±0.174 | **1.767±0.030** | 1.783±0.052 | 1.771±0.131 |
| HLS-CP (BiGINE) | MSE ↓ | 1.152±0.077 | 1.158±0.132 | 1.186±0.107 | 1.118±0.069 (**1.113** w/o EdgeSPE) |

On the synthetic FlowGraph sanity check ($K\in\{2,3,6\}$, where graphs are converted to undirected after PE computation and classified by unidirectional GINE), No PE and LapPE remain at random chance, whereas PathLapPE and Multi-$q$-MagLapPE nearly solve $K=2$ and stay well above random for $K\in\{3,6\}$, with single-$q$ magnetic Laplacian proving noticeably less stable than PathLapPE.

### Ablation Study
The table below contrasts PathLapPE with and without EdgeSPE across transductive (WebKB) and inductive (OCB/HLS) settings alongside precomputation costs on Roman-Empire (Tables 1, 3, and 10):

| Config | WebKB Avg. Rank ↓ (GAT / BiGINE / BiGCNE) | OCB & HLS Avg. Rank ↓ (BiGINE / GINE) | Roman-Empire Precompute Time / Mem | Note |
|---|---|---|---|---|
| PathLapPE (w/o EdgeSPE) | 4.00 / 2.33 / 2.17 | 4.33 / 4.25 | 3.053s / 70.5 MB | Linear projection of raw edge eigenvectors; unstable across unseen graphs |
| PathLapPE (w/ EdgeSPE) | **1.33 / 1.50 / 1.67** | **1.50 / 1.83** | 3.053s / 70.5 MB | Sign/basis invariance yields 6/12 first-place and 11/12 top-2 finishes on OCB/HLS |
| Multi-$q$-MagLapPE (#q=10) | 2.67 / 3.00 / 2.33 (best single $q$ on WebKB) | 3.17 / 3.50 (q=0.01) | 2.102s / 21.0 MB | Suffers seed divergence with GINE (e.g., OCB-BW RMSE jumps to 44.98) |
| LapPE | 4.67 / 3.17 / 3.83 | 3.75 / 3.33 | 0.154s / 4.49 MB | Undirected only, fastest precomputation |

### Key Findings
- **EdgeSPE is critical for inductive generalization**: removing EdgeSPE degrades PathLapPE's average rank on OCB/HLS from 1.50/1.83 to 4.33/4.25, falling behind even undirected LapPE. On single-graph transductive tasks (Roman-Empire), where training and inference share one fixed eigenbasis, raw PathLapPE already performs competitively (89.50% vs. 89.17% on BiGINE-shared).
- **Direction- and edge-aware backbones benefit most**: BiGINE and BiGCNE achieve up to +22.2 and +18.4 percentage-point gains over No PE on WebKB, and on BiGINE-shared (which shares MLP weights across directions so edge PEs must carry orientation), PathLapPE beats all baselines by ~1.8 points on Roman-Empire. By contrast, GAT and BiGAT gain the least from any PE.
- **Robustness to $k$ and parameter budget**: on Roman-Empire, varying $k\in\{8,16,32,64\}$ changes accuracy minimally ($k=8$ or $16$ suffices), and halving node/edge PE hidden dimensions ($256\times 2$) to match baseline capacity stays within one standard deviation (reaching 91.38% on BiGINE).
- **Favorable runtime-stability trade-off**: on sparse graphs, PathLapPE precomputes faster than Multi-$q$-MagLapPE for $\#q\ge 3$, taking only 3.05s and 70.5 MB on 22k-node Roman-Empire with a sparse solver, while avoiding the training divergences observed for Multi-$q$-MagLapPE on GINE.

## Highlights & Insights
- **Algebraic topology replaces phase-parameter tuning**: deriving real-valued spectral PEs from directed path complexes simultaneously captures edge orientation and directed 2-path motifs (triangles, squares, double arrows) without any magnetic phase hyperparameter $q$.
- **Closed-form orthonormal basis for $\Omega_2$ (Theorem 1)**: exploiting the fact that each column of $\partial_2^{\mathcal{D}}$ has at most one nonzero entry yields Helmert-style orthonormal basis vectors grouped by non-allowed 1-paths, bypassing generic kernel solvers and Gram-matrix inversion.
- **Decoupling higher-order topology from message passing**: higher-order path-complex structure is distilled offline into node and edge PEs while downstream networks run standard first-order message passing on the original graph—a pattern easily transferable to simplicial or cellular complexes.
- **Directional kernel aggregation in EdgeSPE**: extending SPE to edges via separate predecessor $\mathcal{P}(e)$ and successor $\mathcal{S}(e)$ kernel sums achieves strict sign/basis invariance while explicitly encoding directed edge-to-edge flow.

## Limitations & Future Work
- **Order truncation and memory scaling on dense graphs**: the study stops at $p=2$, and because $\mathbf{L}_1$ scales with $|E|$, dense graphs incur higher memory usage than node-level magnetic Laplacians; extending to $p\ge 3$ would further amplify memory demands.
- **No Graph Transformer evaluation yet**: experiments focus on uni- and bidirectional GNNs (GAT, GINE, BiGCNE), leaving empirical validation on Graph Transformers—where edge-level PathLapPE could serve directly as attention biases—for future work.
- **Task-level understanding of when directionality helps**: on HLS DSP and LUT, No PE and undirected LapPE remain very close to directed PEs, highlighting the need to characterize which directed graph tasks genuinely benefit from directional higher-order encodings and to explore low-rank or randomized solvers for dense graphs.

## Related Work & Insights
- **vs Multi-$q$-MagLapPE (Huang et al., 2025)**: Multi-$q$-MagLapPE stacks multiple complex magnetic Laplacian decompositions across tuned $q$ values to approximate directed walk profiles, risking extra tuning cost and GINE training instability; PathLapPE is purely real-valued, tuning-free, and supplies 2-path-aware edge encodings, though $\mathbf{L}_1$ uses more memory on dense graphs.
- **vs Path-Complex Higher-Order MPNNs (Truong & Chin, 2024)**: prior path-complex GNNs operate on undirected simple paths and run costly higher-order message passing on lifted complexes; PathLapPE uses truly directed path complexes solely for PE precomputation, keeping online message passing lightweight.
- **vs Dir-GNN (Rossi et al., 2024) & SPE (Huang et al., 2024)**: Dir-GNN separates in/out aggregation at the architecture level and SPE ensures node-level basis invariance; this work complements both by extending SPE to directed edges (EdgeSPE) and using edge-gated bidirectional propagation (BiGCNE).

## Rating
- Novelty: ⭐⭐⭐⭐☆ First direction-aware spectral PE grounded in directed path Laplacians, paired with a clean closed-form orthonormal basis for $\Omega_2$ and edge-level EdgeSPE.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers synthetic flow probing, heterophilic and large-scale node classification, circuit/compiler graph regression, and runtime/memory analysis, missing only Graph Transformer backbones.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition, worked examples, full proofs, and thorough appendix hyperparameter details.
- Value: ⭐⭐⭐⭐☆ Offers a practical, tuning-free, real-valued alternative to magnetic Laplacian PEs with strong utility for circuits, program graphs, and heterophilic directed networks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] LEAP: Local ECT-Based Learnable Positional Encodings for Graphs](../../ICLR2026/graph_learning/leap_local_ect-based_learnable_positional_encodings_for_graphs.md)
- [\[AAAI 2026\] Skill Path: Unveiling Language Skills from Circuit Graphs](../../AAAI2026/graph_learning/skill_path_unveiling_language_skills_from_circuit_graphs.md)
- [\[ICML 2026\] Understanding Truncated Positional Encodings for Graph Neural Networks](../../ICML2026/graph_learning/understanding_truncated_positional_encodings_for_graph_neural_networks.md)
- [\[AAAI 2026\] Enhancing Logical Expressiveness in GNNs via Path-Neighbor Aggregation](../../AAAI2026/graph_learning/enhancing_logical_expressiveness_in_graph_neural_networks_via_path-neighbor_aggr.md)
- [\[ICLR 2026\] Directed Semi-Simplicial Learning with Applications to Brain Activity Decoding](../../ICLR2026/graph_learning/directed_semi-simplicial_learning_with_applications_to_brain_activity_decoding.md)

</div>

<!-- RELATED:END -->
