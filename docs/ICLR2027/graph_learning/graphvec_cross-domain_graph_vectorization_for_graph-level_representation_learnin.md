---
title: >-
  [Paper Note] GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning
description: >-
  [ICLR 2027][Graph Learning][Cross-Domain Graph Representation] GraphVec maps heterogeneous graphs into transferable fixed-dimensional vectors via multi-scale relational spectral features, density-maximization orthogonal alignment, and hierarchical MMD reference distributions.
tags:
  - ICLR 2027
  - Graph Learning
  - Cross-Domain Graph Representation
  - Graph Vectorization
  - Graph Foundation Models
date: 2026-12-19
content_hash: 5582bc5cceb3cd93
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/) for clean math rendering, diagrams, and cross-venue search.

# GraphVec: Cross-Domain Graph Vectorization for Graph-Level Representation Learning

**Conference**: ICLR 2027  
**arXiv**: [2602.04244](https://arxiv.org/abs/2602.04244)  
**OpenReview**: [https://openreview.net/forum?id=2lFqeLZcwb](https://openreview.net/forum?id=2lFqeLZcwb)  
**Area**: Graph Learning  
**Keywords**: Cross-Domain Graph Representation, Graph Vectorization, Spectral Embedding Alignment, Reference Distribution Learning, Graph Foundation Models  
**Web**: [https://en.papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/](https://en.papernotes.org/ICLR2027/graph_learning/graphvec_cross-domain_graph_vectorization_for_graph-level_representation_learnin/)  

## TL;DR
This paper proposes GraphVec, a language-model-free cross-domain graph vectorization model that combines multi-scale global relational spectral features, density-maximization orthogonal mean alignment, and hierarchical reference distribution encoding to map heterogeneous graphs into transferable fixed-dimensional vectors, consistently outperforming strong graph pretraining and graph foundation model baselines on cross-domain few-shot graph classification and graph clustering.

## Background & Motivation
Graph-level representation learning underpins applications ranging from molecular property prediction to social network analysis and visual structure understanding. Yet conventional GNNs and self-supervised graph learners (such as GraphCL, InfoGraph, and GCC) are largely dataset-specific, requiring training or tuning from scratch for each new dataset without reusing cross-domain knowledge. Graph prompt-tuning methods (such as GraphPrompt, GPF, and EdgePrompt) narrow the gap between pretraining and downstream tasks, but remain mostly confined to single-dataset settings. Meanwhile, emerging graph foundation models (GFMs) face a sharp dilemma: LLM-based GFMs (such as OFA and GOFA) serialize graph topology and numerical node features into text, incurring heavy compute costs, discarding fine-grained structural details, and suffering representation collapse on numerical graphs; non-LLM GFMs (such as GFT, RiemannGFM, and BRIDGE) primarily target node-level tasks and rely on simple global pooling when adapted to graph-level benchmarks.

Building a universal cross-domain graph-level encoder confronts three structural mismatches. First, raw node attributes across domains differ wildly in semantics and dimensionality—chemical descriptors in molecular graphs cannot be directly compared with user profiles or geometric coordinates. Second, many graph datasets (especially social networks) lack node attributes altogether, and heuristic substitutes such as node degrees do not align with semantic features from attributed domains. Third, standard graph-level pooling compresses a set of node embeddings into a single summary vector, discarding rich distributional geometry in the latent space.

The paper sidesteps direct alignment of incomparable raw attributes by modeling pairwise relational similarity among all nodes within each dataset, exploiting the fact that normalized kernel similarity matrices are inherently invariant to translation, rotation, and scaling. **Core idea: construct multi-scale Gaussian-kernel global relational graphs over all nodes in each dataset to extract truncated-SVD spectral features, align dataset-level spectral means across domains via a monotonically convergent density-maximization orthogonal transformation, and encode each graph through a GIN-Graph Transformer backbone equipped with layer-wise MMD reference distributions to produce universal fixed-dimensional graph vectors.**

## Method

### Overall Architecture
GraphVec takes $M$ graph datasets from heterogeneous domains—with differing feature dimensions or no node attributes at all—and maps every graph into a fixed-dimensional vector $\mathbf{g}_i^{(j)} \in \mathbb{R}^r$ that feeds directly into downstream classifiers or clustering algorithms. The pipeline proceeds in four stages: it first constructs multi-scale global similarity graphs over all nodes per dataset and extracts truncated-SVD spectral embeddings; next, it aligns the mean spectral embeddings across datasets through orthogonal Procrustes iterations to resolve SVD sign and ordering ambiguities; then, it encodes local neighborhoods and global pairwise interactions via parallel GIN branches followed by a Graph Transformer; finally, it attaches learnable reference distributions to every backbone layer, concatenating layer-wise negative-MMD similarities with a standard pooled readout to form the graph vector.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Multi-Domain Graphs<br/>(varying dims or no attributes)"] --> B["Multi-Scale Relational Spectral Features<br/>multi-bandwidth RBF global graphs + truncated SVD"]
    B --> C["Density-Maximization Orthogonal Alignment<br/>iterative Procrustes rotations for sign invariance"]
    C --> D["GIN-GT Local-Global Encoding<br/>Q parallel GINs + Graph Transformer concatenation"]
    D --> E["Hierarchical Reference Distribution Encoding<br/>layer-wise negative MMD + pooled readout"]
    E --> F["Cross-Dataset Contrastive Pretraining<br/>supervised SCL / unsupervised UCL"]
    F --> G["Fixed-Dimensional Graph Vectors<br/>few-shot classification / graph clustering"]
```

### Key Designs

**1. Multi-Scale Relational Spectral Features: unifying heterogeneous and missing node attributes**

Concatenating raw node attributes or applying linear dimension reduction such as PCA cannot bridge semantic gaps across domains and breaks down when attributes are absent. For each dataset $\mathcal{G}_j$, GraphVec stacks all node features across all graphs, normalizes pairwise Euclidean distances by the dataset-wide mean distance $\mu$, and builds $Q$ global similarity graphs with Gaussian kernel bandwidths $\lambda_q \in \{0.25, 0.5, 1, 2, 5, 10\}$:

$$
\mathbf{K}_{\lambda_q}^{(j)} = \left[\exp\left(-\frac{\|\mathbf{x}_u - \mathbf{x}_v\|_2^2}{2\lambda_q \mu^2}\right)\right]_{u,v=1}^{\bar{N}_j}
$$

Truncated SVD is then applied to each global kernel matrix to obtain $\bar{d}$-dimensional embeddings (default $\bar{d}=32$) via $\mathbf{Z}_{\lambda_q}^{(j)} = \mathbf{U}_{\bar{d}}\mathbf{\Sigma}_{\bar{d}}^{1/2}$, and concatenating across all $Q$ scales yields a uniform-width input representation. Because the kernel depends only on normalized pairwise distances, it is invariant to translation, rotation, and rescaling of the raw feature space. For datasets without node attributes, GraphVec first computes structural attributes via truncated SVD of each graph's self-looped adjacency matrix $\mathbf{A}_i^{(j)} + \mathbf{I}$, and then passes them through the exact same multi-scale global graph pipeline. For large datasets, Nyström approximation and mini-batch global graph construction keep kernel decomposition tractable.

**2. Density-Maximization Orthogonal Alignment: resolving SVD sign and basis ambiguity**

Singular vectors from SVD carry arbitrary signs and unstable ordering when singular values are close, so two structurally similar datasets can end up with misaligned spectral coordinate systems that hinder cross-domain transfer. For each dataset $j$ (per kernel scale), GraphVec introduces an orthonormal transformation $\mathbf{R}_j \in \mathbb{R}^{\bar{d} \times \bar{d}}$ ($\mathbf{R}_j^\top \mathbf{R}_j = \mathbf{I}_{\bar{d}}$) that preserves all inner products and relational geometry while maximizing the kernel density estimate of the transformed dataset mean embeddings $\mathbf{R}_j \bm{\mu}_j$:

$$
\max_{\mathbf{R}_j^\top \mathbf{R}_j = \mathbf{I}_{\bar{d}}} \frac{1}{M}\sum_{i=1}^{M}\sum_{j=1}^{M}\exp\left(-\gamma \|\mathbf{R}_i \bm{\mu}_i - \mathbf{R}_j \bm{\mu}_j\|_2^2\right)
$$

To solve this non-trivial constrained objective, the authors formulate a proximal surrogate with parameter $\eta$ that decouples each iteration into independent orthogonal Procrustes subproblems with closed-form SVD updates $\mathbf{R}_i^{(t)} = \mathbf{U}_i \mathbf{V}_i^\top$. Theorem 3.1 proves that whenever $\eta > 4\gamma\nu^4 M^{3/2} + \nu^2 M$, the objective is monotonically non-decreasing and every accumulation point is stationary. At downstream inference time, the pretrained dataset means and rotations are frozen, and the same alignment routine maps unseen training and test graphs into the aligned coordinate system without updating the backbone.

**3. GIN-GT Local-Global Encoding: combining neighborhood structure with all-pair reasoning**

Cross-domain graphs span small localized chemical motifs and large social networks with long-range interactions. GraphVec therefore pairs $Q$ parallel 3-layer GIN encoders—one per kernel scale—to extract fine-grained local neighborhood representations, followed by a 3-layer Graph Transformer (4 attention heads per layer) that models all pairwise node interactions. The final node representation concatenates the Graph Transformer output with the GIN output, retaining local message-passing inductive bias while adding global context.

**4. Hierarchical Reference Distribution Encoding: preserving node distributions beyond pooling**

Standard mean or sum pooling collapses a graph's node embeddings into a single aggregate statistic and loses distributional shape. GraphVec attaches $R$ learnable discrete reference distributions $\mathbf{V}_b^{(l)} \in \mathbb{R}^{m \times d}$ (default $R=64$) after every layer $l$ of both the GIN and Graph Transformer backbones. At each layer, a graph is characterized by its negative kernelized Maximum Mean Discrepancy (MMD) against every reference distribution:

$$
s_{i,b}^{(j,l)} = -\mathrm{MMD}\left(\mathbf{H}_i^{(j,l)}, \mathbf{V}_b^{(l)}\right) = -\left\|\frac{1}{n_i}\sum_{p=1}^{n_i}\phi\left(\mathbf{h}_p^{(j,l)}\right) - \frac{1}{m}\sum_{q=1}^{m}\phi\left(\mathbf{v}_q^{(b,l)}\right)\right\|_2
$$

Concatenating the layer-wise similarity vectors $\mathbf{s}_i^{(j)}$ with a standard pooled readout $\mathbf{p}_i^{(j)}$ yields the final graph vector $\mathbf{g}_i^{(j)} = \mathbf{s}_i^{(j)} \| \mathbf{p}_i^{(j)}$. This multi-layer comparison captures local, mid-level, and global node-distribution patterns simultaneously, with both the reference nodes and Gaussian kernel bandwidth $\gamma$ learned end to end. Theorem 3.2 further establishes a Rademacher-complexity generalization bound for the full architecture: the bound tightens with the total number of training graphs $MN$, remains insensitive to per-graph node count $n$ thanks to a $1/\sqrt{n}$ factor, and grows only mildly as $\mathcal{O}(\sqrt{\gamma R})$ in the number of reference distributions.

### Loss & Training
To pretrain seamlessly across datasets with different numbers of classes without swapping classification heads, GraphVec uses a cross-dataset contrastive objective in either a supervised (SCL) or unsupervised (UCL) regime. Supervised pretraining pulls same-class graph embeddings together and pushes different-class graphs apart via cosine similarity within each dataset; unsupervised pretraining constructs three augmented views per graph (10% node dropping, 10% edge permutation, and subgraph extraction) before building the global multi-graphs. Default hyperparameters use 6 RBF bandwidths, SVD dimension $\bar{d}=32$, GIN hidden size 128, and 48-dimensional attention heads; Adam optimizes backbone and reference parameters for 50 epochs (learning rate $\alpha_1=5\times 10^{-4}$, weight decay $10^{-5}$, batch size 64), while the reference-layer kernel parameter $\gamma$ uses a separate learning rate $\alpha_2=0.1$. For downstream few-shot classification, the encoder is frozen and a linear softmax classifier is trained on the output graph vectors (500 epochs, lr $10^{-3}$); for graph clustering, spectral clustering is applied directly to the graph vectors.

## Key Experimental Results

### Main Results
GraphVec is evaluated on 13 graph datasets spanning biochemical, social-network, and computer-vision domains against more than 15 baselines, covering leave-one-out 50-shot biochemical classification, cross-domain transfer to social and vision graphs, and graph clustering.

**Table 1: 50-shot graph classification accuracy (%) on five biochemical datasets (GraphVec uses cross-dataset leave-one-out pretraining)**

| Paradigm | Method | ENZYMES | DD | NCI1 | NCI109 | Mutagenicity | Average |
|----------|--------|---------|----|------|--------|--------------|---------|
| In-dataset pretrain+tune | SimGRACE + EdgePrompt+ | 32.67 ± 2.53 | 67.72 ± 1.62 | 67.07 ± 1.96 | 66.53 ± 1.30 | 68.31 ± 1.36 | 60.46 |
| In-dataset pretrain+tune | SimGRACE + GPF-plus | 27.33 ± 2.01 | 67.20 ± 1.56 | 61.61 ± 2.89 | 62.84 ± 0.23 | 67.69 ± 0.64 | 57.33 |
| In-dataset representation | GraphCL | 30.50 ± 1.16 | 62.89 ± 2.19 | 62.49 ± 1.95 | 61.68 ± 0.93 | 66.62 ± 1.87 | 56.84 |
| Cross-dataset pretraining | BRIDGE | 36.67 ± 5.96 | 64.95 ± 3.38 | 63.50 ± 2.27 | 61.78 ± 1.63 | 65.12 ± 2.83 | 58.40 |
| Cross-dataset pretraining | GFT | 34.61 ± 3.12 | 56.00 ± 1.77 | 59.16 ± 6.25 | 60.50 ± 2.71 | 67.82 ± 3.18 | 55.61 |
| Cross-dataset pretraining | RiemannGFM | 34.27 ± 1.72 | 68.74 ± 1.31 | 55.10 ± 2.24 | 59.86 ± 1.30 | 62.56 ± 4.04 | 56.11 |
| Cross-dataset pretraining | **GraphVec (Supervised)** | **51.00 ± 3.22** | **75.94 ± 2.70** | **67.32 ± 1.51** | **67.90 ± 1.67** | **68.57 ± 1.62** | **66.14** |
| Cross-dataset pretraining | **Unsupervised GraphVec** | 48.33 ± 2.36 | 74.02 ± 1.26 | 66.11 ± 2.30 | 64.34 ± 2.38 | 68.38 ± 2.88 | 64.23 |

**Table 2: Cross-domain few-shot classification accuracy (%) transferring from biochemical pretraining to unattributed social networks and computer-vision graphs**

| Method | COLLAB (50-shot) | REDDIT-B (50-shot) | IMDB-B (50-shot) | IMDB-M (50-shot) | Letter-med (50-shot) | COIL-RAG (5-shot) | Cuneiform (1-shot) |
|--------|------------------|--------------------|------------------|------------------|----------------------|-------------------|--------------------|
| EdgePrompt+ | **68.76 ± 1.60** | 74.60 ± 1.60 | **71.17 ± 1.07** | 46.60 ± 0.50 | 74.66 ± 1.69 | 5.60 ± 0.21 | 18.22 ± 0.72 |
| OFA (LLM-GFM) | 33.07 ± 0.43 | 50.02 ± 0.99 | 51.06 ± 0.67 | 34.33 ± 0.50 | 20.19 ± 0.37 | 20.48 ± 0.79 | 19.94 ± 0.67 |
| GOFA (LLM-GFM) | 38.31 ± 1.02 | OOM | 49.49 ± 0.84 | 34.67 ± 0.61 | 11.11 ± 0.25 | 3.84 ± 0.18 | 6.25 ± 0.31 |
| SAMGPT | 67.20 ± 0.91 | 55.77 ± 0.90 | 49.50 ± 0.50 | 46.00 ± 6.30 | 56.90 ± 0.74 | 57.34 ± 1.66 | 52.00 ± 6.96 |
| GFT+DiffPool | 63.44 ± 1.35 | OOM | 65.83 ± 1.12 | 46.30 ± 0.94 | 37.83 ± 0.71 | 7.68 ± 0.42 | 10.34 ± 0.39 |
| BRIDGE | 54.52 ± 3.73 | 57.80 ± 8.79 | 50.20 ± 6.27 | 36.60 ± 5.48 | 35.40 ± 2.09 | 27.02 ± 6.90 | 23.07 ± 9.42 |
| **GraphVec (Supervised)** | 68.09 ± 2.99 | **81.52 ± 1.50** | 68.39 ± 4.06 | **46.70 ± 0.99** | **85.60 ± 1.44** | **74.20 ± 0.77** | **55.86 ± 8.15** |
| **Unsupervised GraphVec** | 64.82 ± 1.87 | 80.62 ± 2.18 | 66.61 ± 1.66 | 45.00 ± 1.81 | 80.63 ± 1.87 | 72.22 ± 1.66 | 53.79 ± 5.97 |

On graph clustering (Table 3), applying spectral clustering directly to GraphVec embeddings achieves the best ACC and NMI across all five benchmarks—for instance, reaching 71.6% ACC / 20.7% NMI on REDDIT-BINARY (vs. 67.6% / 9.2% for GLCC and 64.3% / 12.1% for AMGC), 40.0% ACC on REDDIT-MULTI (vs. 35.5% for AMGC), and 29.1% / 7.7% on ENZYMES (vs. 26.7% / 5.2% for AMGC). When adapted to node-level tasks by removing reference layers and retraining with a node-level contrastive loss, GraphVec also outperforms EdgePrompt+ on 5-shot cross-dataset node classification across Cora (58.66%), CiteSeer (45.45%), PubMed (65.72%), and ogbn-arxiv (23.75%).

### Ablation Study
The authors ablate the density-maximization alignment module and the hierarchical reference distribution layers across the 7 cross-domain benchmarks, and compare input feature constructions on the three computer-vision datasets (Appendices H.9 and H.14).

| Config | 7-Dataset Avg. Acc. (%) | Letter-med (%) | COIL-RAG (%) | Cuneiform (%) | Note |
|--------|-------------------------|----------------|--------------|---------------|------|
| **Full GraphVec** | **68.62** | **85.60 ± 1.44** | **74.20 ± 0.77** | **55.86 ± 8.15** | full model |
| w/o Reference Layers (mean readout only) | 63.95 | 83.17 ± 0.99 | 72.87 ± 1.26 | 41.04 ± 3.64 | -4.67% avg., -14.82% on Cuneiform |
| w/o Mean Alignment | 64.37 | 81.87 ± 1.31 | 72.14 ± 0.35 | 42.87 ± 5.18 | -4.25% avg., -12.99% on Cuneiform |
| w/o Alignment & w/o Reference Layers | 63.16 | - | - | - | -5.46% cumulative avg. drop |
| Zero-padded raw node attributes | - | 55.33 ± 1.78 | 58.12 ± 1.97 | 33.56 ± 3.52 | 16%–30% drop on vision graphs |
| PCA-reduced node attributes | - | 56.73 ± 1.93 | 10.29 ± 0.45 | 28.05 ± 7.07 | severe collapse on COIL-RAG |

### Key Findings
- **Global multi-graph spectral construction drives cross-domain transfer**: Replacing multi-scale kernel spectral features with zero-padded raw attributes or PCA causes 16% to 64% accuracy drops on vision graphs. Compared against AnyGraph's direct SVD alignment on raw attributes, GraphVec's relational alignment yields massive gains on COIL-RAG (74.20% vs. 29.05%) and Cuneiform (55.86% vs. 10.46%).
- **Reference distributions and orthogonal alignment provide complementary gains**: Removing either module drops 7-dataset average accuracy by more than 4.2 percentage points, with the sharpest losses in extreme low-shot transfer (1-shot Cuneiform) and complex social graphs. Backbone-only GIN and GT variants also trail full GraphVec across all five biochemical datasets.
- **Clear safe operating ranges for hyperparameters**: Performance is relatively stable across contrastive temperature $\tau$, alignment parameter $\gamma$, and reference count $R$, but sensitive to SVD dimension $\bar{d}$ and backbone depth—pushing $\bar{d}$ to 64 or 128 causes severe degradation on COIL-RAG (down to 3.37% at $\bar{d}=128$) and Cuneiform, while $(l_{\mathrm{GIN}}, l_{\mathrm{GT}})=(3,3)$ provides the best cross-domain stability.
- **Strong unsupervised scaling and noise robustness**: Unsupervised GraphVec reaches 64.23% average accuracy on the five biochemical datasets without graph labels (beating all prompt-tuning and cross-domain baselines). Accuracy on ENZYMES scales steadily as the number of pretraining datasets grows from 1 to 4, and randomly adding/deleting 10% of edges on 50% of test graphs causes only mild degradation.

## Highlights & Insights
- **Reframing cross-domain alignment as relational kernel graphs + orthogonal density maximization**: Rather than forcing numerical attributes into natural language, GraphVec strips away raw scale and semantics via multi-scale RBF similarity and resolves SVD sign/ordering ambiguity with a provably convergent Procrustes routine, cleanly unifying attributed and unattributed graphs while avoiding LLM collapse and OOM.
- **Layer-wise MMD reference distribution readout**: Extending reference distributions from a final readout to every GIN and Graph Transformer layer preserves multi-scale latent node geometry that standard global pooling erases, proving especially impactful in 1-shot and 5-shot regimes.
- **Tight coupling of theory and architecture**: Beyond proving monotonic convergence and stationarity for the alignment solver, the Rademacher generalization bound explicitly explains why the model transfers effectively across both small molecular graphs (ENZYMES) and large social graphs (REDDIT).
- **Transferable recipe**: The combination of multi-scale intra-dataset kernel graphs and orthogonal mean alignment can generalize to other heterogeneous tabular or relational pretraining domains where raw features are incomparable but pairwise distances are well-defined.

## Limitations & Future Work
- **No zero-shot capability (author-acknowledged)**: Because GraphVec uses no language models or textual class descriptions, it cannot perform zero-shot classification and requires at least 1-shot labeled examples to train a linear head; the authors plan to add cross-modal alignment in future work.
- **High peak RAM consumption**: While pretraining wall-clock time is faster than ProNoG and BRIDGE (899s vs. 1195s/1600s on `deezer_ego_net`), constructing and storing global similarity graphs drives peak RAM to 46.42 GB on `deezer_ego_net` (vs. 1.1–1.3 GB for baselines); Nyström sampling and mini-batching help, but sparser global graph approximations are needed at larger scale.
- **Batch-level test alignment assumption**: Downstream inference (Algorithm 3) computes a cross-kernel matrix over the test set and aligns the test-set mean, implicitly assuming test graphs arrive in batches rather than one-by-one in online streaming inference.
- **Sensitivity to truncated SVD dimension**: Performance on small or sparse vision datasets (COIL-RAG, Cuneiform) collapses when $\bar{d}$ exceeds 32, pointing to a need for adaptive rank selection based on dataset size or spectral decay.

## Related Work & Insights
- **vs OFA / GOFA (LLM-based GFMs)**: LLM-based methods serialize graphs into text to enable zero-shot inference, but suffer representation collapse on numerical attributes and OOM on large graphs like REDDIT-B; GraphVec stays language-model-free and preserves numerical and topological geometry at far higher cross-domain accuracy, trading away zero-shot support.
- **vs GFT / RiemannGFM / BRIDGE (Non-LLM GFMs)**: These foundation models focus primarily on node-level tasks or structural vocabularies (trees/manifolds) and rely on mean pooling or DiffPool for graph-level evaluation; GraphVec is purpose-built for graph-level vectorization via global relational graphs and hierarchical reference distributions.
- **vs AnyGraph**: Both leverage SVD for dimension unification, but AnyGraph applies SVD directly to raw node attributes, leaving cross-domain semantic gaps unresolved; GraphVec applies SVD to multi-scale kernel similarity graphs followed by density-maximization orthogonal alignment, outperforming AnyGraph's alignment by over 40 percentage points on vision benchmarks.
- **vs EdgePrompt+ / GPF-plus (Graph Prompt Tuning)**: Prompt-tuning approaches adapt single-dataset pretrained encoders well in-domain (edging out GraphVec on COLLAB and IMDB-B), but struggle under large domain shifts or extreme low-shot transfer (5-shot COIL-RAG, 1-shot Cuneiform), where GraphVec excels with only a linear classifier.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Coherent, well-motivated synthesis of multi-scale relational spectral features, provably convergent orthogonal mean alignment, and hierarchical MMD reference distributions for language-model-free graph-level foundation modeling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 13 datasets and 15+ baselines covering few-shot classification, clustering, node-level extension, ablations, kernel choices, noise robustness, scalability, and resource profiling.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation and rigorous theoretical analysis (convergence and generalization bounds), though tight page limits push many informative ablations into the appendix.
- Value: ⭐⭐⭐⭐☆ High practical and conceptual value for cross-domain graph representation learning on numerical and unattributed graphs, with room to improve memory footprint and online single-graph inference.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] T-GINEE: A Tensor-Based Multilayer Graph Representation Learning](../../ICML2026/graph_learning/t-ginee_a_tensor-based_multilayer_graph_representation_learning.md)
- [\[AAAI 2027\] Collaboration without Representation Alignment: Sparse Prediction Topology Learning for Vertical Graph Views](../../AAAI2027/graph_learning/collaboration_without_representation_alignment_sparse_prediction_topology_learni.md)
- [\[ICLR 2026\] On the Trade-off Between Expressivity and Privacy in Graph Representation Learning](../../ICLR2026/graph_learning/on_the_trade-off_between_expressivity_and_privacy_in_graph_representation_learni.md)
- [\[ICLR 2026\] Temporal Graph Thumbnail: Robust Representation Learning with Global Evolutionary Skeleton](../../ICLR2026/graph_learning/temporal_graph_thumbnail_robust_representation_learning_with_global_evolutionary.md)
- [\[ICLR 2026\] Multi-Domain Riemannian Graph Gluing for Building Graph Foundation Models](../../ICLR2026/graph_learning/multi-domain_riemannian_graph_gluing_for_building_graph_foundation_models.md)

</div>

<!-- RELATED:END -->
