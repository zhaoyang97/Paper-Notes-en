---
title: >-
  [Paper Note] From Topology to Retrieval: Decoding Embedding Spaces with Unified Signatures
description: >-
  [NeurIPS 2026][information_retrieval][Unified Topological Signatures] Proposes Unified Topological Signatures aggregating homology, intrinsic dimension, diversity, and isotropy to predict dense retrieval performance, detect retrievability bias, and challenge Platonic representation convergence.
tags:
  - NeurIPS 2026
  - information_retrieval
  - Unified Topological Signatures
  - Dense Retrieval
  - Retrievability Bias
date: 2026-10-26
content_hash: 7bf21b41e10e9995
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/information_retrieval/from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/information_retrieval/from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures/) for clean math rendering, diagrams, and cross-venue search.

# From Topology to Retrieval: Decoding Embedding Spaces with Unified Signatures

**Conference**: NeurIPS 2026  
**arXiv**: [2511.22150](https://arxiv.org/abs/2511.22150)  
**Code**: [https://github.com/Boehringer-Ingelheim/unified-topological-signatures](https://github.com/Boehringer-Ingelheim/unified-topological-signatures)  
**Area**: Information Retrieval  
**Keywords**: Unified Topological Signatures, Dense Retrieval, Embedding Space Geometry, Retrievability Bias, Platonic Representation Hypothesis  
**Web**: [https://en.papernotes.org/NeurIPS2026/information_retrieval/from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures/](https://en.papernotes.org/NeurIPS2026/information_retrieval/from_topology_to_retrieval_decoding_embedding_spaces_with_unified_signatures/)  

## TL;DR
This paper introduces Unified Topological Signatures (UTS), a multidimensional geometric framework aggregating persistent homology, intrinsic dimensionality, diversity, isotropy, and clustering descriptors to comprehensively characterize text embedding spaces, accurately predict downstream dense retrieval effectiveness and document retrievability bias without ground-truth labels, and refute scale-driven representation convergence claimed by the Platonic Representation Hypothesis.

## Background & Motivation
Transformer-based dense text representations form the backbone of modern neural information retrieval and Retrieval-Augmented Generation (RAG) architectures. When mapping massive collections of documents and user queries onto continuous high-dimensional geometric manifolds, disparate embedding backbones exhibit pronounced performance divergence. However, standard evaluation protocols such as MTEB rely strictly on annotated benchmark test sets with task-specific ground-truth relevance labels; they neither predict effectiveness on unlabelled collections nor elucidate the underlying geometric drivers governing embedding quality. Recent efforts have examined isolated geometric properties—such as anisotropy, intrinsic dimensionality, or persistent homology features—attempting to link representation geometry with downstream performance.

The fundamental tension resides in the inherently multidimensional nature of high-dimensional embedding spaces: evaluating isolated scalar descriptors produces an incomplete and frequently misleading perspective. For instance, expanding embedding dimension can naturally elevate the effective rank, yet often induces acute anisotropy along dominant principal axes; similarly, variations in local point density directly alter graph connectivity and the fairness of nearest-neighbor search. Concurrently, the widely debated Platonic Representation Hypothesis asserts that as foundation models scale, their latent representations converge toward an optimal shared global geometry. However, this global convergence hypothesis has never been rigorously scrutinized using a comprehensive topological fingerprint across diverse dense retrieval models.

This paper tackles this gap by breaking away from isolated scalar evaluations and consolidating diverse descriptors from topological data analysis (TDA) and differential geometry into a unified profile. **The core idea is to introduce Unified Topological Signatures (UTS), combining persistent homology, intrinsic dimensionality, diversity, density, isotropy, and clustering descriptors into global and local signature vectors to enable label-free retrieval performance prediction and document retrievability bias diagnosis, while demonstrating via interpretable topological distances that architecture and training data—rather than parameter scale—govern representational alignment.**

## Method

### Overall Architecture
The Unified Topological Signatures (UTS) framework decodes text embedding spaces across both global corpus-wide geometries and local neighborhood sub-manifolds. The pipeline first samples embedding point clouds generated by a given model on a target retrieval dataset, balancing computational tractability and statistical stability. It then computes 15 complementary geometric descriptors across persistent homology, intrinsic dimension, diversity, density, isotropy, and clustering. These raw metrics are normalized using a global maximum-value scaling across embedding spaces to yield comparable, unit-free UTS vectors. Global UTS vectors are subsequently leveraged to predict downstream ranking metrics (Recall, MAP, NDCG) and reverse-engineer proprietary black-box model architectures and activation functions via interpretable Manhattan distances; meanwhile, local UTS vectors computed on $k$-nearest-neighbor graphs are applied to diagnose and predict document retrievability bias.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Corpus Embeddings & Models<br/>27 models across 11 MTEB retrieval datasets"] --> B["Multidimensional Descriptors Extraction<br/>Homology / Intrinsic Dim / Diversity / Density / Isotropy / Clustering"]
    B --> C["Global & Local UTS Construction<br/>Global point cloud profile & k-NN local manifold signatures"]
    C --> D["Max Normalization & Interpretable Manhattan Metric<br/>Component-wise scaling & decomposable distance attribution"]
    D --> E["Downstream Prediction & Bias Diagnosis<br/>Label-free performance regression / Black-box decoding / Retrievability detection"]
```

### Key Designs

**1. Global and Local UTS Construction: Unifying Homological and Manifold Geometry**
To circumvent the blind spots of individual geometric descriptors, the authors systematically formulate 15 distinct descriptors spanning six topological and geometric axes. In the homology family, Vietoris-Rips complexes provide mean persistence lifetime, mean midlife, persistence entropy, and Euler characteristics. In the intrinsic dimension family, the TwoNN estimator, Fukunaga-Olsen PCA dimension, and Effective Rank capture the effective degrees of freedom and singular value distribution. In the diversity family, the framework incorporates asymptotic Magnitude dimension, Magnitude area, metric space Spread, and kernel-based Vendi Score. In the density, isotropy, and clustering families, average pairwise similarity (Euclidean and Cosine), hyperspherical Uniformity, IsoScore, and optimal $k$-means Silhouette Score are extracted. While global signatures summarize entire point clouds, local signatures $\boldsymbol{s}^{\mathcal{N}_k(x)}$ are computed on the $k$-nearest neighbors of individual document embeddings $\boldsymbol{x}$, capturing localized density collapse and manifold distortion.

**2. Max Normalization and Interpretable Manhattan Metric: Decomposable Representation Divergence**
Because raw geometric descriptors exhibit vast discrepancies in physical scale (e.g., Magnitude area scales to thousands while Silhouette scores hover around zero), direct concatenation would cause models to be dominated by large numerical axes. Each descriptor $s_i^X$ is normalized by the maximum absolute value observed across all candidate embedding spaces:
$$
\tilde{s}_i^X = \frac{s_i^X}{\max_{X'} |s_i(X')|}, \quad i = 1, \dots, K
$$
To quantify the topological dissimilarity between two embedding spaces $\mathcal{E}$ and $\mathcal{E}'$, the framework adopts the Manhattan distance ($L_1$ norm) rather than Cosine similarity or Euclidean distance:
$$
d(\tilde{\boldsymbol{s}}^{\mathcal{E}}, \tilde{\boldsymbol{s}}^{\mathcal{E}'}) = \sum_{i=1}^{K} \left| \tilde{s}_i^{\mathcal{E}} - \tilde{s}_i^{\mathcal{E}'} \right|
$$
This design guarantees linear decomposability: unlike Cosine distance, the Manhattan metric allows the total topological distance to be partitioned exactly into element-wise contributions, clearly revealing which geometric property drives representational divergence (e.g., confirming that Qwen differs primarily in Effective Rank, while Gemini diverges along clustering structures).

**3. Topology-Informed Downstream Prediction and Retrievability Bias Diagnosis: Label-Free Quality Assessment**
To convert theoretical geometry into practical tools, the authors establish two diagnostic pipelines. For downstream effectiveness prediction, Random Forest regressors take global UTS vectors as inputs to predict Recall@k, MAP@k, and NDCG@k under 3-fold group cross-validation by dataset, achieving robust performance forecasting without access to query distributions or test ground-truth. For retrieval fairness, the framework investigates retrievability bias—the systemic phenomenon where specific documents remain perpetually invisible in dense retrieval. By extracting local UTS vectors for the 100 most-retrieved and 100 least-retrieved documents per collection, a binary classifier predicts document retrievability, exposing that poorly retrievable documents reside in isolated, sparse regions characterized by compressed local intrinsic dimensionality.

### A Worked Example
Consider evaluating an unknown 7B dense retrieval checkpoint on the SciFact scientific benchmark:
1. **Subsampling & Descriptor Extraction**: From document embeddings generated on SciFact, the framework draws sample subsets calibrated by scaling convergence (100k points for Effective Rank, 50k points for TwoNN, 5k points for persistent homology) to compute the 15 raw metrics.
2. **Maximum Normalization**: Each raw metric is divided by the pre-recorded global maximum to produce the standardized vector $\tilde{\boldsymbol{s}} \in [0, 1]^{15}$.
3. **Effectiveness Forecasting**: The vector is fed into the cross-validated Random Forest regressor, predicting Recall@20 = 0.68 without requiring any labeled query-document pairs.
4. **Black-box Property Decoding**: Guided by high Effective Rank and characteristic anisotropic signatures, the classifier infers with 98% balanced accuracy that the backbone is a decoder-only architecture utilizing SiLU activations.
5. **Retrievability Auditing**: Local UTS vectors computed on $k=100$ nearest neighbors identify documents with severely depressed local similarity and distorted intrinsic dimensions, flagging them as non-retrievable dead zones requiring synthetic augmentation.

### Loss & Training
As a post-hoc analysis and representation audit framework, UTS operates entirely without backpropagation on the embedding encoders. Downstream property classification and ranking metric regressions employ Random Forest models from scikit-learn with a maximum tree depth restricted to 5 to avoid overfitting. Experiments utilize a rigorous 3-fold group cross-validation strategy grouped by dataset, ensuring that models are evaluated on completely unseen datasets while preprocessing and normalizations are fitted strictly on training folds to prevent data leakage. All embeddings are unit-normalized ($L_2$ norm), and descriptor calculations are distributed across an 8-node GPU cluster.

## Key Experimental Results

### Main Results
The authors evaluate 27 open-source and proprietary text embedding models across 11 diverse retrieval datasets from MTEB, totaling 891 distinct embedding spaces.

| Method | Recall@5 | Recall@20 | Recall@100 | MAP@5 | MAP@20 | MAP@100 | NDCG@5 | NDCG@20 | NDCG@100 |
|---|---|---|---|---|---|---|---|---|---|
| TwoNN Dim. | $0.07_{\pm.09}$ | $0.08_{\pm.11}$ | $0.04_{\pm.09}$ | $0.07_{\pm.11}$ | $0.06_{\pm.11}$ | $0.04_{\pm.09}$ | $0.06_{\pm.11}$ | $0.07_{\pm.10}$ | $0.05_{\pm.09}$ |
| Effective Rank | $0.44_{\pm.11}$ | $0.47_{\pm.08}$ | $0.42_{\pm.09}$ | $0.44_{\pm.09}$ | $0.43_{\pm.08}$ | $0.43_{\pm.07}$ | $0.45_{\pm.09}$ | $0.45_{\pm.08}$ | $0.45_{\pm.07}$ |
| Mean Similarity | $0.17_{\pm.13}$ | $0.18_{\pm.15}$ | $0.20_{\pm.11}$ | $0.17_{\pm.11}$ | $0.18_{\pm.12}$ | $0.19_{\pm.13}$ | $0.20_{\pm.13}$ | $0.19_{\pm.14}$ | $0.19_{\pm.14}$ |
| IsoScore | $0.23_{\pm.15}$ | $0.34_{\pm.06}$ | $0.30_{\pm.07}$ | $0.24_{\pm.10}$ | $0.24_{\pm.11}$ | $0.25_{\pm.10}$ | $0.24_{\pm.10}$ | $0.27_{\pm.09}$ | $0.26_{\pm.10}$ |
| UTS-PCA (top 5) | $0.49_{\pm.03}$ | $0.56_{\pm.05}$ | $0.55_{\pm.10}$ | $0.49_{\pm.01}$ | $0.49_{\pm.01}$ | $0.50_{\pm.02}$ | $0.48_{\pm.03}$ | $0.52_{\pm.01}$ | $0.52_{\pm.02}$ |
| **Full UTS (Ours)** | $\mathbf{0.64}_{\pm.16}$ | $\mathbf{0.70}_{\pm.11}$ | $\mathbf{0.67}_{\pm.12}$ | $\mathbf{0.63}_{\pm.17}$ | $\mathbf{0.66}_{\pm.14}$ | $\mathbf{0.68}_{\pm.15}$ | $\mathbf{0.66}_{\pm.14}$ | $\mathbf{0.69}_{\pm.13}$ | $\mathbf{0.68}_{\pm.14}$ |

When decoding intrinsic properties of unknown embedding spaces, UTS significantly outperforms baselines and raw embedding vectors:

| Feature Input | Model (27 cls) | Family (12 cls) | Architecture (Enc/Dec) | Activation (GELU/ReLU/SiLU) |
|---|---|---|---|---|
| Random Baseline | 0.04 | 0.08 | 0.50 | 0.33 |
| Most Frequent Class | 0.04 | 0.17 | 0.72 | 0.59 |
| Raw Embeddings | $0.26_{\pm.01}$ | $0.37_{\pm.02}$ | $0.78_{\pm.01}$ | $0.38_{\pm.01}$ |
| TwoNN Dim. | $0.02_{\pm.00}$ | $0.09_{\pm.01}$ | $0.02_{\pm.00}$ | $0.32_{\pm.01}$ |
| Effective Rank | $0.39_{\pm.02}$ | $0.47_{\pm.02}$ | $\mathbf{0.98}_{\pm.00}$ | $0.78_{\pm.02}$ |
| Mean Similarity | $0.23_{\pm.05}$ | $0.46_{\pm.04}$ | $0.63_{\pm.04}$ | $0.56_{\pm.02}$ |
| IsoScore | $0.11_{\pm.03}$ | $0.16_{\pm.01}$ | $0.79_{\pm.03}$ | $0.53_{\pm.02}$ |
| UTS-PCA | $0.44_{\pm.03}$ | $0.50_{\pm.05}$ | $0.97_{\pm.01}$ | $0.83_{\pm.07}$ |
| **Full UTS (Ours)** | $\mathbf{0.66}_{\pm.02}$ | $\mathbf{0.68}_{\pm.07}$ | $\mathbf{0.98}_{\pm.01}$ | $\mathbf{0.84}_{\pm.02}$ |

### Ablation Study
The impact of descriptor families was evaluated by removing each group systematically from the signature vector:

| Configuration | Model Acc. | Family Acc. | Architecture Acc. | Activation Acc. | Note |
|---|---|---|---|---|---|
| **Full UTS Signature** | $\mathbf{0.66}_{\pm.02}$ | $\mathbf{0.68}_{\pm.07}$ | $\mathbf{0.98}_{\pm.01}$ | $\mathbf{0.84}_{\pm.10}$ | Contains all 6 descriptor categories |
| w/o Persistent Homology | $0.64_{\pm.02}$ | $0.67_{\pm.07}$ | $0.98_{\pm.01}$ | $0.82_{\pm.07}$ | Loses topological hole lifespans, minor drop |
| w/o Intrinsic Dimension | $0.62_{\pm.02}$ | $0.67_{\pm.07}$ | $0.98_{\pm.01}$ | $0.84_{\pm.09}$ | Drops model discrimination by ~4% |
| w/o Density Descriptors | $0.41_{\pm.01}$ | $0.40_{\pm.07}$ | $0.98_{\pm.01}$ | $0.70_{\pm.20}$ | Severe collapse across model & family identification |
| w/o Isotropy Descriptors | $0.39_{\pm.01}$ | $0.47_{\pm.07}$ | $0.98_{\pm.01}$ | $0.78_{\pm.20}$ | Model classification drops from 0.66 to 0.39 |

### Key Findings
- **Multidimensionality is Indispensable**: Although Effective Rank is the strongest single predictor of retrieval metrics ($\rho = 0.47$), removing Density or Isotropy features from UTS causes catastrophic drops in model fingerprinting (plunging from 0.66 to 0.39–0.41), proving that space compactness and orientation variance provide irreplaceable structural signatures.
- **Refuting the Platonic Representation Hypothesis**: Hierarchical clustering over UTS Manhattan distances reveals that representations cluster strongly by **model family and architecture**, rather than parameter scale. Encoders (BERT/T5/GTE) cluster tightly together, while Decoders (Qwen/Mistral) form an isolated branch. Increasing model size within a family does not drive convergence toward models of other families, demonstrating that architectural inductive bias and training objectives outweigh scale.
- **Topological Roots of Retrievability Bias**: Local UTS predicts document retrievability with 0.76 accuracy (far surpassing word-length heuristics and raw embeddings). Non-retrievable documents consistently exhibit lower local point density and compressed local intrinsic dimensionality, proving that retrieval starvation originates from geometric isolation on the manifold.

## Highlights & Insights
- **Unified Multi-Scale Geometry**: Unifies persistent homology with differential geometry, creating a comprehensive topological profile that eliminates the blind spots of isolated geometric metrics.
- **Label-Free Retrieval Quality Forecaster**: Achieves Spearman $\rho = 0.70$ on unseen datasets without requiring a single annotated query-document pair, providing a practical pre-deployment monitoring tool.
- **Topological Reverse Engineering**: Demonstrates that high-level architectural traits—including encoder vs. decoder structures (98% accuracy) and specific activation functions (84% accuracy)—are indelibly imprinted onto the geometry of the embedding manifold.

## Limitations & Future Work
- **Sampling Complexity Bottleneck**: Constructing Vietoris-Rips complexes and computing high-dimensional covariance eigendecompositions over millions of documents requires subsampling, which introduces approximation variance.
- **English and Retrieval Scope**: Primary experiments focus on English retrieval tasks; extending UTS to cross-lingual embedding spaces and structured generative tasks remains an open direction.
- **Absence of Differentiable Training Priors**: UTS currently operates as an analytical post-hoc auditor; formulating these topological signatures into differentiable regularizers during contrastive pre-training represents an exciting avenue.

## Related Work & Insights
- **vs Centered Kernel Alignment (CKA)**: CKA requires paired sample alignment and measures linear/kernel correlations that fail to capture global topological holes and local manifold collapse; UTS compares non-paired spaces and offers interpretable element-wise distance attribution.
- **vs Local Intrinsic Dimension (TwoNN / LID)**: While LID was linked to nearest-neighbor search complexity in prior literature, it exhibits near-zero correlation with retrieval ranking quality ($\rho = 0.08$); UTS shows that intrinsic dimension must be combined with density and rank to unlock predictive power.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes Unified Topological Signatures, dismantling isolated metric analyses and challenging Platonic convergence claims.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 27 models, 11 datasets, and 891 embedding spaces with rigorous group cross-validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise mathematical formulations, thorough appendices addressing convergence and computational complexity.
- Value: ⭐⭐⭐⭐⭐ Highly actionable for label-free embedding quality monitoring, bias mitigation, and representation alignment research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Attribution-Guided Decoding](../../ICLR2026/information_retrieval/attribution-guided_decoding.md)
- [\[NeurIPS 2026\] UniRank: Unified List-wise Reranking via Confidence-Ordered Denoising](https://en.papernotes.org/NeurIPS2026/information_retrieval/unirank_unified_list-wise_reranking_via_confidence-ordered_denoising/)
- [\[ICLR 2026\] The Topology of Reasoning: Augmenting Generation with Retrieved Cell Complexes for Text-Graph QA](../../ICLR2026/information_retrieval/topology_of_reasoning_retrieved_cell_complex-augmented_generation_for_textual_gr.md)
- [\[ICLR 2026\] Youtu-GraphRAG: Vertically Unified Agents for Graph Retrieval-Augmented Complex Reasoning](../../ICLR2026/information_retrieval/youtu-graphrag_vertically_unified_agents_for_graph_retrieval-augmented_complex_r.md)
- [\[ICCV 2025\] MonSTeR: a Unified Model for Motion, Scene, Text Retrieval](../../ICCV2025/information_retrieval/monster_a_unified_model_for_motion_scene_text_retrieval.md)

</div>

<!-- RELATED:END -->
