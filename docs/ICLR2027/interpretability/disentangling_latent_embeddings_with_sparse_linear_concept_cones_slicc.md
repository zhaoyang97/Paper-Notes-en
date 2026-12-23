---
title: >-
  [Paper Note] Disentangling Latent Embeddings with Sparse Linear Concept Cones (SLiCC)
description: >-
  [ICLR 2027][Interpretability][Concept Disentanglement] Decomposes CLIP and DINOv2 embeddings into non-negative group-sparse concept cones via dictionary learning and autoencoders, boosting coarse and fine-grained concept-filtered retrieval and latent concept editing.
tags:
  - ICLR 2027
  - Interpretability
  - Concept Disentanglement
  - Sparse Dictionary Learning
  - Concept-Filtered Retrieval
date: 2026-12-19
content_hash: c0f09e92924223aa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/interpretability/disentangling_latent_embeddings_with_sparse_linear_concept_cones_slicc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/interpretability/disentangling_latent_embeddings_with_sparse_linear_concept_cones_slicc/) for clean math rendering, diagrams, and cross-venue search.

# Disentangling Latent Embeddings with Sparse Linear Concept Cones (SLiCC)

**Conference**: ICLR 2027  
**arXiv**: [2508.20322](https://arxiv.org/abs/2508.20322)  
**OpenReview**: [https://openreview.net/forum?id=EmKx9dIbAs](https://openreview.net/forum?id=EmKx9dIbAs)  
**Area**: Interpretability  
**Keywords**: Concept Disentanglement, Sparse Dictionary Learning, Concept Cones, Concept-Filtered Retrieval, Representation Interpretability  
**Web**: [https://en.papernotes.org/ICLR2027/interpretability/disentangling_latent_embeddings_with_sparse_linear_concept_cones_slicc/](https://en.papernotes.org/ICLR2027/interpretability/disentangling_latent_embeddings_with_sparse_linear_concept_cones_slicc/)  

## TL;DR
This paper introduces Sparse Linear Concept Cones (SLiCC), a non-negative group-sparse dictionary learning and autoencoder framework that decomposes pretrained CLIP and DINOv2 image embeddings into concept-specific convex cones, substantially improving both coarse and unseen fine-grained concept-filtered retrieval while enabling concept deletion, cross-image recombination, and conditional generation.

## Background & Motivation
Pretrained vision encoders such as CLIP and DINOv2 compress complex multi-object scenes into dense latent embeddings that power cross-modal retrieval and conditional generation. Because these embeddings encode an entire scene holistically, different semantic concepts are entangled in the same vector. When a user queries with an image containing a dog and wants other dog images, unfiltered cosine similarity often ranks visually similar scenes without any dog ahead of relevant matches. Supporting concept-filtered retrieval—focusing selectively on user-chosen concepts—requires more than detecting concept presence: the representation for a broad concept such as "animal" must preserve within-concept variation so that a dog query retrieves dogs rather than arbitrary animals.

Existing interpretability and disentanglement approaches fall short of isolating concepts while preserving fine-grained within-concept structure in the native embedding space. Discriminative methods such as Concept Bottleneck Models (CBMs) and Concept Activation Vectors (CAVs) predict concept presence or find separating hyperplane normals, but cannot decompose an embedding into additive components that remain directly comparable to unmodified gallery embeddings or usable by generative decoders. On the decomposition side, vocabulary-based sparse coding such as SpLiCE lacks group structure and operates only at the instance-token level, whereas reconstruction methods like $\beta$-VAE and standard sparse autoencoders (SAEs) lack explicit group sparsity and require post-hoc neuron probing; NMF-based concept factorizations further require non-negative activations and typically overlook multi-concept co-activation.

To resolve this gap, the authors adopt a linear synthesis view of pretrained embeddings: a multi-concept embedding can be modeled as a sparse sum of concept-specific vectors, each constrained to a multi-atom non-negative cone whose group activity is governed by multi-label supervision. **Core idea: Sparse Linear Concept Cones (SLiCC) learns non-negative, group-sparse concept dictionaries—via alternating K-SVD optimization or a lightweight cosine-reconstruction autoencoder—so that each concept occupies a multi-atom convex cone in the original embedding space, separating co-occurring concepts while preserving fine-grained sub-concept structure.**

## Method

### Overall Architecture
SLiCC takes unit-normalized image embeddings from a pretrained vision backbone (CLIP or DINOv2) and models each embedding as a sparse linear combination of concept components, where every concept component lies inside a non-negative convex cone spanned by its dedicated dictionary atoms. During training, the framework learns concept cones and group-sparse activations either from coarse multi-label annotations (via alternating dictionary learning S-SLiCC or neural autoencoder S-SLiCC-AE), from CLIP zero-shot pseudo-labels (self-supervised SS-SLiCC), or via top-$k$ group-norm selection without labels (unsupervised SLiCC-AE). At inference time, projecting a query embedding onto a target cone—or decoding a single masked latent group—yields a concept-specific vector in the same embedding space for concept-filtered retrieval, concept deletion, cross-image recombination, and conditional image generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Image Embeddings<br/>Unit-sphere CLIP / DINOv2 vectors"] --> B["Non-Negative Group-Sparse Concept Cones<br/>Multi-atom convex cone per concept"]
    B -->|Coarse multi-labels| C["K-SVD Alternating Optimization & Autoencoder<br/>Optimal sign flip or cosine reconstruction"]
    B -->|No labels / concept names only| D["Self-Supervised & Unsupervised Cone Learning<br/>CLIP zero-shot pseudo-labels / Top-k group norms"]
    C --> E["Partial Disentanglement Retrieval & Concept Editing<br/>Cone projection · Deletion · Recombination"]
    D --> E
    E --> F["Concept-Filtered Retrieval / Image-to-Prompt Generation"]
```

### Key Designs

**1. Non-Negative Group-Sparse Concept Cones: preserving within-concept diversity via multi-atom convex cones**

Representing a concept with a single direction vector collapses all sub-categories under that concept onto one ray, destroying fine-grained retrieval. SLiCC instead assigns each concept $j \in \{1, \dots, S\}$ a sub-dictionary $\mathbf{B}_j$ of $d_0$ boundary atoms and approximates an image embedding as $\mathbf{x} \approx \sum_{j=1}^S \mathbf{v}_j$, where each component $\mathbf{v}_j = \mathbf{B}_j \boldsymbol{\alpha}_j$ uses strictly non-negative coefficients $\boldsymbol{\alpha}_j \ge \mathbf{0}$ and therefore resides in the convex cone $\mathcal{V}_j$.

The non-negativity constraint directly aligns with cosine-similarity geometry in CLIP and DINOv2: antipodal directions signify semantic negation or unrelated content, so a concept is semantically present only with positive weight. Multi-label indicators enforce hard group sparsity by zeroing out all atoms of inactive concepts. Because atoms within the same concept group are always permitted to co-occur during training, they naturally self-organize to be nearly orthogonal (mean within-group cosine similarity $-0.056 \pm 0.062$) without redundant interior atoms, forming sub-clusters inside each cone that correspond to unseen fine-grained sub-labels.

**2. K-SVD Alternating Optimization & Autoencoder: balancing convergence guarantees with scalability**

For supervised dictionary learning (S-SLiCC), the authors adapt K-SVD to alternate between updating coefficients and updating atoms. Updating the active coefficients per sample is a convex non-negative least squares (NNLS) problem on the labeled support set, yielding a unique global minimum. Updating an atom with non-negative coefficients, however, is a rank-1 semi-NMF problem that is NP-hard in general. SLiCC resolves this with a simultaneous rank-1 truncated SVD of the residual matrix followed by a majority-norm sign flip: it picks $p^\star \in \{1, -1\}$ according to whether the positive or negative part of the singular coefficient vector $\tilde{\boldsymbol{\beta}}$ has larger $\ell_2$ norm, flips the atom accordingly, and thresholds negative entries to zero. The authors prove that this majority rule always minimizes the non-negative approximation error for the SVD direction, and adding a monotonic acceptance check guarantees convergence as a cyclic minimizer.

Because per-atom SVD updates scale poorly as the number of concepts $S$ or atoms per concept $d_0$ grows, the paper introduces a neural autoencoder formulation (SLiCC-AE). A single linear layer with bias followed by ReLU serves as the encoder $\mathcal{E}(\mathbf{x})$ predicting non-negative group coefficients, paired with a linear decoder $\mathcal{D}$ mapping back to the embedding space. Rather than minimizing Frobenius reconstruction error, SLiCC-AE directly optimizes directional alignment via cosine distance, since downstream similarity tasks ignore vector magnitude:

$$\mathcal{L}_{\text{AE}}(\mathbf{x}, \mathbf{y}) = 1 - \mathrm{sim}\big(\mathbf{x},\, \mathcal{D}(\mathcal{E}(\mathbf{x}) \odot \mathbf{y})\big)$$

where $\mathbf{y}$ is the broadcast binary concept mask. This formulation trains substantially faster and consistently outperforms alternating dictionary learning across most benchmarks.

**3. Self-Supervised & Unsupervised Cone Learning: removing the need for manual annotations**

When image-level multi-label annotations are unavailable, SLiCC offers two label-free extensions. First, for image-text aligned models such as CLIP, self-supervised SLiCC (SS-SLiCC) embeds known concept names via prompt templates (e.g., "This is a picture of {word}"), computes cosine similarity against uncentered image embeddings, and activates the top-$k$ concepts per image as pseudo-labels (setting $k$ to the dataset's average concept count per image) before running the exact same supervised dictionary or autoencoder training.

Second, for fully unsupervised discovery without concept names or text encoders, unsupervised SLiCC-AE imposes an explicit group structure of $\widetilde{S}$ groups of size $d_0$ on the encoder output and retains only the top-$k$ groups with the largest $\ell_2$ norms during reconstruction. Unlike standard $k$-sparse autoencoders whose sparsity acts on individual neurons, this group-norm bottleneck induces coherent concept cones directly; for evaluation, decoded groups can be matched to concept names via greedy exclusive assignment against CLIP text embeddings.

**4. Partial Disentanglement Retrieval & Concept Editing: filtering, deletion, and recombination**

At test time, requiring full multi-label annotations for a query image would make retrieval impractical. For S-SLiCC, the paper uses partial disentanglement: projecting the query embedding $\mathbf{x}$ onto only the target cone $\mathcal{V}_j$ via NNLS over $\mathbf{B}_j$, yielding the closest vector $\tilde{\mathbf{v}}_j$ in that cone. For SLiCC-AE, the target component is obtained directly by masking out all other groups before decoding, $\mathbf{v}_j = \mathcal{D}(\mathcal{E}(\mathbf{x}) \odot \mathbf{m})$. Concept-filtered retrieval then ranks unmodified gallery embeddings $\mathbf{x}_i$ by $\mathrm{sim}(\mathbf{v}_j^\star, \mathbf{x}_i)$, requiring zero re-indexing of the image pool.

Beyond single-concept filtering, components support algebraic manipulation directly in latent space. Concept deletion subtracts a component ($\mathbf{x} - \mathbf{v}_j$), while cross-image concept recombination linearly combines normalized components from multiple queries ($\mathbf{z}^\top \mathbf{v}$). Because equal weights may not yield visually balanced matches in high-dimensional embedding space, two-concept recombination sweeps weights $z \in [0, 1]$, fits each top retrieved candidate's optimal weight $z^\star$, and re-ranks candidates by ascending $|z^\star - 0.5|$ to favor balanced mixtures. Adding the precomputed mean back and renormalizing aligns edited vectors with uncentered CLIP ViT-L/14 space (or via Procrustes alignment from other backbones) for Image-to-Prompt generation with Stable Diffusion; the appendix also formulates a cone-projection likelihood for Diffusion Posterior Sampling (DPS) to visualize individual cones directly.

### Loss & Training
- **Preprocessing**: CLIP image embeddings are mean-centered using a precomputed mean vector (following SpLiCE) to narrow the image-text modality gap, then $\ell_2$-normalized onto the unit sphere; zero-shot pseudo-labeling in SS-SLiCC uses uncentered CLIP embeddings to match standard CLIP classification. DINOv2 embeddings are unit-normalized directly.
- **Optimization & Hyperparameters**: S-SLiCC runs 10 iterations (mini-batch size 2,000 on Double MNIST, MS COCO, and synthetic CIFAR-100); SLiCC-AE trains for 150 iterations with batch size 64, with results reported as mean $\pm$ std over 5 runs.
- **Dictionary Sizing**: For supervised SLiCC, $d_0 \in [5, 20]$ is selected on the validation set by sub-label retrieval mAP@20 and reused for SS-SLiCC. Unsupervised SLiCC-AE grid-searches $k \in \{2,3,4,5\}$, $d_0 \in \{8,16,32\}$, and $\widetilde{S} \times d_0 \in \{512, 1024, 2048\}$.

## Key Experimental Results

### Main Results
Experiments evaluate four backbones (CLIP-RN50, CLIP-ViT-B/32, CLIP-ViT-L/14, DINOv2 ViT-B/14) across five multi-label datasets (Double MNIST, MIRFlickr25K, MS COCO, PASCAL VOC 2012, and synthetic multi-label CIFAR-100) using mAP@20 for both coarse general-label retrieval (Gen.) and unseen fine-grained sub-label retrieval (Sub.). The table below highlights the strongest multimodal (CLIP-ViT-L/14) and pure-vision self-supervised (DINOv2) backbones (full results in Table 1):

| Backbone & Method | Double MNIST (Gen.) | MIRFlickr25K (Gen. / Sub.) | MS COCO (Gen. / Sub.) | PASCAL VOC 2012 (Gen. / Sub.) | CIFAR-100 (Gen. / Sub.) |
|-------------------|---------------------|----------------------------|-----------------------|-------------------------------|-------------------------|
| **CLIP-ViT-L/14** UF (Unfiltered) | 0.883 | 0.714 / 0.680 | 0.794 / 0.694 | 0.851 / 0.784 | 0.601 / 0.450 |
| CLIP-ViT-L/14 SpLiCE | 0.417 | 0.665 / 0.591 | 0.747 / 0.659 | 0.794 / 0.783 | 0.498 / 0.358 |
| CLIP-ViT-L/14 F-SpLiCE | 0.432 | 0.692 / 0.639 | 0.681 / 0.564 | 0.841 / 0.803 | 0.538 / 0.347 |
| CLIP-ViT-L/14 S-SVD | 0.979 | 0.920 / 0.663 | 0.849 / 0.294 | 0.953 / 0.328 | 0.797 / 0.275 |
| CLIP-ViT-L/14 SS-SLiCC-AE (Self-Sup.) | 0.882±0.056 | 0.892±0.006 / 0.734±0.000 | 0.891±0.003 / 0.689±0.003 | 0.927±0.001 / 0.810±0.002 | 0.748±0.015 / 0.460±0.006 |
| CLIP-ViT-L/14 S-SLiCC | 0.995 | 0.923 / 0.829 | 0.950 / 0.785 | 0.967 / 0.863 | 0.909 / 0.658 |
| CLIP-ViT-L/14 **S-SLiCC-AE** | **0.996±0.001** | **0.958±0.003** / **0.845±0.007** | **0.975±0.001** / **0.810±0.002** | **0.987±0.001** / **0.885±0.001** | 0.950±0.002 / **0.758±0.003** |
| **DINOv2** UF (Unfiltered) | 0.662 | 0.726 / 0.678 | 0.793 / 0.698 | 0.840 / 0.804 | 0.580 / 0.449 |
| DINOv2 S-SVD | 0.837 | **0.967** / 0.695 | 0.909 / 0.728 | 0.979 / 0.288 | 0.674 / 0.245 |
| DINOv2 S-SLiCC | 0.929 | 0.943 / **0.818** | 0.984 / 0.785 | 0.972 / 0.858 | 0.918 / 0.675 |
| DINOv2 **S-SLiCC-AE** | **0.940±0.004** | 0.966±0.003 / 0.808±0.004 | **0.990±0.000** / **0.787±0.003** | **0.982±0.000** / **0.866±0.005** | 0.948±0.001 / 0.760±0.002 |

CLIP-RN50 and CLIP-ViT-B/32 follow the same pattern: on MS COCO sub-label retrieval, S-SLiCC-AE raises mAP@20 from 0.663 to 0.746 on RN50 and from 0.671 to 0.765 on ViT-B/32. On synthetic CIFAR-100 sub-label retrieval, gains reach +0.308 on CLIP-ViT-L/14 (0.450 to 0.758) and +0.311 on DINOv2 (0.449 to 0.760).

### Ablation Study
The ablation below on CLIP-ViT-L/14 isolates non-negativity (`-N` removes ReLU), mean centering (`-UC` omits centering), and full vs. partial disentanglement (`-FD` jointly disentangles all active concepts instead of single-cone projection), measured by mAP@20:

| Config | Double MNIST (Gen.) | MIRFlickr25K (Gen. / Sub.) | MS COCO (Gen. / Sub.) | PASCAL VOC 2012 (Gen. / Sub.) | CIFAR-100 (Gen. / Sub.) | Note |
|--------|---------------------|----------------------------|-----------------------|-------------------------------|-------------------------|------|
| S-SLiCC-AE (full model) | **0.996±0.001** | **0.958±0.003** / **0.845±0.007** | **0.975±0.001** / **0.810±0.002** | **0.987±0.001** / **0.885±0.001** | 0.950±0.002 / **0.758±0.003** | Non-negative + centered + cosine loss |
| S-SLiCC-AE-UC (no centering) | 0.974±0.042 | 0.954±0.005 / 0.844±0.006 | 0.972±0.001 / 0.797±0.004 | 0.984±0.001 / 0.866±0.006 | **0.954±0.002** / 0.750±0.003 | Slight drop in most settings; minor gain on RN50 |
| S-SLiCC-AE-N (no non-negativity) | 0.907±0.035 | 0.854±0.019 / 0.726±0.035 | 0.936±0.006 / 0.664±0.016 | 0.970±0.010 / 0.692±0.037 | 0.893±0.008 / 0.620±0.008 | Steep sub-label drops (-0.119 to -0.193) |
| S-SLiCC (partial disentanglement) | 0.995 | 0.923 / 0.829 | 0.950 / 0.785 | 0.967 / 0.863 | 0.909 / 0.658 | Single-cone projection only |
| S-SLiCC-FD (full disentanglement) | 0.979 | 0.906 / 0.806 | 0.938 / 0.739 | 0.977 / 0.880 | 0.911 / 0.721 | Trails partial on complex scenes; helps on synthetic/few-class sets |

### Key Findings
- **Non-negativity is essential for fine-grained semantics**: Removing the ReLU constraint (`S-SLiCC-AE-N`) causes sub-label mAP@20 on CLIP-ViT-L/14 to drop by 0.193 on PASCAL VOC and 0.146 on MS COCO (with similar drops on DINOv2), confirming that signed linear combinations erode directional coherence inside concept cones.
- **Modeling concept co-activation drives fine-grained generalization**: Per-class SVD initialization (`S-SVD`) achieves strong coarse-label mAP@20 (e.g., 0.953 on VOC) but collapses on sub-label retrieval (0.328 vs. 0.784 for unfiltered CLIP-ViT-L/14), showing that without joint disentanglement of co-occurring concepts, each subspace absorbs background co-occurrence noise.
- **Partial vs. full disentanglement trades off shared context against strict isolation**: On complex natural datasets (MS COCO, MIRFlickr25K, Double MNIST), partial disentanglement outperforms full disentanglement because retaining some shared cross-concept cues preserves query similarity without needing full query labels; on disjoint synthetic quadrants (CIFAR-100) and PASCAL VOC, full disentanglement achieves higher sub-label mAP@20 (up to 0.761 on DINOv2 CIFAR-100).
- **Cross-image concept recombination doubles unfiltered baseline accuracy**: Across 12 high-co-occurrence MS COCO concept pairs (Table 3), optimal weighted SLiCC recombination reaches 0.346 mean mAP@20 on CLIP-ViT-L/14 versus 0.184 for averaging unfiltered embeddings, and edges out equal-weight concept averaging (0.342) on more pairs.
- **Learned cones align cleanly with vocabulary captions**: Interpreting cones via minimum non-negative reconstruction error over 10,000 LAION-400m words (Table 2) shows coherent semantics for S-SLiCC-AE across all 12 MS COCO concepts (e.g., `animal` maps to dogs/horses/pups/cows and `electronic` to cellphone/phone/smartphone), while SS-SLiCC-AE exhibits only minor drift on a few concepts (such as `electronic` picking up clock/trains).

## Highlights & Insights
- **Convex cones over single concept vectors**: Representing each concept with a multi-atom non-negative cone rather than a single hyperplane normal lets intra-group atoms self-orthogonalize and preserve fine-grained sub-class structure even when trained exclusively on coarse labels.
- **Clean bridge from K-SVD theory to a scalable autoencoder**: Establishing the optimality of majority-norm sign flipping and cyclic convergence in dictionary learning motivates a minimal linear+ReLU autoencoder with cosine loss that is both faster and more accurate.
- **Zero-reindexing compatibility with existing embedding pipelines**: Because disentangled components live in the same unit-sphere space as the original backbone embeddings, SLiCC plugs directly into unmodified retrieval indices, Image-to-Prompt diffusion generation, and DPS sampling—a pattern readily transferable to text, audio, or multi-event video embeddings.

## Limitations & Future Work
- **Performance gap in label-free variants**: Self-supervised SS-SLiCC depends on CLIP zero-shot classification accuracy and struggles on domains where zero-shot CLIP is weak (e.g., 0.432 on Double MNIST with ViT-B/32 and modest gains on CIFAR-100); unsupervised SLiCC-AE lacks quantitative mAP@20 tables and still requires post-hoc greedy matching to text embeddings to name concepts.
- **Uniform cone dimensionality across heterogeneous concepts**: Fixing the same atom count $d_0$ for every concept ignores large differences in semantic breadth across categories (e.g., `person` vs. `appliance`), risking collapse when $d_0$ is too small or redundancy when too large; adaptive per-concept sizing is a natural next step.
- **Qualitative-only generation evaluation and missing coefficient priors**: Conditional generation, concept deletion, and recombination are evaluated mostly qualitatively without FID or CLIP-Score benchmarks; as the authors note in Appendix B.3, cone-projection DPS encourages samples to enter the cone without modeling whether atom coefficients are prototypical, which could be improved via explicit coefficient priors such as exponential naive Bayes models.

## Related Work & Insights
- **vs SpLiCE (Bhalla et al., 2024)**: SpLiCE decomposes embeddings over a fixed vocabulary of word embeddings without group structure; even its concept-filtered adaptation (`F-SpLiCE`) underperforms unfiltered retrieval on most datasets, whereas SLiCC learns grouped visual concept cones directly from image embeddings and preserves fine-grained sub-concept structure.
- **vs CBMs, CAVs & Concept Whitening**: These discriminative or activation-whitening methods output concept probabilities or single separating directions and cannot reconstruct manipulable components in the original embedding space; SLiCC provides a generative linear synthesis model that natively supports retrieval and conditional generation.
- **vs CRAFT / NMF-CAV & standard SAEs**: NMF-based concept decompositions require non-negative input activations and do not explicitly model multi-concept co-activation, while standard $k$-SAEs lack group sparsity and rely on post-hoc feature probing; SLiCC handles arbitrary real-valued embeddings and enforces explicit group-level sparsity via masks or top-$k$ group norms.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces a clean geometric formulation of non-negative group-sparse concept cones for pretrained vision embeddings, backed by both K-SVD convergence analysis and a practical autoencoder.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong quantitative coverage across 4 backbones, 5 datasets, coarse/fine retrieval, and key ablations, though unsupervised retrieval and generative editing lack quantitative metrics.
- Writing Quality: ⭐⭐⭐⭐☆ Rigorous derivations (sign-flip optimality, convergence, BCD comparison, and DPS likelihood) paired with clear visualizations make the paper easy to follow.
- Value: ⭐⭐⭐⭐☆ Unlocks fine-grained concept filtering and latent editing on frozen CLIP/DINOv2 embeddings without re-indexing galleries or retraining backbones.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Latent Concept Disentanglement in Transformer-based Language Models](../../ICLR2026/interpretability/latent_concept_disentanglement_in_transformer-based_language_models.md)
- [\[ICLR 2027\] Principled Nonlinear Concept Erasure and Steering](principled_nonlinear_concept_erasure_and_steering.md)
- [\[ICLR 2027\] D-Scope: Decomposing and Steering Diffusion Transformers with Sparse Autoencoders](d-scope_decomposing_and_steering_diffusion_transformers_with_sparse_autoencoders.md)
- [\[ICLR 2026\] Sparling: End-to-End Spatial Concept Learning via Extremely Sparse Activations](../../ICLR2026/interpretability/sparling_end-to-end_spatial_concept_learning_via_extremely_sparse_activations.md)
- [\[ICLR 2026\] Bridging Explainability and Embeddings: BEE Aware of Spuriousness](../../ICLR2026/interpretability/bridging_explainability_and_embeddings_bee_aware_of_spuriousness.md)

</div>

<!-- RELATED:END -->
