---
title: >-
  [Paper Note] Hierarchical Semantic Tree Anchoring for CLIP-based Class-Incremental Learning
description: >-
  [NeurIPS 2026][Multimodal VLM][Class-Incremental Learning] Hasten anchors multimodal features in hyperbolic Lorentz space using an incrementally expanded semantic tree and projects shared mapper updates onto an approximate null space to mitigate feature drift and catastrophic forgetting.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Class-Incremental Learning
  - Vision-Language Models
  - Hyperbolic Geometry
date: 2026-10-26
content_hash: 0f6d5d947dc61996
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/hierarchical_semantic_tree_anchoring_for_clip-based_class-incremental_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/hierarchical_semantic_tree_anchoring_for_clip-based_class-incremental_learning/) for clean math rendering, diagrams, and cross-venue search.

# Hierarchical Semantic Tree Anchoring for CLIP-based Class-Incremental Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2511.15633](https://arxiv.org/abs/2511.15633)  
**Code**: [https://github.com/LAMDA-CL/NeurIPS2026-HASTEN](https://github.com/LAMDA-CL/NeurIPS2026-HASTEN)  
**Area**: Multimodal VLM  
**Keywords**: Class-Incremental Learning, Vision-Language Models, Hyperbolic Space, Semantic Tree, Null Space Projection  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/hierarchical_semantic_tree_anchoring_for_clip-based_class-incremental_learning/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/hierarchical_semantic_tree_anchoring_for_clip-based_class-incremental_learning/)  

## TL;DR
Addressing catastrophic forgetting and fine-grained feature drift caused by flat class assumptions in CLIP-based class-incremental learning, Hasten anchors multimodal features in hyperbolic Lorentz space via an incrementally grown semantic tree with partial-order cone constraints and contrastive learning, while stabilizing the shared mapper using covariance null space gradient projection.

## Background & Motivation
In Continual Learning and Class-Incremental Learning (CIL), models must sequentially incorporate streaming data of novel classes without catastrophically forgetting previously mastered categories. With the emergence of foundation vision-language models such as CLIP, freezing pre-trained backbones and inserting parameter-efficient adapters or prompt tuning modules has become the dominant paradigm. By tapping into the broad zero-shot transferable representations of multi-modal pre-training, these approaches mitigate forgetting substantially under the challenging exemplar-free setting where historical samples cannot be replayed. Nevertheless, natural visual and linguistic categories possess an innate hierarchical tree structure: broad generic concepts at the top (e.g., "animal") branch into intermediate categories ("cat", "dog"), which further divide into fine-grained sub-breeds ("Labrador", "Golden Retriever"), with leaf concepts grounded in real-world image instances.

Existing CLIP-based CIL approaches treat classes as isolated, flat labels, largely overlooking this intrinsic hierarchical organization. This structural omission causes severe category boundary blurring and progressive feature drift across sequential learning tasks. Crucially, CLIP relies on a standard Euclidean embedding geometry where volume expands merely polynomially with radius and distance metrics are uniformly flat. When a generic category embedding is pulled toward numerous related fine-grained sub-classes in Euclidean space, the local neighborhood is heavily compressed, inadvertently dragging in unrelated categories and collapsing semantic boundaries. As incremental tasks arrive, early fine-grained representations lack structural geometric anchors and drift into unaligned regions, culminating in severe catastrophic forgetting.

The core motivation of this work stems from the geometric advantage of hyperbolic manifolds: negative curvature provides exponential volume expansion that seamlessly embeds tree-structured partial orders with minimal distortion. By introducing an external hierarchical semantic prior as structured supervision and mathematically isolating shared mapper updates from past tasks, models can achieve robust cross-modal stability. **Core idea: dynamically construct a causally expanding semantic hierarchy tree using an LLM, embed multimodal representations into hyperbolic Lorentz space with partial-order entailment cones and contrastive anchoring, and restrict updates of the shared hyperbolic mapper to the approximate null space of past-task features to synergistically suppress feature drift and catastrophic forgetting.**

## Method

### Overall Architecture
The overall pipeline of Hasten consists of five sequential components: causal incremental tree expansion, multimodal hierarchical perception and feature accumulation, global hyperbolic mapping with fidelity regularization, hyperbolic partial-order cone anchoring and contrastive alignment, and shared mapper null-space gradient projection. At each incremental stage, only currently revealed class names are provided to an LLM (GPT-5) to expand the existing taxonomy tree without altering prior edges or virtual parents; next, frozen CLIP vision and text representations are transformed through task-specific linear perception modules and accumulated across stages in Euclidean space; the accumulated representations are then mapped onto the Lorentz hyperbolic manifold via a global task-shared mapping layer; inside the hyperbolic space, text–text and text–image entailment cone objectives along with hyperbolic contrastive losses enforce radial hierarchy and multi-modal clustering; finally, back-propagated gradients of the shared mapping layer are projected onto the approximate null space derived from past feature covariance, preventing updates from disturbing previously learned transformations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Images and incremental class labels"] --> B["Incremental Semantic Tree Construction<br/>GPT-5 dynamic is-a tree growth with frozen old edges"]
    B --> C["Hierarchy-Aware Perception & Feature Aggregation<br/>Frozen historical modules with Euclidean accumulation"]
    C --> D["Global Hyperbolic Mapping Layer & Regularization<br/>TP linear projection to Lorentz model with fidelity loss"]
    D --> E["Hyperbolic Partial-Order Cone Anchoring & Contrast<br/>Text entailment cones + visual anchoring + hyperbolic contrast"]
    E --> F["Shared Hyperbolic Mapper Null Space Projection<br/>SVD-derived orthogonal complement gradient projection"]
    F --> G["Dual-Space Probabilistic Fusion Prediction<br/>Euclidean class prototype + Hyperbolic geodesic distance"]
```

### Key Designs

**1. Incremental Semantic Tree Construction: Causal and leak-free hierarchical expansion**

To provide structured supervision without violating the strict CIL protocol, Hasten constructs the dataset-conditioned semantic hierarchy tree $\mathcal{K}=(\mathcal{C},\mathcal{E},r)$ strictly forward in time. At the initial task ($t=0$), base class names are fed into GPT-5 to form an is-a hierarchy rooted at a single virtual node `"entity"`, introducing intermediate abstract virtual concepts (e.g., `"animal"`, `"cat"`) when necessary to connect leaf categories. In subsequent incremental tasks ($t>0$), the existing taxonomy and only the newly arriving class names are supplied to the LLM with the strict constraint that existing edges and nodes cannot be deleted or rewired. New nodes are appended as leaves or through novel virtual parents linking to existing branches. The hyperbolic text embeddings of all virtual nodes are cached and permanently frozen at the end of each stage, providing stable coordinate anchors across task transitions.

**2. Lorentz Hyperbolic Projection and Perception Aggregation: Matching exponential tree capacity via negative curvature**

Euclidean metrics suffer from uniform density and polynomial volume growth, making them inherently ill-fitted to embed branching trees without distortion and distance collapse. Hasten utilizes the $d$-dimensional Lorentz manifold $\mathcal{B}^d \subset \mathbb{R}^{d+1}$ with curvature $c=1$. A hyperbolic point $\mathbf{p}=[\mathbf{p}_s, p_t]$ satisfies $\langle\mathbf{p},\mathbf{p}\rangle_{\mathcal{B}} = \|\mathbf{p}_s\|^2 - p_t^2 = -1/c$ and $p_t = \sqrt{1/c+\|\mathbf{p}_s\|^2}$, with geodesic distance defined as $d_{\mathcal{B}}(\mathbf{p},\mathbf{q})=\frac{1}{\sqrt{c}}\cosh^{-1}\!\bigl(-c(\langle\mathbf{p}_s,\mathbf{q}_s\rangle-p_t q_t)\bigr)$. Because hyperbolic surface area scales exponentially with geodesic radius $\rho$ as $\Theta(e^{(d-1)\sqrt{c}\rho})$, abstract concepts naturally position themselves near the origin $\mathbf{o}=[\mathbf{0}, 1/\sqrt{c}]$, while fine-grained leaves spread out across the expansive outer rim without crowding.

To ingest task-specific distributions while preserving frozen CLIP representations, task-private linear layers $H_v^b$ and $H_t^b$ are attached after the frozen vision encoder $g_v$ and text encoder $g_t$. Historical perception modules are frozen, and outputs are accumulated in Euclidean space: $\tilde{\mathbf{z}}_v = \sum_{i=1}^b H_v^i(\mathbf{e}_v)$ and $\tilde{\mathbf{z}}_t = \sum_{i=1}^b H_t^i(\mathbf{e}_t)$. A globally shared linear mapping layer $\mathrm{TP}(\cdot): \mathbb{R}^d \to \mathbb{R}^d$ then maps aggregated features to the spatial component of the Lorentz model: $\mathbf{z}_s = \mathrm{TP}(\tilde{\mathbf{z}})$. To prevent unconstrained distortions, $\mathrm{TP}$ is regularized toward the origin exponential map $\mathrm{expm}_{\mathbf{o}}(\mathbf{v})=\frac{\sinh(\|\mathbf{v}\|)}{\|\mathbf{v}\|}\mathbf{v}$:

$$\mathcal{L}_{\mathrm{tp}}=\big\|\mathrm{TP}(\tilde{\mathbf{z}})-\mathrm{expm}_{\mathbf{o}}(\tilde{\mathbf{z}})\big\|_{2}^{2}$$

**3. Partial-Order Entailment Cone Anchoring and Hyperbolic Contrast: Geometric stabilization against drift**

To enforce parent–child partial orders in hyperbolic space, Hasten assigns each node an origin-anchored directed entailment cone. The half-aperture angle of a node $\mathbf{p}$ is defined as $\mathrm{aper}(\mathbf{p})=\sin^{-1}(2\kappa / (\sqrt{c}\|\mathbf{p}\|))$, so that deeper, fine-grained categories have narrow, restrictive cones, whereas higher-level ancestors subtend broad volumes. For any child node $\mathbf{q}$ and parent $\mathbf{p}$, the exterior angle measuring violation beyond the cone boundary is given by:

$$\mathrm{ext}(\mathbf{p},\mathbf{q})=\cos^{-1}\!\left(\frac{q_{t}+p_{t}\,(c\langle\mathbf{p},\mathbf{q}\rangle_{\mathcal{B}})}{\|\mathbf{p}_{s}\|\sqrt{(c\langle\mathbf{p},\mathbf{q}\rangle_{\mathcal{B}})^{2}-1}}\right)$$

Whenever a child falls outside its parent's cone, an entailment loss penalizes the deviation via $\mathcal{L}_{\mathrm{entail}}(\mathbf{p},\mathbf{q})=\operatorname{SoftPlus}(\mathrm{ext}(\mathbf{p},\mathbf{q})-\mathrm{aper}(\mathbf{p}))$. This geometric constraint operates across two interfaces:
- **Text–Text hierarchy**: For each directed edge $(p,c)\in\mathcal{E}$, child text must lie inside the parent text cone while maintaining a minimum geodesic separation $\delta$ to avert point collapse: $\mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{txt}}=\mathcal{L}_{\mathrm{entail}}(\mathbf{z}_t^p,\mathbf{z}_t^c)+\operatorname{SoftPlus}(\delta-d_{\mathcal{B}}(\mathbf{z}_t^p,\mathbf{z}_t^c))$.
- **Text–Image anchoring**: Visual leaf representations $\mathbf{z}_v$ are pulled into their respective text category cone: $\mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{img}}=\mathcal{L}_{\mathrm{entail}}(\mathbf{z}_t^c,\mathbf{z}_v)$.

In parallel, a symmetric hyperbolic contrastive loss $\mathcal{L}_{\mathrm{contrast}}$ using negative geodesic distance reinforces tight multimodal clustering. Supported by frozen cached virtual text anchors and Gaussian feature surrogates $\mathcal{N}(\mu_k, \Sigma_k)$ for old classes, representations are firmly pinned within their semantic tree branches, eliminating cross-class drift over time.

**4. Shared Mapper Approximate Null Space Gradient Projection: Zero-interference parameter updates**

Because the mapping layer $\mathrm{TP}$ is shared across all tasks and modalities, unconstrained gradient descent during new tasks would alter its projection weights and distort historical mappings in hyperbolic space. To resolve this, Hasten tracks the accumulated uncentered second-moment covariance matrix $C^{(b-1)}$ of past pre-TP Euclidean features and performs SVD: $C^{(b-1)}=U \Sigma V^\top$. By selecting the singular vectors beyond a cumulative energy cutoff, it constructs an orthogonal complement matrix $V_\perp = [\mathbf{v}_{r+1}, \dots, \mathbf{v}_d]$ spanning directions of near-zero variance for past data.

During back-propagation at task $b$, the raw parameter gradient $\Delta W$ of $\mathrm{TP}$ is projected onto this approximate null space:

$$\Delta W_{\mathrm{proj}} = V_\perp V_\perp^\top \Delta W$$

Because historical feature activations satisfy $X^o V_\perp \approx 0$, the projected weight update induces negligible perturbation on past representations: $X^o \Delta W_{\mathrm{proj}} = (X^o V_\perp)(V_\perp^\top \Delta W) \approx 0$. This provides an optimal stability–plasticity trade-off, insulating past mappings from degradation while granting full plasticity along orthogonal dimensions to encode novel categories.

### Loss & Training
The overall optimization objective in each incremental stage combines the geometric and contrastive terms:

$$\mathcal{L} = \mathcal{L}_{\mathrm{hier}} + \mathcal{L}_{\mathrm{contrast}} + \beta \mathcal{L}_{\mathrm{tp}} = (\lambda_1 \mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{txt}} + \lambda_2 \mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{img}}) + \mathcal{L}_{\mathrm{contrast}} + \beta \mathcal{L}_{\mathrm{tp}}$$

Default hyperparameter values are $\lambda_1 = 0.5$, $\lambda_2 = 0.1$, $\beta = 0.1$, margin $\delta = 0.2$, and aperture factor $\kappa = 0.1$. The model is trained using AdamW with batch size 64 for 10 epochs per task, using a starting learning rate of 0.001 decayed via cosine annealing.

During inference, Hasten ensembles predictions across both metric spaces:
1. **Original Euclidean space probability** $P_{\mathrm{orig},k}(\mathbf{x})$: computed via cosine similarity between frozen visual feature $\mathbf{e}_v$ and empirical class centers $\mu_k$;
2. **Hyperbolic space probability** $P_{\mathrm{hyp},k}(\mathbf{x})$: computed from the negative geodesic distance $-d_{\mathcal{B}}(\mathbf{z}_v, \mathbf{z}_t^c)$ between adapted image embedding $\mathbf{z}_v$ and hyperbolic text prototype $\mathbf{z}_t^c$.

The final prediction is obtained by maximizing the ensembled probability: $\hat{y} = \arg\max_k (P_{\mathrm{orig},k}(\mathbf{x}) + P_{\mathrm{hyp},k}(\mathbf{x}))$.

## Key Experimental Results

### Main Results
Hasten was evaluated across nine diverse image recognition benchmarks using a pre-trained CLIP ViT-B/16 (LAION-400M) under consistent class order seeds (seed 1993). Evaluation metrics include the average incremental accuracy across all stages $\bar{\mathcal{A}}$ and the final-stage accuracy $\mathcal{A}_B$. The table below presents quantitative comparisons against leading methods:

| Dataset | Split | Metric | Hasten (Ours) | PROOF (Prev. SOTA) | SimpleCIL | Gain (vs PROOF) |
|---|---|---|---|---|---|---|
| **CIFAR100** | B0 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **88.64%** / **82.51%** | 86.77% / 79.11% | 84.15% / 76.63% | **+1.87%** / **+3.40%** |
| **CIFAR100** | B50 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **85.45%** / **82.38%** | 83.32% / 79.73% | 80.20% / 76.63% | **+2.13%** / **+2.65%** |
| **StanfordCars** | B0 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **93.06%** / **88.93%** | 90.74% / 86.51% | 92.04% / 86.85% | **+2.32%** / **+2.42%** |
| **StanfordCars** | B50 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **90.23%** / **88.46%** | 88.00% / 85.58% | 88.96% / 86.85% | **+2.23%** / **+2.88%** |
| **FGVCAircraft** | B0 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **67.23%** / **56.32%** | 63.81% / 56.14% | 59.24% / 48.09% | **+3.42%** / **+0.18%** |
| **CUB200** | B0 Inc20 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **86.22%** / **80.96%** | 82.31% / 76.64% | 83.81% / 77.52% | **+3.91%** / **+4.32%** |
| **ImageNet-R** | B0 Inc20 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **85.73%** / **80.70%** | 83.84% / 78.40% | 81.06% / 74.48% | **+1.89%** / **+2.30%** |
| **UCF101** | B0 Inc10 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **96.49%** / **92.69%** | 94.58% / 91.10% | 90.44% / 85.68% | **+1.91%** / **+1.59%** |
| **SUN397** | B0 Inc30 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **86.30%** / **80.40%** | 83.89% / 77.25% | 82.13% / 75.58% | **+2.41%** / **+3.15%** |
| **ObjectNet** | B0 Inc20 | $\bar{\mathcal{A}}$ / $\mathcal{A}_B$ | **58.63%** / **46.18%** | 56.07% / 43.69% | 52.06% / 40.13% | **+2.56%** / **+2.49%** |

### Ablation Study
Ablation experiments across Cars, CIFAR100, and UCF101 systematically isolate the impact of each core component, as detailed in Table 2 of the paper:

| Config | Cars ($\bar{\mathcal{A}}$ / $\mathcal{A}_B$) | CIFAR100 ($\bar{\mathcal{A}}$ / $\mathcal{A}_B$) | UCF101 ($\bar{\mathcal{A}}$ / $\mathcal{A}_B$) | Note |
|---|---|---|---|---|
| **Hasten (Full Model)** | **93.06%** / **88.93%** | **88.64%** / **82.51%** | **96.49%** / **92.69%** | Full model achieves peak performance across all metrics |
| w/o $\mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{txt}}$ | 91.99% / 87.56% | 86.75% / 80.48% | 94.21% / 91.80% | Removing text hierarchy causes 2.03% final accuracy drop on CIFAR100 |
| w/o $\mathcal{L}_{\mathrm{hier}}^{\mathrm{txt}\to\mathrm{img}}$ | 92.38% / 88.25% | 87.37% / 81.33% | 95.84% / 92.54% | Removing visual-textual cone anchoring degrades multimodal alignment |
| w/o separation term | 92.93% / 88.73% | 88.68% / 82.62% | 96.16% / 92.57% | Removing parent–child margin $\delta$ slightly affects local separation |
| w/o $\mathcal{L}_{\mathrm{tp}}$ | 90.98% / 86.25% | 85.70% / 80.55% | 94.06% / 90.46% | Removing mapper regularization causes 2.08% average drop on Cars |
| **Euclidean Counterpart** | 90.14% / 85.86% | 84.58% / 78.41% | 93.25% / 88.57% | Replacing hyperbolic with Euclidean space drops CIFAR100 final accuracy by 4.10% |

Furthermore, the forgetting measure $F_B$ (lower is better, Table 3 in the paper) highlights that under zero-base (B0) settings, Hasten achieves record-low forgetting on Food ($F_B=4.86$), Cars ($F_B=4.30$), UCF ($F_B=4.12$), and SUN ($F_B=7.32$), dramatically outperforming prompt tuning methods (e.g., L2P at 24.69 and DualPrompt at 24.28 on Food).

### Key Findings
- **Crucial advantage of hyperbolic geometry over Euclidean space**: Swapping the Lorentz manifold for Euclidean space causes final accuracy on CIFAR100 to plummet from 82.51% to 78.41% (-4.10%). This verifies that flat Euclidean space lacks the necessary exponential capacity to house branching hierarchies without severe distortion.
- **Complementary behavior of hierarchy and null-space projection**: In stage-by-stage ablation curves, removing hierarchical supervision incurs an immediate and persistent drop across all stages, whereas removing the null space projection shows modest early degradation but sharp drops in late stages as task interference accumulates.
- **Geodesic traversals confirm seamless semantic abstraction**: Tracing paths from leaf image embeddings along hyperbolic geodesics toward the virtual root `"entity"` smoothly traverses intermediate ancestors ("Tai Chi" $\to$ "martial art" $\to$ "entity"), whereas flat CLIP representations collapse and retrieve no meaningful intermediate concepts.

## Highlights & Insights
- **Grounding external semantic trees via geometric entailment cones**: Rather than treating LLM-derived taxonomies as text prompts, Hasten formalizes them into geometric angular constraints in hyperbolic space, addressing feature drift directly from first principles.
- **Approximate null space projection via uncentered second-moment covariance**: By calculating SVD on accumulated feature representations, the shared mapper's updates are restricted to orthogonal directions, eliminating historical task interference without storing exemplar buffers.
- **Dual-space ensemble decision rule**: Combining Euclidean global prototype similarities with hyperbolic geodesic distance logits effectively unifies coarse-grained cluster separation with fine-grained partial-order discrimination.

## Limitations & Future Work
- **Reliance on LLM tree generation fidelity**: The hierarchical tree is synthesized by GPT-5; in specialized domains with fine-grained ambiguities (e.g., medical pathologies or industrial defect categories), hallucinated or imprecise taxonomy edges could distort the geometric hierarchy.
- **Rigid incremental tree freezing**: To prevent forgetting, past branches and virtual nodes are strictly frozen, which prevents the framework from dynamically re-organizing or pruning historical tree structures when later tasks provide better semantic context.
- **Promising directions**: Future extensions could explore data-driven hierarchy discovery directly from image clusters, or lightweight human-in-the-loop verification on ambiguous tree branches.

## Related Work & Insights
- **vs PROOF [Zhou et al., TPAMI 2025c]**: PROOF introduces projection heads to mitigate inter-task interference but operates entirely in flat Euclidean space with isolated class assumptions; Hasten embeds features in hyperbolic space with explicit partial-order cones, preventing fine-grained breed confusion.
- **vs RAPF [Huang et al., ECCV 2024]**: RAPF applies parameter fusion across adapters which risks diluting specialized knowledge over long sequences; Hasten uses feature accumulation with strict null-space parameter protection.
- **vs CLG-CBM [Yu et al., CVPR 2025]**: CLG-CBM uses concept bottleneck models to enhance interpretability across tasks, but treats concepts as flat sets; Hasten unifies horizontal distinction and vertical hierarchy in a single manifold.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Elegant combination of hyperbolic Lorentz manifolds, partial-order cones, and causal LLM semantic trees for continual learning)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Tested across 9 benchmarks, multiple incremental splits, extensive ablations, and geodesic path visualizations)
- Writing Quality: ⭐⭐⭐⭐⭐ (Clear mathematical formulation, disciplined narrative structure, and compelling geometric intuition)
- Value: ⭐⭐⭐⭐⭐ (Offers a solid blueprint for mitigating feature drift in foundation model continual learning via geometric inductive biases)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] BOFA: Bridge-Layer Orthogonal Low-Rank Fusion for CLIP-Based Class-Incremental Learning](../../AAAI2026/multimodal_vlm/bofa_bridge-layer_orthogonal_low-rank_fusion_for_clip-based_.md)
- [\[ICLR 2026\] Naming to Learn: Class Incremental Learning for Vision-Language Model with Unlabeled Data](../../ICLR2026/multimodal_vlm/naming_to_learn_class_incremental_learning_for_vision-language_model_with_unlabe.md)
- [\[NeurIPS 2026\] Language-Assisted Image Clustering Guided by Discriminative Relational Signals and Adaptive Semantic Centers](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/language_assisted_image_clustering_guided_by_discriminative_relational_signals_a/)
- [\[NeurIPS 2026\] Visual Grounding First, Multimodal In-context Learning Follows](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/visual_grounding_first_multimodal_in-context_learning_follows/)
- [\[NeurIPS 2026\] LoMo: Local Modality Substitution for Deeper Vision-Language Fusion](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/lomo_local_modality_substitution_for_deeper_vision_language_fusion/)

</div>

<!-- RELATED:END -->
