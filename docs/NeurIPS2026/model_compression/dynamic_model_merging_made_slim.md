---
title: >-
  [Paper Note] Dynamic Model Merging Made Slim
description: >-
  [NeurIPS 2026][Model Compression][Dynamic Model Merging] DiDi-Merging jointly allocates low-rank capacity to shared and expert modules via differentiable rank selection and data-free parameter-space refinement, achieving 89.3% accuracy at 1.24x backbone storage.
tags:
  - NeurIPS 2026
  - Model Compression
  - Dynamic Model Merging
  - Low-Rank Decomposition
  - Differentiable Rank Selection
date: 2026-10-25
content_hash: 2d81366f175138c5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/dynamic_model_merging_made_slim/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/dynamic_model_merging_made_slim/) for clean math rendering, diagrams, and cross-venue search.

# Dynamic Model Merging Made Slim

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18904](https://arxiv.org/abs/2605.18904)  
**Code**: [https://github.com/WanyuGroup/NeurIPS2026-DiDi-Merging](https://github.com/WanyuGroup/NeurIPS2026-DiDi-Merging)  
**Area**: Model Compression  
**Keywords**: Dynamic Model Merging, Differentiable Rank Selection, Low-Rank Decomposition, Data-Free Reconstruction, Parameter-Efficient  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/dynamic_model_merging_made_slim/](https://en.papernotes.org/NeurIPS2026/model_compression/dynamic_model_merging_made_slim/)  

## TL;DR
Addressing the severe parameter imbalance between shared and expert components in dynamic model merging, DiDi-Merging jointly optimizes low-rank capacities via differentiable continuous rank selection followed by data-free parameter-space refinement, matching independent fine-tuning accuracy with an ultra-compact 1.24x backbone storage footprint.

## Background & Motivation
In modern machine learning workflows, fine-tuning task-specific models from a common pre-trained backbone has become standard practice. However, deploying numerous independent fine-tuned checkpoints simultaneously incurs prohibitive storage and GPU memory overheads. Furthermore, joint multi-task training across all source datasets is frequently impractical due to privacy regulations, commercial data isolation, or severe computational constraints. Model merging circumvents these issues by consolidating multiple fine-tuned models directly in parameter space without requiring access to original training data. Traditional static merging fuses all task vectors into a single monolithic checkpoint, inevitably triggering severe parameter interference across heterogeneous tasks. Dynamic model merging alleviates interference by routing inputs to task-relevant expert modules, maintaining modular extensibility and task fidelity.

Nevertheless, prior dynamic model merging schemes fall into two polarized failure modes dictated by rigid parameter partitioning. The first is the "heavy shared" regime (exemplified by TALL-Mask, EMR-Merging, Twin-Merging, FREE-Merging, and MMER), which insists on maintaining a full-sized, uncompressed shared backbone and stores only tiny per-task masks or scaling vectors, meaning the shared component never shrinks below the original model size. The second is the "heavy expert" regime (such as TSV-C and SMILE), which completely discards the shared component and offloads all task knowledge into isolated per-task expert vectors, causing total expert parameter storage to grow linearly with the number of tasks. Neither extreme strikes a balanced trade-off between cross-task generic representations and task-specific specialized capacity under strict parameter constraints.

The fundamental insight of this work is that shared knowledge and expert specialization should dynamically compete for a unified low-rank storage budget: highly correlated tasks naturally benefit from shared low-rank dimensions, whereas diverse tasks require dedicated expert capacity. **Core idea: DiDi-Merging parameterizes both shared and expert modules into low-rank representations, recasts budget allocation as an end-to-end differentiable continuous rank optimization problem via smooth singular-value truncation, and performs data-free parameter-space LoRA refinement to fully recover task performance.**

## Method

### Overall Architecture
DiDi-Merging consolidates $T$ independently fine-tuned task models $\{\boldsymbol{\theta}_t\}_{t=1}^T$ into a slim dynamic model without accessing original training data. The pipeline consists of three sequential phases: first, task vectors $\boldsymbol{\tau}_t = \boldsymbol{\theta}_t - \boldsymbol{\theta}_0$ are decoupled into an initial shared matrix $\boldsymbol{M}_s$ computed via task-vector averaging and per-task residual expert matrices $\boldsymbol{M}_t$; second, both shared and expert matrices undergo singular value decomposition (SVD) where a smooth truncation function relaxes discrete integer ranks into continuous, learnable rank variables optimized against a joint task reconstruction and compression penalty objective; third, after freezing the optimal discrete ranks, low-rank LoRA factors are initialized and refined in parameter space using the stored task vectors as supervision targets to restore accuracy lost during truncation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Vector Construction<br/>Extract τ_t = θ_t - θ_0 for each task"] --> B["Shared-Expert Decomposition<br/>Average M_s and residual M_t = τ_t - M_s"]
    B --> C["Differentiable Rank Optimization<br/>Smooth SVD truncation + reconstruction and budget loss"]
    C --> D["Discrete Rank Selection & Init<br/>Extract integer ranks and init (A, B) via truncated SVD"]
    D --> E["Data-Free Parameter Refinement<br/>Adam optimization fitting original task vectors via MSE"]
    E --> F["Dynamic Inference Activation<br/>θ*(x) = θ_0 + M~_s + Σ w_t(x) M~_t"]
```

### Key Designs

**1. Shared-Expert Low-Rank Decomposition: Unifying Generic and Specialized Capacity**

To break away from the heavy-shared and heavy-expert extremes, DiDi-Merging decouples task knowledge into shared commonalities and task-specific residuals. Given a pre-trained backbone $\boldsymbol{\theta}_0$ and task models $\boldsymbol{\theta}_t$, task vectors are formulated as $\boldsymbol{\tau}_t = \boldsymbol{\theta}_t - \boldsymbol{\theta}_0$. A shared knowledge matrix $\boldsymbol{M}_s$ is computed via uniform averaging across all task vectors, and each expert matrix $\boldsymbol{M}_t$ is defined as the residual deviation from this shared anchor:
$$\boldsymbol{M}_t = \boldsymbol{\tau}_t - \boldsymbol{M}_s$$
Both shared and expert matrices are subsequently decomposed via SVD: $\boldsymbol{M} = \boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^\top$. Because any task vector is algebraically reconstructed as the sum $\boldsymbol{M}_s + \boldsymbol{M}_t$, this formulation provides a mathematically lossless foundation for redistributing low-rank capacities between common representations and specialized experts.

**2. Differentiable Continuous Rank Optimization: End-to-End Budget Competition**

Uniform or heuristic rank assignment across layers and tasks inevitably leads to suboptimal capacity distribution. DiDi-Merging introduces a continuous, differentiable truncation function over the singular values of matrix $\boldsymbol{M} \in \mathbb{R}^{m \times n}$ to softly select rank components:
$$\tilde{\sigma}_i = \sigma_i \left[ 0.5 \cdot \tanh(\beta(r - i)) + 0.5 \right]$$
where $r$ is a continuous learnable rank parameter and $\beta$ governs the steepness of the smooth truncation boundary. During this stage, the orthogonal singular vectors $\boldsymbol{U}$ and $\boldsymbol{V}$ remain frozen, and only the layer-wise continuous ranks $r_{s,l}$ and $r_{t,l}$ are updated via gradient descent. To enforce a global parameter budget, the factor footprint $B_{\rm factors} = \sum_l (m_l + n_l)(r_{s,l} + \sum_{t=1}^T r_{t,l})$ is normalized into a relative compression ratio $R_{\rm now}$ and combined with a Frobenius-norm task reconstruction loss:
$$\mathcal{L} = \frac{1}{T}\sum_{t=1}^T \sum_{l=1}^L \|\tilde{\boldsymbol{\tau}}_{t,l} - \boldsymbol{\tau}_{t,l}\|_F^2 + \gamma \cdot |R_{\rm now} - R_{\rm tar}|$$
This mechanism allows similar tasks to adaptively reinforce the shared rank $r_{s}$, while highly divergent tasks dynamically claim larger expert ranks $r_{t}$.

**3. Data-Free Parameter-Space LoRA Refinement: Eliminating Truncation Errors**

Hard rank truncation inevitably discards subtle but critical task information. Upon determining discrete integer ranks $\{r_{t,l}\}$, each module is instantiated as a low-rank LoRA factor pair $\boldsymbol{M}_{*,l} = \boldsymbol{A}_{*,l}\boldsymbol{B}_{*,l}$. To prevent slow convergence associated with random parameter initialization, factor pairs are pre-warmed using the truncated singular values: $\boldsymbol{A}_{*,l} \leftarrow \boldsymbol{U}_{*,l}^{(r)}(\boldsymbol{\Sigma}_{*,l}^{(r)})^{1/2}$ and $\boldsymbol{B}_{*,l} \leftarrow (\boldsymbol{\Sigma}_{*,l}^{(r)})^{1/2}{\boldsymbol{V}_{*,l}^{(r)}}^\top$. With the pre-trained backbone and module ranks held fixed, the factor parameters are directly optimized in parameter space using Adam to minimize the reconstruction error against the uncompressed task vectors:
$$\mathcal{L}_{\text{task}} = \frac{1}{T} \sum_{t=1}^T \sum_{l=1}^L \|\boldsymbol{A}_{s,l}\boldsymbol{B}_{s,l} + \boldsymbol{A}_{t,l}\boldsymbol{B}_{t,l} - \boldsymbol{\tau}_{t,l}\|_F^2$$
This optimization is entirely data-free and requires neither original training batches nor synthetic proxy data, enabling the low-rank factors to adjust coordinates on the constrained manifold to closely approximate the multi-task parameter space.

## Key Experimental Results

### Main Results
On the 8-task image classification benchmark (SUN397, Cars, RESISC45, EuroSAT, SVHN, GTSRB, MNIST, DTD) using CLIP-ViT-B/32, DiDi-Merging achieves superior performance retention relative to independently fine-tuned models under strict storage constraints.

| Method | Type | #Params | Average Accuracy (%) | Normalized Retention (%) |
|---|---|---|---|---|
| Individuals (Fine-tuned) | Upper Bound | $8.00\times$ | 90.5 | 100.0 |
| Multitask (Joint Training) | Traditional MTL | $1.00\times$ | 88.9 | 99.2 |
| Weight Averaging | Static Merging | $1.00\times$ | 65.8 | 72.7 |
| TSV-Merging (CVPR'25) | Static Merging | $1.00\times$ | 84.0 | 92.8 |
| WUDI-Merging (ICML'25) | Static Merging | $1.00\times$ | 85.2 | 94.1 |
| WEMoE (ICML'24) | Dynamic Merging | $6.27\times$ | 89.2 | 98.6 |
| SMILE (TPAMI'25) | Dynamic Merging | $3.07\times$ | 89.3 | 98.7 |
| TALL-Mask+TIES (ICML'24) | Dynamic Merging | $2.25\times$ | 88.7 | 98.0 |
| Twin-Merging (NeurIPS'24) | Dynamic Merging | $2.25\times$ | 87.8 | 97.0 |
| EMR-Merging (NeurIPS'24) | Dynamic Merging | $2.25\times$ | 87.7 | 96.9 |
| FREE-Merging (ICCV'25) | Dynamic Merging | $2.16\times$ | 89.2 | 98.6 |
| TSV-C (CVPR'25) | Dynamic Merging | $2.08\times$ | 89.5 | 98.9 |
| **DiDi-Merging-S (Ours)** | **Dynamic Merging** | **$1.24\times$** | **89.3** | **98.7** |
| **DiDi-Merging-M (Ours)** | **Dynamic Merging** | **$1.40\times$** | **89.8** | **99.2** |

### Ablation Study
Ablations on ViT-B/32 and ViT-L/14 under matched parameter budgets evaluate the necessity of each constituent design (ablated components are substituted with budget-preserving uniform-rank baselines).

| Config | ViT-B/32 Acc. (%) | ViT-L/14 Acc. (%) | Note |
|---|---|---|---|
| **DiDi-Merging (Full)** | **89.8** | **95.6** | Full model with adaptive ranks and LoRA refinement |
| − w/o Shared Matrix | 87.3 | 93.7 | Degrades to pure expert modules (-2.5% / -1.9%) |
| − w/o Shared Optimal Rank | 88.9 | 94.7 | Replaces shared rank with fixed uniform value |
| − w/o Expert Optimal Rank | 87.4 | 93.6 | Replaces expert ranks with fixed uniform values |
| − w/o Layer-wise Optimal Rank | 88.2 | 94.1 | Disables depth-wise rank variation across layers |
| − w/o Low-rank Module Update | 85.5 | 91.2 | Removes data-free parameter refinement (-4.3% / -4.4%) |
| − w/o Low-rank Module Init. | 89.6 | 95.5 | Uses random initialization instead of truncated SVD |

### Key Findings
- **Data-free refinement is indispensable**: Removing low-rank module refinement drops ViT-B/32 accuracy from 89.8% to 85.5% (-4.3 percentage points), showing that raw SVD truncation causes substantial information loss that requires gradient-based parameter-space recovery.
- **Adaptive rank allocation substantially outperforms uniform recovery**: Comparing static mergers supplemented with uniform-rank expert compensation (Simple Averaging, TIES, Iso-CTS, WUDI) under a matched 1.24x budget shows they achieve at most 84.6% accuracy, trailing DiDi-Merging-S (89.3%) by 4.7 to 8.9 points.
- **Lightweight computation and memory footprint**: On ViT-B/32, the complete optimization finishes in 14 minutes 37 seconds with peak GPU memory of only 1.1 GB, providing far greater efficiency than optimization-based baselines like Adamerging (127 min, 17.1 GB).

## Highlights & Insights
- **Smooth Hyperbolic Tangent SVD Truncation**: Converting discrete rank cutoffs into continuous gating via $\tanh$ enables discrete capacity allocation to be solved end-to-end via standard back-propagation.
- **Bridging the Shared vs. Expert Capacity Dichotomy**: By placing shared and expert components under a unified low-rank budget competition, DiDi-Merging dynamically balances generalizability and task specialization according to task affinities.
- **Data-Free Parameter Self-Reconstruction**: Supervising low-rank LoRA factors solely using uncompressed task vectors bypasses data access and privacy hurdles while restoring fine-tuning accuracy.

## Limitations & Future Work
- **Known Task Identity Assumption**: The primary benchmark assumes known task identity at test time; routing accuracy and parameter overhead for unlabelled inputs under realistic routing mechanisms require separate evaluation.
- **Sequential Optimization Across Tasks**: The rank-search phase (Find-Optimal-Rank) currently solves tasks sequentially, accounting for over 70% of wall-clock solving time (10 min 22 s out of 14 min 37 s) and offering room for parallelization.
- **Scalability to Large Task Catalogs**: As the number of tasks scales into hundreds, whether a single low-rank shared matrix remains sufficient or requires hierarchical clustering remains an open empirical question.

## Related Work & Insights
- **vs. TSV-C (CVPR'25)**: TSV-C omits shared parameters and compresses each task vector independently, scaling storage up to $2.08\times$; DiDi-Merging leverages a low-rank shared matrix to reach matching performance at only $1.24\times$ storage.
- **vs. Twin-Merging (NeurIPS'24) / FREE-Merging (ICCV'25)**: These methods retain a full-size uncompressed shared backbone ($>2.1\times$ storage total); DiDi-Merging shrinks both shared and expert components into low-rank representations.
- **vs. Dobi-SVD / AdaLoRA**: While earlier works focus on pruning individual models during fine-tuning or compression, DiDi-Merging coordinates cross-task shared and expert decomposition under a unified task reconstruction loss.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegant formulation of joint shared-expert low-rank decomposition and continuous differentiable rank allocation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across vision, language, and multimodal tasks with controlled resource and ablation analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation and well-structured empirical comparisons.
- Value: ⭐⭐⭐⭐⭐ Highly practical data-free consolidation framework for resource-constrained multi-task deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Differentially Private Model Merging](https://en.papernotes.org/NeurIPS2026/model_compression/differentially_private_model_merging/)
- [\[NeurIPS 2026\] Can Model Merging Improve Aggregation in DiLoCo?](https://en.papernotes.org/NeurIPS2026/model_compression/can_model_merging_improve_aggregation_in_diloco/)
- [\[NeurIPS 2026\] Communication-Efficient Personalized Adaptation via Federated-Local Model Merging](https://en.papernotes.org/NeurIPS2026/model_compression/communication_efficient_personalized_adaptation_via_federated_local_model_mergin/)
- [\[CVPR 2026\] DuetMerging: Synergizing Dynamic and Static Strategies for Mitigating Task Interference in Model Merging](../../CVPR2026/model_compression/duetmerging_synergizing_dynamic_and_static_strategies_for_mitigating_task_interf.md)
- [\[NeurIPS 2026\] Rethinking Layer-wise Model Merging through Chain of Merges](rethinking_layer-wise_model_merging_through_chain_of_merges.md)

</div>

<!-- RELATED:END -->
