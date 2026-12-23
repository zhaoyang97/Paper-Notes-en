---
title: >-
  [Paper Note] Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data
description: >-
  [ICLR 2027][Model Compression][Adaptive Pruning] Routing the Lottery (RTL) extracts and jointly retrains multiple specialized sparse subnetworks from a shared initialization, outperforming single- and multi-model IMP baselines across vision, INR, and speech enhancement with up to 10x fewer parameters than independent models.
tags:
  - ICLR 2027
  - Model Compression
  - Adaptive Pruning
  - Lottery Ticket Hypothesis
  - Context-Aware Routing
date: 2026-12-19
content_hash: 618ebac5e320317f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/) for clean math rendering, diagrams, and cross-venue search.

# Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data

**Conference**: ICLR 2027  
**arXiv**: [2601.22141](https://arxiv.org/abs/2601.22141)  
**OpenReview**: [https://openreview.net/forum?id=L4heLJVter](https://openreview.net/forum?id=L4heLJVter)  
**Area**: Model Compression  
**Keywords**: Adaptive Pruning, Lottery Ticket Hypothesis, Heterogeneous Data, Context-Aware Routing, Subnetwork Collapse  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/](https://en.papernotes.org/ICLR2027/model_compression/routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/)  

## TL;DR
This paper introduces Routing the Lottery (RTL), an adaptive pruning framework that extracts and jointly retrains multiple specialized sparse subnetworks from a single random initialization for distinct classes, semantic clusters, or acoustic environments, outperforming single- and multi-model IMP baselines across classification, implicit neural representations, and speech enhancement with up to 10x fewer parameters than independent models.

## Background & Motivation
Modern deep neural networks continue to grow in parameter count and inference cost, making them difficult to deploy in resource-constrained or real-time environments. Pruning has long been a primary tool for model compression, and the Lottery Ticket Hypothesis (LTH) with Iterative Magnitude Pruning (IMP) further demonstrated that large randomly initialized networks contain sparse subnetworks ("winning tickets") capable of matching dense accuracy when trained in isolation. Although subsequent advances have improved initialization schemes, learning rate rewinding, and dynamic sparse training (such as SET and RigL), almost all pruning methods retain a single implicit assumption: one universal sparse mask is shared uniformly across the entire dataset.

This one-size-fits-all assumption clashes with the heterogeneity of real-world data. Different object categories, semantic image regions, or acoustic noise environments rely on distinct feature representations; forcing all inputs through a single static sparsity mask causes competing patterns to fight over limited active weights, degrading representational fidelity. Conditional computation paradigms such as Mixture-of-Experts (MoE) or conditional convolutions address heterogeneity by activating input-dependent pathways, but they typically introduce complex learned gating networks, large auxiliary parameter budgets, and high training overhead. Conversely, pruning a separate independent model per data subset eliminates cross-subset conflict at the cost of linear parameter growth and complete loss of shared low-level representations.

This work investigates whether pruning alone, without auxiliary routing networks or extra parameters, can align sparse network topology with underlying data heterogeneity. **Core idea: generalize the Lottery Ticket Hypothesis from a single universal ticket to multiple "adaptive tickets" extracted from a shared dense initialization, refined via balanced-batch masked-gradient joint retraining so that inference can switch between compact, specialized subnetworks using simple context-based mask routing.**

## Method

### Overall Architecture
Routing the Lottery (RTL) learns a collection of $K$ subset-specific binary masks $\{m_1, \dots, m_K\}$ over a single shared backbone $\theta$, enabling context-aware inference by selecting the subnetwork $f(x; m_k \odot \theta)$ corresponding to an input's class, semantic cluster, image region, or acoustic scene. The pipeline consists of four connected components: first, the dataset is partitioned into $K$ subsets via supervised annotations or unsupervised clustering; second, adaptive ticket extraction iteratively performs short subset-specific training, magnitude pruning, and weight rewinding from a shared random initialization $\theta_0$; third, a label-free collapse diagnostic monitors pairwise mask Jaccard similarity to guard against oversparsification; and finally, balanced-batch joint retraining refines active weights with masked gradients while keeping all mask topologies fixed.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input dataset D and random initialization f(x; θ₀)"] --> B["Subset Partitioning & Multi-Mask Objective<br/>Split into K subsets via labels or clustering"]
    B --> C["Adaptive Ticket Extraction<br/>Subset training → magnitude pruning → rewind to θ₀"]
    C -->|Compute pairwise mask IoU| D["Label-Free Subnetwork Collapse Diagnosis<br/>Track IoU spike to cap safe sparsity"]
    D -->|Below target sparsity & no collapse| C
    D -->|Fix sparse mask set M| E["Balanced-Batch Masked-Gradient Joint Retraining<br/>Cyclic batch balancing + interleaved masked updates"]
    E --> F["Context-Aware Routed Inference<br/>Select f(x; mₖ ⊙ θ) by subset k"]
```

### Key Designs

**1. Subset Partitioning & Multi-Mask Objective: relaxing global sparsity into subset-specific topologies**

Standard pruning searches for a single binary mask $m^*$ applied identically to every sample, ignoring the divergent feature requirements across classes or operating conditions. RTL begins by partitioning the dataset $\mathcal{D}$ into $K$ disjoint subsets $\{\mathcal{D}_1, \dots, \mathcal{D}_K\}$ in a manner completely agnostic to the partitioning source: subsets can come directly from class labels, semantic segmentation regions, or acoustic scene tags, or from unsupervised clustering (for example, on CIFAR-100, class names are embedded with a CLIP text encoder, reduced with UMAP, and grouped into 8 coarse semantic clusters using HDBSCAN).

Each subset $\mathcal{D}_k$ is assigned its own binary mask $m_k \in \{0,1\}^d$ while sharing the same dense parameter tensor $\theta$. The optimization objective minimizes the sum of expected losses across all subsets subject to a per-subnetwork sparsity budget $s$:

$$\mathcal{L}_{\mathcal{M}^*} = \min_{m_k \in \mathcal{M}^*} \sum_{k=1}^{K} \mathbb{E}_{(x,y)\sim \mathcal{D}_k}\left[\ell\left(y, f(x; m_k \odot \theta)\right)\right], \quad \text{s.t. } \|m_k\|_0 \le s\ \forall k$$

Formulating pruning this way allocates structural capacity heterogeneously across the input space without enlarging the underlying backbone, while still permitting related subsets to reuse common parameters.

**2. Adaptive Ticket Extraction: subset-wise iterative magnitude pruning with shared initialization rewinding**

Pruning $K$ independent networks from separate random initializations multiplies memory cost by $K$ and forfeits shared feature hierarchies. Instead, RTL initializes a single backbone $f(x; \theta_0)$ via Kaiming initialization and sets all $K$ binary masks to all-ones. In each pruning round, the algorithm iterates sequentially over $k=1,\dots,K$: it optimizes the network on subset $d_k$ for $T$ steps to obtain temporary weights $\theta_T^{(k)}$, prunes the lowest-magnitude weights by a fixed pruning factor $p$ (4,096 weights per epoch in the experiments) to update mask $m_k$, and then rewinds the surviving weights back to $\theta_0$.

Repeating this train-prune-rewind cycle until each mask reaches the target sparsity yields a set of specialized winning tickets $f(x; m_k \odot \theta_0)$ anchored to the same initialization manifold. Because every ticket starts from $\theta_0$, shallow layers naturally converge onto overlapping general-purpose filters while deeper layers diverge into subset-specific pathways, making subsequent single-backbone joint training feasible.

**3. Balanced-Batch Masked-Gradient Joint Retraining: preventing interference and catastrophic forgetting**

Once the sparse mask set $\mathcal{M}$ is fixed, naive joint optimization over the shared tensor $\theta$ risks letting larger subsets dominate updates and allowing gradients from one subset to overwrite weights critical to another. RTL first constructs a balanced training schedule: each subset $d_k$ is split into $M_k$ mini-batches, and smaller subsets cyclically repeat their batches until every subset has $M = \max(M_1, \dots, M_K)$ batches, guaranteeing equal gradient update counts per epoch across all subnetworks.

During training, RTL interleaves mini-batches across subnetworks $k=1,\dots,K$. For each subnetwork $f_k(\cdot; \theta_k) = f(\cdot; m_k \odot \theta)$, forward and backward passes use only subset $d_k$, and gradients are masked element-wise by $m_k$ before updating the shared weights:

$$\theta_k \leftarrow \theta - \eta \left(\nabla_\theta \mathcal{L}(f_k(x^k; \theta_k), y^k) \odot m_k\right)$$

Masking the gradients preserves the discovered sparsity topologies and restricts parameter updates to active connections of the current subnetwork, suppressing cross-subset interference and catastrophic forgetting while reinforcing shared representations where masks overlap.

**4. Label-Free Subnetwork Collapse Diagnosis: detecting oversparsification via pairwise mask similarity**

Under aggressive pruning, the authors observe a sharp failure mode termed **subnetwork collapse**: once sparsity crosses a critical threshold, distinct subnetworks are forced onto heavily overlapping residual weights, destroying structural specialization and causing an abrupt drop in balanced accuracy or reconstruction fidelity. To diagnose this regime without requiring labeled validation data, RTL tracks the pairwise Jaccard similarity (IoU) between binary pruning masks:

$$J(M_i, M_j) = \frac{|M_i \cap M_j|}{|M_i \cup M_j|}$$

Across CIFAR-10, CIFAR-100, and ADE20K implicit neural representations, a sudden spike in average pairwise mask IoU consistently precedes or coincides with performance collapse. This metric therefore serves both as a label-free early-stopping signal for pruning and as a layer-wise probe for measuring how structural overlap aligns with semantic relationships.

### Loss & Training
- **Image classification (CIFAR-10 / CIFAR-100)**: Uses a truncated GhostNet backbone (convolutional stem + first 9 Ghost bottleneck blocks, ~126K prunable convolutional parameters; BatchNorm, SE modules, and final linear classifier remain dense). Trained with Adam at learning rate $1\times 10^{-4}$ without weight decay, batch size 320 (CIFAR-10) or 256 (CIFAR-100). Each pruning iteration runs 10 epochs of pruning (removing 4,096 weights per epoch per subnetwork) and 10 epochs of joint retraining. RTL and multi-model IMP subnetworks are trained as binary classifiers with balanced mini-batches; single-model IMP is trained for 20 epochs to match total data exposure.
- **Implicit neural representations (ADE20K INR)**: Uses a 5-layer ReLU MLP with Fourier positional features (dimensions $[128,34]\rightarrow[128,128]\times 3\rightarrow[3,128]$), Adam at learning rate $0.01$, 10,000 optimization steps per round followed by pruning 4,096 weights and rewinding. The baseline concatenates a learned region class embedding at the input layer (input dimension 50) while sharing identical weight initialization on all common parameters.
- **Speech enhancement (DNS 2020 + TAU 2020)**: Uses a compact 5-stage complex STFT U-Net with time-axis downsampling stride $(1,2)$ predicting a 2-channel complex ratio mask, optimized with weighted source-to-distortion ratio (wSDR) loss using Adam at learning rate $1\times 10^{-4}$ for 10 epochs of pruning and 10 epochs of retraining. All experiments run on a single NVIDIA H100 GPU.

## Key Experimental Results

### Main Results

Table 1: Classification results on CIFAR-10 (10 class-specific subnetworks) and CIFAR-100 (8 unsupervised semantic cluster subnetworks) across 25%, 50%, and 75% sparsity.

| Dataset | Method | Balanced Acc (25% / 50% / 75%) | Precision (25% / 50% / 75%) | Recall (25% / 50% / 75%) | #Params (25% / 50% / 75%) |
|---------|--------|--------------------------------|-----------------------------|--------------------------|---------------------------|
| CIFAR-10 | IMP (single model) | 0.711 / 0.711 / 0.732 | **0.479** / **0.478** / **0.515** | 0.480 / 0.480 / 0.518 | 94K / 63K / 31K |
| CIFAR-10 | IMP (multiple models) | 0.712 / 0.710 / 0.760 | 0.233 / 0.222 / 0.262 | 0.701 / 0.702 / 0.766 | 944K / 629K / 314K |
| CIFAR-10 | **RTL (ours)** | **0.781** / **0.778** / **0.772** | 0.282 / 0.276 / 0.257 | **0.821** / **0.810** / **0.816** | 103K / 72K / 38K |
| CIFAR-100 | IMP (single model) | 0.722 / 0.707 / 0.742 | **0.450** / **0.463** / **0.522** | 0.420 / 0.421 / 0.463 | 94K / 63K / 31K |
| CIFAR-100 | IMP (multiple models) | 0.712 / 0.700 / 0.744 | 0.276 / 0.271 / 0.286 | 0.660 / 0.637 / 0.732 | 944K / 629K / 314K |
| CIFAR-100 | **RTL (ours)** | **0.765** / **0.751** / **0.759** | 0.298 / 0.290 / 0.289 | **0.764** / **0.729** / **0.754** | 108K / 76K / 40K |

Table 2: Cross-modal validation on ADE20K implicit neural representations (mean PSNR over 10 images) and real-world speech enhancement across 3 acoustic environments (SI-SNRi).

| Task / Dataset | Metric | Method | 25% Sparsity | 50% Sparsity | 75% Sparsity | #Params (25% / 50% / 75%) |
|----------------|--------|--------|--------------|--------------|--------------|---------------------------|
| INR (ADE20K) | PSNR ↑ | IMP (single model) | 15.94 | 14.72 | 12.69 | 40.5K / 27.0K / 13.5K |
| INR (ADE20K) | PSNR ↑ | **RTL (ours)** | **18.86** | **17.25** | **14.87** | 48.0K / 36.5K / 22.0K |
| Speech Enhancement | SI-SNRi ↑ | IMP (single model) | 6.885 | 6.970 | 6.967 | 28.0K / 18.6K / 9.3K |
| Speech Enhancement | SI-SNRi ↑ | IMP (multiple models) | 5.295 | 5.775 | 5.899 | 84.1K / 56.1K / 28.0K |
| Speech Enhancement | SI-SNRi ↑ | **RTL (ours)** | **7.248** | **7.178** | **6.992** | 32.0K / 22.8K / 12.3K |

### Ablation Study
Rather than a standard module-removal table, the paper isolates the effects of parameter sharing, noisy subset partitioning, and structural specialization through controlled baseline comparisons and layer-wise mask similarity analyses.

| Analysis Dimension / Config | Key Metric & Observation | Note |
|-----------------------------|--------------------------|------|
| Parameter sharing effect (CIFAR-10, 50% sparsity) | RTL 0.778 (72K) vs. IMP-multi 0.710 (629K) | Shared initialization and joint retraining beat independent models by +6.8% Balanced Acc with ~9x fewer parameters |
| Robustness to noisy clusters (CIFAR-100 8 clusters, 75% sparsity) | RTL 0.759 (40K) vs. IMP-single 0.742 (31K) | RTL stays ahead even when text-derived clusters imperfectly align with visual boundaries |
| Shallow vs. deep mask overlap (CIFAR-10) | Shallow mean IoU $\approx 0.86$ vs. deep mean IoU $\approx 0.31$ | Early layers share generic edge/texture filters while deeper layers form WordNet-aligned block-diagonal clusters |
| Semantic correlation (WordNet vs. mask IoU) | Animal classes (cat/deer) $\rho \in [0.6, 0.7]$ vs. vehicles $\rho \in [0.2, 0.3]$ | Conceptually related classes (cat-dog, deer-horse) retain stronger mask overlap than unrelated classes |
| Collapse signal (ADE20K 15-region INR, 50% sparsity) | Strong monotonic relation between region PSNR and mask IoU (Spearman $\rho \approx 0.982$) | Beyond ~70–80% sparsity on CIFAR-10, a sharp IoU surge coincides with precipitous accuracy collapse |

### Key Findings
- **Shared-backbone specialization outperforms independent models**: On CIFAR-10 and CIFAR-100, RTL uses only 10%–25% more total active parameters than single-model IMP (38K–108K) yet beats multi-model IMP (314K–944K) across every sparsity level. In speech enhancement, independent multi-model IMP actually underperforms single-model IMP (5.295–5.899 vs. 6.885–6.970), whereas RTL at 75% sparsity (12.3K parameters) still achieves 6.992 SI-SNRi, showing that shared initialization and cross-subset parameter reuse curb overfitting in compact networks.
- **Recall-over-precision trade-off**: RTL achieves markedly higher recall than single-model IMP (e.g., 0.810 vs. 0.480 at 50% sparsity on CIFAR-10) at the expense of lower precision (0.276 vs. 0.478). Because each subnetwork is trained as a binary detector for its subset, it prioritizes sensitivity to target-class signals, making downstream thresholding or ensembling desirable when high precision is required.
- **Emergent semantic hierarchy across depth**: Without any semantic regularization, RTL spontaneously organizes shallow layers into class-agnostic filters (mean IoU $\approx 0.86$) and deep layers into conceptually aligned subnetworks (mean IoU $\approx 0.31$), where related animal pairs (cat, dog, horse, deer) exhibit higher overlap (0.33–0.36) than unrelated classes (0.27–0.31).
- **Graceful degradation under extreme sparsity**: In ADE20K INR reconstruction, RTL outperforms single-model IMP on all 10 test images and every sparsity level (+2.18 to +2.92 dB on average), and qualitative visualizations at 90% sparsity show that RTL preserves recognizable object boundaries and color coherence where single-model IMP collapses into blurry artifacts.

## Highlights & Insights
- **Zero-overhead "lightweight MoE" via mask routing**: RTL achieves conditional computation without learned gating networks or replicated expert parameters, switching subnetworks purely through binary masks over a shared dense backbone. This makes it particularly well-suited for edge deployment when operating context is already known (e.g., acoustic scene metadata or known segmentation masks).
- **Mask Jaccard similarity as a label-free health metric**: By framing high-sparsity failure as subnetwork collapse rather than raw parameter shortage, the paper turns pairwise mask IoU into a label-free early-stopping diagnostic. The same structural diversity monitor can transfer cleanly to multi-task pruning, continual learning subnetwork isolation, or MoE expert-collapse detection.
- **Pruning as semantic structuring**: Rather than treating pruning purely as uniform compression, RTL demonstrates that subset-aware pruning induces interpretable modular structure—shared low-level feature extraction followed by semantically grouped high-level pathways.

## Limitations & Future Work
- **Reliance on external context at inference time**: RTL assumes the target subset $k$ (class, cluster, region, or acoustic environment) is known during inference, so it cannot directly perform standard open-input multi-class inference without an auxiliary lightweight router or context detector; the authors acknowledge this trade-off between structural compactness and dynamic routing flexibility.
- **Low classification precision and small-scale backbones**: On CIFAR-10/100, binary per-subset training yields substantially lower precision than single-model IMP (~0.26–0.30 vs. ~0.45–0.52), requiring calibration or ensembling for practical multi-class deployment. Moreover, all experiments use compact backbones (~126K GhostNet, 5-layer MLP, small U-Net), leaving scalability to modern ResNets, ViTs, and large language models untested.
- **Concrete next steps**: Pairing RTL with a lightweight feature-based router or test-time clustering module would remove the known-context assumption; incorporating pairwise mask IoU as a diversity regularizer or automated early-stopping trigger could push safe sparsity higher, and extending unstructured masks to structured channel/block pruning would unlock real hardware speedups.

## Related Work & Insights
- **vs IMP / Lottery Ticket Hypothesis (Frankle & Carbin, 2019)**: Standard IMP extracts a single universal winning ticket shared across all inputs, which struggles under heterogeneous distributions; RTL generalizes IMP to multiple subset-specific masks over a shared initialization, achieving higher accuracy and recall with modest parameter overhead.
- **vs Dynamic Sparse Training (SET / RigL, Evci et al., 2020)**: Dynamic sparse training prunes and regrows weights online during optimization, but still converges to a single global subnetwork at inference; RTL explicitly retains distinct static subnetworks per data regime for context-conditioned execution.
- **vs Mixture-of-Experts (Switch Transformer, Fedus et al., 2022) & CondConv**: MoE and conditional convolutions provide flexible input-dependent routing at the cost of large auxiliary expert parameters and complex gating; RTL trades dynamic routing flexibility for extreme parameter compactness and zero routing parameters on a shared backbone.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly generalizes the Lottery Ticket Hypothesis to context-adaptive multi-mask subnetworks and introduces a practical label-free IoU diagnostic for subnetwork collapse.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Covers four diverse tasks (classification, noisy clustering, INR, speech enhancement) with transparent appendix details, but stays at small model scales (~10K–126K parameters) and omits end-to-end unknown-context routing evaluations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, explicit pseudocode, and thorough architectural/qualitative appendices; one minor text-table typo exists where Section 5.3 cites ADE20K 25% PSNR as 18.58 while Table 2 and Table 6 report 18.86.
- Value: ⭐⭐⭐⭐☆ Offers a simple, reusable recipe for compact context-aware conditional computation and a transferable structural metric for monitoring subnetwork collapse.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] A universal compression theory for lottery ticket hypothesis and neural scaling laws](../../ICLR2026/model_compression/a_universal_compression_theory_for_lottery_ticket_hypothesis_and_neural_scaling_.md)
- [\[CVPR 2026\] Adaptive Depth Lightweight RGB-T Tracking with Holistic Token Routing](../../CVPR2026/model_compression/adaptive_depth_lightweight_rgb-t_tracking_with_holistic_token_routing.md)
- [\[NeurIPS 2026\] HiLoRA: Adaptive Hierarchical LoRA Routing for Training-Free Domain Generalization](../../NeurIPS2026/model_compression/hilora_adaptive_hierarchical_lora_routing_for_training-free_domain_generalizatio.md)
- [\[CVPR 2025\] PrunNet: Learning Compatible Multi-Prize Subnetworks for Asymmetric Retrieval](../../CVPR2025/model_compression/learning_compatible_multi-prize_subnetworks_for_asymmetric_retrieval.md)
- [\[ICML 2025\] Predictive Data Selection: The Data That Predicts Is the Data That Teaches](../../ICML2025/model_compression/predictive_data_selection_the_data_that_predicts_is_the_data_that_teaches.md)

</div>

<!-- RELATED:END -->
