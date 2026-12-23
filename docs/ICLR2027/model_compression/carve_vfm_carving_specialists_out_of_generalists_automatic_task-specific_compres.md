---
title: >-
  [Paper Note] Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models
description: >-
  [ICLR 2027][Model Compression][Structured Pruning] Carve VFM jointly searches layer-wise capacity allocations and attention pruning operators using recoverability-aware local-global evaluation and mergeable closed-form low-rank repair, extracting dense task-specific vision encoders from pretrained VFMs without backbone retraining.
tags:
  - ICLR 2027
  - Model Compression
  - Structured Pruning
  - Vision Foundation Models
  - Low-Rank Recovery
date: 2026-12-18
content_hash: cce3183a1f388ae0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/) for clean math rendering, diagrams, and cross-venue search.

# Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models

**Conference**: ICLR 2027  
**arXiv**: [2610.16813](https://arxiv.org/abs/2610.16813)  
**OpenReview**: [https://openreview.net/forum?id=mztlVxoA85](https://openreview.net/forum?id=mztlVxoA85)  
**Area**: Model Compression  
**Keywords**: structured pruning, vision foundation models, model compression, low-rank recovery, task specialization  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/](https://en.papernotes.org/ICLR2027/model_compression/carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/)  

## TL;DR
Carve VFM jointly searches task-specific layer-wise capacity allocations and attention pruning operators using a recoverability-aware local-to-global criterion and mergeable closed-form low-rank repair, extracting compact dense vision encoders from pretrained VFMs in minutes on a single GPU without backbone retraining and achieving the highest mean accuracy in 7 of 8 structured-pruning settings with 1.3–2.0x higher GPU throughput.

## Background & Motivation
Vision foundation models (VFMs) such as DINOv3 and MetaCLIP-2 offer highly transferable visual representations, yet this generality becomes a deployment liability when a massive general-purpose encoder is dedicated to a narrow production task like distinguishing car models or medical tissues. Full or parameter-efficient fine-tuning adapts the backbone to the target task without shrinking inference compute or memory, while knowledge distillation produces compact students only at the cost of expensive teacher-guided training. Structured pruning offers a more direct route by physically removing MLP channels or attention heads to yield a smaller dense model.

Under aggressive compression budgets, however, existing structured-pruning methods (such as FLAP, SnapViT, CORP, or local importance ranking rules) degrade sharply because they decouple subnetwork selection from weight recovery. First, local importance scores rank structures within a single layer but give little guidance on how capacity should be distributed across depth for a specific task, or whether an attention layer should drop complete heads versus narrowing dimensions across all heads. Second, once tight budgets force the removal of useful structures, the true cost of pruning a component depends not only on its standalone importance but also on how accurately its lost output can be reconstructed from the surviving weights. Evaluating every candidate subnetwork after full extraction and repair is combinatorially intractable, whereas cheap local proxies miss cross-layer interactions and task decision boundaries.

The authors tackle this interdependence by formulating VFM specialization as a budget-constrained joint optimization over capacity allocation, removal operators, and recoverability, backed by an adaptive held-out audit that intervenes whenever the local proxy loses fidelity. **Core idea: run evolutionary search over per-layer MLP/attention retention ratios and attention pruning operators guided by cached conditional-recovery damage and an adaptive held-out task audit, then physically carve the selected subnetwork and fold closed-form low-rank corrections directly into the surviving dense weights.**

## Method

### Overall Architecture
Given a frozen pretrained VFM, a small task-specific calibration set $\mathcal{C}$ (512 class-balanced training images), and a target dense parameter budget $B$, Carve VFM executes a three-stage pipeline without backbone retraining. Stage 1 runs a single forward/backward pass over $\mathcal{C}$ to cache second-order input statistics, task-gradient importance, and reference activations; Stage 2 explores a mixed continuous–discrete space of per-layer retention ratios and attention operators via evolutionary search steered by an adaptive local-global fitness; Stage 3 physically slices the tensor dimensions and applies closed-form low-rank recovery merged directly into the retained weights, producing a standard dense encoder within budget $B$ (optionally followed by end-to-end fine-tuning).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Frozen VFM + 512 Calibration Samples + Budget B"] --> B["One-Time Statistics Caching<br/>Gram Matrices / Gradients / Reference Activations"]
    B --> C["Task-Specific Joint Search Space<br/>Layer MLP & Attention Retention + H/C Operators"]
    C --> D["Recoverability-Aware Local Fitness<br/>Cached Cumulative Conditional Damage Lookup"]
    D -->|Ranking reliable| C
    D -->|Low correlation or high regret| E["Adaptive Global Audit<br/>Held-Out Linear Probe Guidance & Re-Ranking"]
    E --> F["Mergeable Closed-Form Low-Rank Repair<br/>Physical Carving + Truncated SVD Ridge Merge"]
    F --> G["Output: Standard Dense Specialist Model (Params ≤ B)"]
```

### Key Designs

**1. Task-Specific Joint Search Space: Non-uniform depth allocation paired with dual attention operators**

Different visual domains depend on different depths of a transformer—texture and fine-grained recognition lean heavily on early-layer features, whereas general semantic tasks rely more on deeper layers—so uniform pruning across depth wastes capacity. Carve VFM assigns every transformer layer an independent MLP retention ratio, an attention retention ratio, and a discrete attention pruning operator $o_l \in \{\mathrm{H}, \mathrm{C}\}$. Before evaluation, every proposed architecture is projected strictly onto the parameter budget $B$ by shifting continuous ratios, clipping retention to $[0.05, 1]$, and solving any remaining discrepancy via bisection, preventing candidates from gaining fitness by retaining extra parameters.

For attention layers, the search chooses between two complementary operators. Operator $\mathrm{H}$ removes complete attention heads, concentrating compression on expendable heads. Operator $\mathrm{C}$ preserves every head while pruning matched coordinate pairs inside the $Q/K$ projections (preserving rotary embedding pairs) and matched coordinates inside the $V/O$ projections with separate survivor sets. This allows fine-grained compression distributed across all heads in layers where removing any entire head would severely disrupt representation quality.

**2. Recoverability-Aware Local Fitness with Adaptive Global Audit: Fast lookup exploration with task-discriminability safeguards**

Standard magnitude or gradient criteria ignore whether surviving weights can compensate for removed structures. Drawing on Optimal Brain Compression (OBC), Carve VFM computes the regularized Gram matrix $G = Z^\top Z / n + \lambda I$ for each projection's calibration inputs and scores the conditional damage of removing a structural group $\mathcal{I}$ (an MLP channel, attention head, or $V/O$ coordinate) after optimally refitting the remaining weights:

$$
d(\mathcal{I}) = \operatorname{tr}\!\left(W_{:\mathcal{I}}\left[G_{\mathcal{I}\mathcal{I}}^{-1}\right]^{-1}W_{:\mathcal{I}}^\top\right)
$$

Greedy iterative removal with Schur-complement updates to $G^{-1}$ yields nested removal orders and cumulative damage curves $E_l^{o}(k)$ for every layer and operator ($Q/K$ rotary pairs are ordered separately by their perturbation of calibration attention logits due to their bilinear interaction). During evolutionary search, scoring a candidate architecture $\mathbf{a}$ reduces to an instant additive lookup $\mathcal{Q}_{\mathrm{local}}(\mathbf{a}) = -\sum_l E_l^{o_l}(k_l)$ with zero model construction or forward passes.

Because an additive layer-wise proxy misses cross-layer interactions and downstream class separability, Carve VFM audits a rank-stratified sample of 12 candidates by actually repairing them and evaluating regularized linear probes across repeated stratified splits of the calibration set. If the Spearman correlation between local and held-out rankings drops below 0.35, or if the locally top-ranked candidate suffers more than 0.03 normalized held-out regret, the search deems the local proxy unreliable and switches to held-out accuracy for a capped continuation. In all cases, the final 20 finalists are re-ranked by global held-out accuracy across five splits.

**3. Mergeable Closed-Form Low-Rank Repair: Folding lost outputs into surviving weights with zero inference overhead**

Once Stage 2 selects an architecture, Stage 3 physically slices producer–consumer weight pairs (MLP up/down projections, attention $Q/K/V/O$ projections, and biases) to shrink tensor dimensions. To reconstruct the lost layer output $Y_{\mathcal{I}} = Z_{\mathcal{I}} W_{\mathcal{I}}^\top$ from the surviving activations $Z_{\mathcal{S}}$, Carve VFM solves a ridge regression problem directly in the reduced coordinate space and applies rank-$r$ SVD truncation for regularization:

$$
\Delta W^\star = Y_{\mathcal{I}}^\top Z_{\mathcal{S}}\left(Z_{\mathcal{S}}^\top Z_{\mathcal{S}} + \lambda I\right)^{-1}, \qquad W_{\mathrm{merged}} = W_{\mathcal{S}} + \operatorname{SVD}_r(\Delta W^\star)
$$

Unlike post-hoc compensation methods such as EoRA that attach extra low-rank branches, the low-rank factors exist only during estimation and are immediately added into the carved dense matrix $W_{\mathcal{S}}$, with residual means folded into the existing biases. Under operator $\mathrm{C}$, the bilinear $Q/K$ projections are repaired separately via alternating ridge updates against the original pre-softmax logits, retained only when they lower end-to-end calibration feature error. The resulting model contains no masks, adapters, or sparse kernels and executes as a standard smaller dense transformer.

### Loss & Training
Carve VFM requires no gradient-based backbone retraining during compression. The evolutionary search uses a population of 20 candidates (8 elites), up to 12 generations (early stopping after 4 stagnant generations), and an evaluation cap of 120–200 candidates; continuous retention ratios mutate with $\sigma = 0.08$, attention operators flip with probability 0.18, and crossover swaps complete layer decisions. Closed-form repair uses ridge regularization $\lambda = 10^{-4}$ with truncation rank $r=128$ for DINOv3 ViT-S/B and $r=256$ for MetaCLIP-2 ViT-B and DINOv3 ViT-L.

In the primary frozen-backbone evaluation protocol, a fresh linear head is trained on the full training set for 10 epochs using AdamW (batch size 32, learning rate $10^{-3}$, weight decay $10^{-4}$), averaged over 3 seeds (17, 42, 91). An optional full-fine-tuning variant optimizes the carved backbone end-to-end for 10 epochs without repeating search (backbone learning rate $10^{-5}$, weight decay $10^{-2}$; head learning rate $10^{-3}$). On a single RTX PRO 6000 Blackwell GPU, complete end-to-end task runs (loading, search, repair, and 10-epoch linear probing) average 5.3 minutes for DINOv3 ViT-S/B, 7.6 minutes for MetaCLIP-2 ViT-B, and 16.4 minutes for DINOv3 ViT-L.

## Key Experimental Results

### Main Results
Evaluations span four source backbones (DINOv3 ViT-S/B/L and MetaCLIP-2 ViT-B) across 12 classification benchmarks covering general, fine-grained, texture/scene, and medical domains. The table below summarizes 12-task mean frozen-backbone linear-probing accuracy (%) at mild and tight budgets from Table 1:

| Source Model (Full Size / Acc.) | Budget | BlockDrop | FLAP | CORP | SliceGPT | OSSCAR | SVD-LLM | Carve VFM |
|---|---|---|---|---|---|---|---|---|
| DINOv3 ViT-S/16 (21.6M / 87.2) | 14M | 46.2 | 59.1 | 83.1 | 53.6 | 77.6 | 76.3 | **85.8** |
| DINOv3 ViT-S/16 (21.6M / 87.2) | 6M | 33.8 | 32.7 | 34.2 | 40.5 | 40.7 | 39.7 | **49.5** |
| DINOv3 ViT-B/16 (85.7M / 90.6) | 60M | 52.9 | 77.0 | 87.3 | 88.1 | 88.6 | 89.7 | **90.8** |
| DINOv3 ViT-B/16 (85.7M / 90.6) | 20M | 26.7 | 34.3 | 34.1 | 42.8 | 45.5 | 51.0 | **54.3** |
| MetaCLIP-2 ViT-B/16 (85.8M / 87.9) | 60M | 46.0 | 58.6 | 83.6 | 84.6 | 84.8 | 80.6 | **86.6** |
| MetaCLIP-2 ViT-B/16 (85.8M / 87.9) | 20M | 32.3 | 39.6 | 37.8 | **53.4** | 41.3 | 43.5 | 48.6 |
| DINOv3 ViT-L/16 (303.1M / 91.7) | 200M | 69.3 | 86.6 | 88.8 | 90.2 | 86.2 | **91.7** | **91.7** |
| DINOv3 ViT-L/16 (303.1M / 91.7) | 100M | 37.5 | 51.6 | 59.9 | 77.7 | 66.4 | **84.9** | 83.7 |

Under 10-epoch full fine-tuning, the 14M specialist carved from DINOv3 ViT-S reaches a 12-task macro-average of **88.1%**, outperforming the strongest evaluated native compact model ConvNeXt-Pico (8.5M, 85.8%) by **2.3 percentage points**, as well as PoolFormer-S12 (11.4M, 83.7%) and ResNet-50 (23.5M, 82.0%).

### Ablation Study
To separate the gains of architecture search from closed-form repair, the authors evaluate uniform allocation and FLAP subnetworks with and without the same repair on DINOv3 ViT-S across CIFAR-100, CUB-200, and BloodMNIST (3-task mean accuracy, %):

| Config | 14M Mean | 6M Mean | Note |
|---|---|---|---|
| Uniform (no repair) | 31.7 | 31.5 | uniform pruning without weight reconstruction |
| FLAP (no repair) | 28.2 | 26.6 | FLAP subnetwork without weight reconstruction |
| FLAP + closed-form repair | 63.5 | 36.7 | substantial recovery from adding repair |
| Uniform + closed-form repair | 78.2 | 47.7 | repair supplies the largest baseline lift |
| Carve VFM (full model) | **85.4** | **54.3** | joint search adds +7.2 / +6.6 pp over repaired uniform |

For deployment efficiency, Table 11 benchmarks ViT-L/16 at 224x224 on CPU (AMD EPYC 9754, FP32, batch 16) and GPU (RTX PRO 6000 Blackwell, BF16, batch 64):

| Model & Budget | GFLOPs | CPU Throughput (img/s) | GPU Throughput (img/s) | GPU Batch-1 Lat. (ms) | GPU Peak Mem. (MiB) |
|---|---|---|---|---|---|
| ViT-L/16 (303.1M Full) | 125.68 | 7.4 | 1371 | **10.06** | 934 |
| SVD-LLM (200M) | 84.17 | 9.3 | 1026 | 13.24 | 738 |
| Carve VFM (200M) | 83.49 | 14.2 | 1722 | 10.82 | 689 |
| SVD-LLM (100M) | 43.96 | 10.4 | 1533 | 13.43 | 546 |
| Carve VFM (100M) | **42.87** | **23.4** | **2708** | 10.85 | **454** |

### Key Findings
- **Repair provides the base, search unlocks the ceiling**: Adding closed-form repair lifts 14M uniform pruning from 31.7% to 78.2%, while joint capacity and operator search adds another +7.2 pp (to 85.4%), confirming that searching for recoverable subnetworks beats post-hoc repair alone.
- **Global auditing matters more under tight budgets and larger backbones**: The adaptive audit switched from local recoverability to global held-out accuracy in 26% of mild and 51% of tight DINOv3 ViT-S/B runs, rising to 79% for MetaCLIP-2 and 89% for ViT-L, showing where additive local proxies lose ranking fidelity.
- **Consistent task-dependent structural patterns**: Texture/scene and fine-grained tasks retain substantially more early-layer MLP capacity to preserve low-level cues, whereas medical benchmarks stay close to uniform allocations. Across all domains, most parameter savings come from MLP pruning, while early attention layers rarely drop whole heads and instead favor column pruning (operator $\mathrm{C}$).
- **Dense narrowing beats low-rank factorization in real hardware throughput**: Even where SVD-LLM edges out Carve VFM in accuracy at ViT-L 100M (84.9% vs. 83.7%), splitting each projection into two serial low-rank operations slows execution; at matched budgets, Carve VFM delivers 1.5–2.3x higher CPU throughput, 1.4–1.8x higher GPU throughput, and 7–17% lower GPU memory.

## Highlights & Insights
- **Integrating recoverability directly into subnetwork search**: Rather than pruning by local importance and patching errors afterward, Carve VFM precomputes OBC conditional-refit damage curves as instant lookup tables, steering evolutionary search toward structures whose lost behavior can be faithfully reconstructed.
- **Adaptive local-to-global gating via rank-stratified auditing**: Auditing just 12 candidates with Spearman rank correlation and normalized regret reliably detects when a cheap local proxy breaks down, keeping search at minutes scale while preserving accuracy under aggressive compression; this gating design transfers cleanly to LLM pruning or mixed-precision quantization search.
- **Zero-overhead mergeable low-rank repair**: Solving truncated-SVD ridge regression directly in the carved coordinate space provides low-rank regularization against small-sample overfitting while folding cleanly back into a single smaller dense weight matrix at inference time.

## Limitations & Future Work
- **Scope limited to labeled image classification**: All experiments use 224x224 classification benchmarks and 512 labeled calibration samples per task; extending the framework to dense prediction (detection/segmentation), multimodal VLMs, and unlabeled self-supervised calibration remains open.
- **Extreme-budget degradation and batch-1 GPU latency**: At very tight budgets (e.g., 6M ViT-S), frozen-backbone accuracy on fine-grained datasets still drops sharply (18.5% on CUB, 10.2% on Cars) with high cross-seed variance. Moreover, despite 1.3–2.0x higher batched GPU throughput, batch-1 GPU latency increases by 6.5%–7.9% over full ViT-L (10.71–10.85 ms vs. 10.06 ms), highlighting a gap between batched throughput and single-image latency.
- **Capacity-dependent fine-tuning gains and compression overhead**: Under full fine-tuning, the 10M carved specialist (82.9%) trails smaller native architectures like ConvNeXt-Pico (8.5M, 85.8%), showing that carving does not dominate native compact models at every budget. Additionally, the 5–16 minute per-task compression cost exceeds one-shot heuristic baselines and must be amortized over deployment workloads.

## Related Work & Insights
- **vs CORP / FLAP / OSSCAR**: These training-free or one-shot structured pruning methods largely separate structure selection from recovery and do not jointly search per-layer capacity allocations alongside whole-head versus intra-head attention pruning; Carve VFM unifies these axes and outperforms all evaluated dense structured-pruning baselines in 7 of 8 source–budget settings.
- **vs SVD-LLM / SliceGPT**: SVD-LLM factorizes projections into serial low-rank pairs and stays competitive in accuracy at ViT-L 100M (84.9% vs. 83.7%), but incurs substantial throughput and memory penalties relative to dense narrowing. SliceGPT removes residual-stream dimensions via orthogonal rotations and outperforms Carve VFM on MetaCLIP-2 20M (53.4% vs. 48.6%), yet suffers steep drops on fine-grained DINOv3 tasks.
- **vs EoRA**: EoRA similarly fits low-rank corrections on calibration data to compensate pruning error, but applies them strictly post-hoc as separate inference branches; Carve VFM embeds recoverability into architecture search and merges the low-rank correction directly into the carved dense weights.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively unifies layer-wise allocation, dual attention operators, OBC-based recoverability lookup, adaptive global auditing, and mergeable low-rank repair into a single training-free pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluates four VFM backbones, 12 diverse benchmarks, multiple budgets, full fine-tuning against native compact models, and real CPU/GPU deployment metrics, while transparently reporting failure cases and latency caveats.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem framing around allocation, recoverability, and evaluation gaps, with crisp derivations and well-documented appendix protocols.
- Value: ⭐⭐⭐⭐☆ Extracts hardware-friendly dense task specialists from general VFMs in minutes on one GPU without backbone retraining, offering high practical value for vision deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] PRISM: Synergizing Vision Foundation Models via Self-Organized Expert Specialization](../../ICML2026/model_compression/prism_synergizing_vision_foundation_models_via_self-organized_expert_specializat.md)
- [\[ICLR 2026\] Vulcan: Tailoring Compact Class-Specific Vision Transformers for Edge Intelligence](../../ICLR2026/model_compression/vulcan_crafting_compact_class-specific_vision_transformers_for_edge_intelligence.md)
- [\[ICLR 2026\] Adaptive Nonlinear Compression for Large Foundation Models](../../ICLR2026/model_compression/adaptive_nonlinear_compression_for_large_foundation_models.md)
- [\[ICML 2026\] End-to-End Compression for Tabular Foundation Models](../../ICML2026/model_compression/end-to-end_compression_for_tabular_foundation_models.md)
- [\[ICLR 2026\] UNITE: Universal Knowledge Integration from Task-Specific Experts](../../ICLR2026/model_compression/unite_universal_knowledge_integration_from_task-specific_experts.md)

</div>

<!-- RELATED:END -->
