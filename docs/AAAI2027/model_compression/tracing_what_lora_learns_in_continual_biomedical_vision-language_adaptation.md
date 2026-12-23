---
title: >-
  [Paper Note] Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation
description: >-
  [AAAI 2027][Medical Imaging][Continual Learning] LoRA Residual Memory preserves internal corrections and reaches 78.62% final average accuracy on an eight-task QuiltNet-B/32 image classification stream.
tags:
  - AAAI 2027
  - Medical Imaging
  - Continual Learning
  - Low-Rank Adaptation
  - Residual Memory
content_hash: f623f194aad615eb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation/) for clean math rendering, diagrams, and cross-venue search.

# Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.07248](https://arxiv.org/abs/2612.07248)  
**Area**: Model Compression  
**Keywords**: continual learning, low-rank adaptation, residual memory, vision-language models  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation/](https://en.papernotes.org/AAAI2027/model_compression/tracing_what_lora_learns_in_continual_biomedical_vision-language_adaptation/)  

## TL;DR

LoRA Residual Memory (LRM) uses class-level activation–residual pairs to preserve the response of a shared visual LoRA at historical representative points and stabilizes pre-update representations on incoming tasks, reaching 78.62% final average accuracy across five orders of the eight-task QuiltNet-B/32 stream.

## Background & Motivation

A vision-language model (VLM) can use one image encoder across public medical imaging datasets and classify images against class text prototypes. The difficulty arises when tasks arrive sequentially and old training images are no longer available. Updating a shared low-rank adapter directly on the new task can change visual features that earlier tasks depend on, while retaining separate prompt modules or adapters can cause adaptation state to grow with each task.

Methods such as InfLoRA and KeepLoRA constrain update directions to limit interference with subspaces occupied by historical features, but they do not directly supervise the target residual at an old input. Knowing the directions in which the old model responded is not the same as knowing what it produced there. Conversely, aligning final embeddings on new images to their pre-update values only covers the current data distribution; it cannot substitute for internal reference points from earlier tasks.

**Core idea: remember the correction the adapter made at a representative activation, rather than storing old images, an entire previous model, or just the LoRA parameters.**

## Method

### Overall Architecture

Labeled image tasks arrive in sequence. Each stage inherits the same shared Q/V LoRA and updates it with current-task labels and existing class-level summaries. Dual-Support Optimization constrains historical residuals and pre-update features on current images; Residual Calibration then attempts to reduce any remaining mismatch at old representative points, and Class-Level Memory Recording summarizes the accepted model for the next stage. At inference, the model neither queries the memory nor routes among adapters. It encodes the image with the accepted shared adapter and scores the fixed text prototypes of the known task.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current images and labels<br/>Inherited adapter"] --> B["Shared Q/V LoRA"]
    B --> C["Dual-Support Optimization"]
    M["Existing class-level memory"] --> C
    C --> D["Residual Calibration"]
    M --> D
    D --> E["Class-Level Memory Recording"]
    E -->|Next stage| M
    D -->|Accepted adapter| F["Test image → class scores<br/>Fixed within-task prototypes"]
```

### Key Designs

**1. Shared Q/V LoRA: define the object of preservation as a within-layer map**

The original visual backbone and text encoder are frozen. Low-rank corrections are added only to the query (Q) and value (V) projections of the final four visual blocks; the key projection is unchanged. Within each block, one down-projection $A_\ell$ feeds separate up-projections for the query and value corrections. Stacking the two outputs gives the adapter's internal input–output relation:

$$
\delta_{\ell,\theta}(h)=G_{\ell,\theta}h,
\qquad
G_{\ell,\theta}=s\begin{bmatrix}B^q_\ell\\B^v_\ell\end{bmatrix}A_\ell.
$$

Here $h$ is the token activation entering the block's projections, and $s$ is a fixed scale. The shared down-projection limits the joint map to rank at most $r$. At the same activation, the frozen projections do not change, so matching the residual is equivalent to matching the adapted Q/V projection outputs. This differs from limiting how much each low-rank factor can move: the correction entering attention is produced by their product.

**2. Dual-Support Optimization: match internal responses on old tasks and stabilize final embeddings on the new task**

LRM recomputes the current LoRA's Q/V residual at each historical representative activation and uses its stored historical residual as the fixed target. The error is squared Euclidean distance on the joint residual, averaged first over classes and both token types within each historical task and adapted block, then equally across tasks and blocks. This prevents a task with more classes from dominating simply because it has more entries. Historical support directly supervises the value of the within-layer map at a given input, without rerunning the visual encoder on historical images.

Current support matches representations at a different location. Before optimization, the inherited model computes normalized visual embeddings for all current training images. Training matches these fixed embeddings to the updated embeddings of the same images using squared Euclidean distance. The cache is discarded at the end of the stage, and no teacher copy is retained. This constraint can limit abrupt feature changes on the new inputs, but says nothing by itself about responses at old representative points. The prototype classification loss drives the changes required by the new labels.

**3. Residual Calibration: correct remaining mismatches at historical representative points after optimization**

An exponential moving average (EMA) of the LoRA factors is updated at each optimization step. At the end, the averaged factors replace the last-step factors. When historical memory exists, the method stacks the old activations and residuals as rows of $H_\ell$ and $V_\ell$ for each block. Starting from the joint EMA map $\widetilde G_{\ell,t}$, it seeks a matrix that stays close to the current map while also fitting the old residuals:

$$
\min_G \;\lVert G-\widetilde G_{\ell,t}\rVert_F^2
+\frac{\gamma}{N_{\mathrm{mem}}}\lVert H_\ell G^\top-V_\ell\rVert_F^2.
$$

$N_{\mathrm{mem}}$ is the number of historical pairs for the block. The rank-unconstrained problem has a unique solution, which truncated singular value decomposition (SVD) converts back into a shared Q/V LoRA of rank at most $r$. Truncation guarantees proximity to the unconstrained solution in Frobenius norm, not a better historical fit. The method therefore measures memory error again and accepts the candidate only if its error is no greater than the EMA map's; otherwise it keeps the EMA factors. The acceptance criterion protects measured memory error, not test accuracy or current-task representations.

**4. Class-Level Memory Recording: use two mean token activations to capture the stage's corrections**

The accepted model extracts activations from the training set. For each class and adapted block, the method averages CLS token activations across images and separately averages patch token activations across images and spatial locations. It computes the joint Q/V residual at each of these representative activations and stores the activation and residual together as fixed FP16 training state. Using class means keeps the entry count independent of the number of images per class, but collapses distinct activation patterns within the class.

Proposition 1 explains when this approximation is informative. For the same historical token, the local bound on Q/V projection drift has three parts: residual mismatch at the representative point, the distance from the historical activation to its representative (scaled by the sum of the two residual maps' spectral norms), and the change in block input across stages (scaled by the sum of the frozen projection and current residual map's spectral norms). LRM directly optimizes the first term. Even zero mismatch does not imply good coverage or stable upstream activations. Before the first adapted block, the network is frozen, so the upstream term vanishes there. The supplement separates FP16 storage and residual evaluation errors; its cross-block and classification-margin results require additional local sensitivity and Lipschitz assumptions.

### Loss & Training

Each fixed class text prototype uses five templates: one task-specific and four shared. Individual text embeddings are normalized, averaged, then normalized again. The model divides cosine similarities between the image embedding and the text prototypes by temperature $\tau=0.01$ and applies cross-entropy over the current class set. The objective also includes current embedding matching with weight $2$ and historical residual matching with weight $0.25$; both terms are inactive on the first task.

The basic matched setup uses Adam, batch size 32, 7 epochs per task, learning rate $10^{-3}$, weight decay $10^{-4}$, EMA decay 0.9, and calibration strength $\gamma=0.1$. The last four blocks use token width 768, rank 32, and scale 1, for 294,912 trainable parameters. Only the adapter parameter count and inference architecture are fixed, not the training storage. For 45 classes across four blocks, historical memory occupies 1.58 MiB. The supplement reports a separate peak of 1.95 MiB for the current-task feature cache, which is not persistent state.

## Key Experimental Results

### Main Results

The public static benchmark comprises 7 MedMNIST+ image tasks and PatchCamelyon (PCam). The study uses official partitions capped at 2,000 images each by class-stratified sampling, with PCam partitions remaining slide-disjoint. Both backbones are compared over five eight-task orders with paired seeds 42–46 per order. Recent baselines retain their own adaptation structures, so the common backbone and data protocol do not imply matched parameter counts or computation.

Let $A_{t,d}$ be the accuracy on task $d$ after stage $t$. Final average accuracy weights all tasks equally at the final stage. Average backward transfer (BWT) averages the final accuracy minus the acquisition-stage accuracy over old tasks. Average forgetting (AF) instead subtracts the final accuracy from the best pre-final accuracy for each old task. The table draws from the paper's Table 2. Accuracy is in percent and changes are in percentage points; the reported uncertainty is sample standard deviation over five order means, not over the five seeds of one order.

| QuiltNet-B/32, eight tasks | Final average accuracy (%) | BWT (pp) | AF (pp) | Additional resident parameters | Persistent auxiliary state |
|---|---:|---:|---:|---:|---:|
| Frozen | 24.06 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0 | 0 |
| Unconstrained | 52.19 ± 3.19 | −32.79 ± 3.73 | 32.93 ± 3.82 | 0.295M | 0 |
| Pooled latent replay | 71.05 ± 1.43 | −11.35 ± 1.68 | 11.75 ± 1.82 | 0.295M | 1.55 MiB |
| InfLoRA | 75.94 ± 1.67 | −3.65 ± 1.20 | 3.95 ± 1.15 | 2.212M | 7.82 MiB |
| KeepLoRA | 76.55 ± 0.47 | −3.14 ± 1.09 | 3.67 ± 0.97 | 0 | 17.28 MiB |
| LRM | 78.62 ± 0.80 | −2.81 ± 0.52 | 3.20 ± 0.62 | 0.295M | 1.58 MiB |
| Offline Joint | 80.12 ± 0.41 | — | — | 0.295M | 0 |

In the eight-task QuiltNet-B/32 comparison, LRM has the highest final average accuracy among continual methods in all five orders and exceeds KeepLoRA by 2.07 percentage points across orders. Frozen's zero forgetting reflects the absence of updates, not successful adaptation. Offline Joint accesses all training sets simultaneously and has a different training budget; it is a joint-data reference. On BiomedCLIP, LRM and KeepLoRA reach eight-task means of 75.96% and 75.88%, respectively, and averages across stages 5, 7, and 8 of 78.55% and 77.73% (paper Table 4). The earlier stages align stream positions, not fixed task subsets across orders.

### Ablation Study

The first four BiomedCLIP rows form a two-factor comparison with EMA on and calibration off. Each stage column reports mean ± sample standard deviation across five order means; the rightmost column averages accuracy across the three stages (paper Table 5).

| Config | Historical support | Current support | EMA | Calibration | Stage 5 (%) | Stage 7 (%) | Stage 8 (%) | Stage mean (%) |
|---|---|---|---|---|---:|---:|---:|---:|
| None | No | No | Yes | No | 76.57 ± 4.58 | 69.90 ± 3.92 | 63.78 ± 1.14 | 70.08 |
| Current | No | Yes | Yes | No | 79.75 ± 2.75 | 73.73 ± 3.42 | 69.93 ± 1.63 | 74.47 |
| Historical | Yes | No | Yes | No | 80.02 ± 3.06 | 75.99 ± 2.08 | 73.27 ± 0.68 | 76.43 |
| Dual | Yes | Yes | Yes | No | 81.10 ± 2.35 | 77.75 ± 2.24 | 75.14 ± 0.90 | 78.00 |
| No EMA | Yes | Yes | No | Yes | 81.11 ± 2.27 | 77.85 ± 2.33 | 75.64 ± 0.95 | 78.20 |
| Full LRM | Yes | Yes | Yes | Yes | 81.48 ± 2.36 | 78.21 ± 2.42 | 75.96 ± 0.72 | 78.55 |

### Key Findings

- Historical support alone gains more on longer streams. At stage 8 it improves on None by 9.49 percentage points, versus 6.15 points for current support alone. Dual support adds another 1.87 points over the stronger single support.
- At stage 8, Full LRM is 0.82 percentage points above Dual and 0.32 points above No EMA. These are descriptive differences between means for the tested configurations; they do not show that every order benefits.
- A held-out post-training diagnostic based on 140 historical-task/later-stage observations found a Pearson correlation of 0.67 between residual drift and forgetting, with a seed-cluster bootstrap 95% interval of [0.46, 0.81] (main-text mechanism analysis and supplementary Figure 1). The association alone does not establish causality.

## Highlights & Insights

- A fixed representative activation and its paired output provide complementary information. Instead of recording only the input direction, researchers can ask how much the adapter's response changed at the same input.
- Calibration separates the full matrix that can fit memory from the low-rank map that can be folded back into the shared adapter. Remeasuring after truncation prevents accepting a poor candidate just because the unconstrained solution was better.
- The local drift bound suggests where to look next. If mismatch at the stored point is already low, examine representative coverage and upstream activations before further increasing the residual loss weight.

## Limitations & Future Work

- Known task identity and candidate classes are evaluation conditions, not learned abilities. The results do not extend to unlabeled or class-incremental settings, and shifts between public static benchmark sources do not validate cross-hospital generalization.
- Persistent memory grows with the number of classes and adapted blocks; class-mean summaries are not a privacy guarantee. For multimodal within-class features, a follow-up could compare multiple representatives with one mean under the same byte budget, measuring both coverage error and forgetting.
- The local bound gives no end-to-end forgetting guarantee. Analysis of final predictions could report each layer's input drift, distance to representatives, and test-sample classification margins instead of just average residual mismatch.

## Related Work & Insights

- **vs KeepLoRA / InfLoRA**: These methods select update subspaces to reduce interference; LRM directly fits original residuals at historical inputs. Smaller mismatch at a representative point tightens the local bound only if the other drift terms do not grow.
- **vs LwF**: LwF matches teacher outputs on new samples. LRM's current support also stabilizes outputs on new samples, but caches references once and adds persistent historical pairs for old-task internal supervision.
- **vs FRCL / FROMP**: These methods preserve predictive functions on historical support, whereas LRM targets the internal Q/V correction. That makes it easier to locate what changed in the adapter, but the constraint is more local.

## Rating

- Novelty: 4/5. Class-level input–residual pairing distinguishes internal behavior from parameter constraints.
- Experimental Thoroughness: 4/5. Two backbones, multiple orders, and paired ablations provide good coverage within static, task-aware evaluation.
- Writing Quality: 4/5. The paper clearly distinguishes training state, inference architecture, and local drift.
- Value: 4/5. The study offers a way to diagnose and constrain forgetting in shared visual adapters.
