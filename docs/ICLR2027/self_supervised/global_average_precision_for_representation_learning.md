---
title: >-
  [Paper Note] Global Average Precision for Representation Learning
description: >-
  [ICLR 2027][Self-Supervised Learning][Global Average Precision] Proposes gSAP, a smooth differentiable surrogate of global Average Precision with negative dropping that serves as a drop-in replacement for InfoNCE and per-query ranking losses, improving cross-query similarity consistency and representation quality across metric learning, cross-modal alignment, and self-supervised pretraining.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - Global Average Precision
  - Surrogate Ranking Loss
  - Contrastive Learning
date: 2026-12-19
content_hash: c884d1f1937435a7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/) for clean math rendering, diagrams, and cross-venue search.

# Global Average Precision for Representation Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.09863](https://arxiv.org/abs/2610.09863)  
**OpenReview**: [https://openreview.net/forum?id=AsDkLi7mAk](https://openreview.net/forum?id=AsDkLi7mAk)  
**Area**: Self-Supervised Learning  
**Keywords**: Global Average Precision, Representation Learning, Surrogate Ranking Loss, Cross-Query Consistency, Contrastive Learning  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/](https://en.papernotes.org/ICLR2027/self_supervised/global_average_precision_for_representation_learning/)  

## TL;DR
This paper introduces gSAP, a differentiable smooth surrogate of global Average Precision (gAP) paired with negative dropping, which drops directly into existing supervised metric learning, cross-modal alignment, and self-supervised pretraining recipes to outperform InfoNCE, SigLIP, and per-query AP surrogates on both global-threshold retrieval and general representation quality.

## Background & Motivation
Standard retrieval metrics such as mean Average Precision (mAP) and Recall@k, along with dominant representation learning objectives like InfoNCE, Smooth-AP (mSAP), and RS@k, evaluate and optimize each query in isolation. Because these objectives depend only on within-query orderings (or per-row/column softmax normalizations), they are invariant to per-query monotonic transformations or offsets of similarity scores. In real-world systems that operate under a single universal decision threshold—such as copy detection, open-set animal re-identification, or retrieval with distractor queries—uncalibrated similarity scales across queries cause positive pairs from one query to fall below negative pairs from another, degrading global precision and recall even when per-query mAP is high.

Global Average Precision (gAP) resolves this blind spot by aggregating all query-candidate pairs into a single ranked list and computing one AP over the entire matrix, thereby capturing both within-query ranking quality and cross-query similarity consistency. Despite its adoption in detection-style retrieval benchmarks, gAP has rarely been used as a training loss for two reasons: sorting is discrete and non-differentiable—where sharp, low-temperature sigmoid surrogates typically suffer from vanishing gradients—and ranking all pairs jointly incurs quadratic computational and memory overhead in batch size.

The authors observe that flattening the full similarity matrix into a single global ranking unexpectedly resolves the classic fidelity-versus-gradient trade-off of smooth AP surrogates: comparing each positive against every pair in the batch rather than only its own row increases the number of comparisons by orders of magnitude, leaving plenty of unsaturated pairs to carry gradients even at very low temperatures. **Core idea: formulate gSAP, a smooth differentiable surrogate of gAP that takes the exact same similarity matrix and binary relevance mask as InfoNCE, and pair it with negative dropping of the lowest negative similarities so it scales to large batches as a universal, modality-agnostic loss.**

## Method

### Overall Architecture
gSAP is a drop-in objective agnostic to encoder architecture, input modality, and supervision source. Given a training batch of size $B$, a unimodal encoder or dual cross-modal encoders produce $\ell_2$-normalized embeddings, forming a $B \times B$ cosine similarity matrix $S^{\mathcal{B}}$ and a matching binary relevance matrix $Y^{\mathcal{B}}$ (same-class labels for metric learning, diagonal aligned pairs for image-text/audio-text learning, or augmented views of the same instance for self-supervised learning, with diagonal self-matches removed in unimodal tasks). Rather than scoring rows independently, gSAP flattens $S^{\mathcal{B}}$ and $Y^{\mathcal{B}}$ into 1D vectors, optionally prunes the lowest-scoring negative similarities to save memory, and optimizes the smooth AP surrogate over the resulting global list. Because the contribution is a concise loss formulation and theoretical analysis rather than a multi-stage network pipeline, the key mechanisms are detailed below.

### Key Designs

**1. Global Smooth Average Precision (gSAP): enforcing cross-query consistency while surviving low temperatures**

Per-query smooth AP losses (mSAP) compute a smooth AP per row and average across queries, leaving the relative interleaving of similarities from different queries unconstrained. gSAP applies the row-wise flattening operator $\operatorname{vec}(\cdot)$ to both the similarity matrix $S$ and binary label matrix $Y$, then computes a single smooth AP over all pairs using the temperature-scaled sigmoid step surrogate $\tilde{h}(\Delta s) = \sigma(\Delta s / \tau)$:

$$\mathcal{L}_{\text{gSAP}} = 1 - \widetilde{\mathrm{AP}}\!\left(\operatorname{vec}(S), \operatorname{vec}(Y)\right), \quad \widetilde{\mathrm{P}}_i(\mathbf{s}, \mathbf{y}) = \frac{\sum_{j \in \mathcal{P}(\mathbf{y})} \sigma\!\left((s_j - s_i)/\tau\right)}{\sum_{j \in \Omega} \sigma\!\left((s_j - s_i)/\tau\right)}$$

Beyond directly penalizing cross-query similarity overlap, global ranking unlocks a much sharper operating regime. In single-batch overfitting diagnostics, lowering $\tau$ improves approximation fidelity to the exact step function but saturates most sigmoid comparisons ($|\Delta s|/\tau \ge 4$). Although the *fraction* of unsaturated comparisons is nearly identical for mSAP and gSAP at any $\tau$, the *total* number of comparisons per positive differs by roughly a factor of $B$ ($B-2 \approx 10^3$ per row for mSAP versus $B(B-1) \approx 10^6$ across the batch for gSAP). At $\tau = 10^{-4}$, an mSAP positive averages fewer than one unsaturated comparison and stalls, whereas a gSAP positive retains over 150 unsaturated comparisons, keeping gradients alive in the near-exact approximation regime.

**2. Negative Dropping: scaling quadratic global ranking to large batches**

Evaluating gSAP over all flattened pairs scales linearly with the number of matrix entries, which is quadratic in batch size $B$ and dominated by easy negatives whose similarities lie far below the positives. To remove this memory bottleneck, gSAP discards the bottom fraction $\alpha \in [0\%, 100\%)$ of negative similarities (along with their labels) from the flattened vectors before computing the loss, while retaining all positives and the hardest negatives.

Inspecting the batch Precision-Recall curve shows that dropping up to 90% of the lowest negative similarities perturbs only the low-precision tail and leaves the high-precision region virtually intact, focusing optimization on ranking-violating negatives. Empirically on SOP, dropping 99% to 99.9% of negatives reduces their count by up to three orders of magnitude with negligible loss in gAP, while freeing enough GPU memory to increase batch size (e.g., from 1,000 to 7,000 on SOP or from 2,304 to 4,096 in CLIP fine-tuning), which yields net performance gains.

**3. Orbit Decomposition into Ranking Ceiling and Consistency Efficiency: isolating why gSAP wins**

To separate per-query ranking quality from cross-query calibration rigorously, the authors define the orbit of a similarity matrix $S$ under the group $G$ of independent strictly increasing per-row bijections. Any per-query metric (mAP, Recall@k) is constant on an orbit, whereas gAP varies with how rows interleave. Letting the ceiling $C(S, Y)$ denote the maximum gAP achievable on the orbit (computed via block-density merging with pool-adjacent-violators and tightly bounded from above) and defining efficiency $\mathrm{eff} = \mathrm{gAP}/C$, the gAP difference between any two models decomposes exactly into a ranking term and a consistency term:

$$\Delta \mathrm{gAP} = \underbrace{\overline{\mathrm{eff}}\,\Delta C}_{\text{ranking}} + \underbrace{\overline{C}\,\Delta \mathrm{eff}}_{\text{consistency}}$$

Applying this decomposition on SOP and iNaturalist reveals that gSAP, mSAP, and RS@k achieve nearly identical ceilings $C$ (within 0.6 points), proving that gSAP's advantage over per-query ranking losses comes almost entirely from higher cross-query consistency efficiency $\mathrm{eff}$ at zero cost to per-query ranking.

### Loss & Training
gSAP replaces only the loss function inside standard recipes while keeping architectures, augmentations, and schedules intact:
- **Cross-modal alignment (CLIP / CLAP)**: Fine-tunes OpenAI CLIP ViT-B/32 (plus ViT-B/16 and LAION-400M ViT-B/32) on CC12M for 5 epochs in OpenCLIP using AdamW, lr $10^{-5}$, global batch size 2,304 (4,096 with $\alpha=95\%$ negative dropping), learnable logit scale initialized at 100, and $\tau=10^{-3}$. Audio-language fine-tunes LAION-CLAP (HTS-AT + RoBERTa) on AudioCaps for 10 epochs (batch size 1,024).
- **Self-supervised pretraining (MoCo v3 / CLMR)**: Follows the official 300-epoch MoCo v3 ImageNet-1k recipe (ViT-S/16 and ViT-B/16, batch size 4,096, lr $4 \times 10^{-3}$) with InfoNCE replaced by gSAP ($\tau=0.2$), and follows CLMR on MagnaTagATune ($\tau=0.05$) for audio SSL.
- **Metric learning & distractor-query benchmarks**: Fine-tunes DINOv3 ViT-S/16 for 100 epochs (batch size 1,000, dim 512) and ResNet50 / ViT-B/16 for 200 epochs (batch size 4,000, $\alpha=95\%$) on SOP and iNaturalist; distractor-query tasks (DISC21, Met, ILIAS, WildlifeReID-10k) default to batch size 4,096, $\tau=0.001$, and $\alpha=90\%$.

## Key Experimental Results

### Main Results

The table below summarizes zero-shot image-text retrieval (Table 1, OpenAI CLIP ViT-B/32 fine-tuned 5 epochs on CC12M) and supervised metric learning (Table 5, DINOv3 ViT-S/16 fine-tuned without negative dropping):

| Task / Dataset | Metric | Pretrained | InfoNCE / mSAP | SigLIP / RS@k | gSAP (Ours) |
|---|---|---|---|---|---|
| Flickr8k (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 31.0 / 65.0 / 79.2 | 41.3 / 71.9 / 85.5 | 43.2 / 72.5 / 86.0 | **45.1** / **73.2** / **86.7** |
| Flickr30k (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 45.3 / 68.7 / 82.9 | 56.1 / 75.1 / 87.6 | 58.5 / 76.3 / 88.5 | **59.7** / **76.6** / **88.9** |
| MS COCO (CLIP) | gAP / mAP (t→i) / R@5 (t→i) | 13.1 / 42.1 / 55.0 | 18.7 / 49.6 / 63.6 | 19.4 / 50.6 / 64.7 | **21.4** / **51.3** / **65.3** |
| SOP (DINOv3) | R@1 / mAP / gAP | — | 86.9 / 72.9 / 57.0 (mSAP) | 86.7 / 72.5 / 56.7 (RS@k) | 86.8 / **72.9** / **58.9** |
| iNaturalist (DINOv3) | R@1 / mAP / gAP | — | 81.3 / 45.4 / 27.8 (mSAP) | 81.0 / 44.5 / 26.6 (RS@k) | **81.5** / **45.5** / **31.6** |

In self-supervised pretraining with MoCo v3 (Table 4), swapping InfoNCE for gSAP lifts frozen-backbone $k$NN top-1 accuracy for ViT-S by +2.5 on ImageNet-1k (68.4→70.9), +3.9 on OOD (31.5→35.4), +4.5 on 10 transfer datasets (61.0→65.5), and +5.3 on ImageNet-C corruptions (39.4→44.7), while ViT-B linear-probe transfer rises from 74.8 to 77.8 (+3.0), led by fine-grained benchmarks (e.g., Stanford Cars LP jumping from 49.9 to 64.3). Across four distractor-query benchmarks (Table 8), gSAP achieves the highest gAP on DISC21 (55.9 vs. 54.5), Met (62.8 vs. 58.3), ILIAS (8.7 vs. 7.4), and WildlifeReID-10k (80.9 vs. 80.2), with the smallest relative gAP drop when distractors are added (e.g., 14.0% vs. 20.1% for mSAP on Met).

### Ablation Study

The table combines universal-threshold evaluation (Table 6, selecting a single threshold on fitting classes and applying it to held-out evaluation classes) with the negative dropping rate sweep on SOP (Table M, DINOv3):

| Study | Config | Primary Metric 1 | Primary Metric 2 | Note |
|---|---|---|---|---|
| Single threshold (SOP) | RS@k / mSAP | F1g: 57.5 / 57.6 | R@P90: 18.3 / 18.7 | Comparable per-query F1q (75.8 / 76.2) |
| Single threshold (SOP) | gSAP | F1g: **59.3** | R@P90: **21.0** | +12% more matches at 90% precision vs. mSAP |
| Single threshold (iNaturalist) | RS@k / mSAP | F1g: 35.8 / 36.6 | R@P90: 0.6 / 0.7 | Comparable per-query F1q (47.7 / 48.5) |
| Single threshold (iNaturalist) | gSAP | F1g: **38.3** | R@P90: **3.0** | **>4x** more matches at 90% precision vs. mSAP |
| Negative dropping (SOP) | $\alpha=0\%$, B=1,000 | gAP: 58.9 | mAP / R@1: 72.9 / 86.8 | Full 1M negative pairs |
| Negative dropping (SOP) | $\alpha=99\%$, B=1,000 | gAP: 59.0 | mAP / R@1: 72.8 / 86.6 | 10k negatives kept; no gAP drop |
| Negative dropping (SOP) | $\alpha=99.9\%$, B=1,000 | gAP: 58.0 | mAP / R@1: 71.9 / 86.1 | 1k negatives kept; modest drop |
| Negative dropping (SOP) | $\alpha=99.99\%$, B=1,000 | gAP: 48.0 | mAP / R@1: 62.5 / 81.0 | Too few negatives (100) degrades training |
| Negative dropping (SOP) | $\alpha=99\%$, B=7,000 | gAP: **60.0** | mAP / R@1: 72.8 / **87.1** | Larger batch on same GPU gains +1.1 gAP |

### Key Findings
- **Global thresholding exposes the true cost of inconsistent scales**: In Table 6, RS@k, mSAP, and gSAP perform almost identically when each query gets its own oracle threshold (F1q), yet gSAP pulls sharply ahead under a single shared threshold (F1g and R@P90) because its per-query optimal thresholds cluster tightly around the global threshold.
- **Gains stem from global ranking, not the specific AP approximation**: Replacing Smooth-AP with SoftBin, BlackBox, or ROADMAP (Table L) shows that converting *any* AP approximation from per-query mAP to global gAP consistently boosts gAP on both SOP and iNaturalist while maintaining mAP and R@1.
- **No extra scale regularizers or huge batches needed**: Adding cross-query regularizers such as TCM or KoLeo on top of gSAP (Table K) yields no benefit or hurts gAP, indicating gSAP already calibrates similarity scales end to end. In CLIP batch-size ablations (Figure A), gSAP at batch size 512 already outperforms InfoNCE trained at 4x larger batch size on Flickr30k and MS COCO.
- **Post-hoc score normalization is not a universal fix**: On DISC21, score normalization (SN) narrows but does not close the gAP gap between mSAP and gSAP (68.0 vs. 68.5); on ILIAS (Table Q), SN actually lowers gAP with distractors across all losses and backbones.

## Highlights & Insights
- **Flattening the similarity matrix solves two problems at once**: Changing per-row smooth AP to global flattened smooth AP is a minimal code change, yet it simultaneously enforces cross-query score consistency and multiplies the number of comparisons per positive by $\sim B$. That larger comparison pool keeps gradients alive at $\tau = 10^{-4}$, resolving the long-standing trade-off between AP surrogate sharpness and vanishing gradients.
- **First ranking loss to replace InfoNCE in CLIP-style and self-supervised pretraining**: By requiring only a similarity matrix and binary relevance mask—and scaling via 90%–99% negative dropping—gSAP moves ranking surrogates beyond supervised retrieval into vision-language, audio-language, and label-free visual/audio pretraining, improving zero-shot classification and fine-grained transfer.
- **Reusable diagnostic lens via orbit ceiling and efficiency**: Decomposing $\mathrm{gAP} = \mathrm{eff} \cdot C$ gives practitioners a clean way to audit whether an embedding model fails due to poor per-query ranking or poor cross-query calibration; this diagnostic transfers directly to dense retrieval thresholding in RAG, open-set recognition, and multimodal reranking.

## Limitations & Future Work
- **Quadratic pairwise construction at extreme batch scales**: Although negative dropping reduces loss memory and sorting cost, forming the full $B \times B$ similarity matrix and gathering embeddings across devices still scales quadratically with batch size; chunked distributed formulations (akin to SigLIP) remain an important systems direction for tens-of-thousands batch pretraining.
- **Unrealized consistency headroom**: The theoretical analysis in Appendix E (Table T) shows that even gSAP realizes only 71.8% of the orbit ceiling $C$ on SOP and 58.7% on iNaturalist, leaving substantial room for complementary techniques such as learnable post-hoc score normalization.
- **From-scratch cross-modal pretraining and ViT-B in-distribution LP**: Cross-modal experiments evaluate 5–10 epoch fine-tuning from pretrained CLIP/CLAP checkpoints rather than full from-scratch web-scale pretraining; additionally, MoCo v3 ViT-B with gSAP trails InfoNCE slightly on ImageNet-1k in-distribution linear probing (75.6 vs. 76.7) despite outperforming it on $k$NN and transfer.

## Related Work & Insights
- **vs Smooth-AP (mSAP) / RS@k / ROADMAP**: These ranking surrogates optimize per-query AP or Recall@k, making them invariant to per-query score transformations and prone to gradient saturation at low temperatures; gSAP ranks the entire batch jointly to achieve cross-query consistency and low-temperature trainability.
- **vs InfoNCE (CLIP / MoCo v3)**: InfoNCE applies row- and column-wise softmax normalizations that are invariant to per-query additive offsets, leaving similarity scales unaligned across queries; gSAP acts as a direct drop-in replacement and improves retrieval, zero-shot classification, and fine-grained SSL transfer.
- **vs SigLIP**: SigLIP introduces a shared global bias across all pairs, but scores each pair independently at a single operating point; gSAP optimizes the area under the entire global Precision-Recall curve, consistently beating SigLIP across image, video, and audio cross-modal benchmarks.
- **vs TCM / Score Normalization (SN)**: TCM relies on auxiliary margin regularizers with extra hyper-parameters, while SN requires a background set at inference time and can fail under distractors (as on ILIAS); gSAP achieves cross-query calibration natively through a single primary loss.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Conceptually clean and minimal (global flattened smooth AP + negative dropping), elevated by a sharp mechanistic explanation of low-temperature gradients and the orbit ceiling decomposition.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans supervised metric learning, vision-language (image, video, CIR, 40-dataset CLIP benchmark), audio-language, visual/audio SSL, and four distractor-query tasks with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-structured, and candid about both strengths and remaining gaps (unrealized consistency ceiling and ViT-B ID linear-probe dip).
- Value: ⭐⭐⭐⭐⭐ A genuinely drop-in replacement for InfoNCE and per-query ranking losses with immediate practical impact on thresholded retrieval, open-set recognition, and representation learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2025\] Discovering Global False Negatives On the Fly for Self-supervised Contrastive Learning](../../ICML2025/self_supervised/discovering_global_false_negatives_on_the_fly_for_self-supervised_contrastive_le.md)
- [\[ICLR 2027\] Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data](rethinking_representation_geometry_in_supervised_contrastive_learning_under_long.md)
- [\[CVPR 2026\] Semantic-Guided Global-Local Collaborative Prompt Learning for Few-Shot Class Incremental Learning](../../CVPR2026/self_supervised/semantic-guided_global-local_collaborative_prompt_learning_for_few-shot_class_in.md)
- [\[CVPR 2026\] Dual-Estimator: Decoupling Global and Local Semantic Shift for Drift Compensation in Class-Incremental Learning](../../CVPR2026/self_supervised/dual-estimator_decoupling_global_and_local_semantic_shift_for_drift_compensation.md)
- [\[ICML 2026\] Statistical Consistency and Generalization of Contrastive Representation Learning](../../ICML2026/self_supervised/statistical_consistency_and_generalization_of_contrastive_representation_learnin.md)

</div>

<!-- RELATED:END -->
