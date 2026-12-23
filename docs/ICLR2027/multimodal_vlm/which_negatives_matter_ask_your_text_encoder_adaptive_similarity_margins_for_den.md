---
title: >-
  [Paper Note] Which Negatives Matter? Ask Your Text Encoder: Adaptive Similarity Margins for Dense-Caption Retrieval
description: >-
  [ICLR 2027][Multimodal VLM][Dense-Caption Retrieval] HN-CLIP turns a dual encoder's detached caption-caption similarity matrix into per-negative adaptive InfoNCE margins, beating heavy pipelines by +2.5 to +4.0 R@1 at 2.4x-5.4x faster training speed.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Dense-Caption Retrieval
  - Adaptive Margin
  - Contrastive Learning
date: 2026-12-19
content_hash: 8dc3ff374fc08b21
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den/) for clean math rendering, diagrams, and cross-venue search.

# Which Negatives Matter? Ask Your Text Encoder: Adaptive Similarity Margins for Dense-Caption Retrieval

**Conference**: ICLR 2027  
**arXiv**: [2608.18521](https://arxiv.org/abs/2608.18521)  
**OpenReview**: [https://openreview.net/forum?id=l6yQeN0R8j](https://openreview.net/forum?id=l6yQeN0R8j)  
**Area**: Multimodal VLM  
**Keywords**: Dense-Caption Retrieval, Vision-Language Models, Adaptive Margin, Hard Negatives, Contrastive Learning  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den/](https://en.papernotes.org/ICLR2027/multimodal_vlm/which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den/)  

## TL;DR
HN-CLIP converts a dual encoder's own detached caption-caption cosine similarity matrix into per-negative adaptive margins for InfoNCE, outperforming machinery-heavy dense-caption retrieval baselines by +2.5 to +4.0 R@1 while training 2.4x–5.4x faster with zero inference overhead.

## Background & Motivation
Contrastively pre-trained vision-language models (VLMs) such as CLIP and SigLIP serve as standard backbones for image-text retrieval, yet they are pre-trained predominantly on short web captions. Recent dense-caption retrieval benchmarks including DOCCI, DCI, and Urban-1K instead demand distinguishing hundred-word descriptions of visually similar scenes. Most recent fine-tuning methods built on Long-CLIP focus on enriching supervision or adding architectural machinery—FineLIP inserts a cross-modal interaction module, GOAL performs local matching over SAM-segmented regions, SmartCLIP reweights salient tokens, and StructXLIP combines edge maps with LLM-filtered lexicons—while leaving the standard symmetric InfoNCE objective untouched.

By inspecting fine-tuning optimization dynamics, the authors uncover severe premature saturation in standard InfoNCE under a strong pre-trained initialization: when fine-tuning Long-CLIP-L on DOCCI, the loss drops below $10^{-3}$ on 80% of measured batches within the first epoch, and the full-parameter gradient becomes numerically zero in 47% of measurements. This collapse stems from the geometry of dense captions: under the pre-trained Long-CLIP-L text encoder, mean pairwise caption cosine similarity reaches 0.84–0.88 across DOCCI, DCI, and Urban-1K, while each caption's hardest negative averages 0.92–0.94. Because the strong initialization separates the easy majority almost immediately, softmax posteriors and gradients vanish while the handful of near-duplicate captions that decide R@1 remain unresolved.

Since caption-level hardness is already encoded accurately in the pre-trained text encoder's representation space, there is no need for noisy cross-modal score reweighting or expensive auxiliary visual pipelines. **Core idea: compute the in-batch caption-caption similarity matrix directly from the text encoder, detach it, mask its diagonal, and add it scaled by $\gamma$ to the negative logits of InfoNCE so every negative receives an adaptive margin proportional to its textual similarity.**

## Method

### Overall Architecture
HN-CLIP fine-tunes a pre-trained dual encoder (Long-CLIP-L) without auxiliary inputs, offline preprocessing, or extra parameters, leaving inference byte-identical to the underlying backbone. Given a batch of image-caption pairs, the dual encoder produces both global L2-normalized embeddings and local patch/token embeddings. The global branch applies the text-geometry adaptive margin objective $\mathcal{L}_{\text{HN}}$, the local branch adds a standard FILIP token-level late-interaction loss $\mathcal{L}_{\text{tok}}$, and after each parameter update the live text encoder recomputes the caption similarity matrix on the next step to naturally anneal the margins.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image-Caption Batch<br/>(Images + Dense Captions)"] --> B["Pre-trained Dual Encoder<br/>Long-CLIP-L"]
    B -->|Global Normalized Embeddings| C["Text-Geometry Adaptive Margin<br/>Detached Text Sim γḠ Added<br/>to Negative Logits → L_HN"]
    B -->|Patch & Word Embeddings| D["Token-Level Late Interaction<br/>Max-Sim Token-Patch Alignment<br/>→ L_tok"]
    C --> E["Joint Objective Update<br/>L = L_HN + λL_tok"]
    D --> E
    E -->|Updated Weights| F["Live-Recomputed Implicit Annealing<br/>Live Text Encoder Recomputes Ḡ<br/>Resolved Pairs Naturally Relax"]
    F -->|Next Training Step| C
```

### Key Designs

**1. Text-Geometry Adaptive Margin: Leveraging the Text Encoder's Own Geometry Without Mining**

To counter premature InfoNCE saturation where easy negatives extinguish gradients before near-duplicate captions are separated, HN-CLIP computes the in-batch text-text cosine similarity matrix $G_{ij} = \mathbf{t}_i^\top \mathbf{t}_j$ from the L2-normalized caption embeddings already present in the forward pass. It detaches $G$ from the computation graph, zeroes the diagonal to leave positives untouched via $\bar{G} = \mathrm{stopgrad}(G) \odot (\mathbf{1} - \mathbb{I})$, and adds $\gamma \bar{G}$ (default $\gamma = 0.5$) directly to the cross-modal similarity matrix $S$:

$$\mathcal{L}_{\text{HN}} = \frac{1}{2}\Big[\mathrm{CE}\big(s(S + \gamma \bar{G}),\, y\big) + \mathrm{CE}\big(s(S + \gamma \bar{G})^\top,\, y\big)\Big]$$

where $s$ is the learned inverse temperature. Because $\bar{G}$ is detached with a zero diagonal, this objective acts as a per-pair adaptive margin: each negative $j$ receives an additive handicap $\gamma G_{ij}$ proportional to how closely its caption resembles the query caption. Examining the softmax posterior ratio between any two negatives $j$ and $k$ reveals multiplicative gradient concentration:

$$\frac{p_{ij}}{p_{ik}} = \exp\big(s(S_{ij} - S_{ik})\big) \cdot \exp\big(s\gamma(\bar{G}_{ij} - \bar{G}_{ik})\big)$$

With $s \approx 100$ and $\gamma = 0.5$, a modest caption-similarity gap of $\Delta \bar{G} = 0.1$ amplifies the relative gradient weight by $e^5 \approx 148$. Unlike reweighting by cross-modal scores $S$—which are unreliable early in training and risk reinforcing erroneous supervision—text-text geometry from a pre-trained encoder is accurate before the first gradient step and symmetric across both retrieval directions. The complete loss takes 11 lines of PyTorch and requires no negative mining, synthesis, or resampling.

**2. Token-Level Late Interaction: Unlocking Fine-Grained Alignment Once Gradients Flow**

While $\mathcal{L}_{\text{HN}}$ decides which pairs receive optimization pressure, distinguishing near-duplicate hundred-word captions often hinges on localized visual details such as signage, object attributes, or species. HN-CLIP therefore pairs $\mathcal{L}_{\text{HN}}$ with a standard FILIP-style late-interaction term $\mathcal{L}_{\text{tok}}$ that aligns each word token with its maximum-similarity image patch (and vice versa), averaged over tokens with in-batch negatives.

Crucially, the two terms exhibit an asymmetric complementarity predicted by the saturation diagnosis. Applied on top of standard InfoNCE alone, $\mathcal{L}_{\text{tok}}$ inherits uniform negative weighting and produces no gain (even dropping average R@1 slightly on DCI/Long-DCI). Once $\mathcal{L}_{\text{HN}}$ removes the negative-weighting bottleneck, the previously inert token branch contributes an additional boost on the longest captions (Long-DCI), while remaining strictly training-time with zero inference cost.

**3. Live-Recomputed Implicit Annealing: Allowing Margins to Relax Across Training**

Although `stopgrad` blocks gradient flow through $\bar{G}$ within each step so the encoder cannot shrink its own margins directly, HN-CLIP recomputes $\bar{G}$ from the live fine-tuned text encoder at every step rather than freezing a copy at initialization. This design serves as an implicit annealing schedule: with an initial off-diagonal mean of 0.84, $s \approx 100$, and $\gamma = 0.5$, a frozen $\bar{G}$ imposes a permanent logit handicap of roughly 42 that never relaxes, causing DCI and Urban-1K accuracy to peak at epoch 1 and degrade thereafter.

By recomputing $\bar{G}$ on the fly, the margins decay naturally as training pushes apart previously near-duplicate text embeddings, releasing pressure on resolved pairs while sustaining focus on remaining hard cases. Live recomputation eliminates the memory and forward-pass cost of a frozen encoder copy and outperforms the frozen variant across all 24 metric columns on all four benchmarks.

### Loss & Training
The full training objective sums the adaptive-margin global loss and the token-level alignment term:

$$\mathcal{L} = \mathcal{L}_{\text{HN}} + \lambda \mathcal{L}_{\text{tok}}, \qquad \gamma = 0.5,\; \lambda = 1$$

All experiments fine-tune the Long-CLIP-L backbone (ViT-L/14 vision encoder with a 248-token positionally stretched text encoder) using AdamW (learning rate $2 \times 10^{-6}$, cosine schedule), micro-batch size 16 with $8\times$ gradient accumulation (effective batch 128), for 10 epochs on Ascend 910B accelerators. On DCI (5.4k images), HN-CLIP finishes 10 epochs in 17 minutes (53 img/s)—nearly matching plain Long-CLIP fine-tuning (~16 min)—while running 2.4x faster than GOAL (~41 min, requiring SAM segments) and 5.4x faster than StructXLIP (~92 min, requiring edge maps and LLM lexicons).

## Key Experimental Results

### Main Results
All fine-tuned models start from the same Long-CLIP-L checkpoint under an identical 10-epoch budget. Recall@1 (%) across all four dense-caption retrieval benchmarks:

| Method | DOCCI T→I | DOCCI I→T | DCI T→I | DCI I→T | Long-DCI T→I | Long-DCI I→T | Urban-1K T→I | Urban-1K I→T |
|--------|-----------|-----------|---------|---------|--------------|--------------|--------------|--------------|
| Long-CLIP (Zero-shot) | 78.78 | 66.75 | 67.83 | 64.13 | 54.61 | 47.35 | 86.10 | 82.40 |
| FineLIP (CVPR'25) | 77.51 | 69.90 | 72.69 | 65.48 | 59.24 | 49.52 | 81.50 | 77.90 |
| GOAL (CVPR'25) | 81.53 | 80.86 | 77.29 | 74.84 | 74.11 | 73.29 | 84.40 | 88.20 |
| StructXLIP (CVPR'26) | 84.73 | 82.61 | 75.84 | 74.49 | 75.31 | 72.56 | 86.80 | 87.70 |
| **HN-CLIP (Ours)** | **88.25** | **86.24** | **80.69** | **78.84** | **78.90** | **76.24** | **90.20** | **90.70** |
| Gain $\Delta$ over Best Competitor | +3.52 | +3.63 | +3.40 | +4.00 | +3.59 | +2.95 | +3.40 | +2.50 |

### Ablation Study
Controlled ablations under an identical training recipe isolating the loss components (DCI / Long-DCI R@1) and the $\bar{G}$ recomputation schedule (4-benchmark average R@1):

| Config | DCI T→I | DCI I→T | Long-DCI T→I | Long-DCI I→T | Avg / Note |
|--------|---------|---------|--------------|--------------|------------|
| Plain FT (no $\mathcal{L}_{\text{tok}}$, no $\mathcal{L}_{\text{HN}}$) | 79.39 | 78.34 | 70.24 | 68.44 | 74.10 avg (standard InfoNCE fine-tuning) |
| $\mathcal{L}_{\text{tok}}$ only | 79.24 | 77.54 | 70.96 | 68.08 | 73.95 avg (inert without hard-negative weighting) |
| $\mathcal{L}_{\text{HN}}$ only | **81.04** | 78.54 | 78.43 | 76.02 | 78.51 avg (drives primary gain: +8.19/+7.58 on Long-DCI) |
| Full model ($\mathcal{L}_{\text{HN}} + \mathcal{L}_{\text{tok}}$) | 80.69 | **78.84** | **78.90** | **76.24** | **78.67** avg (unlocks token branch on longest captions) |
| Recomputed $\bar{G}$ (default) vs. Frozen $\bar{G}$ | 80.69 vs 77.79 | 78.84 vs 75.84 | 78.90 vs 77.93 | 76.24 vs 74.75 | 83.76 vs 80.68 4-benchmark avg (+7.20 on Urban-1K I→T) |

### Key Findings
- **Sustained, direction-compatible gradients**: Direct gradient measurements confirm that standard InfoNCE yields exact zero gradients in 47% of steps, whereas $\mathcal{L}_{\text{HN}}$ keeps at least 26% of batches active in every epoch, exceeds nonzero standard gradient norms by $10^2\text{–}10^6\times$ in per-epoch median, and stays positively aligned with the standard gradient ($\mu = 0.47$ cosine; 0.58 median across data scales, positive in 98% of measurements).
- **Consistent plug-and-play gains across six frameworks**: Dropping $\mathcal{L}_{\text{HN}}$ ($\gamma = 0.5$, untuned) into Long-CLIP, FineLIP, GOAL, StructXLIP, LoRA, and DoRA improves all 12 framework-benchmark pairs on DOCCI and Long-DCI, with Long-DCI gains ranging from +3.73 to +23.87 R@1 (GOAL + $\mathcal{L}_{\text{HN}}$ reaches 84.27/82.28 R@1).
- **Strong sample efficiency and cross-domain transfer**: Using only 20% of training data, HN-CLIP surpasses the strongest 100%-data baselines on both DOCCI (85.43/83.75) and DCI (78.09/76.79). Trained on DCI and evaluated zero-shot on DOCCI, it achieves 85.00/83.14 R@1, exceeding every competitor's in-domain DOCCI score.
- **Interpretable in-domain vs. transfer trade-off in $\gamma$**: In-domain accuracy forms a flat plateau across $\gamma \in [0.25, 1.0]$ (spread of only 0.7 R@1), with Long-DCI peaking at $\gamma = 0.75\text{–}1.0$ (80.05/76.48), whereas transfer to Urban-1K favors milder margins ($\gamma = 0.25$ achieves 91.70/93.10, and $\gamma = 0$ reaches 92.00/92.90 vs. 90.20/90.70 at default $\gamma = 0.5$).

## Highlights & Insights
- **Root-cause diagnosis over architectural complexity**: Rather than stacking segmentation masks, edge maps, or LLM lexicons, the paper directly measures InfoNCE loss and gradient collapse, proving that premature optimization saturation—not supervision granularity—is the primary bottleneck.
- **Free, symmetric hardness estimation with implicit annealing**: Reading hardness from the text encoder's own text-text geometry avoids noisy early cross-modal scores, while combining `stopgrad` with live recomputation simultaneously prevents margin-gaming within a step and relaxes margins across epochs.
- **Broad transferability to other dense retrieval tasks**: The exact same 11-line detached query-query or document-document margin can be ported to long-document text retrieval, video-paragraph retrieval, and audio-caption retrieval wherever near-duplicate negatives cause early contrastive saturation.

## Limitations & Future Work
- **Single backbone evaluation**: All experiments use Long-CLIP-L (ViT-L/14), justified by its status as the standard public long-context CLIP backbone, but behavior on alternative architectures such as SigLIP or larger ViT-G/H models with different temperature scales remains untested.
- **Transfer trade-off under strong margins**: Both the $\gamma$ sweep and the frozen-$\bar{G}$ ablation show that overly aggressive or persistent margins sharpen in-domain boundaries at some expense to out-of-domain transfer (Visual Genome → Urban-1K); explicit cosine annealing of $\gamma$ or domain-adaptive scaling is a promising next step.
- **Sensitivity to true false negatives**: Treating high caption similarity purely as a hard negative assumes distinct ground-truth images in every batch. On noisy web corpora with duplicate images or semantically interchangeable captions, pushing apart maximally similar texts could amplify false-negative penalties unless paired with deduplication or false-negative filtering.

## Related Work & Insights
- **vs. StructXLIP / GOAL / FineLIP**: Prior dense-caption methods enrich supervision via edge maps and LLM lexicons, SAM region matching, or cross-modal modules while retaining standard InfoNCE. HN-CLIP requires no auxiliary machinery, trains 2.4x–5.4x faster, and stacks cleanly onto those frameworks for further gains.
- **vs. DiHT / VSE++ / Hard-Negative Mining**: Conventional hard-negative methods rely on cross-modal similarity scores or explicit mining/synthesis, which can be noisy early in fine-tuning and add sampling overhead. HN-CLIP exploits pre-trained text-text geometry that is accurate from step zero without altering the batch.
- **vs. ArcFace / CosFace / AdaFace**: Classic margin-based metric learning uses fixed scalar margins or norm-based adaptive margins for closed-set recognition, whereas HN-CLIP defines a per-pair, detached margin driven by pairwise textual similarity tailored to open-vocabulary contrastive retrieval.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pinpoints an overlooked InfoNCE gradient-saturation failure mode in dense-caption retrieval and resolves it elegantly via the text encoder's own geometry
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks, three-seed replications, six plug-and-play frameworks, direct gradient tracking, sample efficiency, and cross-domain transfer
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clear mathematical intuition, and tightly aligned empirical evidence throughout
- Value: ⭐⭐⭐⭐⭐ An 11-line, zero-inference-overhead loss modification that beats heavy pipelines and universally improves existing fine-tuning frameworks

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] CaptionQA: Is Your Caption as Useful as the Image Itself?](../../CVPR2026/multimodal_vlm/captionqa_is_your_caption_as_useful_as_the_image_itself.md)
- [\[ICLR 2027\] Preserve-and-Compose Training for Composed Image Retrieval](preserve-and-compose_training_for_composed_image_retrieval.md)
- [\[ICLR 2027\] PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles](polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles.md)
- [\[NeurIPS 2026\] The Many Senses of Visual Similarity: A Text-Prompted Image Perceptual Metric](../../NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric.md)
- [\[ACL 2025\] Teaching Vision-Language Models to Ask: Resolving Ambiguity in Visual Questions](../../ACL2025/multimodal_vlm/teaching_vlm_ask_ambiguity.md)

</div>

<!-- RELATED:END -->
