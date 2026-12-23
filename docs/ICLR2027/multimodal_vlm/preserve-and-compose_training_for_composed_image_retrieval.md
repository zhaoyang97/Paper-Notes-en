---
title: >-
  [Paper Note] Preserve-and-Compose Training for Composed Image Retrieval
description: >-
  [ICLR 2027][Multimodal VLM][Composed Image Retrieval] PACT pairs target-caption supervision with cross-modification source-image visual preservation and training-free Chord scoring, reaching 23.59 CIRCO test mAP@5 and 31.24 CIRR R@1 on ViT-L/14 without target images or gallery updates.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Composed Image Retrieval
  - Zero-Shot Learning
  - Visual Preservation
  - Contrastive Learning
  - CLIP
date: 2026-12-19
content_hash: ada10f0cc1dba8be
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/) for clean math rendering, diagrams, and cross-venue search.

# Preserve-and-Compose Training for Composed Image Retrieval

**Conference**: ICLR 2027  
**arXiv**: [2609.31202](https://arxiv.org/abs/2609.31202)  
**OpenReview**: [https://openreview.net/forum?id=uAL5VSL9fC](https://openreview.net/forum?id=uAL5VSL9fC)  
**Area**: Multimodal VLM  
**Keywords**: Composed Image Retrieval, Zero-Shot Learning, Visual Preservation, Contrastive Learning, CLIP  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/](https://en.papernotes.org/ICLR2027/multimodal_vlm/preserve-and-compose_training_for_composed_image_retrieval/)  

## TL;DR
This paper introduces PACT (Preserve-and-Compose Training) and training-free Chord scoring to train composed image retrieval from image-text-text triplets without target images or gallery updates, achieving 23.59 CIRCO test mAP@5 and 31.24 CIRR R@1 with ViT-L/14.

## Background & Motivation
Composed image retrieval (CIR) requires combining a reference image with a text modification instruction to retrieve an image that satisfies the requested edit while retaining relevant visual content from the reference. An instruction such as "show the same person practicing martial arts" specifies only the new action; the person's identity, appearance, and attire live entirely in the reference image. Collecting matched source-modification-target-image (ITI) triplets at scale is expensive, which has driven zero-shot CIR (ZS-CIR) toward cheaper proxy supervision: early methods such as Pic2Word and SEARLE learn visual inversion from image-caption pairs, language-only approaches such as LinCIR and RTD train on text-text-text (TTT) triplets, and recent image-text-text (ITT) methods such as MCL and MoTa-Adapter replace target images with generated target captions.

Target captions, however, provide incomplete visual evidence. A caption like "a person practicing martial arts" captures the requested action but omits unmentioned reference details—such as facial identity or clothing—that remain decisive during retrieval. Supervising composed queries solely with target captions risks erasing these source-specific cues, whereas pulling each modified query directly toward the source image interferes with the requested edit. Furthermore, standard inference ranks gallery candidates solely by cosine similarity to the composed query, ignoring whether a candidate's change relative to the reference image actually aligns with the requested modification.

This paper resolves both tensions by assigning complementary roles to the two supervision sources and to retrieval scoring. During training, target captions supervise what should change, while averaging multiple modified queries of the same source image cancels out edit-specific variations and isolates the shared visual evidence that should align with the frozen source-image teacher, paired with negative captions that preserve the source yet fail the edit. At inference, reference-relative directional agreement is combined with standard cosine matching. **Core idea: jointly optimize caption-guided composition, cross-modification source-image visual preservation, and negative-caption discrimination over a lightweight query adapter (PACT), then rerank frozen galleries with training-free Chord scoring that fuses query-candidate similarity with reference-relative directional agreement.**

## Method

### Overall Architecture
PACT keeps the pretrained CLIP image encoder $E_I$, frozen teacher text encoder $E_T^0$, and all gallery embeddings completely fixed, optimizing only a lightweight image-to-pseudo-word MLP mapper $M_\phi$ and attention LoRA parameters in the query text encoder $E_T^\theta$. Training relies on an offline-constructed corpus of image-text-text (ITT) triplets without target images. During training, a caption-guided composition objective $\mathcal{L}_{\rm compose}$ and a preservation objective $\mathcal{L}_{\rm preserve}$ (combining visual preservation and negative-caption discrimination) jointly update the query encoder; at inference, the encoder produces both the modified query and an empty-edit identity query, which Chord scoring combines to rank candidates in the frozen image space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["CC3M Source Images & Captions<br/>with DreamLIP Recaptions"] --> B["ITT Triplet Construction<br/>Rule Substitution + Multimodal LLM Generation & Filtering"]
    B --> C["Query Encoder<br/>MLP Pseudo-Word Mapper + Text LoRA"]
    subgraph S1["Caption-Guided Composition"]
        direction TB
        C1["Align Identity Queries to Source Captions<br/>Align Modified Queries to Target Captions"]
    end
    subgraph S2["Cross-Modification Visual Preservation & Negative Discrimination"]
        direction TB
        C2["Pool Multi-Edit Queries per Source<br/>Contrastively Align to Frozen Source Image"]
        C3["Separate Target Captions from<br/>Failed-Edit Negative Captions"]
    end
    C --> S1
    C --> S2
    S1 --> D["Updated Query Encoder"]
    S2 --> D
    D -->|Output modified & identity queries at inference| E["Chord Scoring<br/>Cosine Similarity + Reference-Relative Direction"]
    E --> F["Ranked Frozen Gallery"]
```

### Key Designs

**1. ITT Triplet Construction: Multi-Edit Supervision Without Target Images**

To obtain both edit targets and multiple distinct modifications per source image without collecting target images, the authors build an offline ITT corpus from CC3M images and their associated source captions (including DreamLIP long recaptions) via two complementary routes. First, a caption-based route applies rule-based lexical substitutions over explicit attributes (color, material, pattern, count)—phrased into natural instructions by Qwen3-8B—and uses Qwen3.5-27B to propose instruction-target-caption pairs from source captions, yielding one caption-based modification per source. Second, an image-conditioned route prompts Qwen3.5-9B directly with the source image to generate additional modification-target pairs together with hard negative captions that preserve relevant source details but fail to satisfy the requested edit, contributing 542,849 eligible records.

Automated validation filters out malformed or overlength outputs, duplicate instructions, no-change edits, and records failing source-support, applicability, or target-consistency checks. The resulting corpus contains 313,240 source images and 856,089 modification triplets (up to three retained modifications per source). Adding one empty-modification identity entry per source yields a 1,169,329-entry composition pool that supports both pre-edit grounding and multi-edit visual preservation.

**2. Caption-Guided Composition: Jointly Calibrating Identity and Modified Queries**

To learn visual-language composition without re-encoding galleries or running an LLM at retrieval time, PACT adopts Pic2Word-style pseudo-word inversion augmented with text-side adaptation. The frozen image encoder extracts the source-image feature, which the lightweight MLP mapper projects into a pseudo-word embedding $u$ inserted into a prompt template such as "a photo of $[u]$ but $[m]$". Passing this prompt through the CLIP text encoder adapted with rank-16 attention LoRA yields the modified query $q$, while omitting the modification text produces the identity query $q_0$.

The composition objective $\mathcal{L}_{\rm compose}$ aligns identity queries $q_0$ with frozen teacher embeddings of their source captions and modified queries $q$ with frozen teacher embeddings of their target captions via symmetric InfoNCE contrastive loss (temperature $\tau_c = 0.05$) over mixed batches of size 512. Including identity entries directly in this contrastive space not only teaches the mapper to project visual content into the text space, but also calibrates $q_0$ and $q$ in a shared geometry that Chord scoring later exploits at inference.

**3. Cross-Modification Visual Preservation & Negative Discrimination: Retaining Unstated Source Details Without Blocking Edits**

Supervising solely with target captions causes the query encoder to drop visual details left unmentioned in text, yet pulling each individual modified query $q_{i,k}$ directly toward the source image embedding $r_i$ would fight the requested edit. PACT resolves this conflict by supervising only the representation shared across multiple modifications of the same source. Within a dedicated preservation batch, for every source image $I_i$ appearing with at least two modified queries (excluding identity queries), their embeddings are averaged and L2-normalized into a pooled representation $z_i$:

$$z_i = \operatorname{normalize}\!\left(\frac{1}{|\mathcal{K}_i|} \sum_{k \in \mathcal{K}_i} q_{i,k}\right)$$

Because distinct edits point in different directions, averaging suppresses edit-specific shifts and isolates the shared source content. The visual preservation loss $\mathcal{L}_{\rm visual}$ (temperature $\tau_v = 0.03$) contrastively aligns $z_i$ with the frozen source-image teacher $r_i$, while treating repeated or near-identical source images in the batch (cosine similarity $> 0.999$) as positive mass rather than false negatives.

To ensure that visual preservation does not make the model ignore the modification instruction, PACT pairs $\mathcal{L}_{\rm visual}$ with a negative-caption discrimination loss $\mathcal{L}_{\rm negative}$ (temperature $\tau_n = 0.07$). For entries with valid negative captions $c_{i,k}^-$ that retain source content yet fail the requested change, a binary softmax contrastive term pushes the modified query $q_{i,k}$ closer to the target caption embedding $t_{i,k}$ than to the negative caption embedding $n_{i,k}^-$:

$$\mathcal{L}_{\rm negative} = -\frac{1}{|\mathcal{V}|} \sum_{(i,k) \in \mathcal{V}} \log \frac{\exp(q_{i,k}^\top t_{i,k} / \tau_n)}{\exp(q_{i,k}^\top t_{i,k} / \tau_n) + \exp(q_{i,k}^\top n_{i,k}^- / \tau_n)}$$

Together, $\mathcal{L}_{\rm preserve} = \alpha \mathcal{L}_{\rm visual} + \beta \mathcal{L}_{\rm negative}$ provides a balanced push-pull constraint that preserves unstated source identity while enforcing the requested edit.

**4. Chord Scoring: Combining Absolute Similarity with Reference-Relative Change at Inference**

Standard cosine ranking measures how closely a candidate $g_j$ matches the composed query $q$, but ignores whether the transition from the reference image $r$ to $g_j$ agrees with the requested edit. On the unit embedding hypersphere, Chord scoring forms two chord vectors—the query shift $q - q_0$ and the image shift $g_j - r$—and adds their directional cosine agreement to standard query-candidate similarity:

$$S_j = \cos(q, g_j) + \lambda \cos(q - q_0, \; g_j - r)$$

Because the directional term compares only orientation (not magnitude) and leaves both learned queries and gallery embeddings untouched, Chord can be applied post hoc without retraining to any CIR model supporting an empty-edit identity query, maintaining the same $O(Nd)$ asymptotic complexity as standard cosine retrieval. The directional term is set to zero when a candidate is identical to the reference image, and a single scalar $\lambda \ge 0$ is selected on validation data (mean of CIRR R@1, CIRCO mAP@5, and FashionIQ R@10) and transferred without tuning.

### Loss & Training
The overall objective is $\mathcal{L}_{\rm PACT} = \mathcal{L}_{\rm compose} + \alpha \mathcal{L}_{\rm visual} + \beta \mathcal{L}_{\rm negative}$ with $\alpha = 1, \beta = 1$, requiring no explicit transition-alignment loss. Training runs in two stages: 333 identity-warmup updates (text encoder frozen, MLP mapper learning rate $10^{-4}$, temperature 0.07, masking off-diagonal source-caption similarities $> 0.999$), followed by 1,000 joint-training updates (mapper learning rate $3 \times 10^{-5}$, text LoRA learning rate $10^{-5}$, rank 16).

Each update draws an independent composition batch of 512 uniformly with replacement from the 1,169,329-entry pool, alongside a preservation batch of 512 consisting of 256 caption-based and 256 image-conditioned modification records (with 128 caption-based records explicitly chosen to share sources with image-conditioned records to guarantee multi-edit groups). Optimization uses AdamW (weight decay 0.001, 100-step linear warmup then constant LR, BF16 weights with FP32 moments) and gradient replay with microbatch size 32. On a single RTX 3090, ViT-L/14 training finishes in ~52 minutes (52 min 9 s) with 8.19 GiB peak GPU memory.

## Key Experimental Results

### Main Results
All primary comparisons use ViT-L/14. PACT reports five-seed means on official CIRR/CIRCO test splits and FashionIQ/GeneCIS validation splits using Chord scoring (with a single validation-selected $\lambda$ transferred untouched to GeneCIS).

| Method | CIRR test R@1 | CIRR test R@5 | CIRR test R@10 | CIRCO test mAP@5 | CIRCO test mAP@10 | CIRCO test mAP@25 | FashionIQ Avg R@10 | FashionIQ Avg R@50 |
|--------|---------------|---------------|----------------|------------------|-------------------|-------------------|--------------------|--------------------|
| Pic2Word (CVPR 2023) | 23.90 | 51.70 | 65.30 | 8.72 | 9.51 | 10.64 | 24.70 | 43.70 |
| SEARLE-XL (ICCV 2023) | 24.24 | 52.48 | 66.29 | 11.68 | 12.73 | 14.33 | 25.56 | 46.23 |
| CIReVL (GPT-3.5, ICLR 2024) | 24.55 | 52.31 | 64.92 | 18.57 | 19.01 | 20.89 | 28.55 | 48.57 |
| LinCIR (CVPR 2024) | 25.04 | 53.25 | 66.68 | 12.59 | 13.58 | 15.00 | 26.28 | 46.49 |
| PrediCIR (CVPR 2025) | 27.20 | 57.00 | 70.20 | 15.70 | 17.10 | 18.60 | 30.10 | 52.30 |
| RTD (ICCV 2025) | 26.63 | 56.17 | 68.96 | 17.11 | 18.11 | 20.06 | 30.24 | 51.08 |
| MoTa-Adapter (AAAI 2026) | 28.02 | 58.62 | 71.06 | 18.22 | 19.46 | – | 28.76 | 49.53 |
| De-MINDS (AAAI 2026) | 30.00 | 59.70 | **74.50** | 21.00 | 22.40 | 22.70 | 32.20 | **54.50** |
| FlowCIR (ECCV 2026) | 26.20 | 56.10 | 68.60 | 14.90 | 15.70 | 17.30 | 29.70 | 48.90 |
| **PACT (ours)** | **31.24** | **60.39** | 71.66 | **23.59** | **24.52** | **26.89** | **32.43** | 52.29 |

PACT scales consistently across backbones, leading all compared methods on CIRR R@1/5/10 and CIRCO mAP@5/10/25 with both ViT-B/32 (CIRR R@1 30.09, CIRCO mAP@5 16.74) and ViT-G/14 (CIRR R@1 40.91, CIRCO mAP@5 31.48 vs. De-MINDS 30.80). On GeneCIS validation (ViT-L/14), zero-tuning transfer of $\lambda$ achieves the highest R@1 across all four task marginals (Focus 18.15, Change 16.96, Attribute 20.06, Object 15.06).

### Ablation Study
Validation ablation on ViT-L/14 separating training objectives and retrieval scoring (Mean averages CIRR R@1, CIRCO mAP@5, and FashionIQ R@10; Cosine and Chord evaluate matched checkpoints):

| Config | CIRR R@1 | CIRCO mAP@5 | FashionIQ R@10 | Mean | Note |
|--------|----------|-------------|----------------|------|------|
| **PACT (full) + Chord** | **32.50** | **24.18** | **32.43** | **29.70** | Full model, best on all three benchmarks |
| $\mathcal{L}_{\rm compose}$ only + Chord | 29.47 | 23.80 | 29.19 | 27.49 | -2.21 mean without preservation |
| $\mathcal{L}_{\rm preserve}$ only + Chord | 28.58 | 16.12 | 29.45 | 24.72 | Preservation alone drops CIRCO by 8.06 |
| $\mathcal{L}_{\rm compose} + \alpha\mathcal{L}_{\rm visual}$ + Chord | 30.40 | 23.64 | 30.47 | 28.17 | +0.68 mean; clear boost on FashionIQ |
| $\mathcal{L}_{\rm compose} + \beta\mathcal{L}_{\rm negative}$ + Chord | 31.26 | 22.83 | 29.23 | 27.77 | Helps CIRR, slight dip on CIRCO |
| **PACT (full) + Cosine** | 25.76 | 18.68 | 28.29 | 24.24 | Still +2.72 over compose-only without Chord |
| $\mathcal{L}_{\rm compose}$ only + Cosine | 23.10 | 16.92 | 24.55 | 21.52 | Removing Chord from full PACT drops 5.46 |

Quantitative person-identity preservation on the MovieNet evaluation set (200 cross-shot edit queries over a 6,162-image gallery with official person-ID annotations):

| Method | Cosine Top-1 Identity (%) | Chord Top-1 Identity (%) | Note |
|--------|---------------------------|--------------------------|------|
| RTD | 64.0 | 64.5 | Strong TTT baseline |
| $\mathcal{L}_{\rm compose}$ only | 58.0 | 62.0 | Target-caption-only loses reference identity |
| $\mathcal{L}_{\rm compose} + \alpha\mathcal{L}_{\rm visual}$ | 78.5 | 81.5 | Adding visual preservation jumps +20.5 / +19.5 pp |
| **PACT (full)** | **80.5** | **82.5** | Full model beats RTD by +16.5 / +18.0 pp |

### Key Findings
- **Composition and preservation are strictly complementary**: Training with $\mathcal{L}_{\rm preserve}$ alone loses 8.06 points on CIRCO mAP@5, confirming that preservation cannot replace target-caption edit supervision. Neither $\mathcal{L}_{\rm visual}$ nor $\mathcal{L}_{\rm negative}$ alone recovers the full gain; combining both improves every benchmark over composition-only training by +2.21 mean with Chord and +2.72 with Cosine.
- **Chord scoring generalizes post hoc and resolves ambiguous cosine ties**: Applied without retraining, Chord lifts the three-benchmark mean by +0.58 (Pic2Word), +1.93 (LinCIR), +0.45 (RTD), and +5.46 (PACT). Quintile analysis over positive-negative cosine deficits (Q1–Q5) confirms that correction rates peak in the smallest-deficit bin (Q5), showing that reference-relative direction acts as a tie-breaker when absolute cosine similarity is ambiguous.
- **Compact inference footprint competitive with much larger models**: With ~443M inference parameters, PACT-L/14 achieves 23.59 CIRCO test mAP@5—outperforming LLM-at-inference pipelines such as CIReVL (18.57), CoLLM (20.30), and 3B–7B MCL variants (14.55–17.67), while nearly matching PrediCIR-G/14 (23.70) with at least $5.7\times$ fewer parameters.
- **Visual preservation directly anchors reference identity**: On MovieNet, adding $\mathcal{L}_{\rm visual}$ alone raises Top-1 identity retention from 58.0% to 78.5% under cosine scoring, directly validating that pooling multi-edit queries against the frozen source image protects unstated visual identity.

## Highlights & Insights
- **Decoupling preservation from editing via multi-edit pooling**: Averaging multiple modified queries from the same source before aligning to the frozen source image naturally cancels edit-specific directions and isolates invariant source evidence, avoiding the edit suppression caused by direct per-query source alignment.
- **Turning the identity query $q_0$ into an inference-time geometric anchor**: Jointly training empty-edit identity queries alongside modified queries calibrates the query shift $q - q_0$ in the same space as $g_j - r$, explaining why PACT captures a much larger Chord gain (+5.46) than baselines not explicitly calibrated on identity queries (+0.45 to +1.93).
- **Transferable recipe for frozen-index retrieval**: Any "reference context + edit instruction $\to$ target" retrieval domain (such as multimodal document editing, audio style modification, or 3D asset retrieval) can adopt multi-edit pooled source supervision plus post-hoc Chord reranking without re-indexing existing vector databases.

## Limitations & Future Work
- **Fine-grained pose and local action constraints remain challenging**: Qualitative failure cases on MovieNet (Appendix F.5) show that both PACT and RTD still miss fine-grained spatial or pose constraints (e.g., a specific two-fist stance or looking down at a wrist) while matching broader scene and identity cues, reflecting limitations of the frozen CLIP visual encoder.
- **Offline synthetic data cost and benchmark scoring asymmetry**: Although training itself takes ~52 minutes on one RTX 3090, offline construction of the 856k ITT corpus relies on Qwen3-8B, Qwen3.5-9B, and Qwen3.5-27B with automated (non-human) filtering whose compute cost is excluded from training time. Main benchmark tables also compare full retrieval systems (PACT with Chord vs. baselines under their native scoring), though matched-checkpoint Cosine and cross-model Chord ablations mitigate this concern.
- **Slight gap on high-recall fashion retrieval**: PACT trails De-MINDS on FashionIQ R@50 (52.29 vs. 54.50 on ViT-L/14; 66.45 vs. 70.50 on ViT-G/14) and CIRR R@10 (71.66 vs. 74.50), suggesting room to improve fine-grained garment attribute recall.
- **Future directions**: Learning query-adaptive Chord weights $\lambda(I, m)$—down-weighting reference preservation for global scene changes and up-weighting it for local attribute edits—and porting PACT to stronger fine-grained vision-language backbones (e.g., SigLIP 2 or EVA-CLIP) are promising next steps.

## Related Work & Insights
- **vs Pic2Word / SEARLE / LinCIR / RTD (Visual Inversion & Text-Only Triplets)**: Prior inversion methods lack explicit edit-target supervision, while language-only TTT methods drop the real source image during training. PACT retains real source images as a cross-modification visual teacher, outperforming RTD by 16.5–18.0 pp on MovieNet identity retention at the cost of offline multimodal LLM triplet generation.
- **vs MCL / MoTa-Adapter (Existing ITT Methods)**: Both also learn from image-text-text triplets, but treat target captions as the sole primary supervision target, and MCL requires a 3B–7B MLLM at inference. PACT adds source-image visual grounding and negative-caption discrimination over a lightweight CLIP + LoRA architecture, outperforming both on CIRCO (23.59 vs. 14.55–18.22) with far lower inference cost.
- **vs PDV / DIPNEC / Slerp (Embedding-Space Geometry Methods)**: These approaches modify query construction or representation learning using directional cues or spherical interpolation. Chord instead leaves learned queries and gallery embeddings unchanged, applying reference-relative directional agreement purely at ranking time for broader plug-and-play compatibility.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cross-modification pooled visual preservation and training-free Chord scoring cleanly address two core bottlenecks in zero-shot CIR: caption omission of source details and ambiguity in cosine-only ranking.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks (CIRR, CIRCO, FashionIQ, GeneCIS), three backbones (B/32, L/14, G/14), five-seed variance analysis, matched-checkpoint ablations, and dedicated MovieNet identity preservation tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative flow, well-disciplined mathematical presentation, and unusually transparent appendices covering sampling, repeated positives, and baseline provenance.
- Value: ⭐⭐⭐⭐⭐ Practical and deployable—trains in under an hour on a single RTX 3090 without gallery updates or inference-time LLMs, and Chord scoring immediately benefits existing CIR systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] ReCALL: Recalibrating Capability Degradation for MLLM-based Composed Image Retrieval](../../CVPR2026/multimodal_vlm/recall_recalibrating_capability_degradation_for_mllm-based_composed_image_retrie.md)
- [\[CVPR 2026\] STiTch: Semantic Transition and Transportation in Collaboration for Training-Free Zero-Shot Composed Image Retrieval](../../CVPR2026/multimodal_vlm/stitch_semantic_transition_and_transportation_in_collaboration_for_training-free.md)
- [\[CVPR 2026\] Adapting In-context Generation for Enhanced Composed Image Retrieval](../../CVPR2026/multimodal_vlm/adapting_in-context_generation_for_enhanced_composed_image_retrieval.md)
- [\[CVPR 2025\] CoLLM: A Large Language Model for Composed Image Retrieval](../../CVPR2025/multimodal_vlm/collm_a_large_language_model_for_composed_image_retrieval.md)
- [\[ACL 2026\] TEMA: Anchor the Image, Follow the Text for Multi-Modification Composed Image Retrieval](../../ACL2026/multimodal_vlm/tema_anchor_the_image_follow_the_text_for_multi-modification_composed_image_retr.md)

</div>

<!-- RELATED:END -->
