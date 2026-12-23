---
title: >-
  [Paper Note] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs
description: >-
  [ICLR 2027][VLM Efficiency][Visual Token Pruning] Bifocal is a training-free, two-stage mixed-granularity visual token pruning method that separately budgets query-focused evidence, image-intrinsic evidence, and residual-pooled coarse context before the LLM, then applies density-adjusted attention pruning inside the LLM to retain over 90% of unpruned performance across all five ability groups at roughly 25% tokens.
tags:
  - ICLR 2027
  - VLM Efficiency
  - Visual Token Pruning
  - Multimodal LLM
  - Mixed Granularity
  - Training-Free
  - Visual Grounding
date: 2026-12-19
content_hash: 219d0e636fb2f7fe
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/) for clean math rendering, diagrams, and cross-venue search.

# Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs

**Conference**: ICLR 2027  
**arXiv**: [2610.18399](https://arxiv.org/abs/2610.18399)  
**OpenReview**: [https://openreview.net/forum?id=NNNxGpgVJ3](https://openreview.net/forum?id=NNNxGpgVJ3)  
**Code**: [https://github.com/EIT-NLP/Bifocal](https://github.com/EIT-NLP/Bifocal)  
**Area**: VLM Efficiency  
**Keywords**: visual token pruning, multimodal LLM, mixed granularity, training-free, visual grounding  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/](https://en.papernotes.org/ICLR2027/vlm_efficiency/bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms/)  

## TL;DR
To fix the severe collapse of training-free visual token pruners on fine-grained OCR and visual grounding despite strong general VQA scores, Bifocal introduces a two-stage mixed-granularity framework that separately allocates pre-LLM budgets to query-focused native patches, image-intrinsic native patches, and residual-pooled coarse context, followed by local-density-adjusted attention pruning inside the LLM, retaining over 90% of unpruned accuracy across all five ability groups on three MLLM families at roughly a quarter of the visual tokens.

## Background & Motivation
Visual token pruning has become a go-to technique for accelerating multimodal large language model (MLLM) inference, with many recent methods claiming 95%+ retention on standard VQA benchmarks using a quarter of the visual tokens or fewer. However, the authors systematically benchmark ten representative training-free methods (including FastV, PDrop, VisionZip, DART, Nüwa, HiPrune, EADP, SID, and VLM-Pruner) across three MLLM families (LLaVA-1.5-7B, Qwen2.5-VL-7B, and LLaVA-NeXT-7B) and 14 benchmarks spanning five ability groups (general VQA, reasoning, OCR/document understanding, object hallucination, and visual grounding). The results expose a stark imbalance: general VQA is forgiving enough that even random retention or plain pooling preserves most of the score, whereas fine-grained tasks degrade sharply or collapse. On LLaVA-1.5-7B with one-third of the tokens, HiPrune, EADP, and SID keep 93.9%–98.1% of general performance yet plummet to 9.5%–14.0% on grounding; Nüwa drops from 314 to 152 on OCRBench at 11% tokens.

The paper traces these failures to two structural flaws of the prevailing paradigm—scoring every patch with a single importance function and retaining the top-ranked native patches. First, a single ranking homogenizes the retained evidence: even when visual and textual cues are fused into one score, all patches compete in one ordering, biasing the budget toward whichever cue dominates. Controlled single-route experiments show that image-driven selection (CLS attention) and question-driven selection (word-patch similarity) pick largely disjoint regions—OCR favors the former while visual grounding relies on the latter—and merely splitting the budget evenly between them already tracks the upper envelope across tasks. Second, subset-based pruning breaks the dual integrity of the visual sequence: sparse, irregular native patches fracture global spatial organization (positional integrity) while discarding the rest of the scene (content integrity). Strikingly, even an oracle subset that keeps all 144 patches strictly on the ground-truth bounding box achieves only 39.1% Acc@0.5 on RefCOCO testA, whereas reallocating 64 of those slots to image-wide pooled tokens lifts accuracy to 63.0%, close to the unpruned 64.5%.

Because both bottlenecks stem from what the retained set contains rather than merely how accurately patches are ranked, refining a single scoring function is insufficient. **Core idea: replace single-ranking native subset selection with a training-free mixed-granularity framework that explicitly budgets three complementary token sets—query-focused fine evidence, image-intrinsic fine evidence, and residual-pooled coarse context—paired with density-adjusted attention pruning inside the LLM.**

## Method

### Overall Architecture
Bifocal operates as a training-free, two-stage pruning pipeline. Before the LLM (Stage 1), it restructures the full visual patch grid into a mixed-granularity sequence combining two separately budgeted fine-grained native patch sets with a full-image coarse context layer: query-focused evidence is selected via a soft conjunction of spatially smoothed word maps weighted by norm-debiased image saliency; image-intrinsic evidence is greedily expanded to maximize attention-weighted representational coverage over the rest of the image; and coarse context is formed by pooling only the unselected residual patches within spatial blocks and placing each pooled token at its block's attention-weighted centroid. Inside the LLM (Stage 2), once visual tokens have interacted with the full instruction through shallow causal layers, Bifocal prunes remaining redundancy at layer $L$ using text-to-image attention reweighted by local Stage-1 survival density.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: ViT patch features<br/>and question word embeddings"] --> B["Query-Focused Evidence Selection<br/>Norm-debiased CLS and soft word conjunction"]
    B --> C["Image-Intrinsic Evidence Selection<br/>Attention-weighted coverage greedy expansion"]
    C --> D["Coarse Context Construction<br/>Residual block pooling and centroid placement"]
    D --> E["Density-Adjusted In-LLM Pruning<br/>Stage 2 text-to-image attention filtering"]
    E --> F["Output: Compact visual sequence<br/>for downstream LLM layers"]
```

### Key Designs

**1. Query-Focused Evidence Selection: Norm-debiased image saliency guides word weighting and soft conjunction**

Before the LLM, the instruction has not undergone sentence-level contextualization. Existing pre-LLM pruners compress the question into a single mean or max vector and rank patches by cosine similarity, an OR-like rule where a strong match to one word ("red" on a fire hydrant) can outweigh a joint match ("red shirt"). Moreover, raw patch-level cosine similarity suffers from heavy single-cell estimation jitter. Bifocal computes a per-word cosine similarity map between each word embedding and projected patch features, applies a $3\times 3$ spatial mean filter to strip away uncorrelated high-frequency noise (verified via spatial autocorrelation and radial power spectra to leave contiguous object signal intact), and min-max normalizes each smoothed map so content and function words are compared by spatial shape rather than overall magnitude.

To weight informative words against noise words, Bifocal uses the ViT's CLS attention as an image-side referee, after removing a strong norm bias: high-norm patches—including low-information background attention sinks—retain a cross-image shared high-norm direction even after LayerNorm, which turns softmax CLS attention into a multiplicative product of norm gain and content score. Regressing the smoothed CLS attention $\tilde{a}$ onto the smoothed projected patch norm $\nu$ via per-image least squares and taking the residual isolates the debiased image saliency map:

$$S_j = \tilde{a}_j - (\hat{\beta}\nu_j + \hat{b})$$

Each normalized word map $\hat{s}_w$ is weighted by $\alpha_w \propto \mathrm{relu}(\mathrm{corr}(\hat{s}_w, S))$, discarding words that disagree with image content, and combined via a weighted geometric mean $R_j = \prod_w \hat{s}_w(j)^{\alpha_w}$—a soft AND that rewards patches jointly supported by relevant query words. Finally, Bifocal combines min-max normalized $R_j$, $S_j$, and a background penalty $B_j = -\nu_j$ through an unweighted geometric mean to produce the query-focused score $I_j$ and retain the top-$K$ native patches.

**2. Image-Intrinsic Evidence Selection: Greedy maximization of attention-weighted representational coverage**

Word-level matching has two inherent blind spots before the LLM: the queried object may be absent from the image (inducing hallucination when the model only sees word-like fragments), or the answer may reside in regions never named in the prompt (common in OCR and scene-level reasoning). Bifocal therefore dedicates an independent budget of $N_i$ native patches to image-intrinsic evidence that represents the remainder of the scene without duplicating already retained regions.

Initialized with the query-focused set $\mathcal{A}$, each patch $j$'s current coverage is its maximum non-negative cosine similarity to any token in $\mathcal{A}$, and overall representational coverage weights every patch by its CLS attention $a_j$:

$$F(\mathcal{A}) = \sum_j a_j \cdot \max\left(0, \max_{i \in \mathcal{A}} \cos(x_j, x_i)\right)$$

Because the $\max$ operator yields zero gain for near-duplicate patches, $F(\mathcal{A})$ is monotone and submodular. Bifocal greedily adds the patch with the largest marginal gain $\Delta(t) = \sum_j a_j\,\mathrm{relu}(\cos(x_t, x_j) - \mathrm{cov}_j)$ at each step and updates $\mathrm{cov}_j$, spreading the budget over diverse, semantically salient regions left uncovered by the query branch.

**3. Coarse Context Construction: Attention-weighted pooling of residual block patches with centroid placement**

Even with both fine-grained evidence sets, keeping only a sparse subset of native patches leaves large empty holes across the 2D grid, damaging both positional and content integrity. Bifocal partitions the image into spatial blocks and, within each block $\mathcal{B}_b$, averages only the residual patches $\mathcal{R}_b = \mathcal{B}_b \setminus \mathcal{Q}$ that were not selected as fine evidence, weighted by their CLS attention. Every original patch thus either appears natively at full resolution or feeds into exactly one coarse token, eliminating cross-granularity redundancy under a tight budget.

Rather than assigning each coarse token to a fixed block corner or center, Bifocal computes the CLS-attention-weighted spatial centroid over all patches in $\mathcal{B}_b$, rounds it to the nearest grid coordinate $\hat{r}_b$, and inserts the coarse token at that position in the visual sequence. This compactly summarizes discarded background and neighborhood content while restoring an even, image-wide positional scaffold crucial for localization.

**4. Density-Adjusted In-LLM Pruning: Correcting isolated-token attention spikes on sparse grids**

After Stage 1 constructs the mixed-granularity sequence, visual tokens pass through early LLM layers where causal self-attention fuses them with the full question, leaving additional redundancy that can be safely removed. Following FastV, Bifocal scores each visual token at LLM layer $L$ by the attention $t_j$ it receives from the final text token and retains the top-$K$.

Because the visual grid entering the LLM is already sparse after Stage 1, raw text-to-image attention frequently spikes on isolated surviving tokens whose spatial neighbors were pruned away. To preserve local structural coherence, Bifocal multiplies each attention score by a local-density prior $d_j$—the fraction of token $j$'s neighborhood that survived Stage 1—yielding $\tilde{t}_j = t_j \cdot d_j$ for Stage-2 ranking.

### A Worked Example
Consider LLaVA-1.5-7B localizing a specific donut among several distractors from an unpruned $24\times 24 = 576$-patch grid under a layer-averaged budget of 128 visual tokens (~22.2%). In Stage 1, Bifocal outputs 224 mixed-granularity tokens: it first smooths per-word cosine maps with a $3\times 3$ filter and combines them via norm-debiased CLS weighting into a soft conjunction to select 80 query-focused native patches clustered on the described donut; next, starting from those 80 tokens, greedy representational coverage selects 80 image-intrinsic native patches distributed across the remaining donuts and table context; finally, across 64 spatial blocks, residual unselected patches in each block are attention-pooled into 64 coarse tokens placed at their block attention centroids. After shallow LLM layers contextualize these 224 tokens with the prompt, Stage 2 applies density-adjusted text-to-image attention pruning at layer $L$ to hit the 128-token layer average, achieving 101.8% of the unpruned grounding accuracy on RefCOCO/+/g.

## Key Experimental Results

### Main Results
Bifocal is evaluated against ten baselines across three MLLM architectures (LLaVA-1.5-7B, Qwen2.5-VL-7B, and LLaVA-NeXT-7B) and three token budgets each (nine model-budget settings total) over 14 benchmarks. Representative results on LLaVA-1.5-7B and Qwen2.5-VL-7B (percentages denote average retention relative to the unpruned baseline) are summarized below:

| Model & Budget | Method | VQAv2 / GQA | TextVQA | OCRBench | DocVQA | POPE | General Avg. | Grounding Avg. (REC) |
|---|---|---|---|---|---|---|---|---|
| **LLaVA-1.5-7B** (Unpruned 576) | Baseline | 78.5 / 61.9 | 46.0 | 314 | 21.5 | 85.9 | 100.0% | 100.0% |
| LLaVA-1.5-7B (Avg. 128) | VisionZip | 75.6 / 57.7 | 43.8 | 298 | 18.8 | 82.9 | 95.2% | — |
| LLaVA-1.5-7B (Avg. 128) | HiPrune | 74.9 / 57.3 | 43.6 | 296 | 19.3 | 82.8 | 95.0% | 5.8% |
| LLaVA-1.5-7B (Avg. 128) | VLM-Pruner | 77.1 / 60.3 | 42.6 | 294 | 17.8 | 84.4 | 94.8% | 50.8% |
| LLaVA-1.5-7B (Avg. 128) | EADP | 76.5 / 59.6 | 41.4 | 290 | 17.2 | 87.2 | 94.5% | 8.3% |
| LLaVA-1.5-7B (Avg. 128) | Nüwa | 77.1 / 60.3 | 43.5 | 202 | 19.0 | 83.6 | 93.6% | 91.1% |
| LLaVA-1.5-7B (Avg. 128) | **Bifocal (Ours)** | **77.6 / 60.5** | **45.6** | 262 | **20.4** | 84.7 | **96.3%** | **101.8%** |
| **Qwen2.5-VL-7B** (Unpruned 100%) | Baseline | — / 60.9 | 82.8 | 842 | 94.7 | 86.4 | 100.0% | 100.0% |
| Qwen2.5-VL-7B (Retain 25%) | Nüwa | — / 58.5 | 77.9 | 680 | 87.8 | 85.7 | 93.4% | 85.4% |
| Qwen2.5-VL-7B (Retain 25%) | VLM-Pruner | — / 58.9 | 76.3 | 678 | 76.8 | 84.9 | 90.3% | 49.1% |
| Qwen2.5-VL-7B (Retain 25%) | EADP | — / 58.6 | 70.8 | 641 | 66.7 | 83.3 | 86.8% | 67.9% |
| Qwen2.5-VL-7B (Retain 25%) | **Bifocal (Ours)** | — / **59.5** | **80.3** | **711** | **90.3** | **86.2** | **94.9%** | **90.2%** |
| Qwen2.5-VL-7B (Retain 15%) | Nüwa | — / 56.2 | 72.2 | 540 | 75.5 | 84.0 | 86.7% | 58.0% |
| Qwen2.5-VL-7B (Retain 15%) | **Bifocal (Ours)** | — / **57.7** | **76.3** | **578** | **81.1** | **85.3** | **89.0%** | **67.9%** |

On the dynamic high-resolution **LLaVA-NeXT-7B** (anyres) backbone, the separation widens further: at ~640 average tokens, no baseline exceeds 72.8% grounding retention (Nüwa), while VisionZip collapses to 10.1%; Bifocal retains **99.1%** on general benchmarks and **90.7%** on grounding. Even at ~160 tokens, Bifocal holds **52.1%** on grounding versus 19.0% for Nüwa. In practical efficiency profiling on LLaVA-1.5-7B (TextVQA, 128 tokens), Bifocal cuts FLOPs from 8.450T to 2.458T and reduces TTFT from 89.32 ms to 70.61 ms (**1.27× speedup**) with 13.4 GiB peak memory (no memory overhead over the 13.5 GiB baseline).

### Ablation Study
Ablating the Stage-1 token allocation among coarse context ($C$), image-intrinsic ($I$), and query-focused ($Q$) tokens on LLaVA-1.5-7B (224 Stage-1 tokens, 128 layer-averaged tokens, identical Stage-2 pruning):

| Config ($C$ / $I$ / $Q$) | GQA | OCRBench | DocVQA | POPE | RefCOCO+ testA / testB | General Avg. | Grounding Avg. (REC) | Note |
|---|---|---|---|---|---|---|---|---|
| Baseline (576) | 61.9 | 314 | 21.5 | 85.9 | 59.4 / 38.9 | 100.0% | 100.0% | unpruned baseline |
| – / 224 / – | 60.6 | 200 | 20.9 | 84.3 | 49.7 / 32.5 | 93.6% | 83.6% | image-intrinsic only; weakest grounding |
| – / 112 / 112 | 59.8 | 213 | 21.2 | 84.2 | 55.0 / 38.3 | 93.9% | 95.5% | dual fine evidence boosts grounding |
| – / – / 224 | 59.6 | 242 | 20.8 | 83.7 | 56.5 / 38.5 | 93.9% | 97.0% | query-focused only; lower POPE |
| 64 / 160 / – | 60.3 | 209 | 19.4 | 83.7 | 53.1 / 34.4 | 92.9% | 89.0% | adding $C$ lifts REC by +5.4% over $I$ alone |
| 64 / – / 160 | 60.0 | 226 | 19.3 | 83.2 | 58.6 / 40.8 | 92.2% | 101.8% | removing $I$ drops POPE to 83.2 |
| **64 / 80 / 80 (Full)** | **60.5** | **262** | **20.4** | **84.7** | **60.3 / 40.4** | **95.4%** | **102.7%** | only config leading both averages |

In addition, Appendix B validates the framework independently by plugging existing pruners into it under matched total budgets: replacing the image-intrinsic branch with HiPrune or VisionZip (LLaVA-1.5-7B) and the query-focused branch with EADP (Qwen2.5-VL-7B) improves per-dataset grounding Acc@0.5 by **+13.4 to +20.6**, **+9.7 to +15.1**, and **+10.9 to +12.4** points respectively, while lifting overall averages by 6.8–9.7 points.

### Key Findings
- **All three token sets play distinct, non-interchangeable roles**: coarse context $C$ drives the largest grounding gains (+5.4% over $I$ alone, +4.8% over $Q$ alone); image-intrinsic evidence $I$ provides scene-wide coverage that suppresses hallucination (removing $I$ drops POPE from 84.7 to 83.2 and general average from 95.4% to 92.2%); query-focused evidence $Q$ is indispensable for localization (removing $Q$ drops REC from 102.7% to 89.0%).
- **Only method above 90% across every ability group at ~25% tokens**: across all three MLLM families at roughly a quarter of the visual tokens, every baseline falls below 90% in at least one group (usually grounding or OCR), whereas Bifocal stays above 90% in all five groups and ranks first in both general and grounding averages across all nine model-budget settings.
- **Pruning surpasses unpruned grounding on LLaVA-1.5-7B**: at 192 and 128 tokens, Bifocal achieves 111.0% and 101.8% of unpruned grounding accuracy on LLaVA-1.5-7B, suggesting that suppressing high-norm background distractors while emphasizing query-relevant foreground sharpens bounding-box prediction.
- **Advantage widens under aggressive compression**: at 15% tokens on Qwen2.5-VL-7B, deduplication pruners DART and VLM-Pruner collapse to 6.9% and 9.5% grounding retention, while Bifocal maintains 67.9%—nearly 10 points ahead of the second-best method (Nüwa at 58.0%).

## Highlights & Insights
- **Controlled diagnosis pinpointing structural failure modes**: the sharpest "aha" result is Figure 3—keeping 144 oracle patches strictly inside the ground-truth box yields only 39.1% Acc@0.5 on RefCOCO testA, whereas trading 64 slots for full-image pooled tokens jumps to 63.0%. Fine-grained failure is driven as much by broken spatial and content integrity as by imperfect token ranking.
- **Closed-form analysis and first-order debiasing of ViT CLS norm bias**: Appendix D shows that LayerNorm removes vector length but leaves a shared cross-image high-norm direction ($\gamma = 0.96$) encoded as alignment, turning CLS attention into a multiplicative norm gain; a simple per-image least-squares linear residual cleanly suppresses background sinks while preserving genuine content ranking. This lightweight correction transfers directly to any ViT CLS-based pruning, segmentation, or retrieval pipeline.
- **Spectral validation of $3\times 3$ cosine-map smoothing**: autocorrelation and 2D radial power spectrum analyses verify that per-word cosine similarity contains a flat high-frequency white-noise plateau while object semantics live at low spatial frequencies, making a cheap $3\times 3$ mean filter both effective and content-safe.
- **Model- and scorer-agnostic framework value**: wrapping existing pruners (HiPrune, VisionZip, EADP) inside the mixed-granularity budget allocation immediately delivers 10–20 point grounding gains without retraining.

## Limitations & Future Work
- **Fixed manual budget split across $(C, I, Q)$**: Stage-1 token ratios (e.g., 64 / 80 / 80) are fixed rather than adapted to prompt type or visual text density; on dense text-heavy OCRBench under LLaVA-1.5 (128 tokens), Bifocal scores 262 versus 298 for VisionZip because reserving fixed slots for query and coarse tokens slightly crowds out fine-grained text patches.
- **Unverified on multi-image and long-video inputs**: experiments cover single-image and dynamic-crop high-resolution backbones (LLaVA-NeXT), leaving spatiotemporal scaling of greedy coverage and centroid pooling on long video streams open.
- **Modest pre-LLM overhead relative to pure visual-attention pruners**: per-word smoothing, linear regression, and greedy coverage make Bifocal's TTFT (70.61 ms, 1.27× speedup) slightly slower than VisionZip (65.42 ms, 1.37×) and HiPrune (64.75 ms, 1.38×) at 128 tokens. Future work can explore adaptive query/image-conditioned budget allocation and vectorized or approximate submodular selection to reduce Stage-1 latency.

## Related Work & Insights
- **vs Nüwa (ICLR 2026)**: Nüwa also targets spatial integrity and strongly outperforms other baselines on grounding, yet suffers severe OCR erosion (OCRBench drops to 202 at 128 tokens and 152 at 64 tokens on LLaVA-1.5). Bifocal's explicit separation of query-focused and image-intrinsic fine evidence preserves both OCR and grounding simultaneously.
- **vs VisionZip / HiPrune / DART (image-guided & deduplication pruners)**: these pre-LLM methods are fast and near-lossless on general VQA, but lack query guidance and break spatial layout, causing grounding accuracy to collapse (5%–10% on LLaVA-1.5). Integrating them into Bifocal's mixed-granularity framework recovers 10–20 points on grounding.
- **vs FastV / PDrop / EADP (text-guided & in-LLM pruners)**: relying solely on word similarity or in-LLM attention is vulnerable to word-level false positives, hallucination, and attention spikes on isolated tokens in sparse grids. Bifocal combines pre-LLM mixed-granularity reconstruction with density-adjusted Stage-2 pruning for stronger cross-task robustness at 1.27× real speedup.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks out of single-ranking native subset pruning with a principled mixed-granularity framework and an analytical norm-debiasing derivation for ViT CLS attention.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three MLLM families, 14 benchmarks (20 evaluations), ten baselines, plug-in framework tests, and real TTFT/memory profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from empirical diagnosis to mathematical derivation and ablations, with unusually rigorous spectral and norm-bias analyses in the appendices.
- Value: ⭐⭐⭐⭐⭐ Training-free, open-source, and immediately practical—ranking first across all nine model-budget settings while also boosting existing pruners as a drop-in framework.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition](../../AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec.md)
- [\[NeurIPS 2025\] SCOPE: Saliency-Coverage Oriented Token Pruning for Efficient Multimodal LLMs](../../NeurIPS2025/vlm_efficiency/scope_saliency-coverage_oriented_token_pruning_for_efficient_multimodel_llms.md)
- [\[AAAI 2027\] Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](../../AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i.md)
- [\[CVPR 2026\] ZOO-Prune: Training-Free Token Pruning via Zeroth-Order Gradient Estimation in Vision-Language Models](../../CVPR2026/vlm_efficiency/zoo-prune_training-free_token_pruning_via_zeroth-order_gradient_estimation_in_vi.md)
- [\[ICLR 2027\] WIRE: Weight Space Implicit Representation Encoding of Frozen Video LLMs](wire_weight_space_implicit_representation_encoding_of_frozen_video_llms.md)

</div>

<!-- RELATED:END -->
