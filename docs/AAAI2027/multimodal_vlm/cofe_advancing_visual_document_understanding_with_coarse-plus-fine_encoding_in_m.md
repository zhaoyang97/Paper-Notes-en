---
title: >-
  [Paper Note] CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models
description: >-
  [AAAI 2027][Multimodal VLM][Visual Document Understanding] CoFE preserves page layout with a thumbnail and selectively adds native-resolution details to shorten the visual context of Qwen3-VL.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Visual Document Understanding
  - Visual Context Compression
  - Dual-Stream Encoding
content_hash: 90b868a96aba507c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m/) for clean math rendering, diagrams, and cross-venue search.

# CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models

**Conference**: AAAI 2027 (acceptance reported by the authors)  
**arXiv**: [2612.08174](https://arxiv.org/abs/2612.08174)  
**Code**: [https://github.com/Xigmoid/CoFE](https://github.com/Xigmoid/CoFE)  
**Area**: Multimodal VLM  
**Keywords**: visual document understanding, visual context compression, dual-stream encoding, on-policy self-distillation  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m/](https://en.papernotes.org/AAAI2027/multimodal_vlm/cofe_advancing_visual_document_understanding_with_coarse-plus-fine_encoding_in_m/)  

## TL;DR

CoFE lets Qwen3-VL read page layout from a full-page thumbnail and recover details from gated native-resolution features, cutting non-padding visual tokens per page from 1,312 to 282 and scoring highest on six of ten tasks in the main table after reinforcement learning with verifiable rewards.

## Background & Motivation

Scanned PDFs convey more than the transcribed text. Which row contains a number, which paragraph a footnote belongs to, and which curve corresponds to a legend marker all depend on the layout. Running optical character recognition (OCR) and then passing plain text to a large language model (LLM) can introduce transcription and reading-order errors or discard these relationships. An end-to-end vision-language model can read the page directly, but its encoder determines what it can see. Fixed-canvas models such as LLaVA can lose small text during resizing. Models such as InternVL combine a global image with local tiles, improving local legibility but breaking continuity in the high-resolution view.

Qwen3-VL's native-resolution encoder keeps the page intact instead of resizing or tiling it to a fixed input size, at the cost of a sequence that grows with the number of pixels. In Figure 1, an A4 page at 40 DPI supports some DocVQA capability, while the marginal benefits of increasing resolution diminish above 120 DPI. In a long PDF, native-resolution tokens consume the context window and make repeated generation during on-policy training harder to afford. Yet adapting the decoder to low-resolution pages alone cannot reliably recover glyphs already lost in rendering.

**Core idea: keep the full-page thumbnail as the layout-preserving representation, compress native-resolution evidence that it does not adequately express into a fixed-length supplement, and give both to the LLM.**

## Method

### Overall Architecture

The input is a document rendered page by page and a task prompt; the LLM generates an answer, transcription, description, or summary. Dual-stream encoding reads a 120-DPI full page and its 40-DPI thumbnail with the same visual backbone. Differential-resolution feature fusion retains the thumbnail grid and extracts a set of gated detail tokens. 2D position re-encoding places both sets in a virtual grid for Qwen3-VL; inference requires neither an external OCR parser nor a high-resolution teacher.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Same document page<br/>120 / 40 DPI"] --> B["Dual-stream encoding"]
    B -->|Native and thumbnail features| C["Differential-resolution<br/>feature fusion"]
    C -->|Detail and thumbnail tokens| D["2D position re-encoding"]
    D --> E["Qwen3-VL"]
    Q["Task prompt"] --> E
    E --> F["Text output"]
```

### Key Designs

**1. Dual-stream encoding: adapt only the thumbnail branch to low DPI**

Two renders of the same page share one visual backbone instead of using separate vision towers. The native-resolution branch follows the pretrained visual path, while only the thumbnail branch activates resolution-conditioned LoRA in the visual encoder and spatial merger. The native spatial merger uses $2\times2$ groups, reducing the token count to one quarter of its pre-merger length. The low-resolution branch uses its own merging and normalization to retain thumbnail tokens in their actual row and column arrangement.

The LoRA rank is 16 and its scaling factor is 32. The adapter remains conditional at inference time: permanently merging its update into the shared weights would also change the native branch. In Figure 4a, adapting only the thumbnail or adapting both branches produces better convergence than adapting only the native branch, supporting the choice to spend the adaptation budget on the input with the greater distribution shift. This does not save the second visual pass; it keeps a source of detail unaffected by low-resolution adaptation.

**2. Differential-resolution feature fusion: suppress duplicates with a thumbnail-conditioned gate**

CoFE does not send the full native-resolution feature sequence to the LLM. It uses a thumbnail-conditioned gate to extract a fixed number of abstract detail tokens. Each branch has its own set of learnable queries, with 128 per set by default. Cross-attention resamples each branch's features into equal-length native-resolution slots $U^h$ and thumbnail slots $U^l$. The thumbnail slots provide a gating signal rather than replacing the directly retained thumbnail grid. The gate attenuates native-resolution slots elementwise after resampling (Equation 5):

$$
G=\sigma(W_g U^l+b_g),\qquad D=(1-G)\odot U^h.
$$

Higher gate values suppress the corresponding native-resolution features. Details not adequately represented in the thumbnail can survive, then pass through a feed-forward projection and layer normalization to match the LLM input dimension. This soft feature mask neither crops pixels nor uses the user question to locate evidence in advance. Slotwise gating relies on correspondence: Appendix D describes a shared query initialization basis and joint adaptation through the Stage I OCR loss. It reports mean spatial cross-correlations of 0.78 for matching attention maps and 0.11 for non-matching ones. This supports slot correspondence without establishing that each slot isolates a unique piece of evidence.

**3. 2D position re-encoding: preserve thumbnail geometry without assigning detail tokens to pixels**

Detail tokens resample features from the full page and have no one-to-one mapping to image patches. CoFE places them in raster order in a prefix panel as wide as the thumbnail, pads only the vacant cells in its final row with shared null tokens, and puts the thumbnail grid below it. All thumbnail row indices shift by the same amount, preserving column indices and relative geometry. Panel coordinates provide a virtual grid rather than actual detail locations. The temporal coordinate is fixed for still pages; a page offset places the resulting grid in the full multimodal sequence.

Qwen3-VL applies rotary positional encoding (RoPE) to queries and keys inside each LLM attention layer instead of rotating the fused input embeddings directly. For DeepStack, selected intermediate visual layers also extract detail features and merge thumbnail features separately, using the same padding positions, sequence order, and position indices as the final layer. This keeps the visual features injected at different LLM depths token-aligned without a separate positioning scheme.

### A Worked Example

Consider a report page with a question about the unit specified in a column's footnote. The 40-DPI thumbnail may show the title, column boundaries, and footnote area but not the unit abbreviation. The 120-DPI branch reads the same full page. Its 128 resampled slots are not dedicated to the footnote, but gating can suppress content visible in both branches and leave capacity for small text.

In the per-page example in Appendix D, 128 detail tokens and 154 thumbnail tokens make 282 non-padding tokens; the actual sequence may also contain less than one row of null tokens. Both representations go to the LLM, which generates the unit as text rather than returning a detail slot's coordinates. This illustrates the data flow, not a reported test item.

### Loss & Training

Training first makes the added visual interface interpretable to the base model, then adapts the LLM to the fused visual representation, and finally optimizes for task answers. None of these training signals appears in the inference diagram above. All three stages run on 8 NVIDIA A800 GPUs; Appendix C reports 1,000, 1,200, and 200 optimization steps, respectively.

Stage I freezes the original model and trains only the added visual modules using OCR transcription supervision annotated with MinerU2.5-pro. The curriculum begins with low-information samples: information volume is the product of page count, normalized page extent in inches, and estimated text tokens per inch. A sparse slide deck and a dense newspaper can therefore have different difficulty at the same page count. The maximum context and response lengths for this stage are 32,768 and 8,192 tokens, respectively.

Stage II freezes the entire visual component and updates only the LLM. Resolution-differential on-policy self-distillation (RD-OPSD) starts with a short supervised fine-tuning (SFT) warm-up. The student then uses CoFE's compact input to generate answer prefixes, while the teacher reads the page at 120 DPI through the original Qwen3-VL visual path. Both predict the next-token distribution given the same question and student-generated prefix. The student minimizes the teacher-to-student KL divergence averaged over generated positions. Unlike SFT on a fixed teacher answer, this teaches the student on prefixes it can actually reach. The training mixture includes 15% OCR examples to preserve recognition; these examples need no online student rollouts.

Synthetic questions cover four axes: recognition versus reasoning, single-modal versus cross-modal, single-document versus cross-document, and open-ended versus multiple choice. Let $y^*$ be the answer generated by the teacher at high DPI, $q$ the question, and $I_l$ and $I_h$ the thumbnail and native-resolution image, respectively. Filtering compares the perplexity of the same answer conditioned on the two images (Equation 13):

$$
\Delta\mathrm{PPL}(q)=\mathrm{PPL}(y^*\mid I_l,q)-\mathrm{PPL}(y^*\mid I_h,q).
$$

Only questions above a threshold remain, concentrating distillation on items whose evidence is more likely to disappear at lower DPI. The filter uses the thumbnail, not the student's fused input, and the teacher's answer is not a human reference. The difference measures sensitivity to resolution, not correctness.

Stage III keeps the visual component frozen and applies reinforcement learning with verifiable rewards (RLVR). A rule-based verifier scores outputs for tasks such as multiple choice, short extraction, arithmetic, tables, and charts; group relative policy optimization (GRPO) updates the LLM. Appendix B also describes filtering candidates by verifiability, page deduplication and quotas, and resolution sensitivity. The volumes in Appendix Table 7 are planning estimates, not independently verified run statistics.

## Key Experimental Results

### Main Results

The following tasks are drawn from Table 1. CoFE denotes the checkpoint after the first two stages. Higher is better within each task, but different metrics and scales should not be compared directly. ANLS is average normalized Levenshtein similarity; CIDEr measures agreement with reference captions.

| Dataset | Metric | mPLUG-DocOwl2 | Qwen3-VL 120 DPI | CoFE | CoFE + RLVR |
|---|---|---:|---:|---:|---:|
| DocVQA | ANLS | 80.7 | 92.3 | 87.8 | 89.6 |
| InfoVQA | ANLS | 46.4 | 78.9 | 68.2 | 72.5 |
| WTQ | Denotation accuracy | 36.5 | 52.4 | 46.5 | 56.8 |
| TabFact | Accuracy | 78.2 | 81.2 | 79.5 | 84.0 |
| ChartQA | Accuracy | 70.0 | 81.6 | 76.2 | 84.8 |
| TextCaps | CIDEr | 131.8 | 136.2 | 132.5 | 141.5 |

In Table 1, CoFE with RLVR beats Qwen3-VL at 120 DPI on seven of ten visual document understanding tasks and scores highest among all models in the table on six. The main text reports 285 visual tokens per page, whereas Table 1 and Appendix D report 282 non-padding tokens. The appendix notes that grid padding varies by page; the text does not explicitly reconcile the counts. From 1,312 to 282, the non-padding sequence falls to about $1/4.65$ of the original length. Appendix F defines the aggregate gain over mPLUG-DocOwl2 as the arithmetic mean of ten relative gains and reports 13.1%, but recomputing the same statistic from the RLVR and mPLUG-DocOwl2 rows in Table 1 gives about 25.8%. The task-by-task comparison is used here.

| Long-context dataset (Table 2) | Qwen3-VL 72 DPI | Qwen3-VL 120 DPI | CoFE + RLVR | Point difference vs. 72 DPI / 120 DPI |
|---|---:|---:|---:|---:|
| LongBench average | 47.79 | 50.60 | 53.95 | +6.16 / +3.35 |
| LooGLE average | 20.86 | 10.73 | 30.85 | +9.99 / +20.12 |

The +6.16 and +9.99 annotations in Table 2 refer to 72 DPI, not 120 DPI. On LooGLE, the 120-DPI baseline overflows on 61.38% of examples. The text reports no overflow for CoFE, but its overflow entry in Table 2 is unfilled. Appendix A's description of which LongBench sub-tasks were included does not fully match the columns in Table 2, so the reported averages are quoted without assuming the protocols agree.

### Ablation Study

Table 13 in Appendix E compares variants with the same 282-token budget. Its final row runs only Stage I and is not a visual component ablation. The reported ten-task mean averages scores with different scales and is not an accuracy measure.

| Config | Ten-task mean | Point difference vs. default | Note |
|---|---:|---:|---|
| Full CoFE (Stages I+II) | 96.37 | 0.00 | Default configuration |
| Without 2D position re-encoding | 63.70 | -32.67 | Uses 1D concatenation |
| Without thumbnail-conditioned gating | 87.40 | -8.97 | Keeps redundant features after resampling |
| CoFE Stage I only | 80.46 | -15.91 | Omits Stage II calibration |

### Key Findings

- Removing 2D position re-encoding has the largest effect among these comparisons. In Table 12, at matching stage budgets, the single-stream 72-DPI baseline averages 95.83 with 456 tokens, while CoFE averages 96.37 with 282. The slightly higher mean does not imply gains on every task.
- Detail capacity shows diminishing returns on WTQ: 64, 128, and 256 queries yield scores of 44.4, 46.5, and 46.8. In Figure 5, RD-OPSD warm-up with filtered questions outperforms random question selection and SFT on the same filtered data. The OCR-aligned cold start eventually reaches zero success rate in the reported setup.
- The common non-overflow subset accounts for 38.62% of LooGLE. CoFE + RLVR and the 120-DPI baseline score 31.45 and 30.82 on those examples, a gap of only 0.63 points. Not all of the full-set gain comes from reading more accurately; fitting the document in context is itself a benefit.
- Dual-stream visual encoding does not lower time to first token. At 50 pages, Appendix Table 11 reports peak prefill memory of 10.51 and 17.44 GiB and time to first token of 131.3 and 57.0 ms for CoFE and native Qwen3-VL, respectively. The main text accompanying Figure 6 instead gives latency values of 141.5 and 36.8 ms. The two sets of absolute values differ, but both show that LLM-side memory savings come with higher time to first token than the native single-stream baseline.

## Highlights & Insights

- The high-resolution branch is a supplement, not an expensive replacement for the thumbnail. CoFE saves visual sequence length at the LLM input, not the work of encoding the native image. Assessing this kind of compression therefore requires separate measures for visual compute and LLM prefill.
- Resolution-gap filtering connects the visual architecture to the data curriculum: it prioritizes evidence such as small text and fine tables that tends to disappear after resizing. A similar design could be tested on other large-image reading tasks, but it would be important to verify that the perplexity gap identifies missing evidence rather than teacher preferences.

## Limitations & Future Work

- The authors report that dense, uniform text smaller than 6 points can leave the gate broadly open, stretching the fixed budget of 128 queries. Dense multiline charts and translucent overlays can also cause values to be assigned to the wrong curve. A density-adaptive detail budget is a direct extension, but should be evaluated on worst-case length and time to first token.
- The main results use the 8B backbone. The appendix gives distillation optimization traces for 4B and 8B, not a controlled comparison of task scores. Appendix E demonstrates portability to GLM-4.1V-9B without DeepStack, but this does not establish robustness across languages, fonts, or scanning quality.
- More controlled tests could separate the benefits of retaining visual evidence, calibrating the LLM, and reducing truncation, using fixed page budgets and consistent latency settings. Such tests should also report the page types with the poorest results.

## Related Work & Insights

- **vs mPLUG-DocOwl2 / HVFA**: These methods enhance compact global representations with local high-resolution tiles. CoFE keeps the native-resolution page intact and applies resampling and thumbnail-conditioned gating to its full-page features. Both compress input to the LLM, but they differ in whether the native-resolution view retains global continuity before detail extraction.
- **vs Glyph / single-stream on-policy distillation**: Low-resolution input and distillation reduce context but cannot supply visual evidence that has disappeared. CoFE pays for a second visual pass to supply high-DPI residual information at inference; the teacher is only used for training-time calibration.

## Rating

- Novelty: 4/5. Differential gating and the virtual 2D grid address how high- and low-resolution features can enter the same LLM interface.
- Experimental Thoroughness: 4/5. The paper includes matched training budgets, component ablations, and a non-overflow control, but some reported protocols and figures are not fully reconciled.
- Writing Quality: 3/5. Figure 3 and the appendix explain the mechanism clearly, while some headline gains and token counts require cross-checking.
- Value: 4/5. It is useful for long-document systems constrained by context length or prefill memory, not a general way to reduce latency.
