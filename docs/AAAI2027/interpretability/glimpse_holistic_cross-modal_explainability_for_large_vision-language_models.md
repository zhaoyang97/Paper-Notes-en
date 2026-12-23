---
title: >-
  [Paper Note] GLIMPSE: Holistic Cross-Modal Explainability for Large Vision-Language Models
description: >-
  [AAAI2027][Multimodal VLM][Interpretability] GLIMPSE weights attention heads, decoder layers, and generated tokens to explain free-form answers, attaining the lowest deletion AUC in all 16 backbone–benchmark combinations evaluated.
tags:
  - AAAI2027
  - Multimodal VLM
  - Interpretability
  - Cross-modal attribution
  - Saliency maps
content_hash: 78b2257ba7c444a0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/interpretability/glimpse_holistic_cross-modal_explainability_for_large_vision-language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/interpretability/glimpse_holistic_cross-modal_explainability_for_large_vision-language_models/) for clean math rendering, diagrams, and cross-venue search.

# GLIMPSE: Holistic Cross-Modal Explainability for Large Vision-Language Models

**Conference**: AAAI2027 (acceptance reported by the author only)  
**arXiv**: [2506.18985](https://arxiv.org/abs/2506.18985)  
**Area**: Interpretability  
**Keywords**: interpretability, vision-language models, cross-modal attribution, saliency maps, faithfulness  
**Web**: [https://en.papernotes.org/AAAI2027/interpretability/glimpse_holistic_cross-modal_explainability_for_large_vision-language_models/](https://en.papernotes.org/AAAI2027/interpretability/glimpse_holistic_cross-modal_explainability_for_large_vision-language_models/)  

## TL;DR

GLIMPSE provides white-box attribution for existing free-form answers, weighting attention heads, decoder layers, and generated tokens to combine local evidence into response-level saliency maps and achieving the lowest deletion AUC in all 16 backbone–benchmark combinations.

## Background & Motivation

A vision-language model (VLM) need not answer with a single class or phrase: it may name an object in one sentence and explain its color, location, or other evidence in the next. Even with one saliency map per token, averaging those maps is not necessarily a good explanation for the whole answer: punctuation, common connectives, and the words carrying visual evidence get equal weight. Raw attention weights show where the model allocates attention, but not how strengthening a connection would affect the current prediction.

Another way to explain the entire answer is to mask the image repeatedly and query the model, but long answers and fine patch grids increase that cost. Propagating attention through the decoder avoids repeated masking but can amplify irrelevant connections across layers. Moreover, which image patch matters depends on whether the current token addresses the question, while which prompt token matters depends on whether it is linked to visual evidence.

**Core idea: trace evidence across layers for each generated token, then use complementary-modality relevance and token confidence to determine its share of the response-level attribution.**

## Method

### Overall Architecture

GLIMPSE leaves generation unchanged and requires no additional training. It takes the image, question prompt, and existing model answer, with their tokens occupying a single causal sequence in the decoder. Within-layer evidence extraction is followed by adaptive layer propagation and cross-modal token aggregation, yielding an image heatmap, prompt-token saliency, and joint relevance scores for answer tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image, prompt, and answer"] --> B["Within-layer<br/>evidence extraction"]
    B --> C["Adaptive layer<br/>propagation"]
    C --> D["Cross-modal<br/>token aggregation"]
    D --> E["Image heatmap, prompt saliency,<br/>and answer-token scores"]
```

### Key Designs

**1. Within-layer evidence extraction: fuse heads by agreement between attention and positive gradients**

Attention heads in the same layer are not interchangeable. For the generated token being explained, GLIMPSE back-propagates the token logit to the attention weights, multiplies the gradients and weights elementwise, and retains only positive contributions to build a local evidence map for each head. A position with high attention but a negative gradient thus does not light up on the positive evidence map. This measures local sensitivity rather than proving that a connection is indispensable.

The method does not choose heads by absolute gradient mass. It divides the total positive contribution by the positive gradient mass, treating the positive gradients as a distribution over which it averages attention. A head receives a larger fusion weight when its strongest attention coincides with positive gradients. The across-head softmax temperature is $0.5$. The fused map's total mass before normalization is retained for layer weighting; the map used for propagation is row-normalized (§3.2, Eqs. 5–8).

**2. Adaptive layer propagation: combine relevance mass and residual write magnitude in one layer weight**

Local gradients alone do not describe how much each layer actually changes the residual stream. GLIMPSE measures relevance mass as the sum of absolute entries in the fused map before row normalization, and residual write magnitude as the Frobenius norm of the change in hidden states across the layer. The latter covers all sequence positions and hidden dimensions. The two signals capture how much positive evidence the layer contains for the target token and how much the layer changes the overall representation. Their product is normalized to give layer weight $\alpha_\ell$, recomputed for each generated token.

Propagation starts from the identity matrix and uses only the last 60% of decoder layers. With $E_\ell$ denoting the row-normalized layer map, the paper's additive update can be written as:

$$
R \leftarrow R + \alpha_\ell (I + E_\ell)R.
$$

The first term keeps accumulated evidence, and the second adds paths reweighted by the current layer. This is not a direct product of raw attention maps, although the propagated result still involves matrix products. Because all modalities share one index space, the target row of the propagated matrix gives its relevance to both image and prompt positions (§3.3, Eqs. 9–14).

**3. Cross-modal token aggregation: let the complementary modality set each token's share of the evidence**

For each generated token, GLIMPSE averages its propagated relevance separately over prompt and image positions. Prompt relevance weights the token's image evidence when producing the image heatmap, so details unrelated to the question are less likely to dominate it. Prompt saliency uses the reverse direction, weighting by image relevance. Both branches multiply their alignment weight by the generated token's softmax probability and normalize separately across the entire answer.

Let $w_t^{(m)}$ denote the complementary-modality alignment weight for token $t$ and target modality $m$, $p_t$ its generation probability, and $Y$ the set of answer positions:

$$
\beta_t^{(m)} = \frac{p_t w_t^{(m)}}{\sum_{k \in Y} p_k w_k^{(m)}}.
$$

Each modality uses these weights to sum the per-token attribution vectors; image attributions are projected back onto the original image. The geometric mean of the two token weights gives joint relevance $\gamma_t$, which can be used to color answer tokens but does not replace the two modality-specific aggregation weights. Generation probability is not a correctness score: it can reduce the influence of low-confidence spans but cannot rule out confident mistakes (§3.4–3.5, Eqs. 15–21).

### A Worked Example

Figure 4 asks what is in the dishes. The model first mentions rice, a serving spoon, and dark sauce or soup. These groups have high prompt relevance and generation confidence, and their separate image attributions can be inspected before aggregation. The later reference to noodles is a hallucination in this example: its token map highlights a region without supporting visual features, while low confidence reduces its share of the response-level map.

The aggregate map alone can obscure this local error, while a token map alone does not say whether that token dominates the full explanation. Together the views show which part of the answer went wrong and whether its influence on the final attribution was amplified or reduced.

## Key Experimental Results

### Main Results

The quantitative experiments cover 8 backbones from 3 model families on VQA-HAT and LLaVABench. There are 6 comparison explainers: iGOS++ natively explains the full answer, while the other baselines uniformly average their per-generated-token maps. All explainers use identical evaluation settings for a given backbone.

Deletion blurs image patches in descending saliency order, and insertion starts with the fully blurred image and restores the same patches in order. Both score the fixed response by its teacher-forced mean log-likelihood, normalize against the fully blurred and original images, and compute the area under the curve over the top 15% of patches. Lower deletion and higher insertion indicate better evidence ranking under this protocol, not better answer accuracy.

| Dataset | Metric | Backbone | GLIMPSE | Best baseline |
|---|---|---|---:|---|
| VQA-HAT | Deletion AUC ↓ | Qwen2.5-VL-32B | 0.567 | 0.624 (TAM) |
| VQA-HAT | Insertion AUC ↑ | Qwen2.5-VL-32B | 0.376 | 0.313 (iGOS++) |
| LLaVABench | Deletion AUC ↓ | Qwen2.5-VL-32B | 0.837 | 0.869 (Grad-CAM) |
| LLaVABench | Insertion AUC ↑ | Qwen2.5-VL-32B | 0.123 | 0.145 (TAM) |
| VQA-HAT | NSS ↑ | LLaVA-OneVision-1.5-8B | 1.551 | 1.094 (TAM) |
| VQA-HAT | Spearman ↑ | LLaVA-OneVision-1.5-8B | 0.354 | 0.257 (TAM) |

The first four rows are representative comparisons from Table 1, and the last two are from Table 2. GLIMPSE has the lowest deletion AUC in all 16 backbone–benchmark combinations, but the highest insertion AUC on only 4 of the 8 LLaVABench backbones. It leads on insertion for all 8 VQA-HAT backbones. These counts differ from the 15/16 insertion wins against iGOS++ alone.

Human consistency is measured only on open-ended VQA-HAT questions with at least 3 annotator maps, which are averaged for each question. Normalized Scanpath Saliency (NSS) standardizes model saliency and averages it over the pixels above the 95th percentile of the reference map. Spearman correlation compares pixel ranks across the flattened maps and does not use this threshold. Leave-one-annotator-out human reference scores are 1.604 and 0.678, respectively, and are not hard upper bounds for the model.

### Ablation Study

Table 3 reports weighting ablations on two backbones. Each cell below lists NSS, deletion AUC, and insertion AUC, in that order. Both AUCs still use the top 15% of patches.

| Config | Qwen2.5-VL-32B | LLaVA-OneVision-1.5-8B |
|---|---|---|
| Full method | 1.422 / 0.567 / 0.376 | 1.551 / 0.568 / 0.344 |
| Without residual write magnitude weighting | 0.282 / 0.773 / 0.241 | 0.772 / 0.840 / 0.205 |
| Without layer relevance weighting | 1.205 / 0.621 / 0.348 | 1.364 / 0.625 / 0.308 |
| Without confidence weighting | 1.046 / 0.625 / 0.330 | 1.325 / 0.652 / 0.302 |
| Without prompt alignment weighting | 1.148 / 0.639 / 0.340 | 1.387 / 0.641 / 0.312 |

### Key Findings

- Removing residual write magnitude weighting has the largest effect among the reported ablations on both backbones, worsening human consistency, deletion, and insertion. The paper reports that propagating through the final 60% of layers gave higher tuning NSS than using 40%, 80%, or all layers. This does not establish that the same cutoff suits other tasks.
- GLIMPSE leads on both measures of human consistency for all 8 VQA-HAT backbones, but high NSS does not imply equally good agreement on pixel rankings. LLaVA-OneVision-1.5-8B approaches the leave-one-annotator-out reference on NSS but falls well short on Spearman correlation.
- The POPE examples in §5 illustrate two distinct phenomena: different answers can draw on different locations, or point to the same region while assigning different object labels. These qualitative cases are not estimates of prevalence or detection accuracy.

## Highlights & Insights

- Using prompt relevance for the image map and image relevance for the prompt map reflects the structure of question answering better than ranking each map independently. Per-token maps remain available, so summarizing an answer need not obscure the origin of individual mistakes.
- Faithfulness and plausibility are measured separately. In the tennis court example, the authors report that the model's map emphasizes the surface and court lines, while the human map emphasizes the player. A difference between the maps does not automatically indicate a wrong answer.
- Changing the model under a fixed image and question, or changing the question under a fixed image and model, helps distinguish looking in the wrong place from interpreting the same object differently. These comparisons suggest hypotheses for interventions; the maps alone do not establish the failure mechanism.

## Limitations & Future Work

- White-box access to attention tensors, gradients, and hidden states is necessary. Under the accounting in §3.6, once the answer and attention have been obtained, each additional explained token costs one backward pass. The main text provides no wall-clock or peak-memory comparison.
- Deletion and insertion depend on the blur baseline and the top 15% interval. They do not eliminate distribution shift or verify every feature interaction. Image-side AUC also cannot substitute for quantitative validation of prompt saliency.
- The paper proposes extending evaluation to image captioning and video question answering. Confident hallucinations and stability across different image perturbation baselines deserve separate tests. This note uses the arXiv v4 cached text, tables, and captions; heatmap pixels were not independently inspected.

## Related Work & Insights

- **vs TMME**: Both use attention weighted by positive gradients. GLIMPSE replaces uniform head fusion and adds residual write weighting and response-level aggregation. The reported ablation does not remove head weighting alone, so its independent effect is not established.
- **vs iGOS++**: iGOS++ natively produces response-level heatmaps through iterative mask optimization, while GLIMPSE uses internal signals from the unperturbed input. This avoids repeated perturbations when producing explanations but requires internal access. The benchmark itself still uses perturbations to test image evidence.

## Rating

- Novelty: 4/5. Complementary-modality weighting offers a more informative response-level explanation than uniform averaging.
- Experimental Thoroughness: 4/5. The experiments cover several backbones and separate two metric families, but do not measure runtime or memory.
- Writing Quality: 4/5. The relationship between token and response maps is clear; quantitative claims should be read alongside the tables.
- Value: 4/5. Useful for diagnosing errors in open-weight VLMs, but not a replacement for hallucination evaluation.
