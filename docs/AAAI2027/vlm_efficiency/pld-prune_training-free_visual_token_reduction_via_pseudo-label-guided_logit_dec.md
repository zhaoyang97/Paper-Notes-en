---
title: >-
  [Paper Note] PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition
description: >-
  [AAAI 2027][VLM Efficiency][Visual Token Pruning] PLD-Prune selects spatially diverse visual tokens and ranks them by their direct support for an intermediate prediction, retaining 98.7% and 98.1% of the full-token scores on two benchmark groups with LLaVA-1.5-7B at a layer-average budget of 64 tokens.
tags:
  - AAAI 2027
  - VLM Efficiency
  - Visual Token Pruning
  - Logit Decomposition
  - KV Cache
content_hash: 499e47e616341498
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec/) for clean math rendering, diagrams, and cross-venue search.

# PLD-Prune: Training-Free Visual Token Reduction via Pseudo-Label-Guided Logit Decomposition

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10826](https://arxiv.org/abs/2612.10826)  
**Code**: [https://github.com/ShuaiLyu0110/PLD-Prune](https://github.com/ShuaiLyu0110/PLD-Prune)  
**Area**: Multimodal Efficiency  
**Keywords**: visual token pruning, training-free inference, pseudo-label, logit decomposition, KV cache  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec/](https://en.papernotes.org/AAAI2027/vlm_efficiency/pld-prune_training-free_visual_token_reduction_via_pseudo-label-guided_logit_dec/)  

## TL;DR

PLD-Prune first selects visual tokens from different regions in the vision encoder, then scores them using an intermediate prediction of the first answer token; with 64 visual tokens retained per layer on average, LLaVA-1.5-7B reaches 98.7% and 98.1% of the full-token scores on the two benchmark groups.

## Background & Motivation

Vision-language models (VLMs) break an image into patches and feed the corresponding visual tokens into the decoder alongside text. High-resolution inputs preserve details such as lettering and boundaries, but also send many tokens describing adjacent regions into prefill. An encoder-side method such as VisionZip shortens the sequence early, before seeing the question. A decoder-side method such as FastV sees the question, but high attention from text to a visual position does not tell us whether the information from that position raises the score of the current prediction.

The two pruning decisions belong at different points in the model. Waiting for a stable prediction before pruning leaves the early decoder to process redundant tokens; using only encoder saliency can let striking regions crowd out the small object that the question asks about. The authors read first-token predictions from each layer using the frozen language model output head. Agreement with the final layer is low and unstable in shallow layers but improves in the middle to later layers (Fig. 2). That suggests a point at which the model can make a better-informed pruning decision without running a second forward pass.

**Core idea**: reserve candidate slots for spatial coverage and complementary evidence, then make the final selection in a middle-to-late decoder layer using each candidate position's positive direct contribution to the current pseudo-label logit.

## Method

### Overall Architecture

The inputs are an image and a text question. In the vision encoder, Salient Region Anchoring picks spatial anchors and Diverse Evidence Complementation adds candidates unlike those anchors; the projected candidates and text then pass through the early decoder layers. At the selected layer, Pseudo-label Logit Decomposition reads the current prediction, reranks visual positions, and passes only the selected visual tokens to the remaining layers. The user still receives a generated text answer. All steps run at inference time without training supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image → vision encoder"] --> B["Salient Region Anchoring"]
    B --> C["Diverse Evidence<br/>Complementation"]
    A -->|deep features and saliency| C
    C --> D["Visual projection<br/>and early decoding"]
    Q["Text question"] --> D
    D --> E["Pseudo-label Logit<br/>Decomposition"]
    E --> F["Later decoding → text answer"]
```

### Key Designs

**1. Salient Region Anchoring: reserve one slot per region first**

At a shallow vision encoder layer, the method partitions the patch grid into non-overlapping regions. With a `[CLS]` token, a patch's saliency is the attention it receives from `[CLS]`; in Qwen models without `[CLS]`, it is the average attention received from other visual positions. Summing patch saliency within each region and dividing by total saliency across regions gives the budget allocation weight (Eq. 6).

Instead of ranking the whole image jointly, the method reserves one slot per region and distributes the remaining slots by these weights. It rounds allocations down, assigns leftover slots in descending order of fractional remainder, then picks the most salient patches within each region (Eqs. 7–8). Salient regions can claim more slots but cannot take them all. This guarantees spatial coverage among candidates, not preservation of every object.

**2. Diverse Evidence Complementation: add candidates unlike the anchors**

Spatial coverage does not guarantee semantic coverage. If only the most salient patches in each region reach the decoder, neighboring anchors may describe the same texture while a less conspicuous cue is missed entirely. The paper uses unit-normalized features from the penultimate vision encoder layer: novelty is 1 minus the highest cosine similarity between an unselected token and any anchor (Eq. 9).

The second-round score multiplies novelty by deep-layer saliency (Eq. 10), so selection favors neither the most unusual background in isolation nor the highest-attention patch regardless of redundancy. The score is measured against the fixed anchors, not recomputed after each selection. The highest-ranked complementary tokens join the anchors to form $K$ candidates; these are original tokens, not merged replacements (Eq. 11). By default, each step uses half the budget and neither uses the question.

**3. Pseudo-label Logit Decomposition: rank candidate positions by support for the current prediction**

At the selected decoder layer during prefill, the frozen prediction head reads the hidden state at the last text position. The next token with the highest vocabulary logit is the pseudo-label. It is an online proxy for the current first-token prediction, not a training label or the complete generated answer. In the same prefill pass the model retains per-layer attention updates received at this text position from candidate visual positions. Once it has a pseudo-label, it projects those updates onto that token's logit direction without rerunning the earlier decoder layers (Appendix B).

Let $T$ denote the last text position, $A^r_{T\leftarrow i}$ the attention update routed from source position $i$ to $T$ at layer $r$, and $e^{(\ell)}_{T,\hat y}$ the pseudo-label output direction adjusted by RMSNorm for the current hidden state. The pruning score combines Eqs. 14–15:

$$
s_i^{(\le \ell)} = \max\!\left(0,\sum_{r=1}^{\ell}\left\langle e^{(\ell)}_{T,\hat y}, A^r_{T\leftarrow i}\right\rangle\right).
$$

Unlike the weight alone, each head's source update incorporates the source value and passes through the attention output projection. After projection onto the logit direction, equally high attention can raise, lower, or barely change the target logit. PLD sums signed contributions across layers before clipping negative totals to zero, then keeps the top $K_{\mathrm{pred}}$ visual tokens for the remaining layers.

The reconstruction identity and the ranking rule are distinct: signed terms from all positions, including text, plus a remainder containing the input residual and feed-forward network (FFN) updates reconstruct the current-layer logit (Eqs. 5 and 13). Pruning uses only positive scores from candidate visual positions. A source position already contains information routed through earlier layers, so its score neither fully attributes the logit to the corresponding original patch nor gives the causal effect of removing that patch from the image.

### A Worked Example

Take the tightest LLaVA-1.5-7B budget in Appendix Table 6. The input has 576 visual tokens. The encoder picks 48 anchors across 16 regions, then adds 48 tokens distinct from the anchors. The first 19 decoder layers process all 96 candidates alongside the text.

Suppose the question asks whether a cat is present and the intermediate head ranks `yes` first. PLD ranks visual positions by their positive direct contribution to that prediction. The question and predicted token illustrate the procedure, not a separate experimental result. Under this configuration the last 13 layers retain 17 visual tokens, giving an average budget of about 64 across 32 decoder layers rather than 64 tokens at every layer.

## Key Experimental Results

### Main Results

Each pair shows retention on general visual understanding and on comprehensive reasoning and robustness, in that order. Each group averages benchmark scores relative to the full-token model. The comparison uses the strongest same-budget pruning baseline in each group (VScan in all rows); benchmarks are not identical across backbones.

| Backbone | Layer-average visual budget | PLD-Prune | VScan | Gain (percentage points) |
|---|---:|---:|---:|---:|
| LLaVA-1.5-7B (Table 1) | 192 / 576 | 100.1% / 99.2% | 98.7% / 98.7% | +1.4 / +0.5 |
| LLaVA-1.5-7B (Table 1) | 128 / 576 | 99.6% / 98.9% | 98.2% / 98.2% | +1.4 / +0.7 |
| LLaVA-1.5-7B (Table 1) | 64 / 576 | 98.7% / 98.1% | 95.8% / 96.4% | +2.9 / +1.7 |
| LLaVA-NeXT-7B (Table 2) | 320 / 2,880 | 97.9% / 100.3% | 94.2% / 96.5% | +3.7 / +3.8 |
| Qwen3-VL-8B (Table 3) | 60% | 99.8% / 101.1% | 98.6% / 98.9% | +1.2 / +2.2 |
| Qwen3-VL-8B (Table 3) | 40% | 98.9% / 99.8% | 96.7% / 97.7% | +2.2 / +2.1 |
| Qwen3-VL-8B (Table 3) | 20% | 94.4% / 96.0% | 91.9% / 93.3% | +2.5 / +2.7 |

On POPE, including token selection overhead, end-to-end speedups for the three backbones were 1.31×, 1.37×, and 1.31×, respectively (Table 4). KV cache usage was 19.7%, 15.6%, and 22.1% of the full-token models. Theoretical FLOPs do not directly predict latency: Appendix A spreads the layer-average visual budget uniformly across all layers, so methods with the same budget receive the same FLOPs estimate even when their layer schedules and selection overhead differ.

### Ablation Study

These LLaVA-1.5-7B results from Table 5 use 11.1% average visual-token retention. Differences are relative to the full PLD-Prune method. The metrics have different units, so their absolute differences are not directly comparable.

| Config | MME | POPE | Note |
|---|---:|---:|---|
| Full method | 1752 | 86.4 | Anchoring, complementation, and PLD |
| Without Salient Region Anchoring | 1714 | 82.7 | −38 / −3.7 |
| Without Diverse Evidence Complementation | 1728 | 84.1 | −24 / −2.3 |
| Without PLD | 1668 | 82.9 | −84 / −3.5; vision encoder selection only |
| Feature norm instead of PLD | 1687 | 83.5 | −65 / −2.9 |
| Vision–text similarity instead of PLD | 1706 | 81.5 | −46 / −4.9 |
| Text-to-vision attention instead of PLD | 1703 | 82.3 | −49 / −4.1 |

Section 5.4 describes removing PLD as causing the largest drops, but in Table 5 this holds only for MME. Removing anchoring drops POPE by 3.7, more than the 3.5 drop from removing PLD.

### Key Findings

- Encoder-side pruning is irreversible. On RefCOCO val, with 96 candidates out of 576 visual tokens, anchoring plus complementation retained 40.2% of the patches covered by the target box, versus 34.8% with anchoring alone (Table 13). This measures candidate recall, not final answer accuracy.
- Given the same candidates, PLD rankings in later layers are closer to those in the final layer. For both LLaVA backbones, Spearman correlation typically exceeds 0.8 in the middle-to-late layers; Qwen3-VL-8B fluctuates more in the middle layers (Fig. 5). On Qwen3-VL-8B, pruning at layer 31 scores 2230.4 on MME versus 2226.8 at layer 27, with POPE at 88.0 for both. The authors chose layer 27 so more subsequent layers benefit (Table 12).
- The positive score retains 96.9% on average across the four benchmarks in Table 15, versus 95.2% for contrastive scoring. Contrastive scoring does better on POPE, with 86.7 versus 86.4 for positive scoring. The best group average does not imply a win on every benchmark.

## Highlights & Insights

- The two pruning stages have different jobs. Early selection keeps potentially useful evidence in the candidate pool; late selection decides what to drop once the question and a tentative prediction are available. This reduces early computation without relying on shallow next-token predictions.
- The method separates the content routed from a source position from the amount of attention paid to it. In Appendix Table 11, masking the top 20% of candidates ranked by PLD reduces the original first token's mean log probability by 0.244, versus 0.152 for attention ranking. This supports the usefulness of the ranking for downstream prediction without turning an algebraic decomposition into a causal account of the input.

## Limitations & Future Work

- The first token can be a generic opening phrase and may miss evidence needed later in a long answer. If the intermediate prediction is wrong, positive scoring may favor visual information that supports the error.
- Appendix E reports failures under tight budgets on overlapping small objects, occluded boundaries, and fragmented equations. Selecting connected patches or regions rather than ranking patches independently could help, as could retaining more candidates in later layers when the first token is unstable.
- The efficiency measurements are per-sample averages on POPE, on an A800-SXM4-40GB with a fixed attention backend. They do not establish the gains for batched serving, longer outputs, or other hardware. The cost of accessing and storing per-source updates can also depend on implementation.

## Related Work & Insights

- **vs VisionZip**: VisionZip retains salient tokens and merges similar content at the encoder. PLD-Prune does not merge tokens and reserves the final question-conditioned selection for the decoder.
- **vs FastV**: FastV prunes earlier using text-to-vision attention. PLD-Prune selects tokens using cross-layer source updates and the target logit direction; its encoder-side reduction offsets the cost of pruning later in the decoder.
- **vs VScan**: Both reduce tokens during visual encoding and language decoding. VScan uses textual relevance at the later stage, whereas PLD-Prune uses positive direct contributions to the current pseudo-label logit. Matched budgets help compare ranking quality, while measured latency captures differences in overhead.

## Rating

- Novelty: 4/5. Uses the logit direction of an intermediate prediction to prune visual tokens instead of relying directly on attention weights.
- Experimental Thoroughness: 4/5. Covers multiple backbones and budgets, with latency, candidate recall, and ablations, although measured efficiency covers a narrow setting.
- Writing Quality: 4/5. Distinguishes exact reconstruction from limited attribution, but some ablation claims need to be checked against the tables.
- Value: 4/5. Separates candidate coverage from prediction-conditioned ranking when reducing inference cost in frozen VLMs.
