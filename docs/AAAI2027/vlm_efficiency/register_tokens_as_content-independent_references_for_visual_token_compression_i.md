---
title: >-
  [Paper Note] Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs
description: >-
  [AAAI 2027][VLM Efficiency][Visual Token Compression] Per-token gating and content-independent references preserve 81.4% of average benchmark performance at a 5% visual token budget on Qwen2.5-VL-7B.
tags:
  - AAAI 2027
  - VLM Efficiency
  - Visual Token Compression
  - Register Tokens
  - Per-Token Gating
content_hash: 15d5a583c3fabc91
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i/) for clean math rendering, diagrams, and cross-venue search.

# Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.08889](https://arxiv.org/abs/2612.08889)  
**Area**: Multimodal Efficiency  
**Keywords**: visual token compression, register tokens, per-token gating, adaptive budget  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i/](https://en.papernotes.org/AAAI2027/vlm_efficiency/register_tokens_as_content-independent_references_for_visual_token_compression_i/)  

## TL;DR

The paper reranks visual tokens using content-independent register tokens and per-token gating, retaining 81.4% of average benchmark performance on Qwen2.5-VL-7B with just 5% of the visual tokens; controls attribute most of the gain to gating rather than information from the registers.

## Background & Motivation

High-resolution images become long visual token sequences in multimodal large language models (LLMs). Discarding most tokens before the LLM shortens prefill, but scorers often conflate representing many similar patches with being important to the task. Grass spanning many patches can score highly, whereas a line of small text or a dog occupies only a few. The paper calls this scoring-stage context blindness. The opposite strategy of retaining only foreground is not an answer either: background can describe the scene, and unusual patches can be noise.

Pooling the image into a summary and then comparing individual patches with it seems like a way to restore a global perspective. Yet if the base score already measures average similarity to all tokens, comparison with the mean patch simply repeats the same statistic. The key question is not whether the scorer has a global token, but whether its reference feeds the current image's majority pattern back into the score.

**Core idea: preserve the base ranking, use per-token gating with references not derived from the current image to make a bounded correction, and isolate the source of the gain with a control that receives no anchor signal.**

## Method

### Overall Architecture

A frozen vision encoder produces image tokens, which go through shared reference scoring, bounded per-token gating, and budgeted selection. The resulting visual sequence and the text prompt go to the frozen LLM. The scorer sees only visual features, so the selection for one image can be reused across questions. Solid arrows show inference data flow; dashed arrows mark the training-only supervision loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Z["Frozen encoder output"] --> A["Shared Reference Scoring"]
    R["Register tokens"] --> A
    A -->|Base scores and reference signals| G["Bounded Per-Token Gating"]
    Z -->|Per-token features| G
    G --> B["Budgeted Selection"]
    Z -->|Visual sequence to prune| B
    B --> L["Frozen LLM<br/>with text prompt"]
    G -.-> T["Soft mask and task loss<br/>training only"]
    T -.->|Update scorer only| A
    T -.->|Update scorer only| G
```

### Key Designs

**1. Shared Reference Scoring: separate within-image statistics from fixed references by using different keys**

The scorer appends input-independent register tokens to the visual sequence and uses the same learnable query and key projections to compute scaled dot products. Let $A$ denote the resulting matrix of raw logits. For the query row of visual token $i$, the first $N$ columns correspond to visual keys and are averaged into the base score. The last $M$ columns correspond to register keys and are read individually. The register columns give each visual token reference signals independent of the other tokens in the current image; the base score still comes from its average dot product with all visual tokens in that image.

$$
\ell_i=\frac{1}{N}\sum_{j=1}^{N} A_{i,j},\qquad g_{i,m}=A_{i,N+m}.
$$

Normalizing over visual keys before averaging would give $1/N$ in every row, erasing the ranking. The registers are used only for scoring: they do not replace discarded patches or enter the LLM. In the default setup, the scorer has 13.8M parameters, and the register embeddings account for about 14K. The registers start independently of the input, but the projections learn how to read their directions.

This split also shows why the pooling baseline can degenerate. Under a linear key projection, the mean visual token maps to the mean visual key, and its dot product gives exactly the base score. Copy the mean into four anchors and their logits are identical, so softmax gives each $1/4$ of the weight: the image summary no longer affects channel weights. This gives the $\lambda$-only control, which retains gating without a reference signal. It is not the same as the no-anchor baseline that removes modulation altogether.

**2. Bounded Per-Token Gating: let each patch receive a different correction**

The same fixed direction need not work the same way for every token. A two-layer MLP predicts a gating vector from the current token feature, and $\tanh$ bounds each component to $(-1,1)$. Reference logits pass through a softmax over register channels at temperature $\tau$. The softmax determines channel weights, while the gate sets the direction and strength of each channel's correction.

$$
s_i=\ell_i\left(1+\sum_{m=1}^{M}\lambda_{i,m}\,\operatorname{softmax}(g_{i,:}/\tau)_m\right).
$$

The multiplier lies strictly between $0$ and $2$. It cannot reverse the sign of a base score or use an independent additive offset to lift a near-zero score sharply. The same multiplier affects negative and positive scores differently, so a positive gate need not raise the final score. At a 5% budget, Appendix E reports that modulation changes 7.5%–16.2% of the kept set relative to ranking by the same scorer's base component alone. The promoted tokens' median base-score percentile is 94–95, consistent with reranking around the cutoff rather than retrieving many tokens from the tail.

**3. Budgeted Selection: decide how many tokens to keep, then take the highest-scoring ones**

With a fixed budget $b$, hard Top-K keeps the $k=\lfloor Nb\rfloor$ highest-scoring tokens out of $N$. The optional adaptive budget reuses the final scores: it applies a softmax across all visual token scores to obtain $p$, divides the entropy by $\log N$, and maps the result linearly to a budget interval.

$$
b=b_{\min}+(b_{\max}-b_{\min})\frac{-\sum_i p_i\log p_i}{\log N}.
$$

More concentrated scores give a budget closer to the lower bound; more uniform scores give one closer to the upper bound. This softmax operates along a different dimension from the register-channel softmax. Budget mapping adds neither a predictor nor another model forward pass, but it still requires normalization and an entropy reduction. Because score scales are not calibrated, entropy should not be read as image complexity. Equal bounds recover the fixed-budget setting used in the main experiments.

### A Worked Example

Consider an image where text occupies only a few regions. Suppose the encoder emits 1,000 tokens and a fixed 5% budget keeps just 50. A text token may initially rank low because it has little in common with the background. The scorer compares it against the fixed registers, and the token's own gate determines how each channel corrects its score. It reaches the LLM only if the resulting rank falls within the top 50.

If a second question is asked about the same image, the text prompt changes but the 50 visual tokens do not. This is the trade-off behind reuse: access to the details needed for the new question still depends on a selection that never saw it. The token counts here illustrate the pipeline and are not measurements.

### Loss & Training

Training uses VisionSelector's differentiable Top-K. A binary search finds a shared offset so the sigmoid soft keep weights sum to approximately $k$, and the soft mask scales the visual features. The frozen LLM reads those features and the training prompt. Task cross-entropy supplies gradients to the scorer through the soft mask, while a detached hard Top-K mask computed from the current scores serves as a target for reducing the train–inference mask gap.

$$
\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+\alpha_t\operatorname{BCE}(m_{\mathrm{soft}},m_{\mathrm{hard}}).
$$

The default setup in Appendices A–B trains for one epoch with AdamW on ChartQA, 10% of COCO, and OCR-VQA, or about 144,000 samples in total. The training budget is 20%, with $M=4$, $\tau=1.5$, and 256 hidden units in the gating MLP; $\alpha_t$ increases linearly from 0.1 to 2.0. The full model allows register embeddings to update, but their measured cosine with the initial directions remains above 0.9998 and their norm drift below 0.4%. The effective keys obtained from those directions can still change with the learnable key projection.

## Key Experimental Results

### Main Results

Avg in Table 1 divides each benchmark metric by its uncompressed score on the same backbone, then averages the resulting ratios equally across eight image benchmarks. It is neither average raw accuracy nor the fraction of tokens kept. The Qwen2.5-VL-7B results below are single runs; differences are in percentage points. Some training-free results at 10% and 20%, and the Dynamic-LLaVA results, are taken from prior evaluation. The authors reevaluated VisionSelector, ApET, and their own method under a common protocol.

| Keep Budget | Metric | Ours | VisionSelector | Difference |
| --- | --- | ---: | ---: | ---: |
| 5% | Average retention across eight benchmarks | 81.4% | 78.9% | +2.5 |
| 10% | Average retention across eight benchmarks | 90.6% | 89.0% | +1.6 |
| 20% | Average retention across eight benchmarks | 96.1% | 96.3% | −0.2 |

Across three paired seeds on Qwen2.5-VL-7B, the mean gain is 1.94 percentage points at 5%, but narrows to 0.58 percentage points at 10%, with one negative seed. The source also gives conflicting accounts of the training-free comparison at 5%: §4.2 calls ApET's 66.8% the best, while Table 1 lists 68.2% for DivPrune. The text's “best” designation is therefore not used here.

### Ablation Study

 Appendix Table A1 reports average retention (%) across eight benchmarks on the same backbone. The values below are means ± standard deviations over three training seeds.

| Config | 5% Budget | 10% Budget | 20% Budget | Note |
| --- | ---: | ---: | ---: | --- |
| No-anchor baseline | 79.00 ± 0.50 | 89.38 ± 0.58 | 95.87 ± 0.35 | No gating modulation |
| $\lambda$-only | 80.86 ± 0.62 | 89.87 ± 0.28 | 95.37 ± 0.38 | Uniform channel weights, gating signal only |
| Frozen registers | 80.43 ± 1.11 | 89.17 ± 1.10 | 95.34 ± 0.82 | Fixed initial embeddings; projections and gates still trained |
| Full model | 80.94 ± 0.44 | 89.96 ± 0.56 | 95.70 ± 0.43 | Register embeddings can be trained |

At a 5% budget, the full model beats the no-anchor baseline by 1.94 percentage points on average, but the zero-anchor-signal control that retains gating by only 0.07 percentage points. Appendix Table A2 puts the latter difference's standard error at 0.12 percentage points, so the gain cannot be attributed to additional visual information from the registers. In a single run, average retention is 75.8% with one gate shared across tokens versus 81.4% with per-token gating (Table A7).

### Key Findings

- On DocVQA, the 5% budget cuts prefill from 353.1 ms to 158.0 ms (2.23×) and end-to-end latency from 476.6 ms to 263.1 ms. Those figures use two RTX 4090 GPUs and an average of 1,952 visual tokens, not the default-resolution setup used to time the scorer in isolation at 2.1 ms (Table A11, Appendix J).
- After retraining the scorer on LLaVA-OneVision-1.5-8B, the 5% budget retains 73.4% on average, ahead of VisionSelector at 70.2% and DivPrune at 70.7%, but it loses to DivPrune on POPE. The main text's improvement across all eight benchmarks concerns VisionSelector, not every baseline; the cross-architecture table reports single runs (Table A12).
- Relative to a fixed budget matched to the realized average for each benchmark, the adaptive budget adds 6 points on OCRBench and loses 0.56 on MMMU; it does not help uniformly. On MVBench, the image-trained scorer reaches 61.30% accuracy at 5%, below PruneSiD's 61.98%, but takes 540.5 ms for prefill versus 643.9 ms for PruneSiD (Tables A14 and A16).

## Highlights & Insights

- The zero-signal control is more diagnostic than simply removing the module: it preserves the gate and its capacity while removing the anchor's effect on channel weights. The gating gain can appear without reference information, so the presence of a module does not establish that it supplies new information.
- Replacing all four registers in a trained checkpoint with copies of their mean vector does not reduce average retention at any of the three budgets (Appendix D). Different register directions do show different activation patterns, but visual specialization does not prove that the scorer relies on it.
- At 5%, foreground precision on COCO rises from 45.6% to 53.1%, but AttnPool-M1 reaches a higher 56.6% while retaining less downstream performance. Foreground coverage is a diagnostic of selection behavior, not a substitute for overall quality (Tables 2 and A4).

## Limitations & Future Work

- At 20%, Qwen2.5-VL-7B shows no average advantage over the no-anchor baseline. Ranking is prompt-agnostic, so it may already have discarded a region needed by a particular question. The TextVQA analysis covers only 2,380 questions whose answers can be localized with OCR, and retaining an answer token does not guarantee a correct response.
- Only some ablations have multiple seeds, and speed depends on hardware and visual sequence length. The published shared attention is written as a full logit matrix; at longer sequences, the scorer and the LLM should be timed separately rather than extrapolating the reported speedup.
- One testable direction is to cache image-ranked candidates and have a lightweight question-conditioned module reconsider tokens near the cutoff. The evaluation should match the average token count while measuring small-region answer recall and actual prefill latency.

## Related Work & Insights

- **vs VisionSelector**: Both learn selection outside the LLM. This paper reuses VisionSelector's differentiable Top-K and adds bounded per-token correction of the base ranking. The three-seed no-anchor comparison says more about where the correction helps than the best single-run score does.
- **vs Vision Transformers Need Registers**: That work places registers inside the vision encoder to address high-norm artifacts. Here, registers only serve as references during scoring after encoding; they neither remodel the visual representation nor act as containers for compressed content.
- **vs DivPrune**: Diversity-based selection tends to preserve broad coverage, whereas a learned gate can allocate scarce slots toward task-relevant content. The different rankings on LLaVA's POPE and document question answering show why a single foreground proxy cannot capture both strengths.

## Rating

- Novelty: 4/5. Separating fixed references from per-token gating in the controls is more instructive than adding registers alone.
- Experimental Thoroughness: 4/5. Main results, seed-matched controls, and interventions complement one another, although transfer experiments and several ablations are single runs.
- Writing Quality: 4/5. The mechanism is easy to reconstruct, but one strongest-baseline claim conflicts with the table.
- Value: 4/5. The study offers direct evidence for designing selectors and controls at very low visual token budgets.
