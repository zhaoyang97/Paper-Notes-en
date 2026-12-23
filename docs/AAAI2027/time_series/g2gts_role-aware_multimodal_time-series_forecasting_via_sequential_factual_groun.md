---
title: >-
  [Paper Note] G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance
description: >-
  [AAAI 2027 (acceptance reported by the authors; not independently verified)][Time Series][multimodal time-series forecasting] G2GTS grounds the historical state in factual narratives before incorporating predictive narratives at a gated strength; the authors report that it beats the corresponding numerical-only baseline in 134 of 144 comparisons on Time-MMD.
tags:
  - "AAAI 2027 (acceptance reported by the authors; not independently verified)"
  - "Time Series"
  - "multimodal time-series forecasting"
  - "factual grounding"
  - "predictive guidance"
  - "adaptive gating"
  - "contrastive learning"
content_hash: c3f309215454a2a4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/time_series/g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/time_series/g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun/) for clean math rendering, diagrams, and cross-venue search.

# G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.05442](https://arxiv.org/abs/2612.05442)  
**Area**: Time Series  
**Keywords**: multimodal time-series forecasting, factual grounding, predictive guidance, adaptive gating, contrastive learning  
**Web**: [https://en.papernotes.org/AAAI2027/time_series/g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun/](https://en.papernotes.org/AAAI2027/time_series/g2gts_role-aware_multimodal_time-series_forecasting_via_sequential_factual_groun/)  

## TL;DR

G2GTS grounds the historical state in factual narratives before incorporating predictive narratives at a gated strength; the authors report that it beats the corresponding numerical-only baseline in 134 of 144 comparisons on Time-MMD.

## Background & Motivation

Time-series models can learn trends and cycles from a historical window, but distinguishing a transient spike from an event that changes the future trajectory is harder. Methods such as TimeCMA introduce language through prompts, whereas TaTS and similar approaches fuse text with numerical representations as an additional modality. Both can add semantic context to the numerical window, but more input does not guarantee better forecasts: Time-MMD contains narratives that are empty, consist only of missing-value markers, or discuss topics unrelated to the target series.

More importantly, the relationship between text and numbers depends on the narrative's role. An account of a change that has already occurred should be compatible with the observed window. An expectation that the trend will continue, however fluent, should not rewrite that account of the past. Aligning both kinds of text with the same raw numerical representation risks turning forward-looking signals into restatements of history; accepting all such signals indiscriminately can amplify unreliable guidance.

**Core Idea: Align factual narratives with historical observations first, then use that grounded state to incorporate predictive guidance that can be attenuated or amplified by a gate.**

## Method

### Overall Architecture

The model takes a historical window and separate factual and predictive narratives, then forecasts numerical values of the target over a specified horizon. Factual Grounding uses bidirectional co-attention to establish a text-grounded historical state. Predictive Guidance applies bidirectional cross-attention in that context, and Noise-Aware Gating scales only the guidance component before the fused result is added back to the forecasting backbone through a residual connection. At training time, the Dual-Narrative Integration (DNI) loss constrains narrative and time-series representations; Gaussian corruption supplies gate supervision and is not part of the inference path.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Historical values and<br/>factual narrative"] --> F["Factual Grounding"]
    F --> P["Predictive Guidance"]
    T["Predictive narrative"] --> P
    P --> G["Noise-Aware Gating"]
    F -->|Grounding left unscaled| G
    G --> R["Residual into backbone<br/>and numerical forecast"]
    P -.->|Training only| D["Dual-Narrative<br/>Integration Loss"]
    F -.-> D
    N["Gaussian-corrupted samples"] -.->|Training only: ranking supervision| G
```

### Key Designs

**1. Factual Grounding: Represent the historical window first**

The forecasting backbone's encoding $E_{ts}$ retains observed patterns, while the GPT-2 factual embedding $T_f$ represents their textual description. Bidirectional co-attention allows the numbers and the factual text to inform one another, rather than treating text as a one-way feature input. The output is a grounded representation $TS_{T_f}$ of the current state, not a forecast. There is no separate fact checker: “factual” identifies the intended role of the input, not a guarantee of its accuracy.

**2. Predictive Guidance: Add forward-looking information in the grounded context**

The predictive embedding $T_p$ interacts with the grounded representation instead of being fused in parallel directly with the raw numerical encoding. Bidirectional cross-attention introduces guidance into the state established by factual grounding. The two attention outputs are concatenated as a guidance feature that remains separate from the factual component, so the influence of the predictive narrative can be adjusted without attenuating the historical evidence. This order constrains how the two narrative roles interact; it is not a language reasoning trace generated one time step at a time.

**3. Noise-Aware Gating: Scale guidance alone**

Using only the predictive posterior's mean and log variance can yield nearly constant gate values because GPT-2 embeddings may be very similar across samples. The authors apply affine-free batch normalization to mean-pooled narrative embeddings and supplement the predictive posterior statistics with cosine similarity between the numerical and factual embeddings and the cross-attention entropy in each direction. Cosine similarity indicates how closely the factual narrative matches the observations, while entropy indicates how concentrated the attention weights are. Neither measures textual truth directly.

The gate preserves the original guidance at $g=0.5$ and attenuates or amplifies it below or above that point. The multiplier in Eq. (6) is $1+0.8(2g-1)$. The same scale applies to the guidance component at the representation and prediction levels; the factual grounding component is not multiplied by it. The gated guidance and grounding provide a residual contribution to the numerical backbone rather than replacing it with a textual output.

**4. Dual-Narrative Integration Loss: Match each latent distribution to a role-specific target**

Shared historical information needs to align without forcing both narratives to repeat it in latent space. The Private Prior Network (PPN) uses a two-layer feed-forward network to produce the means and log variances of the text latents, then samples using reparameterization. The two KL alignments have different conditioning inputs: the factual posterior is matched to a prior conditioned on the raw time-series encoding, whereas the predictive posterior is matched to one conditioned on the grounded representation. The same ordering therefore governs both attention and distribution alignment.

Distribution alignment does not ensure that individual pairs match, so DNI uses bidirectional InfoNCE to align paired numerical and factual instances. The numerical latent reuses the co-attention key projection, sharing parameters between instance alignment and fusion. DNI also penalizes off-diagonal covariance within each narrative latent and cross-covariance between the narrative latents to reduce redundancy across dimensions and roles. The covariance penalty is used as a proxy for mutual information, not a guarantee of statistical independence.

### A Worked Example

Consider forecasting gasoline prices in Energy. This is an illustration of the data flow, not a measured example from the paper. Given 24 historical steps and a factual narrative describing a recent rebound, Factual Grounding relates that description to the observed price trajectory. If the predictive narrative suggests that the rebound could continue, the model computes guidance in the grounded context rather than treating that possibility as an observation.

A hypothetical gate value of $0.25$ yields a multiplier of $0.60$; a value of $0.75$ yields $1.40$. Neither changes the factual component. With a horizon of 12, the output consists of gasoline price forecasts for the next 12 time steps, not a narrative or a confidence score.

### Loss & Training

The training objective sums forecasting mean squared error (MSE), DNI, and a weighted gate-ranking loss with weight $0.5$. Gaussian noise is added to the text embeddings of a randomly chosen $30\%$ of training samples. The ranking loss uses the mean gate value of clean samples in the same batch as a reference and penalizes corrupted samples whose gate is not lower by at least a margin. Corrupted samples are excluded from forecasting MSE so that their synthetic noise does not directly affect forecasting-loss gradients.

Appendix B reports that the KL weight increases linearly from $0.1$, the within-narrative covariance penalty ramps up from zero, and the cross-narrative covariance penalty is zero for the first half of training before ramping up in the second. The aim is to let useful time-series–text correspondences form before penalizing redundancy between roles. The appendix defaults are 50 epochs, a batch size of 32, and a learning rate of $10^{-4}$.

## Key Experimental Results

### Main Results

The nine Time-MMD domains use a 7:1:2 train/validation/test split and a fixed look-back window of 24. Each dataset has four forecast horizons, and the main table averages over those horizons. The rows below are selected from Table 1 and compare G2GTS with a numerical-only baseline and two direct-fusion baselines on the same backbone. Cells show MSE / mean absolute error (MAE); lower is better for both.

| Dataset / backbone | Numerical only | TaTS | MM-TSFlib | G2GTS |
|---|---:|---:|---:|---:|
| Health / iTransformer | 2.707 / 0.914 | 1.792 / 0.826 | 1.923 / 0.854 | 1.227 / 0.741 |
| Traffic / Informer | 0.188 / 0.342 | 0.170 / 0.300 | 0.219 / 0.381 | 0.160 / 0.275 |
| Energy / iTransformer | 0.265 / 0.371 | 0.343 / 0.447 | 0.270 / 0.391 | 0.218 / 0.340 |
| Agriculture / iTransformer | 0.107 / 0.228 | 0.117 / 0.241 | 0.112 / 0.231 | 0.111 / 0.238 |
| Economy / Informer | 0.532 / 0.670 | 0.231 / 0.447 | 0.473 / 0.650 | 0.418 / 0.617 |

On Traffic with Informer, G2GTS reduces MSE from 0.188 to 0.160 and MAE from 0.342 to 0.275 relative to the numerical-only baseline. The authors report the best result among the methods in Table 1 in 107 of 144 comparisons; the number of wins does not measure average improvement in any one setting. Table 2 separately compares the iTransformer-based G2GTS with TimeCMA and GPT4MTS, with stronger prompt-based baselines on Environment, Climate, and Security.

### Ablation Study

Table 5 compares auxiliary losses on iTransformer. Its base objective already includes gate supervision; it is not MSE alone. Cells show MSE / MAE averaged over four horizons.

| Config | Agriculture | Energy | Environment |
|---|---:|---:|---:|
| Base (MSE + gate loss) | 0.113 / 0.243 | 0.222 / 0.343 | 0.291 / 0.403 |
| Base + MI term as listed | 0.119 / 0.245 | 0.227 / 0.346 | 0.292 / 0.406 |
| Base + InfoNCE + KL | 0.114 / 0.238 | 0.226 / 0.346 | 0.279 / 0.391 |
| Base + DNI | 0.111 / 0.238 | 0.218 / 0.340 | 0.262 / 0.376 |

### Key Findings

- Full DNI gives the lowest MSE on all three datasets in Table 5, while its Agriculture MAE ties with InfoNCE + KL. Adding only the listed MI term makes both metrics worse than the base on all three datasets, so the full objective's gains do not show that decorrelation by itself helps.
- Using both narratives gives the lowest MSE on all three datasets in Table 3, but SocialGood MAE is 0.449 versus 0.447 for cross-attention alone. In Table 4, gating reduces Energy MSE from 0.293 to 0.218 but raises Health MSE from 1.210 to 1.227.
- In the synthetic corruption test (Table 7), mean gate values are 0.571 for clean text and 0.408 for corrupted text, a gap of 0.163. Welch's test reports $p<0.001$ on each dataset. This establishes discrimination under the experimental corruption, not detection of naturally misleading text.
- The paper lists Security / iTransformer G2GTS MSE as 92.48, 92.488, and 92.478 in Tables 1, 2, and 4, respectively. These are treated as reported rather than silently reconciled.

## Highlights & Insights

- Grounding before guidance determines both the input to cross-attention and the conditioning of the KL objectives. When auxiliary modalities play different temporal roles, assigning separate alignment targets can precede the choice of a fusion mechanism.
- The gate preserves the representation grounded in observations and scales only claims about the future. Forecasting systems with historical logs and forward-looking statements could separate those roles by timestamp and test whether the gate is reliable under genuinely stale, missing, or contradictory text.

## Limitations & Future Work

- The authors note that training requires explicit separation of the two narratives. Appendix A compares original and preference-optimized generated texts on Agriculture, but replacements do not always help: DPO-All gives a Crossformer MSE of 0.187 versus 0.116 for the original Time-MMD text. Generated descriptions can fill gaps without necessarily adding new exogenous information.
- Gaussian corruption does not model a plausible narrative tied to the wrong date. A deployment-oriented test would enforce text availability at the forecast origin, audit the time window visible to the text generator, and separately test missing, misdated, and directionally contradictory guidance.
- This note uses the cached arXiv v1 main text and relevant appendix tables. The paper refers to code in supplementary material; the code and experimental reproducibility were not verified.

## Related Work & Insights

- **vs TaTS**: In this evaluation TaTS fuses paired factual text directly into time-series modeling. G2GTS models predictive narratives separately and adjusts their influence per sample. Economy / Informer in Table 1 shows that more elaborate fusion does not always beat direct fusion.
- **vs TimeCMA / GPT4MTS**: Prompt-based systems involve large language models in forecasting. G2GTS uses GPT-2 text representations, but the time-series backbone and its residual fusion path still produce the numerical forecast. Table 2 compares system-level errors and cannot isolate the effect of prompting or attention structure.

## Rating

- Novelty: 4/5 — Narrative roles determine attention, prior conditioning, and where gating is applied.
- Experimental Thoroughness: 4/5 — Several domains and backbones are covered, but natural text noise and real-time availability need separate tests.
- Writing Quality: 4/5 — The roles map clearly to the mechanisms; a few reported values and claims need cross-checking across tables.
- Value: 4/5 — The design transfers to forecasting systems that distinguish historical evidence from forward-looking signals.
