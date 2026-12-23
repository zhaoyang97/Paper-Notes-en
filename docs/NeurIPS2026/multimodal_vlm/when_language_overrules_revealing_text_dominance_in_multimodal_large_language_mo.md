---
title: >-
  [Paper Note] When Language Overrules: Revealing Text Dominance in Multimodal Large Language Models
description: >-
  [NeurIPS 2026][multimodal_vlm][Text Dominance] Uncovers pervasive text dominance across five modalities in MLLMs via MDI and AEI metrics, identifies token redundancy as the driver of attention dilution, and shows training-free token compression restores balanced multimodal attention.
tags:
  - NeurIPS 2026
  - multimodal_vlm
  - Text Dominance
  - Cross-Modal Attention
  - Token Compression
date: 2026-10-26
content_hash: a535bc23188a54d1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/when_language_overrules_revealing_text_dominance_in_multimodal_large_language_mo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/when_language_overrules_revealing_text_dominance_in_multimodal_large_language_mo/) for clean math rendering, diagrams, and cross-venue search.

# When Language Overrules: Revealing Text Dominance in Multimodal Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2508.10552](https://arxiv.org/abs/2508.10552)  
**Area**: Multimodal VLM  
**Keywords**: Multimodal Large Language Models, Text Dominance, Cross-Modal Attention, Modality Dominance Index, Token Compression  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/when_language_overrules_revealing_text_dominance_in_multimodal_large_language_mo/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/when_language_overrules_revealing_text_dominance_in_multimodal_large_language_mo/)  

## TL;DR
This paper provides the first systematic cross-modal investigation revealing pervasive "text dominance" across images, videos, audio, time-series, and graphs in MLLMs, introduces the Modality Dominance Index (MDI) and Attention Efficiency Index (AEI), proves that attention dilution stems from non-text token redundancy, and demonstrates that training-free token compression rebalances cross-modal attention.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have demonstrated impressive performance across a wide array of multimodal benchmarks, spanning image understanding, video captioning, audio perception, and embodied reasoning. However, empirical studies in visual question answering (VQA) have persistently uncovered an unsettling modality imbalance: models frequently rely excessively on textual priors, arriving at correct answers even when visual inputs are completely missing. Previous literature has predominantly ascribed this pathology to superficial data statistical priors or parameter capacity asymmetry between frozen visual encoders and massive language backbones, while confining their empirical scopes almost exclusively to vision-language settings.

Yet, how the internal self-attention and cross-attention mechanisms of the Transformer backbone dynamically govern cross-modal resource allocation remains critically under-explored. As MLLMs expand rapidly into long-context videos, speech audio waveforms, multivariate time-series signals, and topological graphs, non-textual inputs are partitioned into hundreds or thousands of tokens. This emergence raises a foundational research question: is text dominance merely an artifact of image-text dataset bias, or is it an intrinsic, structural vulnerability of generative Transformer attention when processing heterogeneous multimodal inputs?

This work approaches the dilemma from the microscopic attention distributions across five distinct non-textual modalities, establishing rigorous metrics to disentangle absolute attentional dominance from token resource conversion efficiency. **Core idea: text dominance is not a static modality bias encoded during pretraining, but an input-induced dynamic consequence of attention dilution driven by massive token redundancy in non-textual inputs; performing saliency-guided token compression on non-text tokens directly curtails dilution and rebalances multimodal attention allocation.**

## Method

### Overall Architecture
The paper formulates an end-to-end framework for measuring, diagnosing, and mitigating cross-modal attention imbalances in MLLMs. The workflow spans three principal stages: first, during autoregressive token generation, attention maps across all decoding layers are aggregated to compute the Modality Dominance Index (MDI) and Attention Efficiency Index (AEI), decoupling absolute per-token dominance from computational resource conversion efficiency; second, systematic controlled comparisons across layer depths, fusion architectures (shallow linear projections versus deep MLP mergers), and token replication scales unpack the three root causes—attention dilution, architectural amplification, and prompt guidance; finally, to resolve attention dilution, an adaptive `[CLS]` attention-guided visual token pruning mechanism is deployed at inference to eliminate low-saliency redundancy, reconstructing an equitable attention landscape without parameter retraining.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Heterogeneous Multimodal Inputs<br/>Text T and Non-text O"] --> B["Autoregressive Generation<br/>Extract Layer-wise Attention Scores"]
    B --> C["Cross-Modal Attention Metrics<br/>Decouple MDI and AEI Indices"]
    C --> D["Causal Attribution Analysis<br/>Token Dilution / Architecture / Prompts"]
    D --> E["CLS-Guided Dynamic Token Pruning<br/>Adaptively Compress Non-Text Redundancy"]
    E --> F["Rebalanced Multimodal Inference<br/>MDI Approaches 1.0 Equilibrium"]
```

### Key Designs

**1. Cross-Modal Attention Metrics: Decoupling Dominance from Resource Efficiency via MDI and AEI**
To move beyond black-box output degradation and indirect ablations, this design measures the internal self-attention maps during autoregressive generation. Given input text tokens $\mathcal{T}$ and non-text tokens $\mathcal{O}$, let $A_T$ and $A_O$ denote the aggregated attention scores directed toward text and non-text tokens during the generation of $N$ output tokens, normalized such that $A_T + A_O = 1$. Because token counts across modalities differ drastically, absolute attention sums do not reveal per-token influence. The paper formalizes the Modality Dominance Index (MDI) as the ratio of average per-token attention between modalities:

$$MDI = \left(\frac{A_T}{|\mathcal{T}|}\right) \cdot \left(\frac{A_O}{|\mathcal{O}|}\right)^{-1}$$

An MDI value exceeding 1 signifies text dominance; an MDI below 1 indicates non-text dominance; and an MDI around 1 marks per-token equilibrium. However, if a modality captures substantial attention purely by virtue of an immense token volume, its normalized efficiency may remain hidden. To capture this dynamic, the Attention Efficiency Index (AEI) is introduced, normalizing the text modality's attention share $P_T = \frac{A_T}{A_T + A_O}$ by its proportional token size $Q_T = \frac{|\mathcal{T}|}{|\mathcal{T}| + |\mathcal{O}|}$:

$$AEI_T = \frac{P_T}{Q_T} = \frac{A_T / (A_T + A_O)}{|\mathcal{T}| / (|\mathcal{T}| + |\mathcal{O}|)}$$

An AEI greater than 1 demonstrates that text converts each token into attention disproportionately efficiently. MDI captures which modality ultimately governs the generation, while AEI evaluates how productively a modality leverages its token budget to attract model focus.

**2. Causal Attribution: Token Redundancy Dilution, Fusion Architectures, and Prompt Anchor Bias**
Through controlled multi-modal experiments, three underlying drivers of text dominance are revealed. First, **token redundancy drives severe attention dilution**. High-dimensional modalities (such as video frames, audio spectrograms, and time-series segments) are partitioned into extensive token sequences with relatively low per-token semantic density. Under Softmax-normalized all-to-all attention competition, semantically dense text tokens command sharp attention peaks, severely diluting the attention spread across non-text tokens. Second, **fusion architecture complexity amplifies the imbalance**. Comparing LLaVA-1.5's shallow linear projection against Qwen2.5-VL's deeper MLP merger demonstrates that deeper fusion modules substantially inflate late-layer MDI, exacerbating text dominance. Third, **task formulations implicitly anchor reasoning to text prompts**. In time-series forecasting or speech emotion classification, task definitions and normalization constraints reside entirely in natural language instructions, structurally conditioning the model to anchor its primary reasoning path on text tokens, even when non-text tokens are duplicated tenfold.

**3. [CLS]-Guided Dynamic Token Pruning: Adaptive Compression to Rebalance Cross-Modal Attention**
Recognizing that text dominance is predominantly driven by attention dilution from non-text token redundancy, the solution lies in elevating the information density of non-text inputs. Leveraging the global semantic awareness of the `[CLS]` token in a frozen visual encoder, saliency scores are computed for all $N$ visual tokens $V = \{v_1, \ldots, v_N\}$:

$$s_i = \mathrm{Attn}([\mathrm{CLS}], v_i)$$

Given a target compression reduction rate $r$ (or computation budget $R$), an adaptive threshold $\tau$ is determined:

$$\tau = \min\left\{\tau \mid \left|\left\{a \in a_{[\mathrm{CLS}]} \mid a \ge \tau\right\}\right| \le N \times (1 - R)\right\}$$

The model retains only the top $M = N(1 - r)$ most salient tokens, producing the compressed visual sequence $V' = \{v'_1, \ldots, v'_M\}$. Pruning directly contracts the non-text token set cardinality $|\mathcal{O}|$, pruning uninformative background tokens and aligning the semantic density of visual inputs with textual prompts, thereby systematically mitigating attention dilution at the source.

### A Worked Example
Consider LLaVA-1.5-7B processing an image reasoning query from MMMU-Pro:
1. **Uncompressed Baseline**: The input consists of 32 textual instruction tokens and 576 visual patch tokens. During autoregressive decoding, the late-layer MDI reaches 17.37, meaning an average text token receives over 17 times the attention weight of a visual patch token, and late AEI reaches 4.23. Despite visual tokens constituting over 94% of the sequence length, the model's computation is heavily dominated by language prompts.
2. **[CLS] Saliency Scoring**: At the final layer of the frozen visual Transformer encoder, the self-attention vector $a_{[\mathrm{CLS}]}$ across all 576 patch tokens is extracted.
3. **90% Token Reduction**: Setting $r = 90\%$, the adaptive cutoff isolates the top 58 highest-scoring visual tokens, discarding the remaining 518 redundant background tokens.
4. **Rebalanced Decoding**: Passing the compressed sequence to the language model causes the middle-layer MDI to plunge from 10.23 to 1.10, and late-layer MDI to drop from 17.37 to 1.84, while late AEI moderates to 1.17. The model shifts from language monopoly to equitable cross-modal reasoning.

### Loss & Training
The proposed `[CLS]`-guided token compression technique (FasterVLM paradigm) operates as a completely **training-free, inference-time plug-and-play module**. It requires zero gradient updates, additional fine-tuning, or parameter modification for the visual encoder, multimodal projector, or LLM backbone. The token selection is executed entirely during input preprocessing based on internal ViT self-attention geometry. By tuning the reduction ratio $r \in \{75\%, 90\%, 95\%\}$, the model simultaneously cuts visual computational overhead and restores cross-modal attention parity.

## Key Experimental Results

### Main Results
The authors evaluated MDI and AEI across early (first 2 layers), middle (middle 2 layers), and late (final 2 layers) stages across 7 prominent MLLMs spanning 5 modalities, including controlled non-text token replication ($\times 1, \times 5, \times 10$):

| Model | Modality | Benchmark / Setting | Early MDI | Early AEI | Mid MDI | Mid AEI | Late MDI | Late AEI |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | Image | MMMU-Pro | 2.26 | 14.24 | 21.12 | 10.86 | 33.10 | 1.42 |
| Qwen2.5-VL-32B | Image | MMMU-Pro | 3.84 | 2.82 | 54.96 | 21.88 | 26.03 | 13.95 |
| Qwen2.5-VL-72B | Image | MMMU-Pro | 9.33 | 6.15 | 92.21 | 60.43 | 24.46 | 14.60 |
| LLaVA-1.5-7B | Image | MMMU-Pro | 1.58 | 1.04 | 10.23 | 3.51 | 17.37 | 4.23 |
| Kimi-VL-A3B-Instruct | Image | MMMU-Pro | 2.27 | 3.91 | 3.78 | 2.99 | 28.39 | 2.59 |
| Qwen2.5-VL-7B | Video | MMBench-Video | 10.72 | 9.60 | 74.13 | 41.78 | 86.95 | 47.84 |
| VideoLLaMA3-7B | Video | MMBench-Video | 19.14 | 17.90 | 140.10 | 73.75 | 157.53 | 76.26 |
| Qwen2-Audio-7B-Instruct | Audio | IEMOCAP $\times 1$ | 1.02 | 1.32 | 3.24 | 1.99 | 1.16 | 1.08 |
| Qwen2-Audio-7B-Instruct | Audio | IEMOCAP $\times 5$ | 2.65 | 2.56 | 8.09 | 5.17 | 6.73 | 4.31 |
| Qwen2-Audio-7B-Instruct | Audio | IEMOCAP $\times 10$ | 2.80 | 2.50 | 10.10 | 5.46 | 8.70 | 5.09 |
| ChatTS-14B | Time-Series | TimeSeries-Reasoning $\times 1$ | 1.52 | 1.19 | 4.37 | 1.40 | 3.52 | 1.37 |
| ChatTS-14B | Time-Series | TimeSeries-Reasoning $\times 5$ | 2.08 | 1.95 | 10.72 | 3.15 | 9.28 | 3.03 |
| ChatTS-14B | Time-Series | TimeSeries-Reasoning $\times 10$ | 2.36 | 2.67 | 20.70 | 5.37 | 16.25 | 5.13 |
| GraphGPT-7B | Graph | GraphGPT-Eval $\times 1$ | 0.14 | 0.84 | 0.14 | 0.84 | 0.20 | 0.90 |
| GraphGPT-7B | Graph | GraphGPT-Eval $\times 5$ | 0.20 | 0.69 | 0.35 | 0.83 | 0.69 | 0.98 |
| GraphGPT-7B | Graph | GraphGPT-Eval $\times 10$ | 0.31 | 0.71 | 0.68 | 0.97 | 1.35 | 1.14 |

### Ablation Study
On LLaVA-1.5-7B and MMMU-Pro, the layer-wise MDI and AEI trajectories under varying `[CLS]` token pruning ratios (FasterVLM) demonstrate clear convergence toward parity:

| Method | Reduction ($r$) | Early MDI | Early AEI | Mid MDI | Mid AEI | Late MDI | Late AEI | Analysis Note |
|---|---|---|---|---|---|---|---|---|
| LLaVA-1.5-7B (Base) | 0% | 1.58 | 1.04 | 10.23 | 3.51 | 17.37 | 4.23 | Severe text dominance, late attention heavily tilted |
| FasterVLM | 75% | 0.57 | 0.71 | 1.81 | 1.33 | 3.39 | 1.64 | Marked reduction in MDI across layers |
| FasterVLM | 90% | 0.57 | 0.80 | 1.10 | 1.03 | 1.84 | 1.17 | Optimal equilibrium: middle MDI near 1.10, AEI near 1.17 |
| FasterVLM | 95% | 0.48 | 0.82 | 0.86 | 0.97 | 3.39 | 1.64 | Non-text slightly dominates early; slight late rebound |

### Key Findings
- **Progressive Text Polarization in Deeper Layers**: In image and video modalities, text dominance intensifies dramatically through the network depth. Qwen2.5-VL-7B rises from an early MDI of 2.26 to a late MDI of 33.10. VideoLLaMA3-7B reaches an extreme late MDI of 157.53 and an AEI of 76.26, indicating that each text token receives over two orders of magnitude more attention than an individual video frame token.
- **Token Inflation Directly Exacerbates Text Dominance**: In audio and time-series tasks, replicating non-text tokens by $5\times$ and $10\times$ under identical textual prompts sharply amplifies text dominance—ChatTS-14B late MDI surges from 3.52 to 16.25, and Qwen2-Audio-7B escalates from 1.16 to 8.70. This demonstrates that expanding low-density non-text tokens dilutes per-token attention, causing the attention mechanism to retreat into text tokens.
- **The Graph Modality Exception Validates Information Density**: GraphGPT-7B initially exhibits non-text dominance under standard settings (late MDI = 0.20, AEI = 0.90) because graph tokens are compact and semantically dense. However, when graph tokens are duplicated tenfold without adding new semantics, the MDI flips past equilibrium to 1.35. This proves that modality bias is an input-driven dynamic response to token count and information density, rather than an immutable pretraining prior.
- **Restoration of Parity via Pruning**: At a 90% compression rate, LLaVA-1.5-7B drops its late MDI from 17.37 to 1.84, while middle-layer MDI reaches 1.10 and AEI aligns at 1.17, proving that removing redundant tokens restores equitable cross-modal attention.

## Highlights & Insights
- Systematically broadens the study of text dominance from vision-language models to five diverse modalities (images, videos, audio, time-series, and graphs), establishing MDI and AEI as formal microscopic cross-modal attention benchmarks.
- Introduces the "Attention Dilution Theory": non-text token inflation causes severe semantic dilution, which inherently disadvantages non-text tokens under competitive Softmax attention normalization against compact text tokens.
- Demonstrates the bidirectional reversibility of modality dominance: token replication can flip non-text preference to text dominance in graphs, while training-free token pruning can restore text-dominated vision models to cross-modal balance.

## Limitations & Future Work
- The token compression evaluation is primarily validated on vision-language models using `[CLS]` attention; generalizable structured compression schemes across continuous audio spectrograms and multivariate time-series remain to be systematically benchmarked.
- The analysis focuses on microscopic attention distribution metrics (MDI/AEI); the non-linear causal relationship between attention rebalancing and downstream benchmark accuracy under extreme domain distributions warrants further theoretical formalization.
- Future directions include designing adaptive multimodal fusion architectures that preserve non-text token saliency and restructuring prompting paradigms to minimize rigid dependency on textual instructions.

## Related Work & Insights
- **vs. VQA Language Bias Studies (Liu et al., 2024b / Leng et al., 2024)**: Early literature primarily analyzed language shortcuts via black-box input masking or Modality Importance Scores (MIS) on VQA outputs. This work inspects the internal attention mechanics of generative Transformers, formalizing MDI and AEI to track per-token competitive dynamics across five modalities.
- **vs. Preference Alignment Approaches (MBPO, Liu et al., 2025 / Data Remixing, Ma et al., 2025)**: Previous alignment techniques relied on compute-heavy DPO on adversarial negatives or two-stage masked retraining. This paper identifies attention dilution from token redundancy as the root cause, showing that training-free token compression during inference effectively neutralizes the bias.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First comprehensive cross-modal exploration of text dominance across five modalities with formal MDI/AEI metrics and the attention dilution framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 7 state-of-the-art models, 5 modality benchmarks, layer-wise trajectories, token scaling, and compression ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive prose, crystal-clear conceptual framing, and tightly coupled methodology and findings.
- Value: ⭐⭐⭐⭐⭐ Demystifies the underlying mechanics of modality imbalance in MLLMs and offers an actionable, training-free path toward balanced multimodal architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When to Align, When to Predict: A Phase Diagram for Multimodal Learning](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/when_to_align_when_to_predict_a_phase_diagram_for_multimodal_learning/)
- [\[NeurIPS 2026\] A Closer Look at Dynamic Scene Graph Generation In the Era of Multimodal Large Language Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/a_closer_look_at_dynamic_scene_graph_generation_in_the_era_of_multimodal_large_l/)
- [\[NeurIPS 2026\] Meow-Omni 1: A Multimodal Large Language Model for Feline Ethology](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/meow_omni_1_a_multimodal_large_language_model_for_feline_ethology/)
- [\[NeurIPS 2026\] Diagnosing and Mitigating Modality Interference in Multimodal Large Language Models](diagnosing_and_mitigating_modality_interference_in_multimodal_large_language_mod.md)
- [\[NeurIPS 2026\] Squeezing Capacity from Multimodal Large Language Models for Subject-Driven Generation](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/squeezing_capacity_from_multimodal_large_language_models_for_subject-driven_gene/)

</div>

<!-- RELATED:END -->
