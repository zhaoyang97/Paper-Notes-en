---
title: '[Paper Note] Model-Aware Tokenizer Transfer'
description: '[NeurIPS 2026][multilingual_mt][Tokenizer Transfer] Introduces Model-Aware
  Tokenizer Transfer (MATT) with Attention Influence Modeling to efficiently align
  token interactions and transfer vocabularies.'
tags:
- NeurIPS 2026
- LLM Pretraining
- multilingual_mt
- Tokenizer Transfer
- Attention Influence Modeling
- Low-Resource Languages
date: 2026-10-26
content_hash: 67121be4393bd6b7

---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_pretraining/model-aware_tokenizer_transfer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_pretraining/model-aware_tokenizer_transfer/) for clean math rendering, diagrams, and cross-venue search.

# Model-Aware Tokenizer Transfer

**Conference**: NeurIPS 2026  
**arXiv**: [2510.21954](https://arxiv.org/abs/2510.21954)  
**Code**: [https://github.com/Goader/matt](https://github.com/Goader/matt)  
**Area**: LLM Pretraining  
**Keywords**: Tokenizer Transfer, Attention Influence Modeling, Embedding Initialization, Low-Resource Adaptation, Knowledge Distillation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_pretraining/model-aware_tokenizer_transfer/](https://en.papernotes.org/NeurIPS2026/llm_pretraining/model-aware_tokenizer_transfer/)  

## TL;DR
Proposes Model-Aware Tokenizer Transfer (MATT), which leverages an Attention Influence Modeling (AIM) distillation objective to align inter-token attention dynamics between source and target tokenizers at a truncated layer depth, recovering over 90% of generative and discriminative performance within a few GPU hours.

## Background & Motivation
As Large Language Models (LLMs) scale across multilingual frontiers, their predefined, static tokenizers have become a primary bottleneck when adapting models to low-resource languages or non-Latin scripts. Standard multilingual tokenizers inevitably prioritize high-resource languages, allocating disproportionately small vocabulary shares to languages with distinct alphabets like Georgian, Ukrainian, and Swahili. This poor token compression severely degrades inference throughput and inflates sequence lengths, while subword over-fragmentation harms downstream task accuracy. Tokenizer transfer—replacing the original tokenizer with an extended, target-adapted vocabulary and re-initializing the embedding layers—offers an attractive path to unlock existing cross-lingual knowledge without training from scratch.

However, existing tokenizer transfer paradigms predominantly rely on surface-level heuristics or prohibitively costly full-model objectives. Popular heuristic strategies such as WECHSEL, FOCUS, Transtokenizers, and TokAlign compute linear combinations of existing embeddings based on bilingual dictionaries, FastText, or GloVe co-occurrences. By confining optimization strictly to the static embedding space, they ignore the model's higher-layer contextual representations and collapse almost entirely on generative generation benchmarks. Conversely, full-model language modeling (NTP) or hypernetwork-based adaptation mandates end-to-end forward and backward passes across all transformer layers for every step, demanding immense compute budgets. Recent token distillation baselines align hidden representations of token sequences but exhibit severe directional asymmetry, failing catastrophic drop-offs on target generation tasks.

The underlying tension lies between the computational impracticality of full-model pretraining and the expressive insufficiency of isolated embedding heuristics. Recognizing that Transformer feed-forward networks (FFNs) store the bulk of static factual knowledge, the core distortion introduced by tokenization changes stems from how attention layers aggregate contextual tokens. **Core idea: Propose Model-Aware Tokenizer Transfer (MATT), which utilizes an offset-based dynamic segmentation to match inter-token communication patterns via Attention Influence Modeling (AIM) at a shallow truncated layer depth, recovering high-layer context dynamics within a few GPU hours at a fraction of standard LM compute.**

## Method

### Overall Architecture
MATT treats the original model with base tokenizer $T$ as a frozen teacher and the model with the extended target tokenizer $T'$ as a student. The workflow operates in three distinct phases: first, an exact, offset-based dynamic segmentation identifies minimal common text segments that never bisect tokens in either tokenizer; second, both student and frozen teacher perform forward passes up to an optimal shallow truncation depth (empirically around the first third of the model), extracting segment-aggregated weighted Value states; third, an Attention Influence Modeling (AIM) loss supervises the student's input embeddings while freezing all internal Transformer backbone layers and overlapping tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Text & Dual Tokenization<br/>Frozen Teacher T vs Student Model T'"] --> B["Offset-Based Dynamic Segmentation<br/>Find minimal common segments respecting token boundaries"]
    B --> C["Attention Influence Modeling AIM<br/>Forward pass up to truncated layer n to gather weighted Value states"]
    C --> D["Segment Representation Aggregation & Alignment<br/>Match inter-segment influence driven by segment query states"]
    D --> E["Partial Freezing & Embedding Adaptation<br/>Freeze overlapping tokens and backbone, update only new token embeddings"]
```

### Key Designs

**1. Offset-Based Dynamic Segmentation: Eliminating Cross-Tokenizer Alignment Discrepancies**
A primary hurdle in multi-tokenizer alignment is that normalization heuristics and pre-tokenization rules produce mismatched subword boundaries, rendering traditional word-level alignment ambiguous or unfeasible in scriptio continua languages. MATT introduces a character-offset-based segmentation function $S(s; \mathcal{T})$ that tracks the starting and ending character indices of each token from both tokenizers. By maintaining a sliding right-boundary and merging intervals whenever tokens overlap, the algorithm produces a canonical sequence of segments $(s_1, \dots, s_m)$ where no segment boundary falls inside any token produced by $T$ or $T'$. This universal segmentation preserves fine-grained subword correspondence across vocabularies without loss of text integrity.

**2. Attention Influence Modeling (AIM): Distilling Inter-Token Dynamics via Segment States**
In standard multi-head self-attention, query token $t_i$ computes output state $o_i = \sum_{j=1}^n A_{i,j} v_j = \sum_{j=1}^n v^*_{i,j}$ by aggregating attention-weighted Value states. To elevate token-level interactions to tokenizer-invariant representations, MATT defines the aggregated weighted Value state for segment $s_k$ relative to query token $t_i$ as $\mathfrak{s}_{i,k} = \sum_{\{j: t_j \in T(s_k)\}} v^*_{i,j}$. Since autoregressive generation uses the final token of a segment to predict the subsequent segment, the query state for segment $s_i$ is mapped directly to its last subword token $t_b$ with index $\ell_T(i) = b$, yielding segment query $\mathfrak{q}_i = q_{\ell_T(i)}$. Enforcing causal masking ($j \le i$), the full AIM objective matches these cross-segment communication patterns between teacher and student:

$$\mathcal{L}_{AIM} = \frac{2}{m(m+1)} \sum_{i=1}^m \sum_{j=1}^i \mathcal{L}^*(\mathfrak{s}_{\ell_T(i),j}, \mathfrak{s}'_{\ell_{T'}(i),j})$$

Here, $\mathcal{L}^*$ is implemented via Mean Squared Error (MSE) or Cosine Embedding loss. For an input of $m$ segments, this pairwise formulation provides $O(m^2)$ rich relational supervision targets per sequence, drastically accelerating embedding adaptation compared to scalar cross-entropy loss.

**3. Truncated Layer Distillation and Partial Freezing: Maximizing Efficiency via Early Plateau Alignment**
Full-depth backpropagation incurs massive memory and compute overheads. Crucially, empirical investigation reveals that Transformer attention layers achieve coherent word-level detokenization within the first quartile to third of the network (e.g., layer 12 of 34 for Gemma 3 12B, or layer 16 of 36 for Qwen 3 8B), after which representation alignment plateaus. MATT applies the AIM loss strictly at this single optimal depth, slashing forward and backward passes by roughly two-thirds. Furthermore, all Transformer attention and MLP weights are frozen, and token embeddings shared between the old and new tokenizers remain fixed. Only newly introduced subwords are initialized via FOCUS and optimized, safeguarding existing linguistic capabilities against catastrophic degradation.

### A Worked Example
Consider the sentence `"CH4 is a formula for methane"`.
Suppose original tokenizer $T$ splits it into 9 tokens: `["CH4", " is", " a", " _for", "m", "ula", " for", " _meth", "ane"]`;
extended tokenizer $T'$ splits it into 7 tokens: `["CH4", " is", " a", " _form", "ula", " for", " _methane"]`.
The offset-based segmentation identifies 6 common segments:
1. `s1: "CH4"`
2. `s2: " is"`
3. `s3: " a"`
4. `s4: " formula"` (teacher tokens `[" _for", "m", "ula"]` vs student `[" _form", "ula"]`)
5. `s5: " for"`
6. `s6: " methane"` (teacher tokens `[" _meth", "ane"]` vs student single token `[" _methane"]`)

When computing attention influence on segment $s_6$ (`" methane"`):
- The teacher uses the query state from its final token `"ane"` ($q_9$); the student uses the query state of `" _methane"` ($q'_7$).
- With respect to segment $s_4$, the teacher sums weighted values across subwords: $\mathfrak{s}_{9,4} = v^*_{9,4} + v^*_{9,5} + v^*_{9,6}$; the student sums its two corresponding subwords: $\mathfrak{s}'_{7,4} = v'^*_{7,4} + v'^*_{7,5}$.
- The AIM objective minimizes the difference between $\mathfrak{s}_{9,4}$ and $\mathfrak{s}'_{7,4}$, driving the single new token `" _methane"` to absorb the chemical term context identically to the teacher's multi-token representation.

### Loss & Training
Optimization uses AdamW with a constant learning rate of $1\times 10^{-4}$ and zero weight decay. Batches contain 4 documents truncated to 256 tokens.
For architectures with tied input-output embeddings (e.g., the Gemma family), updating input embeddings automatically syncs the LM projection head.
For untied models (e.g., Qwen 3 8B), MATT incorporates an auxiliary Next Token Prediction (NTP) loss to properly train the output matrix:
$$\mathcal{L}_{total} = \mathcal{L}_{AIM} + \lambda \mathcal{L}_{NTP}$$
where losses are balanced by magnitude scale alignment, ensuring robust generative output head training alongside attention alignment.

## Key Experimental Results

### Main Results
On Ukrainian adaptation using the 12B Gemma 3 12B PT base model, the extended tokenizer increases characters-per-token compression from 2.98 to 4.44 (~50% inference speedup). Trained on 240M tokens from the Kobza corpus over 7 hours. Evaluation covers Belebele and Global MMLU (discriminative, accuracy %) alongside Long FLORES (both translation directions), WMT24++, and XL-Sum (generative, BLEU):

| Model / Method | Train Time | Belebele | Global MMLU | Long FLORES en→uk | Long FLORES uk→en | WMT en→uk | XL-Sum | Avg Disc | Avg Gen |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 3 12B PT (Base) | - | 89.33 | 67.03 | 14.36 | 26.32 | 3.52 | 6.52 | 78.18 | 12.68 |
| **Heuristics** | | | | | | | | | |
| WECHSEL | - | 22.67 | 24.61 | 0.00 | 0.00 | 0.00 | 0.00 | 23.64 | 0.00 |
| Transtokenizers | - | 61.89 | 46.03 | 0.04 | 0.10 | 0.09 | 0.02 | 53.96 | 0.06 |
| TokAlign | - | 31.44 | 32.98 | 0.00 | 0.31 | 0.00 | 0.01 | 32.21 | 0.08 |
| FOCUS | - | 48.78 | 37.14 | 1.01 | 6.19 | 0.88 | 0.20 | 42.96 | 2.07 |
| **Optimization-Based** | | | | | | | | | |
| Transtokenizers w/ NTP | 7h 00m | 85.22 | 59.83 | 4.63 | 2.17 | 0.95 | 4.80 | 72.53 | 3.14 |
| FOCUS w/ NTP | 7h 00m | 87.00 | 60.55 | 4.32 | 23.00 | 2.51 | 5.04 | 73.78 | 8.72 |
| Token Distillation | 8h 20m | 82.89 | 59.23 | 0.00 | 21.92 | 0.72 | 4.06 | 71.06 | 6.68 |
| **MATT (Ours)** | **7h 00m** | **89.56** | **64.98** | **8.70** | **27.89** | **4.71** | **5.95** | **77.27** | **11.81** |

### Ablation Study
Ablations on Gemma 3 4B PT transferring to a Ukrainian tokenizer, comparing layer supervision modes and embedding initialization methods:

| Configuration | Variation | Target Depth | VRAM (GiB) | Train Time | Belebele | Global MMLU |
|---|---|---|---|---|---|---|
| **Layer Scope** | All Layers Accumulated | 3 layers | 17.3 | 1h 33m | 32.56 | 28.63 |
| | All Layers Accumulated | 5 layers | 26.5 | 2h 19m | 35.11 | 29.00 |
| | Single Last Layer | 3 layers | 9.1 | 0h 56m | 37.22 | 29.95 |
| | **Single Last Layer (Default)** | **5 layers** | **10.1** | **1h 04m** | **60.11** | **34.80** |
| **Initialization Method** | WECHSEL Init | 5 layers | 10.1 | 1h 04m | 59.78 | 33.56 |
| | Transtokenizers Init | 5 layers | 10.1 | 1h 04m | 60.89 | 34.75 |
| | **FOCUS Init (Default)** | **5 layers** | **10.1** | **1h 06m** | **60.89** | **34.72** |

Cross-lingual multilingual generalization results averaged across four typologically diverse languages (Arabic, German, Japanese, Swahili):

| Model Base | Method | Belebele | Global MMLU | MMMLU | Long FLORES en→x | Long FLORES x→en | XL-Sum | Avg Disc | Avg Gen |
|---|---|---|---|---|---|---|---|---|---|
| **Gemma 3 4B PT** | Baseline | 70.53 | 55.00 | 49.26 | 7.93 | 20.22 | 4.14 | 58.26 | 10.76 |
| | FOCUS | 43.33 | 40.50 | 36.63 | 1.93 | 8.39 | 0.18 | 40.15 | 3.50 |
| | Token Distillation | 57.39 | 45.81 | 43.52 | 1.31 | 12.87 | 1.09 | 48.91 | 5.09 |
| | **MATT** | **66.03** | **52.81** | **46.84** | **3.94** | **13.22** | **1.27** | **55.23** | **6.14** |
| **Qwen 3 4B** | Baseline | 73.47 | 56.00 | 53.80 | 10.02 | 28.29 | 1.93 | 61.09 | 13.41 |
| | FOCUS | 41.94 | 33.94 | 34.73 | 4.77 | 9.49 | 0.23 | 36.87 | 4.83 |
| | Token Distillation | 57.22 | 44.19 | 42.68 | 5.11 | 17.74 | 0.04 | 48.03 | 7.63 |
| | **MATT** | **66.39** | **48.50** | **47.11** | **5.20** | **20.68** | **0.90** | **54.00** | **8.93** |

### Key Findings
- **Robust Generative Preservation**: While heuristic baselines fail almost completely on generation (Avg Gen $\le 2.07$) and Token Distillation drops to 0.00 BLEU on target generation (en→uk), MATT achieves 11.81 Avg Gen on Gemma 3 12B, recovering over 93% of the base model's generative capacity with balanced performance in both translation directions.
- **Single-Layer Distillation Superiority**: Restricting AIM supervision to a single truncated layer depth requires less than half the VRAM and training time of all-layer distillation, while delivering far superior downstream transfer accuracy (60.11 vs 35.11 on Belebele).
- **Rapid Convergence**: MATT captures over 50% of its final benchmark gains within the first 10% of training steps (fewer than 5M tokens per language), and small discrepancies among initialization techniques (FOCUS vs Transtokenizers) quickly wash out during AIM adaptation.
- **Teacher Ceiling Constraint**: As a self-distillation framework, MATT is fundamentally upper-bounded by the teacher model's pre-existing internal representations. For distant languages where the base model is near-random (e.g. Swahili on Qwen 3 4B), MATT narrows the gap to the teacher but cannot synthesize new linguistic knowledge.

## Highlights & Insights
- **Targeting Contextual Dynamics Over Static Embeddings**: Pinpoints that the primary point of failure in tokenizer replacement is distorted attention interaction rather than damaged FFN factual storage, directly addressing it via AIM.
- **Offset-Based Segmentation Bridge**: Bypasses the fragility of multi-language linguistic tokenizers by aligning characters greedily to construct consistent cross-tokenizer semantic segments.
- **Extreme Efficiency via Shallow Layer Truncation**: Exploits the biological detokenization plateau occurring in early transformer layers to minimize compute overheads.
- **Orthogonal Modularity**: Operates as a drop-in warm-up stage prior to continual pretraining, substantially shortening full-parameter adaptation schedules.

## Limitations & Future Work
- **Supervision Asymmetry on Output Embeddings**: AIM solely optimizes input embeddings directly. In tied architectures, projection heads benefit implicitly, but untied architectures require joint training with NTP to preserve generation.
- **Pretraining Data Boundary**: Cannot bootstrap performance on completely out-of-distribution languages unobserved in the teacher's original pretraining mix.
- **Continual Pretraining Unfreezing**: Full-model fine-tuning post-MATT remains unexplored due to computational limitations, leaving the ultimate upper bound under end-to-end training for future study.

## Related Work & Insights
- **vs FOCUS / WECHSEL / Transtokenizers**: Heuristics rely entirely on weighted token embeddings in isolation, suffering catastrophic collapse on generative tasks; MATT incorporates dynamic attention signals to preserve generative fluency.
- **vs Token Distillation**: Token Distillation aligns end-of-sequence hidden vectors but collapses on target-language generation; MATT optimizes causal attention flows across all segments, yielding balanced bidirectional capabilities.
- **vs Full NTP Pretraining**: Conventional language modeling requires backpropagating through the entire network; MATT achieves superior or comparable alignment at ~40% of the compute budget via shallow truncation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant reformulation of tokenizer transfer as attention influence distillation using offset-based alignment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across 12B, 8B, and 4B models, covering Ukrainian and 4 distinct linguistic families across both discriminative and generative metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical framework, clear conceptual progression, and transparent ablation reporting.
- Value: ⭐⭐⭐⭐⭐ Practical, compute-efficient paradigm for adapting foundation LLMs to underserved languages and customized vocabularies.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] XTransfer: Modality-Agnostic Few-Shot Model Transfer for Human Sensing at the Edge](../../ICML2026/llm_pretraining/xtransfer_modality-agnostic_few-shot_model_transfer_for_human_sensing_at_the_edg.md)
- [\[ACL 2025\] Unsupervised Morphological Tree Tokenizer](../../ACL2025/llm_pretraining/unsupervised_morphological_tree_tokenizer.md)
- [\[NeurIPS 2026\] Dynamic Tokenization via Reinforcement Patching: End-to-end Training and Zero-shot Transfer](https://en.papernotes.org/NeurIPS2026/llm_pretraining/dynamic_tokenization_via_reinforcement_patching_end_to_end_training_and_zero_sho/)
- [\[ICLR 2026\] SemHiTok: A Unified Image Tokenizer via Semantic-Guided Hierarchical Codebook](../../ICLR2026/llm_pretraining/semhitok_a_unified_image_tokenizer_via_semantic-guided_hierarchical_codebook_for.md)
- [\[NeurIPS 2026\] How to Train Your Latent Diffusion Language Model Jointly with the Latent Space](how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space.md)

</div>

<!-- RELATED:END -->
