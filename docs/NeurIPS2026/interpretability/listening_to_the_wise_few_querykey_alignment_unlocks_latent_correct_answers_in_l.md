---
title: >-
  [Paper Note] Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models
description: >-
  [NeurIPS 2026][Interpretability][Mechanistic Interpretability] Uncovering select-and-copy attention heads in LLM middle layers via un-rotated Query-Key scores to extract latent correct MCQA answers without decoding.
tags:
  - NeurIPS 2026
  - Interpretability
  - Mechanistic Interpretability
  - Attention Heads
  - Multiple Choice QA
date: 2026-10-25
content_hash: a3b10b9f64f82756
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/) for clean math rendering, diagrams, and cross-venue search.

# Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2410.02343](https://arxiv.org/abs/2410.02343)  
**Code**: [https://github.com/applied-ai-institute/wise-few](https://github.com/applied-ai-institute/wise-few)  
**Area**: Interpretability  
**Keywords**: Large Language Models, Mechanistic Interpretability, Attention Heads, Multiple-Choice QA, Query-Key Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/](https://en.papernotes.org/NeurIPS2026/interpretability/listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/)  

## TL;DR
Uncovering a universal family of "select-and-copy" attention heads in the middle layers of LLMs, this work introduces the Query–Key (QK) score evaluated without rotary positional embeddings to directly extract latent correct answers in multiple-choice QA without text decoding.

## Background & Motivation
Multiple-choice question answering (MCQA) serves as an indispensable benchmark for probing factual knowledge, reading comprehension, and commonsense reasoning in large language models. The predominant evaluation protocols rely on multiple-choice prompting (MCP), where models generate the predicted option letter or compare output token probabilities over predefined choice labels. However, this standard generation paradigm suffers from notorious systematic vulnerabilities: models frequently succumb to severe positional biases (such as disproportionately favoring options "A" or "D"), surface formatting brittleness, and verbosity in zero-shot regimes where answer prefixes or chain-of-thought artifacts derail exact-string match evaluations.

A deeper tension lies in the discrepancy between internal representations and outward generations: an incorrect token choice at the final vocabulary projection layer does not necessarily mean the model lacks the requisite reasoning or factual information internally. Prior mechanistic interpretability investigations predominantly rely on linear probes or vocabulary projection techniques, observing that early-to-middle layers store substantial task-relevant features that subsequent layers sometimes corrupt or suppress. Yet, existing circuit motifs—most notably induction heads and copy-suppression circuits—operate primarily on verbatim surface repetition and relative token intervals, heavily conditioned by Rotary Position Embeddings (RoPE). They fail to elucidate how transformers make purely semantic, symbol-invariant choices across scrambled option permutations and multilingual contexts with zero surface overlap.

This work addresses the problem through white-box mechanistic interpretability by directly interrogating internal attention dynamics. **Core idea: LLM middle layers host a universal class of "select-and-copy" attention heads whose un-rotated Query–Key inner products (QK-score) align prompt questions with option semantics, unlocking latent correct answers that are frequently suppressed or distorted before final decoding.**

## Method

### Overall Architecture
Given an MCQA instance consisting of question/context $q$, option contents $o = \{o_1, \dots, o_n\}$, and candidate labels $d = \{d_1, \dots, d_n\}$, the proposed pipeline extracts predictions directly from intermediate attention interactions. The end-to-end framework operates across four sequential phases: option-representative token identification, RoPE-stripped Query-Key dot product scoring, attention head selection (via validation calibration or unsupervised scoring), and argmax answer extraction without autoregressive decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Sequence: Context + Question + Options A-F + Prompt Tail"] --> B["Option-Representative Token Identification<br/>Locate terminal newline token after each option"]
    B --> C["RoPE-Stripped QK-Score Computation<br/>Compute dot product between last query and option keys"]
    C --> D["Attention Head Selection Mechanism<br/>Validation calibration / Unsupervised HeadScore"]
    D --> E["Decoding-Free Answer Extraction<br/>Select option corresponding to argmax score"]
```

### Key Designs
**1. Option-Representative Token Identification: Aggregating Option Semantics at Causal Anchors**
Autoregressive attention restricts token representations to contextual information from preceding positions. Consequently, the semantic representation of an entire answer choice accumulates at its trailing boundary. Experimental comparisons across potential anchor points (such as option labels, periods following labels, and mean pooling over all option tokens) demonstrate that mean pooling dilutes salient features, while labels remain largely uninformative in zero-shot regimes. In contrast, the terminal newline token `\n` immediately following option content $o_i$ serves as the optimal causal summary anchor $t_i$. These tokens act as localized semantic memory cells that subsequent query operations can directly address.

**2. RoPE-Stripped QK-Score Computation: Semantic Alignment Without Positional Distortion**
Modern transformer architectures incorporate Rotary Position Embedding (RoPE) into query and key projections, which injects relative positional decay and biases attention toward neighboring tokens. When assessing candidate choices distributed over dozens or hundreds of tokens, standard post-RoPE attention scores confound semantic preference with positional distance. To isolate genuine semantic affinity, the Query–Key (QK) score for head $h$ in layer $l$ is defined as the inner product between the sequence-final query vector at position $N$ and the key vector at option representative token $t_i$, computed **strictly prior to the application of RoPE**:
$$S^{(l,h)}_{QK}(d_i) = {\bm{q}}_N^{(l,h)\top}{\bm{k}}_{t_i}^{(l,h)}, \quad i \in \{1, 2, \dots, n\}$$
Because this metric dispenses with positional rotation and Softmax normalization across unrelated context tokens, it directly measures the unperturbed semantic compatibility between the prompt query and each option candidate. The predicted option is obtained via $\hat{d} = \arg\max_{d_i} S^{(l,h)}_{QK}(d_i)$.

**3. Head Selection Mechanisms and Unsupervised HeadScore: Isolating Stable Reasoners**
Not all attention heads participate in choice selection; optimal performance is concentrated within specialized middle layers (e.g., layers 12–21 in LLaMA-3.1-8B). The paper formalizes three strategies to identify these select-and-copy heads:
- **Validation Calibration (Supervised Top Heads)**: By evaluating QK-score accuracy on a minimal 5% validation split $\mathcal{D}_{val}$, a compact set of universal heads—such as (16, 19), (17, 26), (17, 29), and (18, 9) in LLaMA-3.1-8B—emerges that consistently beats the full model baseline across diverse evaluation benchmarks.
- **Simple Synthetic Dataset (SSD)**: A knowledge-free synthetic matching task ("Which option corresponds to <<word>>?") identifies heads that achieve near 100% accuracy across multiple languages and varying choice cardinalities, transferring effectively to real-world datasets zero-shot.
- **Unsupervised HeadScore**: To discover predictive heads without ground-truth labels on unlabelled corpora $\hat{\mathcal{D}}$, the authors formulate an unsupervised ranking metric combining total attention mass on option anchors and prediction entropy/variance:
$$\text{HeadScore} = \left(\frac{1}{|\hat{\mathcal{D}}|}\sum_{\hat{\mathcal{D}}}\sum_{i=1}^n a_{N, t_i}\right) \left(\frac{1}{|\hat{\mathcal{D}}|}\mathbb{I}\{\arg\max_i(a_{N, t_i}) \neq \hat{i}\}\right)$$
where $\hat{i}$ denotes the modal option selection for that head. This unsupervised score successfully isolates the top-performing heads without requiring a single annotated validation sample.

**4. Fictional Options as Uncertainty Sinks: Pruning Degenerate Heads**
To filter out degenerate heads exhibiting rigid positional heuristics (e.g., perpetually selecting the last option or defaulting blindly to option A), the prompt is augmented with two synthetic options: "E. I don’t know." and "F. None of the above." Although never correct, these choices act as "uncertainty sinks." On 4-choice tasks, guessing heads cluster around 25% accuracy; introducing options E and F drops degenerate heads to near 0% or random chance (16.7%), while authentic select-and-copy heads maintain robust accuracy on legitimate options A–D.

### A Worked Example
Consider an MMLU zero-shot question:
- Prompt text: `Question: Where is the Louvre museum?\nOptions:\nA. Paris.\nB. Lyon.\nC. Geneva.\nD. Vichy.\nE. I don’t know.\nF. None of the above.\nAnswer:`
- The last token index $N$ corresponds to the end of `Answer:`.
- Option representative tokens $t_1, \dots, t_6$ are indexed at the trailing newline `\n` of options A through F.
- For head (17, 26) in LLaMA-3.1-8B, extract pre-RoPE vectors ${\bm{q}}_N^{(17, 26)}$ and ${\bm{k}}_{t_i}^{(17, 26)}$ for each option $i$.
- Inner products evaluate to $S_{QK}(A) > S_{QK}(B), S_{QK}(C), \dots, S_{QK}(F)$, with option A scoring highest by a decisive margin.
- The argmax selects option A ("Paris") directly, bypassing output layer distortions or format collapse.

## Key Experimental Results

### Main Results
Zero-shot performance comparing the full model output baseline against single validation-selected head QK-score across MMLU, CosmosQA, HellaSwag, and HaluDialogue. Reported metrics are standard Accuracy (Acc) and Permutation Accuracy (PA, the percentage of instances answered correctly both before and after option shuffling).

| Model | Benchmark | Baseline Acc (%) | Baseline PA (%) | QK-score Acc (%) | QK-score PA (%) | Gain (Acc / PA) |
|---|---|---|---|---|---|---|
| LLaMA-3.1-8B | MMLU | 59.1 | 48.6 | 62.5 | 50.7 | +3.4 / +2.1 |
| LLaMA-3.1-8B | Cosmos QA | 80.7 | 73.1 | 84.2 | 78.6 | +3.5 / +5.5 |
| LLaMA-3.1-8B | HellaSwag | 39.2 | 22.5 | 64.0 | 54.3 | +24.8 / +31.8 |
| LLaMA-3.1-8B | HaluDialogue | 51.5 | 36.6 | 56.1 | 41.1 | +4.6 / +4.5 |
| LLaMA-3.1-70B | MMLU | 72.9 | 65.7 | 75.9 | 68.5 | +3.0 / +2.8 |
| LLaMA-3.1-70B | Cosmos QA | 88.9 | 85.7 | 91.3 | 87.4 | +2.4 / +1.7 |
| LLaMA-3.1-70B | HellaSwag | 69.5 | 59.6 | 85.2 | 78.0 | +15.7 / +18.4 |
| LLaMA-3.1-70B | HaluDialogue | 18.9 | 11.8 | 68.7 | 56.3 | +49.8 / +44.5 |

### Ablation & Conditional Error Analysis
Conditional correctness breakdown for DeepSeek-R1-Distill-Qwen-7B in a zero-shot setting, comparing the single validation head QK-score against baseline output generation:

| Benchmark | Both Correct (Both ✓) | QK Correct / Base Wrong (QK ✓, Base ×) | Base Correct / QK Wrong (Base ✓, QK ×) | Both Wrong (Both ×) | Destroy-to-Repair Ratio |
|---|---|---|---|---|---|
| MMLU | 61.09% | 7.99% | 6.07% | 24.85% | 1.32 : 1 |
| CosmosQA | 79.26% | 8.64% | 2.64% | 9.46% | 3.27 : 1 |
| HellaSwag | 76.69% | 5.91% | 5.26% | 12.14% | 1.12 : 1 |
| HaluDialogue | 48.06% | 15.07% | 6.44% | 30.43% | 2.34 : 1 |

### Key Findings
- **Latent Knowledge Suppression Before Decoding**: In datasets like HaluDialogue and HellaSwag, between 24.3% and 47.7% of all baseline errors represent instances where the intermediate QK-score had already selected the correct answer. The failure is not an absence of reasoning, but an inability of deeper layers to consolidate and propagate this selection to final logits.
- **Causal Necessity of Select-and-Copy Heads**: Applying zero-ablation exclusively to the identified select-and-copy heads causes MCQA performance to collapse to near-random chance. In contrast, ablating an equivalent number of random heads produces negligible degradation, proving the causal centrality of these heads in multiple-choice reasoning circuits.
- **Layer-Wise Evolutionary Dynamics**: Analysis of layer-wise relative depth $\rho = l/L$ reveals distinct phases: early layers ($\rho \approx 0.15$) exhibit rigid positional bias (defaulting universally to option A); middle layers ($\rho \approx 0.43$) manifest an uncertainty peak (favoring option F); and upper layers ($\rho \ge 0.68$) require strong head consensus to secure a correct output. When final generations fail, the prominent internal signature is a collapse in consensus among late-stage heads.

## Highlights & Insights
- Discovers that LLMs harbor an intrinsic "wise few" attention heads whose internal alignment accurately resolves MCQA tasks even when the broader network fails to emit the correct letter token.
- Demonstrates that stripping Rotary Position Embeddings (RoPE) unmasks pure semantic matching, highlighting how positional encodings can actively impede long-range semantic comparison in attention layers.
- Formulates an unsupervised HeadScore metric that successfully identifies universal reasoning heads from unlabelled sequences alone, providing a drop-in tool for white-box model inspection and potential circuit pruning.

## Limitations & Future Work
- The approach requires white-box access to internal transformer attention matrices and query/key projection weights, precluding its application to closed-source commercial APIs.
- The mechanics rely on structured multiple-choice syntax where option semantics condense at designated delimiter tokens; extending this alignment paradigm to unconstrained generation or open-ended mathematical proofs remains unexplored.
- While significantly more robust than output logits, individual attention heads can still inherit residual token biases; integrating intermediate QK readings with post-hoc logit debiasing schemes represents a promising direction.

## Related Work & Insights
- **vs Induction Heads & Circuit Analysis (Olsson et al. / Elhage et al.)**: Induction heads specialize in copying verbatim patterns based on prior token sequences, heavily reliant on relative token offsets. In contrast, select-and-copy heads execute abstract semantic matching that functions across languages, scrambled labels, and zero surface lexical overlap.
- **vs Logit Debiasing Baselines (PriDe / Zheng et al.)**: Methods like PriDe operate as external post-processing techniques that re-weight output vocabulary logits across permutations. QK-score reads internal intermediate representations before decoding, offering an orthogonal and mechanistically deeper signal.
- **vs Cloze Prompting (Robinson & Wingate / Wiegreffe et al.)**: Cloze evaluations suffer from "probability stealing" across diverse surface synonyms. QK-score cleanly decouples option selection from token generation, providing a more reliable probe into factual comprehension.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling option selection from decoding via RoPE-stripped QK inner products provides an elegant, fresh interpretability paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Tested across 24 models ranging from 1.5B to 72B parameters across multiple families, validated with causal ablations and multilingual setups.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous exposition with well-defined mathematical foundations, clear circuit analysis, and comprehensive appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers high practical and theoretical impact for mechanistic interpretability, model pruning, and robust evaluation of LLM capabilities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_.md)
- [\[NeurIPS 2026\] Can Large Language Models Develop Gambling Addiction?](https://en.papernotes.org/NeurIPS2026/interpretability/can_large_language_models_develop_gambling_addiction/)
- [\[NeurIPS 2026\] Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)
- [\[NeurIPS 2026\] Transformers Linearly Represent Highly Structured World Models](https://en.papernotes.org/NeurIPS2026/interpretability/transformers_linearly_represent_highly_structured_world/)
- [\[NeurIPS 2026\] Sparse Reward Subsystem in Large Language Models](https://en.papernotes.org/NeurIPS2026/interpretability/sparse_reward_subsystem_in_large_language_models/)

</div>

<!-- RELATED:END -->
