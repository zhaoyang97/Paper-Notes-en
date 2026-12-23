---
title: >-
  [Paper Note] How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning
description: >-
  [AAAI 2027][VLM Efficiency][Visual Token Pruning] ReCaP uses offline answer influence to calibrate query-aware pruning, retaining 92.0% of Qwen3-VL-8B performance across ten benchmarks at 128 visual tokens.
tags:
  - AAAI 2027
  - VLM Efficiency
  - Visual Token Pruning
  - Query Relevance
  - Reliability Calibration
content_hash: c78ef4fffc821d01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/vlm_efficiency/how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/vlm_efficiency/how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele/) for clean math rendering, diagrams, and cross-venue search.

# How Far Should a VLM Rely on the Query? Calibrating the Reliability of Query Relevance for Visual Token Pruning

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.10361](https://arxiv.org/abs/2612.10361)  
**Code**: [https://github.com/jayaylee/ReCaP](https://github.com/jayaylee/ReCaP)  
**Area**: Multimodal Efficiency  
**Keywords**: visual token pruning, query relevance, reliability calibration, visual saliency, determinantal point process  
**Web**: [https://en.papernotes.org/AAAI2027/vlm_efficiency/how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele/](https://en.papernotes.org/AAAI2027/vlm_efficiency/how_far_should_a_vlm_rely_on_the_query_calibrating_the_reliability_of_query_rele/)  

## TL;DR

ReCaP measures offline how well query relevance identifies influential visual tokens, uses the resulting weight to fuse visual saliency, and removes redundancy; Qwen3-VL-8B retains 92.0% of its performance across ten benchmarks at 128 visual tokens.

## Background & Motivation

High-resolution inputs help a vision-language model (VLM) read small text and resolve fine details, but also send large numbers of visual tokens into the large language model (LLM) at prefill. VisPruner shortens that input using encoder saliency and feature diversity, but a prominent logo may have nothing to do with the question. CDPruner uses visual–query similarity to steer selection toward regions relevant to the question, but similarity cannot tell whether it found the target or just the closest look-alike.

A fixed budget amplifies this distinction: even when the target is missing, a similarity-based selector must fill the budget and may discard the context that would refute the premise. Section 4.1 compares the same selector with and without query relevance: accuracy rose by up to 19.6 percentage points when the proposition held and fell by up to 6.4 points when it did not. Section 4.2 isolates 895 POPE examples on which only one selector answered correctly. For distinguishing cases where relevance helped from those where it hurt, the best pre-inference signal reached an AUC of 0.660, versus 0.892 for the unavailable ground-truth label. This shows the limits of the signals tested, not that per-input prediction is impossible.

**Core Idea: Rather than decide whether to trust each query before seeing an answer, use the full model to estimate how reliably relevance ranks tokens for that backbone and give it a corresponding weight during pruning.**

## Method

### Overall Architecture

ReCaP separates offline reliability calibration from online token pruning. Offline, it uses unlabeled image–query pairs and the full model’s own answers to measure the quality of the relevance ranking, carrying only one scalar per backbone into deployment. Online, it encodes the whole query and image for calibrated geometric fusion, then runs conditional DPP selection; the LLM generates its answer from the retained subset and the original query.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    C["Unlabeled image–query pairs"] --> A["Offline Reliability Calibration"]
    X["Inference image and query"] --> B["Calibrated Geometric Fusion"]
    A -.->|Fixed weight| B
    B --> D["Conditional DPP Selection"]
    D --> Y["Retained subset and original query<br/>into the LLM to generate an answer"]
```

### Key Designs

**1. Offline Reliability Calibration: Define influence using the model’s own answer**

The quantity of interest is how far the log probability of the full model’s original answer falls if a token is removed. Deleting tokens one at a time takes repeated model runs, and the answer has not been generated at deployment. ReCaP first lets the frozen model greedily generate an answer with all visual tokens. It then uses teacher forcing to differentiate the log probability of a four-token span of that answer. For each visual token, the inner product of its representation and the corresponding gradient provides a first-order estimate; influence magnitudes are accumulated across injection sites (the projected input and each DeepStack layer for Qwen3-VL). A large magnitude can indicate that a token supports or suppresses the original answer. It measures sensitivity, not correctness, and a local estimate is not equivalent to actual removal.

For each example, the visual tokens in the top 10% by answer influence are labeled positive and all others negative. The ranking AUC measures how often query relevance ranks a positive ahead of a negative, with ties counting for half. The method macro-averages over examples:

$$
\alpha = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}} \operatorname{AUC}(r_c,z_c).
$$

Here $\mathcal{C}$ is the calibration set, $r_c$ is the relevance score vector of example $c$, and $z_c$ contains its high-influence labels. Each example counts equally, so high-resolution images do not dominate just because they have more patches. This token-level AUC differs from the earlier example-level AUC for predicting whether enabling relevance helps. ReCaP uses the former directly as the deployment weight, without fitting an additional weight or running back-propagation for individual requests (§5.1 and Appendices A and I).

**2. Calibrated Geometric Fusion: Let a low score restrain a high score on the other signal**

Scoring has two branches online. Query relevance uses the whole prompt, not an extracted object name. The paired text tower embeds it into a contrastive space, and the backbone’s visual features are pooled or projected for cosine similarity in that space. SigLIP uses cosine similarity directly; CLIP negates dense patch cosine similarity, with the sign fixed by encoder family. Visual saliency does not read the query: SigLIP uses attention from its pooling probe to the patches, and CLIP uses [CLS]-to-patch attention from the penultimate layer. Both are aggregated to the granularity of the visual tokens the LLM actually receives (Appendix A).

The two scores undergo per-image min–max normalization with positive floors. Constant scores map to 0.5 and do not change relative quality among candidates. With normalized relevance $r_i$ and saliency $s_i$, the fusion rule is (§5.2, Eq. 4):

$$
q_i=r_i^{\alpha}s_i^{1-\alpha}.
$$

This is a weighted average in log space. At an interior weight, a high score on one signal has difficulty compensating for a score near the floor on the other. Relevance steers the budget toward the evidence the task needs, while saliency keeps some structures that may help interpret the image without closely matching the query. Fusion cannot recover evidence that both signals score poorly.

**3. Conditional DPP Selection: Rank subsets rather than individual tokens**

The Gram matrix $L$ stores cosine similarities between normalized visual features, and the fused qualities $q$ scale its rows and columns. The conditional determinantal point process (DPP) searches for a subset $S$ under the fixed budget $m$ (§5.2, Eqs. 5–6):

$$
\widetilde L=\operatorname{diag}(q)L\operatorname{diag}(q),\qquad
S^\star=\arg\max_{|S|=m}\log\det(\widetilde L_{S,S}).
$$

Near-duplicate patches can lower the determinant when placed in the same subset even if each scores highly. Fast greedy MAP inference approximates the solution instead of enumerating all subsets. The retained tokens replace the prefill visual block and its associated position IDs. Qwen3-VL’s DeepStack injection sites are pruned too, so discarded tokens cannot re-enter through later layers. The query stays intact and the original model generates the answer.

### A Worked Example

Appendix Fig. E2(C) shows a GQA question that asks for a vehicle based on where the trees are. On the same image, with Qwen3-VL-8B and a budget of 32 tokens, the relevance-only, saliency-only, and diversity-only variants all answer “none.” The calibrated mixture retains a clue to the vehicle behind the rider and answers “trailer.” This qualitative example shows that fusion can retain evidence missed by either score alone; it does not imply an improvement on every input.

## Key Experimental Results

### Main Results

Table 1 compares methods across ten benchmarks on Qwen3-VL-8B. Mean retention divides each benchmark score by that of the unpruned backbone on the same benchmark, then averages the ten ratios. It is not a single-task accuracy. The margins below are calculated from the displayed retention values.

| Retained visual tokens | ReCaP retention | Strongest baseline at that budget | Gain (percentage points) | ReCaP TextVQA | ReCaP DocVQA |
|---|---:|---|---:|---:|---:|
| 32 | 81.9% | CDPruner 79.8% | +2.1 | 60.3 | 25.1 |
| 64 | 87.1% | VisPruner 85.1% | +2.0 | 68.8 | 37.3 |
| 128 | 92.0% | VisPruner 91.7% | +0.3 | 74.5 | 52.6 |
| Unpruned (up to 2,048) | 100.0% | — | — | 80.4 | 95.1 |

With 32 visual tokens on Qwen3-VL-8B, ReCaP retains 81.9% across ten benchmarks, 2.1 percentage points above CDPruner, the strongest baseline at that budget. Table 2 tests transfer on six shared benchmarks: LLaVA-1.5-7B, LLaVA-NeXT-7B, and Qwen3-VL-4B use weights of 0.683, 0.644, and 0.639, respectively, and each achieves the highest mean retention at all three tested budgets. LLaVA-NeXT-7B uses a per-view budget, not the same total budget as single-view models. Appendix Table B4 also reports an exception: on Gemma-3-4B at 128 tokens, ReCaP retains 97.9% versus 98.2% for CDPruner.

### Ablation Study

Table 3 fixes Qwen3-VL-8B and the 64-visual-token budget and varies fusion or selection. Mean is the average of six scores with MME rescaled from its 2,000-point maximum. It is not the relative retention reported in Table 1.

| Config | MME | MMBench | TextVQA | GQA | Mean |
|---|---:|---:|---:|---:|---:|
| Geometric fusion + Top-K | 1689.8 | 82.0 | 59.7 | 60.4 | 77.2 |
| Arithmetic fusion + conditional DPP | 1708.5 | 82.6 | 68.1 | 60.4 | 78.9 |
| Geometric fusion + conditional DPP | 1720.6 | 82.4 | 68.8 | 61.0 | 79.3 |

At fixed quality scores, conditional DPP beats Top-K by 2.1 points on the mean and by 9.1 on TextVQA. Changing the form of fusion gives a smaller mean gain of 0.4 points, with geometric fusion slightly worse on MMBench. Retaining complementary patches and scoring each patch well are different problems.

### Key Findings

- With the same DPP, relevance-only selection detects more positives on POPE but also mislabels more negatives. At 32 tokens, Table 4 shows that ReCaP lowers the true-positive rate from CDPruner’s 85.8% to 83.7% and the false-positive rate from 6.9% to 5.8%. Its disagreement with the unpruned model falls from 3.8% to 2.9%. Agreement is not correctness.
- In the 64-token sweep of Fig. 4, every main-text backbone favors an interior mixture, and the calibrated weights are at the measured optimum or within one grid step. In Appendix Table F2, two independent calibration pools yield 95.7% and 95.7% retention on Qwen3-VL-8B at that budget, versus 95.9% for the original pool. These six-benchmark retention scores are not directly comparable to the ten-benchmark ones.
- The abstract’s headline efficiency and performance numbers come from different settings. On one A40, Table 5 uses the first 1,500 TextVQA questions and fixes the budget at 32 tokens with $\alpha=0.5$. LLM prefill FLOPs fall from 15.6 T to 5.4 T (about a factor of 2.9) and prefill latency from 253.4 ms to 56.1 ms, while end-to-end latency moves from 389.5 ms to 307.5 ms. The paired text tower raises peak memory from 16.6 GB unpruned to 20.7 GB with ReCaP, or 18.6 GB with the text tower in bfloat16.

## Highlights & Insights

- The answer gradients unavailable at deployment remain offline; only a weight moves online. A similar approach could support document-image retrieval by measuring whether a frozen model’s cheap passage scorer identifies influential regions before increasing its role in candidate filtering.
- Query relevance acts differently depending on whether the target is present. Splitting evaluation by whether the queried proposition holds can uncover systematic loss of counterevidence that a mean question-answering score would conceal.
- Calibration addresses ranking reliability; selection addresses coverage. Even a better offline token ranking need not replace a subset rule that accounts for redundancy (Appendix H).

## Limitations & Future Work

- Calibration is anchored to the unpruned model’s answer, not external facts. When the backbone gets an image wrong, its gradients can highlight evidence contributing to the error. A small independent set with region annotations could test whether answer retention tracks evidence retention.
- The case against per-input decisions relies mostly on POPE disagreements and the cheap signals tested. A single weight may not hold under distribution shift, across languages, or on new visual tasks. The default pool draws from the shared benchmarks, and the downstream test with two external pools covers only one backbone and one budget.
- Document understanding remains a clear weakness: the 128-token DocVQA score is 52.6 versus 95.1 unpruned. For documents, an additional text-line coverage constraint could be tested alongside memory, selection latency, and accuracy rather than prefill FLOPs alone.

## Related Work & Insights

- **vs CDPruner**: ReCaP inherits the query-conditioned DPP and its diversity objective but calibrates the relevance weight and offsets it with saliency. CDPruner can still score higher on POPE F1; aggregate retention and object-existence detection are different objectives.
- **vs VisPruner**: Both avoid retaining too many redundant image regions, but VisPruner does not use the query. At the larger Qwen3-VL-8B budgets it remains close to ReCaP without the paired text tower.
- **vs CrisPrune / CoIn**: Both also combine query and visual signals. ReCaP instead estimates the mixing weight from offline answer influence rather than setting it manually. The comparisons use the ReCaP authors’ reimplementations of both baselines.

## Rating

- Novelty: 4/5. The main advance is using measured query-relevance reliability directly as the fusion weight.
- Experimental Thoroughness: 4/5. Coverage spans several backbones and budgets, but downstream validation using external calibration pools is limited.
- Writing Quality: 4/5. The diagnosis motivates the method clearly; readers need to separate the efficiency and retention claims in the abstract.
- Value: 4/5. The work offers a training-free option for fixed-budget VLM pruning and makes its costs visible.
