---
title: >-
  [Paper Note] Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories
description: >-
  [AAAI 2027][AIGC Detection][Contrastive Likelihood] ContraDetect compares token likelihoods under two prompts in one scorer and weights them by position, reaching 0.9897 macro-AUROC on MIRAGE after out-of-domain adaptation.
tags:
  - AAAI 2027
  - AIGC Detection
  - Contrastive Likelihood
  - Positional Weighting
  - Paired Fine-Tuning
content_hash: 80483702660603d3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/aigc_detection/position-aware_machine-generated_text_detection_via_contrastive_likelihood_traje/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/aigc_detection/position-aware_machine-generated_text_detection_via_contrastive_likelihood_traje/) for clean math rendering, diagrams, and cross-venue search.

# Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.10386](https://arxiv.org/abs/2612.10386)  
**Code**: [https://github.com/UESTC1010/ContraDetect](https://github.com/UESTC1010/ContraDetect)  
**Area**: AIGC Detection  
**Keywords**: machine-generated text detection, contrastive likelihood, positional weighting, paired fine-tuning  
**Web**: [https://en.papernotes.org/AAAI2027/aigc_detection/position-aware_machine-generated_text_detection_via_contrastive_likelihood_traje/](https://en.papernotes.org/AAAI2027/aigc_detection/position-aware_machine-generated_text_detection_via_contrastive_likelihood_traje/)  

## TL;DR
ContraDetect compares token likelihoods under two writing priors using the same language model and weights the retained machine-oriented evidence by position, reaching 0.7679 macro-AUROC on full MIRAGE with a frozen scorer and 0.9897 after out-of-domain fine-tuning.

## Background & Motivation
A language model can say how predictable a passage is without distinguishing who wrote it from how familiar its subject and style are. Fast-DetectGPT uses conditional probability curvature instead of raw likelihood, while Binoculars contrasts predictions from two related models. Other approaches study the structure of probability sequences across the document. This paper draws on both directions: the prediction context can change without replacing the scorer, and token-level evidence need not be immediately reduced to a position-invariant average.

The motivating observation concerns group means. On academic text from MIRAGE DIG-Generate, both human and machine responses decline with position, but a mean gap in the machine direction persists later in the sequence. Greater relative prominence does not imply a larger absolute gap or a pattern shared by every document. Supplementary Section A.7 reports absolute and relative gaps separately. For the relative gap, it divides the machine-minus-human mean gap by the average of the two class responses plus a numerical stability constant, then summarizes the early, middle, and late regions. In five partitions the late relative gap is at least as large as the middle gap; DIG-Polish is the exception.

**Core idea: score the same text under two writing priors with a shared scorer, retain machine-oriented evidence token by token, and combine it with smooth positional weights.**

## Method

### Overall Architecture
The input is a document to be screened. Dual-prompt contrast yields aligned token-wise likelihood differences, one-sided rectification turns them into a nonnegative trajectory, and linear positional aggregation produces a single document score. The frozen variant (ZS) uses the pretrained scorer as is. The fine-tuned variant (Adapted) updates the scorer with a paired margin and human anchor during training only; it retains the inference path and adds no classifier head. Documents can be ranked by score or classified if a separate threshold is available.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input document"] --> B["Dual-prompt contrast"]
    B --> C["One-sided rectification"]
    C --> D["Linear positional aggregation"]
    D --> E["Document score"]
    E -.->|Training only: paired scores| F["Paired margin and<br/>human anchor"]
    F -.->|Update scorer| B
```

### Key Designs

**1. Dual-prompt contrast: predict identical tokens under two writing priors**

Rather than asking the model for an authorship label, dual-prompt contrast uses the same autoregressive scorer to score each target token under fixed machine-oriented and human-oriented prompts. Both conditions see the same observed text prefix, not a continuation sampled from the model. Supplementary Section C.2 specifies that only aligned target tokens are scored: prompt, chat-control, and padding positions are excluded. The target cap is 1,024 tokens and truncation retains the beginning of the document. The later region is therefore the end of the scored sequence, not necessarily the end of the original document.

The difference between the two log probabilities is denoted by $\ell_t$. A token-difficulty component cancels only if it enters both terms as the same additive offset; asymmetric effects of register or genre may remain. By autoregressive factorization, summing the signed differences gives the exact sequence log-likelihood ratio under the two prompts (main paper, Eq. 2). The prompts are not class distributions fitted to real human and machine documents, so the ratio cannot be read as posterior odds of authorship.

**2. One-sided rectification: prevent negative contrasts from canceling machine-oriented evidence**

The detector retains the positive part $d_t=\max(0,\ell_t)$ and sets the other positions to zero. A zero means the position adds no positive evidence to this statistic, not that it proves human authorship. A negative contrast in one part of the document therefore cannot cancel a positive contrast elsewhere. The rectified score is no longer an exact sequence log-likelihood ratio and cannot be obtained by clipping the sum of signed differences after aggregation.

The authors recompute scores from archived log probabilities with the records, prompts, and checkpoints held fixed, changing rectification and positional weighting separately. Removing rectification while retaining linear weights reduces AUROC for both variants. This supports a distinction between the two directions of evidence in this detector, independent of how much weight later positions receive.

**3. Linear positional aggregation: emphasize later positions without discarding earlier ones**

Let $T$ be the number of scored tokens. ContraDetect takes a convex average using linearly increasing weights:

$$
C_{\mathrm{linear}}(x)=\sum_{t=1}^{T}\frac{2t}{T(T+1)}d_t.
$$

Because the weights sum to one, the score does not mechanically increase just by adding more terms; this does not make it independent of length. Unlike a hard tail boundary, the linear profile still allows earlier tokens to contribute and has no point at which a token suddenly becomes eligible for scoring.

The rule is not fitted to MIRAGE labels. Equation 3 and Supplementary Sections B.2–B.3 fix the document length and compare the squared projected class-mean gap with within-class variance. With positive definite within-class covariance and a nonzero mean gap, the unconstrained Fisher direction is $\Sigma^{-1}\Delta$. Only under a diagonal approximation does the position-wise weight reduce to the mean gap divided by the within-class variance at that position. Linear weighting is a simple surrogate when that ratio broadly increases toward the end, not an optimum derived directly from the relative late gap.

**4. Paired margin and human anchor: learn relative order and a low human response**

A human document and its machine-polished counterpart form a training pair. If the loss constrains only the score difference, both scores can rise together without changing the ranking loss. The human anchor directly penalizes the nonnegative human score and can supply a gradient even after the margin is met. Because it acts on each document's actual score rather than subtracting a constant after inference, it can also change the ranking across pairs.

### A Worked Example
The scoring trajectory alone is sufficient for an illustration. Suppose the signed differences at three positions are $0.6,-0.5,0.3$. Rectification yields $0.6,0,0.3$, and aggregation with relative weights $1,2,3$ gives $0.25$. The third position has a smaller difference but makes a larger weighted contribution; the second does not cancel evidence from the other positions. This is a teaching example, not a measured sample or deployment threshold.

### Loss & Training
Let $\hat C_{\mathrm{ai}}$ and $\hat C_{\mathrm{hu}}$ be the machine and human scores within a pair. The primary configuration in Eqs. 5–8 of the main paper weights the margin and anchor terms equally:

$$
L=\max\!\left(0,\delta-(\hat C_{\mathrm{ai}}-\hat C_{\mathrm{hu}})\right)+\hat C_{\mathrm{hu}}.
$$

The margin is $\delta=0.5$. Dividing the margin term by the positive margin upper-bounds the within-pair misordering indicator; it does not make optimization over model parameters convex. If the two documents share an additive content offset in their scores, the paired difference also cancels it. This is the conditional interpretation in Supplementary Section B.5, not a guarantee that pairing removes topic effects.

The primary model uses LoRA on Qwen2.5-3B-Instruct, with loss computed per pair and averaged within the batch. The 500 English ImBD pairs are from outside MIRAGE, and training runs for 12 epochs. The prompts, rectification, and linear weights stay fixed; neither MIRAGE nor DetectRL-X supplies fine-tuning labels. Supplementary Section C describes 12 epochs as the pre-specified endpoint for the main result and a shorter budget for some diagnostics.

## Key Experimental Results

### Main Results
Table 1 of the main paper covers all 93,837 MIRAGE pairs: Generate, Polish, and Rewrite under both Disjoint-Input Generation (DIG) and Shared-Input Generation (SIG). Each cell below gives AUROC / TPR@5%. The second metric is the highest true-positive rate attained on the empirical ROC curve at a false-positive rate of at most 5%, not a result at a shared deployment threshold. In each partition, the same trained comparator is the strongest on both metrics.

| MIRAGE partition | Binoculars (training-free comparator) | ContraDetect-ZS | Best other trained method | ContraDetect-Adapted |
|---|---:|---:|---|---:|
| DIG Generate | 0.7829 / 0.3970 | 0.8026 / 0.1915 | SV-Detect: 0.9777 / 0.8862 | 0.9993 / 0.9986 |
| DIG Polish | 0.6139 / 0.1040 | 0.7361 / 0.1607 | DetectAnyLLM: 0.9297 / 0.7756 | 0.9827 / 0.9453 |
| DIG Rewrite | 0.6039 / 0.1290 | 0.7602 / 0.1932 | DetectAnyLLM: 0.9234 / 0.7778 | 0.9864 / 0.9566 |
| SIG Generate | 0.7768 / 0.4210 | 0.8058 / 0.2197 | SV-Detect: 0.9779 / 0.8839 | 0.9994 / 0.9980 |
| SIG Polish | 0.6229 / 0.1070 | 0.7369 / 0.1515 | DetectAnyLLM: 0.9316 / 0.7779 | 0.9834 / 0.9501 |
| SIG Rewrite | 0.6083 / 0.1350 | 0.7658 / 0.1901 | DetectAnyLLM: 0.9158 / 0.7574 | 0.9870 / 0.9615 |

The frozen variant leads the listed training-free methods in AUROC across all six partitions, but not in TPR@5% on either Generate partition. The adapted variant leads the listed trained comparators on both metrics in all six partitions. Its six-partition macro-AUROC / TPR@5% is 0.9897 / 0.9684, versus 0.7679 / 0.1845 for the frozen variant (main paper, Table 2). Some baseline results retain their original published configurations, so this is not a uniformly matched-backbone comparison.

### Ablation Study
Table 2 of Supplementary Section A.8 uses a fixed stratified subset of 1,000 pairs per partition and varies the weighting profile or the definition of token evidence separately. The two comparisons share the same linearly weighted, rectified reference. These are partition macro-averages and should not be mixed with the full-benchmark results.

| Factor | Config | ZS AUROC / TPR@5% | Adapted AUROC / TPR@5% |
|---|---|---:|---:|
| Position | Uniform weighting | 0.691 / 0.137 | 0.987 / 0.960 |
| Position | Square-root weighting | 0.750 / 0.165 | 0.989 / 0.967 |
| Position | Tail only | 0.781 / 0.227 | 0.988 / 0.965 |
| Shared reference | Linear weighting, one-sided rectification | 0.770 / 0.181 | 0.989 / 0.969 |
| Evidence | Linear weighting, signed differences | 0.511 / 0.106 | 0.896 / 0.874 |

On this subset alone, tail-only aggregation outperforms linear aggregation with the frozen scorer. Linear weighting is not the best choice in every setting. A separate three-epoch loss ablation (main paper, Table 2 caption and surrounding text) gives 0.708 / 0.238 for anchor only, 0.952 / 0.807 for separation only, and 0.981 / 0.933 for the full objective. Comparing the anchor's incremental contribution requires the same training budget and evaluation subset.

### Key Findings
- With unchanged English prompts and no target-language supervision, macro-AUROC across seven non-English DetectRL-X languages rises from 0.7385 to 0.9827 (main paper, Fig. 6). Metrics are computed within languages before macro-averaging; they do not establish that one decision threshold works across languages.
- Adaptation improves AUROC for all 17 MIRAGE source generators (main paper, Fig. 5), but Enron and OpenWebText remain the lowest-performing source corpora after adaptation (main paper, Fig. 4). Cross-generator gains are not a substitute for validation by genre and domain.
- The length groups in Fig. 3 are not a randomized intervention. In the long-document group, performance on polishing and rewriting is lower than on direct generation. Sample composition changes with length, so the differences cannot be attributed to length alone.

## Highlights & Insights
- **Prediction context is a controlled variable.** Sharing the scorer isolates a comparison in which the model and target tokens are held fixed and only the prompt changes. Training two different preference models yields a different kind of contrast.
- **Absolute gaps, relative gaps, and variance should be distinguished.** The group trajectories motivate retaining later evidence but do not establish a consistently higher later signal-to-noise ratio. Re-aggregation ablations test the design instead of treating the trajectory plots as proof of optimality.
- **Training and inference use the same score.** Both the paired margin and human anchor act directly on the final scoring function. This makes changes from the frozen to the fine-tuned variant easier to examine without interpreting a separate classifier head.

## Limitations & Future Work
- Prompts define proxy writing priors, not identity labels. Scores are screening signals for review, not standalone proof of authorship or misconduct. Deployment requires independent false-positive evaluation and calibration.
- Very long documents are scored only on the retained segment, and natural length buckets also mix different corpora. Future evaluations could isolate length while controlling for corpus and genre, and test score stability on documents with mixed authorship.
- The main paper describes full evaluation without cleaning, whereas Supplementary Section C.1 says the loader trims surrounding whitespace and rejects empty records. The absence of content-level rewriting is not byte-for-byte preservation, and an exact duplicate audit cannot rule out semantic near-duplicates.
- Supplementary Sections A–C clarify the cited analyses and settings; the code and results were not independently reproduced here. Cross-language and cross-corpus results support claims about the corresponding test sets only.

## Related Work & Insights
- **vs Binoculars**: Binoculars contrasts an observer and a performer. ContraDetect switches task prompts within one parameterization and preserves positional structure; avoiding a second model copy does not eliminate the second scoring pass.
- **vs Fast-DetectGPT**: Fast-DetectGPT uses conditional probability curvature, while ContraDetect contrasts how two fixed task contexts explain observed tokens. DIG Generate in Table 1 shows that ranking across all thresholds and performance at low false-positive rates can favor different methods.
- **vs DetectAnyLLM**: Both approaches train using probability evidence, but ContraDetect uses the same fixed one-sided positionally aggregated score for frozen detection and fine-tuning, rather than taking a new evaluation benchmark as its primary contribution.

## Rating
- Novelty: 4/5. Dual-prompt contrast within one scorer and a one-sided positional trajectory make a distinct detector design.
- Experimental Thoroughness: 4/5. The main evaluation, multilingual tests, and controlled ablations are complementary but do not establish a common deployment threshold.
- Writing Quality: 4/5. The paper distinguishes analytical assumptions from its practical rule, though the main loss-ablation table must be read with its caption.
- Value: 4/5. Useful for research on authorship screening and detector comparisons, not for determining authorship on its own.
