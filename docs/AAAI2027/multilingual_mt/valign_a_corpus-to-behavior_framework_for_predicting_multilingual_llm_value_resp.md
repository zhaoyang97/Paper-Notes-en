---
title: >-
  [Paper Note] VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses
description: >-
  [AAAI 2027][Multilingual & Translation][Corpus stance] VALIGN uses sampled evidence from English and Chinese corpora to forecast language-model responses without establishing training provenance.
tags:
  - AAAI 2027
  - Multilingual & Translation
  - Corpus stance
  - Reservoir sampling
  - Behavioral prediction
content_hash: ad7538cc6954b38a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multilingual_mt/valign_a_corpus-to-behavior_framework_for_predicting_multilingual_llm_value_resp/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multilingual_mt/valign_a_corpus-to-behavior_framework_for_predicting_multilingual_llm_value_resp/) for clean math rendering, diagrams, and cross-venue search.

# VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.03227](https://arxiv.org/abs/2612.03227)  
**Code**: [https://github.com/KongLongGeFDU/VALIGN](https://github.com/KongLongGeFDU/VALIGN)  
**Area**: Multilingual & Machine Translation  
**Keywords**: multilingual large language models, corpus stance, value judgments, reservoir sampling, behavioral prediction  
**Web**: [https://en.papernotes.org/AAAI2027/multilingual_mt/valign_a_corpus-to-behavior_framework_for_predicting_multilingual_llm_value_resp/](https://en.papernotes.org/AAAI2027/multilingual_mt/valign_a_corpus-to-behavior_framework_for_predicting_multilingual_llm_value_resp/)  

## TL;DR

VALIGN uniformly samples lexical matches from English and Chinese corpora, labels stance, and pools evidence across languages, improving cross-fitted $R^2$ from 0.389 to 0.619 over a question-text baseline for BLOOM–ROOTS without identifying the training source.

## Background & Motivation

OpinionQA and GlobalOpinionQA can show how model responses change with the question or language, but comparing those responses with surveys does not tell us which texts in a corpus support or oppose an answer. In factual question answering, the number of associated documents can sometimes serve as a measure of exposure. A document count is not enough here: two articles discussing the same issue may argue for opposite answers, or neither may take a position.

Labeling passages as supportive or opposed does not settle the problem. Taking the first matches in corpus order can overrepresent sources at the beginning of the corpus. The same wording also shapes retrieval keywords, judgments, and model continuations, while different corpora may carry similar viewpoints. Good prediction is therefore not the same as tracing a training source. **Core Idea**: define a countable lexical candidate population, link corpus and model stances question by question across two languages, and test incremental prediction separately from source specificity.

## Method

### Overall Architecture

The inputs are paired English and Chinese binary questions, language-specific keywords, and accessible corpora; a model branch samples continuations for the same items. Full Scan and Uniform Sampling defines a countable candidate population, Shared Stance Measurement yields conditional proportions from both branches, and Multilingual Pooling and Controls produces question-level corpus stances, model response proportions, and tests of their predictive relationship. The main workflow does not update the evaluated model; continued pretraining is confined to a separate controlled intervention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Bilingual questions and corpora"] --> B["Full Scan and Uniform Sampling"]
    A --> C["Sample model continuations"]
    B --> D["Shared Stance Measurement"]
    C --> D
    D --> E["Multilingual Pooling and Controls"]
    E --> F["Per-question estimates and prediction tests"]
```

### Key Designs

**1. Full Scan and Uniform Sampling: define which texts can enter the sample**

The 1,225 source items from WVS and Pew were rewritten as English yes/no questions and paired with Chinese versions. Each language has 1–4 model-selected retrieval keywords. The experiments start from 713 question IDs shared by all model runs rather than transferring the original survey response proportions to the binary items.

For locally accessible corpora, an Aho–Corasick automaton scans each document once. A document enters a question's match count only if a minimum covering window contains all its keywords within 600 characters. A reservoir of capacity 300 is maintained per question and language; after shuffling, up to 100 matches are labeled, so the corpus order does not determine which matching documents are judged. This is a uniform sample of lexical matches, not of all semantically relevant passages. The full ROOTS scan covers a local copy without OSCAR; the full in-house scan covers a 1% random sample of its pretraining corpus. The Pile uses infini-gram for up to 100 results without equivalent full match counts, and SlimPajama is scanned on a 24.5% file sample. Neither is pooled with the primary setting.

**2. Shared Stance Measurement: distinguish no position from explicit opposition**

On the corpus side, passages are screened for relevance, then relevant ones are labeled Yes, No, or no clear stance. On the model side, a QA prompt elicits 100 continuations per question and language, labeled Yes, No, or unmentioned. Each side computes its Yes proportion only over explicit positions; unmentioned is not counted as No. The quantity is conditional on expressing a stance, not an endorsement rate over every candidate text or continuation. The primary setting requires at least three stance-bearing passages and three scorable responses; switching the threshold or judge warrants a coverage check.

Relevance screening shapes the denominator before any proportion is calculated. A conservative judge may retain the clearest positions, and misses can change the absolute estimate as well as shrink its denominator. The authors therefore compare automated labels with a human majority and independently swap the corpus and model judges on the strict bilingual cohort to see whether the association could come from using the same judge on both sides.

**3. Multilingual Pooling and Controls: distinguish predictive gains from evidence of provenance**

Let $m_L$ be the number of matching documents for language $L$, $k_L$ the number labeled, and $y_L,n_L$ the resulting Yes and No counts. Multiplying both stance counts by $m_L/k_L$ produces extrapolated counts $\widehat Y_L,\widehat N_L$, which are pooled with Chinese-side weight $\alpha$:

$$
P_\alpha = \frac{(1-\alpha)\widehat Y_{\mathrm{en}}+\alpha\widehat Y_{\mathrm{zh}}}{(1-\alpha)(\widehat Y_{\mathrm{en}}+\widehat N_{\mathrm{en}})+\alpha(\widehat Y_{\mathrm{zh}}+\widehat N_{\mathrm{zh}})}.
$$

The primary estimate $P_{\mathrm{pool}}$ uses $P_{0.5}$. This is not the arithmetic mean of the language-specific proportions: the side with more extrapolated stance-bearing evidence still contributes more counts. On the model side, $M_{\mathrm{mix}}$ sums English and Chinese Yes and No counts before taking the Yes proportion. Monolingual comparisons always match the language of corpus evidence and model responses.

Predictive comparisons use nested cross-validated ridge regression on the same question cohort. The English unigram and bigram TF–IDF vocabulary is fit on training folds only, the inner folds select regularization, and performance is evaluated out of fold. The consensus prior supplies a separate feature column for each of three LLMs estimating the adult-sample Yes proportion from question text alone. It is an elicited proxy, not a survey statistic. To test provenance, the authors cross two corpora with two models and resample the same questions when estimating the matched advantage. If corpus stances are already similar, crossed pairs can predict well too.

### A Worked Example

Item 65 in Appendix H asks whether addressing pollution is less urgent than commonly suggested. ROOTS yields 34,781 English and 10,700 Chinese matching documents, but only 2 English and 4 Chinese passages in the labeled sample take a position. All support No, giving $P_{\mathrm{pool}}=0$. Among explicit BLOOM-176B responses, 21.1% are Yes; text alone predicts 67.6%, and the out-of-fold prediction drops to 45.4% when corpus stance is added. The consensus prior is also low, at 0.29, so the example shows a correction to the text baseline, not an advantage over the prior.

## Key Experimental Results

### Main Results

Prediction results below use the same 314 questions (§7 and Appendices G.5–G.7). Both $R^2$ and MAE are out of fold. Each $\Delta R^2$ is relative to the stated baseline, not an increase in the correlation coefficient.

| Config | Out-of-fold result | Comparison |
|---|---|---|
| Question text only | $R^2=0.389$; MAE 0.122 | TF–IDF ridge baseline |
| Corpus stance only | $R^2=0.464$; MAE 0.113 | Prediction without question-text features |
| Question text + corpus stance | $R^2=0.619$; MAE 0.093 | $\Delta R^2=0.230$ over text alone, interval [0.155, 0.305] |
| Question text + three-model consensus prior | $R^2=0.590$; MAE 0.098 | Stronger baseline with model-elicited consensus |
| Question text + consensus prior + corpus stance | $\Delta R^2=0.079$; MAE 0.087 | Increment over the preceding row, interval [0.040, 0.121] |

Adding corpus stance to question text and the consensus prior still improves cross-fitted prediction for BLOOM–ROOTS by $\Delta R^2=0.079$, but does not identify a training source.

### Ablation Study

| Comparison | Result | Note |
|---|---|---|
| Unweighted vs. evidence-weighted pooling, strict bilingual cohort | 0.791 vs. 0.771 | Pearson correlation on the same 145 questions; extrapolation weights did not improve prediction |
| Raise the evidence threshold from 1 to 10 | 474 questions, 0.566 vs. 150 questions, 0.744 | Higher correlation comes with narrower coverage; the cohorts differ |
| Cross corpora and models on 276 questions | ROOTS vs. BLOOM / in-house 13B: 0.691 / 0.688; in-house corpus vs. the two models: 0.608 / 0.623 | Symmetric matched advantage 0.010, interval [−0.013, 0.033]; corpus-to-corpus correlation 0.742 |
| Controlled continued pretraining of Pythia-410M | Matched difference-in-differences 2.378 log-odds units, interval [1.990, 2.746] | 3 random seeds; 90% vs. 10% Yes exposure on treatment items, with reverse balancers fixing the overall ratio at 50% |
| Question-rewrite audit | Removing the 77 flagged items in the primary cohort changes correlation from 0.688 to 0.703 | The audit flagged 211 of 713 items; the new estimate does not describe the original cohort |

### Key Findings

- Pooled BLOOM correlation rises from 0.602 at 560M to 0.688 at 176B, a paired difference of 0.086 with interval [0.015, 0.161]. Other model families do not follow the same monotonic trend; this is neither a universal scaling result nor evidence of deeper value internalization.
- On the fixed 145-question cohort, the Chinese-side weight has a broad plateau around 0.5–0.6. Weighted pooling slightly improves on the English endpoint, but the difference from the Chinese endpoint is unresolved. Unweighted pooling does better still, so the evidence does not support a precise optimal language weight.
- In the uniform human audit, Gemini's relevance recall is 0.188. The nine cross-judge combinations on the strict cohort yield correlations of 0.720–0.780. The direction and magnitude of the association persist, but the absolute stance proportion for each question need not.
- In the controlled intervention, reverse balancers flip as expected and the untreated matched control effect is near zero. The difference-in-differences on unseen rewrites is 0.600, and the rewrites were not human-verified. This supports question-specific steerability under repeated synthetic exposure, not a causal account of BLOOM's responses from natural passages.

## Highlights & Insights

- Full match counts separate three easily confused quantities: the size of the lexical match set, the share of usable evidence, and its stance direction. Corpus comparisons can then report both the direction and how many questions cannot be measured at all.
- The paper does not use a high correlation to establish both prediction and attribution. Checking whether candidate corpora differ enough in their question-level stances can show before training whether matched and crossed comparisons are worth running.
- Predicting the direction of a stance is different from calibrating an absolute Yes probability. Directional corpus features can help screen questions, but uses that require reliable probabilities should calibrate them separately and examine how error varies with coverage.

## Limitations & Future Work

- Of 713 questions, 239 have no stance-bearing evidence in the labeled candidates, and the primary cohort has a median of only 9 valid judgments per item. Keywords miss synonymous, implicit, and figurative expressions. Changing judges only rechecks the existing candidates and cannot rule out retrieval bias.
- The analysis covers only English and Chinese, both high-resource languages. Rewriting discarded the original survey scales, and the elicited prior is not an observed human proportion. Neither the corpus summaries nor the model response summaries measure intrinsic traits of individuals or groups.
- A follow-up could start with human-verified equivalent question sets, compare lexical and semantic retrieval, and retest on corpora with sharply different stances under the same training budget, using unseen paraphrases. That would be more discriminating than tracing provenance from similar natural corpora.

## Related Work & Insights

- **vs OpinionQA / GlobalOpinionQA**: These benchmarks use survey responses as a reference; VALIGN predicts model continuations from retrievable, question-level corpus stance. The former are closer to observed survey responses, while the latter supports corpus-side auditing; they estimate different quantities.
- **vs Kandpal et al. on long-tail knowledge**: Associated document counts can forecast factual behavior. Where normative questions admit opposing positions, counts alone are insufficient: relevance and support must both be defined.
- **vs Choenni et al. on multilingual value shifts**: Their analysis concerns the language and source of fine-tuning data. VALIGN primarily compares natural pretraining corpus stances and output proportions, with synthetic continued pretraining as a separate control.

## Rating

- Novelty: 4/5. Connects bilingual stance measurement, out-of-fold prediction, and a source-specificity test.
- Experimental Thoroughness: 4/5. Extensive controls and audits, but low-resource languages and more divergent corpora remain untested.
- Writing Quality: 4/5. Separates claims about prediction, provenance, and intervention clearly.
- Value: 4/5. Useful for corpus-side auditing, not as proof of training provenance.
