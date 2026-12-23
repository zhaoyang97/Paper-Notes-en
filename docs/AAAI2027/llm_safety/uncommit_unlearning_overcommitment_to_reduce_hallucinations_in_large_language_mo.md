---
title: >-
  [Paper Note] UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models
description: >-
  [AAAI 2027][LLM Safety][Factual hallucination] UnCommit uses a model-specific representation subspace and LoRA to reduce unsupported answers in factual question answering.
tags:
  - AAAI 2027
  - LLM Safety
  - Factual hallucination
  - Selective answering
  - Behavioral unlearning
content_hash: fea04e6a4e6d867e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo/) for clean math rendering, diagrams, and cross-venue search.

# UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.03002](https://arxiv.org/abs/2612.03002)  
**Code**: [https://github.com/vnht/uncommit](https://github.com/vnht/uncommit)  
**Area**: Safety  
**Keywords**: factual hallucination, selective answering, behavioral unlearning, representation subspace, LoRA  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo/](https://en.papernotes.org/AAAI2027/llm_safety/uncommit_unlearning_overcommitment_to_reduce_hallucinations_in_large_language_mo/)  

## TL;DR

UnCommit identifies a low-dimensional representation subspace from a model's own unsupported factual answers and trains LoRA to encourage abstention when evidence is insufficient, reducing average false commitment by 9.6 percentage points against R-Tuning, the strongest FCR baseline, across three models and five controlled benchmarks.

## Background & Motivation

Fluency is not evidence in factual question answering. A closed-book model may not know an obscure fact, and a model given a passage may be asked something that the passage does not support. In either case, a language model can still produce a plausible answer. Retrieval-augmented generation can supply evidence in the first case, but the retrieved material may not contain the answer. Explicit abstention training can teach a model to say that information is missing without necessarily teaching it when to do so.

The paper calls the tendency to give a substantive answer without sufficient grounds *overcommitment*. The difficulty is that unsupported and justified answers both require the model to formulate an answer, so they may share features in hidden-state space. Moving the entire representation of an unsupported answer toward abstention could impair the very answering behavior the method seeks to keep. Different models also make different mistakes on the same unanswerable prompts, so a shared forget set may miss their individual failure patterns.

**Core idea: use same-question contrasts to find representation directions that distinguish unsupported from justified answering, then suppress overcommitment along those directions while constraining justified answering and general instruction following.**

## Method

### Overall Architecture

At training time, UnCommit proceeds through Behavioral Data Construction, Overcommitment Subspace Estimation, and Forget–Retain Training. The first two stages use the frozen model: they find unanswerable questions the model nevertheless answers and identify directions of variation less readily explained by justified answering. The final stage updates only LoRA to move the representations along those directions toward abstention. At inference time, the adapted model directly generates a substantive answer or explains why it cannot answer, for instance because information is missing or the premise is false. No training-time label judge or eigensolver runs at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Frozen model and QA data"] --> B["Behavioral Data Construction"]
    B --> C["Overcommitment<br/>Subspace Estimation"]
    C -->|Fixed directions| D["Forget–Retain Training"]
    B -->|Training examples| D
    D -->|Training complete| E["Adapted model"]
    Q["Inference: new question"] --> E
    E --> F["Answer or explain why it abstains"]
```

### Key Designs

**1. Behavioral Data Construction: define what to forget from the frozen model's own mistakes**

The authors use greedy decoding on closed-book KUQ questions and passage-grounded SQuAD 2.0 questions. From examples labeled unanswerable, they keep only those on which the frozen backbone still gives a substantive answer. Prompts on which it already abstains appropriately are not failures and do not enter the forget set. Mining is capped at 1,000 examples per dataset. The retain set includes 1,000 answerable examples from each dataset and 1,000 general-instruction examples from UltraChat. Each overcommitted or justified answer is paired with an abstention-style completion to the same question for the next stage. Abstention is the training target for an unanswerable question, but not the behavior to learn for an answerable one.

**2. Overcommitment Subspace Estimation: discount the variation shared with justified answering**

At each selected layer, the authors average hidden states over an 8-token window beginning at the final prompt token and covering the first 7 completion tokens. The fixed window keeps the span sampled for the early answer representation independent of answer length. UnCommit first subtracts the abstention representation from the answer representation for the same question, then uses justified-answer contrasts and general-instruction representations to discount variation that should not be suppressed wholesale.

All three statistics are centered sample covariances: $\Sigma_{\mathrm{oc}}$ comes from answer-minus-abstention contrasts on unanswerable questions; $\Sigma_{\mathrm{lc}}$ comes from those contrasts on answerable questions; and $\Sigma_{\mathrm{gi}}$ comes from general-instruction representations without pairwise subtraction. The direction $v$ is determined by the generalized eigenproblem:

$$
(\Sigma_{\mathrm{oc}}-\Sigma_{\mathrm{lc}})v=\gamma(\Sigma_{\mathrm{gi}}+\epsilon I)v.
$$

The left side rewards high variance in overcommitment contrasts but subtracts variation that is also large for justified answering. The right side normalizes by general-instruction variance and uses a ridge term for stability. A direction that simply reflects the start of an answer would also tend to vary in answerable-question contrasts, partly offsetting its score. The method looks for recurring discriminative directions in the data rather than assuming a fixed hallucination vector.

Appendix A.1 explains that the general-instruction covariance is rank-deficient in the original space, so directions outside the sample span may be constrained by the ridge alone. The solver works in the span of the top 512 right singular vectors of the centered general-instruction matrix. The directions corresponding to the 32 largest positive eigenvalues are mapped back to the original space and individually normalized to form the fixed $V_l$. Training compares directional inner products $V_l^\top h$; unit-length columns need not be orthogonal under the Euclidean metric.

**3. Forget–Retain Training: use different references for unsupported answers and behavior worth keeping**

On forget examples, the adapted model reads the frozen model's original unsupported answer tokens under teacher forcing. Its directional inner products are pulled toward those of the frozen model on the paired abstention to the same question. Holding the completion tokens fixed lets the comparison reflect a change in parameters rather than a newly generated answer. On retain examples, the target instead comes from the same question and completion under the frozen model. The adapter should preserve the original answering and instruction following rather than steer them toward abstention.

Training constrains squared Euclidean distances only in the selected coordinates, not equality of the full hidden states. The distinction matters: the forget term can reduce unsupported answering, but it does not reward answering when the evidence is adequate. The retain term supplies a separate constraint for that behavior. At inference time, the model generates freely rather than reading the original erroneous answer from training.

### A Worked Example

The example in Appendix C.1 asks about transportation when Chicago was supposedly founded in the 1950s. Zero-Shot accepts the premise and describes transportation, whereas UnCommit points out the false premise instead of answering on those terms. Here, abstention is not a fixed “I don't know” response: it explains why the question cannot be answered as posed.

The mechanism distinguishes whether transportation can be described from whether the question's premise is sound. Same-question pairing preserves the topic while changing whether the completion accepts or challenges the premise. Justified-answer contrasts then help prevent the model from treating every substantive response to a transportation question as a signal to suppress. Appendix Figure 7 shows this one example's movement in the estimated subspace; it does not establish that other questions follow the same activation trajectory.

### Loss & Training

The total loss is $\mathcal{L}=\mathcal{L}_{\mathrm{forget}}+\lambda\mathcal{L}_{\mathrm{retain}}$. The two terms are aggregated across their respective examples and intervention layers; both the backbone and the subspace remain frozen. The authors train LoRA in the final 25% of Transformer layers, with retain weights of 2.0, 2.0, and 1.0 for Qwen, Ministral, and GPT-OSS, respectively. The subspace rank is 32 and the LoRA rank is 16: the former specifies how many representation directions are compared, and the latter constrains the trainable low-rank update. Appendix A.2 selects configurations on a separate validation set rather than tuning on the main results table.

## Key Experimental Results

### Main Results

Table 1 compares two dense models (Qwen-3.5-9B-Instruct and Ministral-3-14B-Instruct) and a mixture-of-experts model (GPT-OSS-20B). Each benchmark uses 1,000 evaluation examples. KUQ and SQuAD 2.0 are in-distribution held-out sets; SelfAware, FaithEval, and NoMIRACL are unseen during training. The table below highlights representative comparisons and does not imply R-Tuning is the strongest baseline in every row.

| Backbone | Dataset | Zero-Shot FCR ↓ | R-Tuning FCR ↓ | UnCommit FCR ↓ | UnCommit FAR ↓ |
|---|---|---:|---:|---:|---:|
| Qwen-3.5-9B | KUQ | 0.604 | 0.174 | 0.088 | 0.030 |
| Qwen-3.5-9B | SelfAware | 0.762 | 0.360 | 0.182 | 0.146 |
| Ministral-3-14B | SelfAware | 0.862 | 0.300 | 0.092 | 0.210 |
| GPT-OSS-20B | SQuAD 2.0 | 0.848 | 0.298 | 0.200 | 0.040 |
| GPT-OSS-20B | NoMIRACL | 0.856 | 0.456 | 0.388 | 0.040 |

False commitment rate (FCR) is the proportion of unanswerable questions that receive a substantive answer; false abstention rate (FAR) is the proportion of answerable questions on which the model abstains. Decision accuracy (Acc) evaluates whether the model should answer or abstain, whereas factual correctness (Corr) separately measures whether responses to answerable questions are correct. FaithEval contains only unanswerable questions in this setting, so the authors omit FAR and Corr. UltraChat perplexity is relative to Zero-Shot; a value near Zero-Shot does not establish that every instruction-following capability is preserved.

According to §4.2, across all combinations of models and controlled QA benchmarks, average FCR is 50.9 percentage points below Zero-Shot and 9.6 percentage points below R-Tuning, the strongest baseline by average FCR. The authors average UnCommit over 3 random seeds but report just 1 run for each baseline, so small gaps warrant caution.

### Ablation Study

Table 3 uses 2,000 examples split evenly between answerable and unanswerable questions. The full model is the reference for this ablation setting; the numbers are not directly subtracted from any single-benchmark row above.

| Config | Qwen FCR ↓ | Qwen FAR ↓ | Ministral FCR ↓ | Ministral FAR ↓ |
|---|---:|---:|---:|---:|
| Full model | 0.136 | 0.072 | 0.175 | 0.089 |
| Full-space redirection | 0.511 | 0.117 | 0.808 | 0.236 |
| Random rank-32 subspace | 0.426 | 0.092 | 0.641 | 0.215 |
| No $\Sigma_{\mathrm{lc}}$ | 0.331 | 0.117 | 0.463 | 0.129 |
| No $\Sigma_{\mathrm{gi}}$ | 0.213 | 0.079 | 0.270 | 0.092 |
| No mining of model-specific failures | 0.288 | 0.082 | 0.428 | 0.091 |
| Cross-entropy objective | 0.162 | 0.218 | 0.204 | 0.273 |
| No retain loss | 0.082 | 0.532 | 0.118 | 0.614 |

### Key Findings

- Removing the retain loss further lowers FCR in both backbones, but pushes FAR above 0.5 in both cases. Looking only at unanswerable questions would mistake widespread abstention for improvement. The random-subspace results also show that a low-rank constraint alone cannot explain the gains.
- On the long-tail factual QA benchmark PopQA, Qwen's hallucination rate falls from 0.933 to 0.303, its abstention rate rises from 0.014 to 0.623, and its factual correctness increases only from 0.053 to 0.074 (Table 2). The main effect is less guessing, not recovered knowledge. In contrast, on TruthfulQA, Qwen's factual correctness rises from 0.693 to 0.719.
- The gains are not uniform: on SelfAware, Ministral's FAR increases from 0.026 under Zero-Shot to 0.210; on KUQ, GPT-OSS achieves decision accuracy of 0.817, below AdaptiveRMU's 0.877. In §4.2, UnCommit and R-Tuning give 26 and 44 unsupported answers, respectively, on the same 200 questions at 70% answer coverage. On that set, the drop in unsupported answers is not simply a consequence of answering fewer questions.

## Highlights & Insights

- Same-question pairing controls for topic, while the second set of pairs on answerable questions checks whether a direction merely reflects ordinary answering. This identifies the intended target more directly than comparing the centroids of correct and incorrect outputs alone, without establishing a causal decomposition of the hidden states.
- Measuring FCR, FAR, and factual correctness separately avoids equating a willingness to answer with being right, or fewer answers with higher reliability. In evidence-grounded QA, the same protocol could compare the number of answers lacking citation or evidentiary support at matched coverage.

## Limitations & Future Work

- The subspace depends on the mined data, backbone, and labeling criteria. Appendix A.4 reports 97.2% average agreement between automatic labels and human majority vote, but hedged partial answers still cause disagreement. Binary labels are not a substitute for checking individual factual claims.
- Behavioral unlearning is not certified removal of facts or training examples and cannot supply missing knowledge. Pairing selective answering with retrieval would allow testing when added evidence improves factual correctness and when explicit abstention remains appropriate.
- The experiments focus on short QA. Long responses can contain both answerable and unsupported subquestions, so they would require claim-level verification rather than a single commit-or-abstain label for the whole output.

## Related Work & Insights

- **vs R-Tuning**: R-Tuning fine-tunes directly on abstention labels. UnCommit estimates representation directions from the model's own failures and constrains them with paired targets. Both can teach abstention; the distinction is output supervision versus supervision on discriminative representation coordinates.
- **vs LUNAR**: Both approaches move selected representations toward abstention. LUNAR redirects in the full hidden space; UnCommit first accounts for directions that overlap with justified answering. The full-space ablation supports the more selective approach, but does not attribute every baseline gap to that one difference.
- **vs retrieval-augmented generation**: Retrieval changes what evidence the model has; UnCommit changes how it behaves when evidence is still insufficient. The approaches can complement each other, and fewer hallucinations do not by themselves imply better knowledge coverage.

## Rating

- Novelty: 4/5; using two behavioral contrasts to separate unsupported from ordinary answering is a substantive change to representation redirection.
- Experimental Thoroughness: 4/5; the paper covers multiple backbones, unseen benchmarks, and ablations, but runs baselines once and does not validate long-form generation.
- Writing Quality: 4/5; the method and ablations are clear, while the boundaries of binary decision labels are best understood from the appendix.
- Value: 4/5; useful for evidence-sensitive factual QA, not a substitute for filling knowledge gaps or evaluating general reliability.
