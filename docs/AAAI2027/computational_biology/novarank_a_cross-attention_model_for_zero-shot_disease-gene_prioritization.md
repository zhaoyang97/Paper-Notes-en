---
title: >-
  [Paper Note] NovaRank: A Cross-Attention Model for Zero-Shot Disease-Gene Prioritization
description: >-
  [AAAI 2027][Computational Biology][Gene Prioritization] NovaRank learns a disease-conditioned ranking whose top 1% shows 16.7-fold enrichment for reference associations on held-out diseases.
tags:
  - AAAI 2027
  - Computational Biology
  - Gene Prioritization
  - Zero-Shot Evaluation
  - Cross-Attention
content_hash: d789dab0308886d0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/computational_biology/novarank_a_cross-attention_model_for_zero-shot_disease-gene_prioritization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/computational_biology/novarank_a_cross-attention_model_for_zero-shot_disease-gene_prioritization/) for clean math rendering, diagrams, and cross-venue search.

# NovaRank: A Cross-Attention Model for Zero-Shot Disease-Gene Prioritization

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2612.06905](https://arxiv.org/abs/2612.06905)  
**Area**: Computational Biology  
**Keywords**: gene prioritization, zero-shot, cross-attention, positive-unlabeled learning  
**Web**: [https://en.papernotes.org/AAAI2027/computational_biology/novarank_a_cross-attention_model_for_zero-shot_disease-gene_prioritization/](https://en.papernotes.org/AAAI2027/computational_biology/novarank_a_cross-attention_model_for_zero-shot_disease-gene_prioritization/)  

## TL;DR

NovaRank ranks candidate genes for non-infectious human diseases with disease-conditioned cross-attention and set-level weak supervision, achieving 16.7× enrichment for reference associations in the top 1% on retrospective whole-disease holdouts.

## Background & Motivation

For a well-studied disease, training a dedicated model on its known associations or walking a network from established entries are both reasonable baselines. But these approaches require known associations for the target disease. They cannot answer a different question: given only a disease description, can a model produce a more targeted ranking than one fixed list of popular candidates? Tools based on the Human Phenotype Ontology (HPO) do not always need known genes as seeds, but they require curated phenotype terms. Matching free text avoids that requirement, but similar wording is not the same as relevant biological evidence.

The missing information is not limited to training examples for the target disease: reliable negatives are scarce as well. High-evidence entries in a retrospective database can serve as positives, but other candidates have not necessarily been ruled out. The database also tends to cover well-studied candidates more thoroughly. If an evaluation rewards only the recovery of popular entries, a ranker that ignores the query can perform quite well. The authors therefore learn a query-dependent ranking on known associations for other diseases, then hold out the target disease and ask whether the model recovers associations already documented but not used to train on that disease. This is a retrospective proxy for zero-shot transfer, not a prospective test of undiscovered causal associations.

**Core idea: let the disease description govern attention across a candidate set, then supervise that attention by comparing the relative evidence in two sets for the same disease without treating each unlabeled candidate as negative.**

## Method

### Overall Architecture

The model takes the disease description as a query and uses annotation text to represent candidates in a fixed universe. At inference, it returns a list of candidate genes in descending match-score order, not probabilities of causation. Disease-conditioned scoring combines a frozen text encoder with learned cross-attention projections. Training uses set-level contrastive supervision on aggregated attention, whereas the full-universe ranking readout at inference uses the scores directly, without the aggregation head or known association labels for the target disease.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Disease description and candidate text"] --> B["Disease-conditioned scoring"]
    B -->|Training| C["Set-level contrastive supervision"]
    L["Training reference labels"] -.-> C
    C -.->|Updates scorer parameters| B
    B -->|Inference| D["Full-universe ranking readout"]
    D --> E["Candidate gene ranking"]
```

### Key Designs

**1. Disease-conditioned scoring: the same candidate can move with the query**

A fixed popularity prior produces the same order for every disease. Off-the-shelf text similarity does respond to the query, but it does not learn from the reference associations which kinds of matches matter. NovaRank freezes a general-purpose sentence encoder and projects the disease embedding into a query, and each candidate embedding into a key and a value. A scaled dot product between the query and a key gives an individual match score. Within a training set, a softmax converts these scores into attention weights. The attention is distributed across candidates; it does not attribute the prediction to tokens in the disease description.

The query also has a shared bias. Its dot product varies with the candidate key, so removing the disease information leaves a learned global ranking rather than a uniform one. This makes the ablation more informative than simply zeroing all scores: it tests what the description contributes beyond a shared prior. Sections 3.2–3.3 also distinguish explicit name cues in the inputs from implicit historical knowledge in the encoder. Input checks can constrain the former but cannot prove the absence of the latter.

**2. Set-level contrastive supervision: compare two bags without assigning hard labels to unlabeled members**

For each disease, training arranges candidates into a bag denser in reference positives and a contrasting bag. Both can contain unlabeled items. Alongside background candidates, the contrasting bag includes candidates with documented associations for other diseases but not labeled positive for the current one. This makes being well studied insufficient to explain the contrast. Cross-attention pools candidate values using the attention weights, and a small prediction head converts the result into a bag statistic. The loss asks only for the denser bag to exceed the contrasting one by a margin; it does not require each member of the latter to be unrelated to the disease.

The set is more than a data wrapper. With a single candidate, softmax assigns it all the weight, so the bag statistic cannot supply gradients to the query and key projections through that weight (Proposition 1). Proposition 2 starts from equal expected background contributions: if the replacement slots hold $k_+$ labeled positives and a fraction $q_d$ of the corresponding contrast pool is genuinely associated with the disease, the paper's assumptions give an expected difference in true-positive counts of $k_+(1-q_d)$. Genuine associations shared across diseases narrow this gap. A positive expected gap does not guarantee a positive difference for every sample. The sparsity assumption is not required for the expectation formula itself; the authors invoke it to explain why unlabeled background should not swamp the anticipated contrast. The study does not directly observe the total number of true associations.

**3. Full-universe ranking readout: the inference order does not depend on the normalization scope**

The other candidates in a bag can change a candidate's attention weight, but they cannot change the relative order of two shared candidates under the same query. The two weights share the same positive softmax denominator, and exponentiation in the numerator is strictly increasing. This is why Lemma 1 shows that moving from small training bags to the fixed universe of 17,644 candidates does not reverse any shared pair solely by changing the normalization scope.

This result compares ranking rules at fixed parameters. It does not guarantee that the small-bag training procedure learns an accurate order for new diseases. It does not make weights probabilities either: adding or removing candidates can change their values even when all relative orders of interest stay the same. The evaluation therefore measures where reference associations land in the full list and at its head, not whether a candidate exceeds a meaningful absolute probability threshold.

### Loss & Training

Training and inference share the query–key match score but read out different quantities. Training updates the attention projections and bag statistic head while keeping the text representations frozen. A bag pair stops contributing margin loss once the statistics are separated by the prescribed margin. Inference neither compares bags nor computes the statistic used for supervision. This separation is what lets the authors compare training with and without within-bag coupling while holding the inference scoring form constant, rather than attributing the difference to a more expressive inference ranker.

## Key Experimental Results

### Main Results

The paper evaluates 47 diseases over 10 repeated holdouts, setting aside 17 whole diseases per run and also introducing a candidate-representation holdout axis. Setting 1 recovers withheld positive labels for diseases seen in training. The primary Setting 2 recovers database associations for unseen diseases. Settings 3 and 4 also restrict training access to the evaluated candidate representations. The table selects Setting 2 comparisons from Table 1 and reports repeated-holdout means ± 95% interval half-widths.

| Method | Information about the target disease | FE@1% (fold) | Recall@100 | NDCG | AUPRC |
| --- | --- | ---: | ---: | ---: | ---: |
| NovaRank | Free-text query | 16.7 ± 1.1 | 0.123 ± 0.009 | 0.574 ± 0.011 | 0.098 ± 0.009 |
| Cosine similarity | Free-text query | 6.9 ± 0.7 | 0.049 ± 0.006 | 0.493 ± 0.005 | 0.031 ± 0.003 |
| Popularity prior | Query-blind | 15.0 ± 1.0 | 0.096 ± 0.008 | 0.570 ± 0.009 | 0.065 ± 0.005 |
| HPO overlap | Curated phenotype profile | 14.2 ± 1.4 | 0.111 ± 0.011 | 0.579 ± 0.013 | 0.093 ± 0.009 |
| Phenolyzer | Reference; zero-shot status unverifiable | 15.6 ± 1.3 | 0.123 ± 0.009 | 0.608 ± 0.011 | 0.116 ± 0.009 |
| GPT-4o | Reference; zero-shot status unverifiable | 13.4 ± 0.7 | 0.131 ± 0.007 | 0.589 ± 0.005 | 0.108 ± 0.006 |

FE@1% divides the number of reference positives in the top 1% by the expected number from a uniform random shortlist of the same size. Recall@100 measures the fraction of reference positives in the first 100 positions. Normalized discounted cumulative gain (NDCG) accounts for their position, while area under the precision–recall curve (AUPRC) summarizes the precision–recall relationship over the full ranking. The evaluation does not count genuine but unrecorded associations as hits, so these metrics do not directly estimate recovery of all true associations.

### Ablation Study

These entries also come from Setting 2 of Table 1. Independent scoring is the paper's bi-encoder control; the point of comparison is whether training couples items within the set.

| Config | FE@1% (fold) | AUPRC | Note |
| --- | ---: | ---: | --- |
| Full model | 16.7 ± 1.1 | 0.098 ± 0.009 | Disease-conditioned attention and set-level supervision |
| Without hard negatives | 16.6 ± 1.2 | 0.080 ± 0.008 | Contrasting bags use background candidates only |
| Without disease conditioning | 11.3 ± 0.8 | 0.055 ± 0.005 | One query shared across all diseases |
| Independent scoring | 11.2 ± 1.2 | 0.052 ± 0.007 | Same bilinear inference scoring without within-bag training coupling |
| Mean pooling | 7.0 ± 1.3 | 0.042 ± 0.009 | No disease-conditioned attention weighting when pooling |

### Key Findings

- On whole-disease holdouts (Setting 2), NovaRank reaches 16.7× FE@1% and 0.098 AUPRC, against 15.0× and 0.065 for the query-blind popularity prior. The disease-level paired estimates in Table 2 give a difference of +1.1× for FE@1%, with a 95% interval of [−1.2, 3.5] that does not rule out zero, and +0.027 for AUPRC, with an interval of [0.008, 0.048]. The first paired estimate is not a subtraction of the Table 1 means.
- Shuffling disease descriptions drops AUPRC from 0.098 to 0.075 in Setting 2. Removing hard negatives has little effect on top-1% enrichment, but increases the mean Jaccard overlap across diseases' top-100 lists from 0.21 to 0.33. These controls show that query information changes the ranking, but do not establish that all remaining signal comes from disease-specific associations (Section 5, Figure 3).
- Enrichment in Setting 1 is 24.5×. With both axes held out in Setting 4, NovaRank reaches 15.7× and 0.044 AUPRC. The popularity prior reaches 16.6× and 0.013, respectively, but still uses candidate associations that NovaRank is denied, so this is not an equal-information comparison. Whole-family holdouts retain about 89% of the FE@1% achieved by matched random holdouts on a separate set of splits (Tables 3 and 11).

## Highlights & Insights

- **Two axes of zero-shot evaluation.** Withholding supervision for a disease and withholding candidate representations test different kinds of generalization. Distinguishing them also exposes differences in the information a given baseline can use across settings.
- **Separate ranking from the training readout.** Comparing attention with an independent-scoring control that shares its inference form is more informative than swapping out the entire ranker. The ablation does not show that the loss function alone accounts for all of the improvement.

## Limitations & Future Work

- Tests draw from one 47-disease corpus, and held-out diseases can overlap across runs. The intervals and paired analyses describe this retrospective benchmark. Holding out entire families reduces the risk of closely related classes appearing in training, but it does not substitute for validation on an independent source.
- Open Targets evidence ranks are reference labels, not independent causal ground truth. Unlabeled items are not necessarily unrelated. The main text uses the top 150 entries per disease as the nominal protocol, but Appendix Table 18 lists 149 for one disease without explaining the discrepancy. The main text describes gene symbol exclusion broadly, while Appendix P explicitly reports a whole-word check only for symbols of at least four characters.
- Results vary across diseases, and evidence coverage is subject to popularity bias. Stronger retrospective evaluation would compare baselines with equal access to information on independent sources and time-based holdouts, and report differences by disease. The current results do not support causal, individual-risk, or clinical-use conclusions.

## Related Work & Insights

- **vs BM25 and cosine retrieval**: These baselines rank candidates using token matching or fixed embedding similarity. NovaRank can also be viewed as retrieval at inference, but it learns query–candidate compatibility from reference associations. The popularity prior is more informative than a random baseline for testing whether the learned score transfers.
- **vs HPO overlap**: HPO overlap explicitly compares curated phenotype profiles and has a higher NDCG point estimate in Setting 2. NovaRank reduces dependence on curated profiles; it does not outperform HPO overlap on every metric. Reference numbers for Phenolyzer and GPT-4o do not establish that they meet the same zero-shot conditions.

## Rating

- Novelty: 4/5. The contribution combines positive-unlabeled set supervision with query-conditioned ranking rather than introducing a new primitive.
- Experimental Thoroughness: 4/5. Two holdout axes, an explicit popularity prior, and several controls provide useful evidence, but independent corpus validation is absent.
- Writing Quality: 4/5. The method and ranking invariance fit together clearly, though some data conventions require checking the appendix.
- Value: 4/5. The study illustrates how to separate query signal from popularity bias in retrospective association evaluation.
