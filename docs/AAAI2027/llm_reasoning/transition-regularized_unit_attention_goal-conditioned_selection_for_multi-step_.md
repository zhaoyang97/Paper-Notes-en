---
title: >-
  [Paper Note] Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text
description: >-
  [AAAI 2027][LLM Reasoning][Multi-step text reasoning] TRUA uses paths or evidence sets to supervise unit selection, improving length transfer on CLUTRR and complete premise coverage over matched content attention on ProofWriter.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Multi-step text reasoning
  - Unit attention
  - Transition regularization
content_hash: 1ee73d672893e477
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_reasoning/transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_reasoning/transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_/) for clean math rendering, diagrams, and cross-venue search.

# Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.07618](https://arxiv.org/abs/2612.07618)  
**Code**: [https://github.com/JavisOS/TRUA-AAAI27](https://github.com/JavisOS/TRUA-AAAI27)  
**Area**: Reasoning  
**Keywords**: multi-step text reasoning, unit attention, goal conditioning, transition regularization, premise coverage  
**Web**: [https://en.papernotes.org/AAAI2027/llm_reasoning/transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_/](https://en.papernotes.org/AAAI2027/llm_reasoning/transition-regularized_unit_attention_goal-conditioned_selection_for_multi-step_/)  

## TL;DR

TRUA models intermediate selection in multi-step text reasoning as a goal-conditioned distribution over units and supervises it with ordered paths or unordered evidence, improving length transfer on CLUTRR and finding all premises of a proof more often than matched content attention on ProofWriter.

## Background & Motivation

In text reasoning, the most salient cue need not be decisive. A story may hint that a conclusion holds and then introduce a blocking condition several sentences later. When training checks only the answer, an encoder can learn local cues that work on short chains but become unreliable on longer ones or when the same cues appear under a different query.

Pretrained encoders can read text directly, but ordinary content attention need not distinguish “these two units are generally related” from “this is the unit to attend to next for this query.” Turning the text into a graph can constrain message passing, but it makes the system depend on edges or proof structure that may not be available at inference time. Prompting for chain-of-thought does not guarantee that the resulting explanation reflects how the answer was produced. TRUA keeps text as the input and uses available path and evidence annotations only during training.

**Core Idea: separate context aggregation from goal-guided next-unit selection, then let the selection weights supervised by paths or evidence update representations and inform the answer.**

## Method

### Overall Architecture

The input is a context and a query. Text Unit Adaptation encodes entities or sentences, a validity mask for pairs, and a query goal. Two-Branch Unit Attention aggregates context and selects units under the goal in parallel within one layer, after which Answer Readout produces task-specific classification scores. The model also outputs the selection matrix; reference paths and evidence are used only to compute a training loss, not as inputs to the inference pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Context and query"] --> A["Text Unit Adaptation"]
    A --> B["Two-Branch<br/>Unit Attention"]
    B --> C["Answer Readout"]
    B --> Y["Selection matrix"]
    C --> Z["Answer classification scores"]
    T["Reference paths or evidence"] -. Training supervision only .-> Y
```

### Key Designs

**1. Text Unit Adaptation: a shared selection interface for two task types**

For entity tasks, the adapter encodes the story jointly with the relation query. It averages the subword states overlapping the span of each entity's first mention. The destination entity in the query supplies the global goal, while both endpoint indices are retained for answer readout. Any valid entity can attend to any other valid entity, including itself, so the correct neighbors from the story graph are not supplied as candidates in advance.

For proposition tasks, the adapter encodes each candidate sentence separately and projects its first-token state to a unit. The query is encoded separately as both a goal and a query anchor prepended to the sentence units. The anchor's selection row distributes weight over valid candidate sentences, excluding the anchor itself as evidence. Both adapters share the attention core; the mask removes padding and adapter-invalid pairs without supplying a reference path or proof edges.

**2. Two-Branch Unit Attention: separate general relatedness from next-step selection**

Before assigning weights, the core determines what information the same destination can send to different source units. A pairwise network reads both endpoint representations and their elementwise product, producing a mixture over latent interaction channels. Each branch projects the destination value separately, then scales and shifts it with shared channel parameters. Unlike content attention with one fixed value per destination, the same sentence can send different messages to different sources.

Both branches score pairs using content compatibility and an interaction bias, but only the selection branch adds a projected goal to the source query. With unit states held fixed, the resulting score change depends on each destination's key, so changing the goal can change the ranking rather than simply shift the entire row. After masking and row normalization, the two branches aggregate messages separately, then combine them in a residual update with layer normalization. Each row can represent where to attend next, but every row is computed in one parallel pass: the model does not execute a path hop by hop.

**3. Answer Readout: use selection to predict the answer, not just as another output**

The entity head predicts a relation from the updated endpoints and their elementwise product, then adds the classification scores from a global first-token representation. Selection influences the answer through the endpoint states; there is no need to decode a path from the selection matrix before classifying.

For propositions, the head also uses the query anchor's selection weights to pool the updated candidate sentences. It concatenates the pooled vector with a global context–query representation before classification. Even though evidence supervision applies to just the anchor row, that row participates in answer computation. The global representation can still influence the answer, however, so readout is not a verifiable proof step, and attention ranks alone do not show which premises the model relies on.

### A Worked Example

Consider an illustrative context: “The seed has sprouted,” “If it sprouts, it grows roots,” “If it grows roots, it can absorb water,” and the irrelevant sentence “The pot is blue.” The query asks whether the seed can absorb water. The proposition adapter has four candidate sentences and one query anchor. If the training annotations identify the first three as evidence, the anchor row receives a target weight of $1/3$ for each and zero for the distractor, with no prescribed order.

At inference time, those annotations are absent. The model pools sentence states using its own anchor weights, then classifies from the result and the global representation. Ranking only the last rule first is enough to hit Evidence@1. But complete support also requires selecting the sprouting fact and the rule linking sprouting to roots, which is why the paper measures complete premise coverage separately.

### Loss & Training

Write the selection matrix as $A^s$, with target distribution $t_{ij}$ over valid destinations $V_i$ for each supervised source row in $I$. One row-wise cross-entropy accepts both annotation types; the loss is zero when no rows are supervised.

$$
\mathcal{L}_{\mathrm{sel}}=-\frac{1}{|I|}\sum_{i\in I}\sum_{j\in V_i}t_{ij}\log A^s_{ij}.
$$

For CLUTRR, a shortest reference path is derived from the training story graph, and each nonfinal entity places all its target mass on its successor. Where available, a separate classifier predicts edge relations between consecutive entities. For ProofWriter and RuleTaker, proofs or traces supply evidence sets, including failure traces for False RuleTaker examples. For a nonempty evidence set, only the query anchor row is supervised, with a uniform target over the set. This loss asks the model to distribute mass across the supporting set, not just give one item a high score.

In the full CLUTRR configuration, the selection and edge-relation loss weights are both 1, and both auxiliary losses use only the original entity view. The answer loss averages the original and consistently renamed views. Proposition tasks add an evidence-selection loss with weight 1 to answer cross-entropy and use no edge-relation loss. Controlled runs use 10 epochs and seeds 0, 1, and 42; the standard deviations below are sample standard deviations across seeds, not confidence intervals.

## Key Experimental Results

### Main Results

CLUTRR training uses official task lengths 2–3, with checkpoints selected on lengths 4–10 of an independent development set. The table compares only answer accuracy on test lengths 4–10 (1,003 examples), using mean ± sample standard deviation from Table 12.

| Backbone | Vanilla FT | TRUA | Gain (percentage points) |
| --- | ---: | ---: | ---: |
| BERT | 26.6 ± 3.0% | 32.3 ± 1.2% | 5.7 |
| RoBERTa | 35.6 ± 4.3% | 55.2 ± 2.5% | 19.6 |
| DeBERTa-v3 | 52.9 ± 3.0% | 66.3 ± 2.7% | 13.4 |
| ModernBERT | 32.3 ± 8.2% | 50.8 ± 2.5% | 18.5 |

ProofWriter OWA trains on depths 0–2, tests on D3 and D5 configurations, and predicts True, False, or Unknown. Table 2 shows no consistent accuracy gain over Vanilla FT. Binary RuleTaker trains on question depths (QDep) 1–2. With DeBERTa-v3 and seen-depth development selection, TRUA has 54.5% pooled accuracy on QDep 3–5; selecting on independent, theory-disjoint QDep 3–5 development data raises it to 88.4%, with matched content attention at 89.1% (Table 11). The latter protocol does not keep depths 3–5 unseen during development.

### Ablation Study

The CLUTRR ablation changes the attention core and decomposes the supervision terms, using DeBERTa-v3 (Table 4). Transition@1 is the fraction of nonfinal entities on reference paths that rank their reference successor first; it is evaluated on the full test set, not just lengths 4–10.

| Core | Supervision | Length 4–10 accuracy | Transition@1 |
| --- | --- | ---: | ---: |
| TRUA | Answer only | 59.9 ± 3.7% | 19.5 ± 0.9% |
| TRUA | Answer + transition | 64.7 ± 2.4% | 49.1 ± 2.6% |
| TRUA | Answer + edge relation | 66.1 ± 4.4% | 14.6 ± 2.6% |
| TRUA | Answer + transition + edge relation | 66.3 ± 2.7% | 49.8 ± 0.7% |
| DAT (two layers) | Answer only | 57.6 ± 6.4% | 17.0 ± 1.3% |
| DAT (two layers) | Answer + transition + edge relation | 67.1 ± 1.2% | 50.0 ± 2.7% |

In the matched BERT/ProofWriter retraining batch, Evidence@1 checks whether the sentence with the highest anchor weight belongs to the reference evidence. Complete-support@10 instead checks whether the top 10 sentences contain all premises of at least one reference proof. It is measured on 8,498 True/False examples with actual proof depths 3–5 (Table 6).

| Core | D3 answer accuracy | D5 answer accuracy | D5 Evidence@1 | Complete-support@10 |
| --- | ---: | ---: | ---: | ---: |
| Matched content attention | 92.4% | 81.7% | 92.2% | 62.2 ± 3.0% |
| TRUA | 92.6% | 81.9% | 84.7% | 67.0 ± 0.9% |
| Matched DAT (two layers) | 92.0% | 80.9% | 97.3% | 76.4 ± 1.4% |

### Key Findings

- On CLUTRR with the TRUA core, adding only edge-relation supervision brings long-chain accuracy close to the full model without improving reference-successor hits at rank one. The same intermediate supervision also improves DAT, so the length gain cannot be attributed entirely to the TRUA core.
- In the matched BERT/ProofWriter comparison, TRUA reaches 67.0% Complete-support@10, above matched content attention at 62.2% but below matched DAT at 76.4%. TRUA's complete-support advantage over matched content attention holds for every seed from $k=5$ to $15$, despite lower D5 Evidence@1 (Figure 4, Table 6).
- After decisive premise deletion, the tested models predict Unknown about 91% of the time. They also handle both decisive and irrelevant deletions correctly at similar rates. This intervention does not distinguish the architectures (§4.6, Appendix G, Table 15).

## Highlights & Insights

- The same row-wise loss handles ordered paths and unordered evidence without collapsing the distinction: paths specify successors across multiple entity rows; evidence covers a set within one anchor row.
- Rank-one agreement and complete coverage can lead to opposite conclusions. For reading tasks that require several premises jointly, a more informative diagnostic is whether a fixed candidate budget contains a full support set, not just whether the first result is right.

## Limitations & Future Work

- The adapter assumes entities can be identified or sentences extracted, and intermediate supervision depends on benchmark metadata. Complex documents contain coreference, propositions spanning sentences, and multiple equivalent sets of evidence; candidates may not be as easy to obtain.
- The dense core handles a number of pairs that grows quadratically with the number of units. Candidate pruning before pairwise interactions is worth testing, but its effect on complete premise coverage should be reported alongside any savings.
- Coverage measures whether premises were selected, not whether they were combined validly or whether the model causally relied on them. Matched DAT also changes depth and feed-forward layers, so the comparison cannot attribute the coverage difference to any single branch.

## Related Work & Insights

- **vs Breakpoint Transformers**: Breakpoint Transformers supervise intermediate truth beliefs about propositions at selected points, whereas TRUA supervises which text units to select. Which sentence was selected and what the model inferred from it are distinct intermediate states.
- **vs Edge Transformer**: Graph methods can organize message passing directly around story edges. TRUA uses annotated edges to construct training targets but does not receive those edges at inference time. It returns answers and selection weights, not verified proofs.

## Rating

- Novelty: 4/5. Unifying two forms of intermediate annotation on a selection matrix that participates in prediction is more direct than adding a separate evidence classifier.
- Experimental Thoroughness: 4/5. The study covers backbones, separates supervision terms, and measures coverage, but still focuses on controlled benchmarks.
- Writing Quality: 4/5. It distinguishes answers, selection alignment, and proof validity; the depth-transfer results require attention to the development protocol.
- Value: 4/5. Complete premise coverage is a reusable diagnostic for multi-premise reasoning over text.
