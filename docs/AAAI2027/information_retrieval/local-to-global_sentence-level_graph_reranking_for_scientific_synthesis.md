---
title: >-
  [Paper Note] Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis
description: >-
  [AAAI 2027][Information Retrieval & RAG][Sentence-Level Reranking] LoG-Reranker uses a typed sentence graph to rank and organize evidence for scientific synthesis.
tags:
  - AAAI 2027
  - Information Retrieval & RAG
  - Sentence-Level Reranking
  - Scientific Synthesis
  - Graph Attention
content_hash: 521d5089637765cf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/local-to-global_sentence-level_graph_reranking_for_scientific_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/local-to-global_sentence-level_graph_reranking_for_scientific_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# Local-to-Global Sentence-Level Graph Reranking for Scientific Synthesis

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.30525](https://arxiv.org/abs/2608.30525)  
**Area**: Information Retrieval & RAG  
**Keywords**: scientific synthesis, sentence-level reranking, graph attention, evidence organization  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/local-to-global_sentence-level_graph_reranking_for_scientific_synthesis/](https://en.papernotes.org/AAAI2027/information_retrieval/local-to-global_sentence-level_graph_reranking_for_scientific_synthesis/)  

## TL;DR

LoG-Reranker scores candidate sentences by query intent, reranks them on a cross-passage sentence graph, and attaches neighboring evidence, improving evidence ranking and giving the same generator higher task scores and citation F1 on seven scientific question-answering and synthesis tasks.

## Background & Motivation

Retrieval-augmented generation (RAG) for scientific literature usually starts by retrieving passages and then reranks them to allocate the generator's context. A relevant passage is not necessarily useful in its entirety: the control condition for a study may be stated in a single sentence that gets buried when the full passage is supplied, but omitted when only the most relevant result sentence is retained. The distinction matters for citations: a passage on the right topic may still fail to support a specific claim in the answer.

Switching from passages to sentences can surface these details, but independent scoring still cannot tell whether two sentences repeat one another, add distinct information, or need to be read together. The same text can also be routine background for one query and decisive methodological information for another. Instead of treating compression as the goal, the paper treats reranking as evidence selection and organization: first identify what a sentence does in its passage, then adjust its rank using relations across the candidate pool.

**Core idea**: Identify useful evidence at sentence granularity, revise the global ranking on a typed sentence graph, and supply each leading sentence with relevant neighbors from the same or other passages.

## Method

### Overall Architecture

The input is a scientific query with passages already retrieved; segmented sentences retain their source and position. Role-Aware Local Scoring estimates how useful each sentence is for the query in its own passage, and Global Sentence-Graph Reranking connects sentences across the candidate pool and ranks them after message passing. Structured Context Construction attaches neighbors to the highest-ranked sentences, returning evidence units ordered by their anchor scores rather than generating answer text.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Query and candidate passages"] --> B["Role-Aware Local Scoring"]
    B --> C["Global Sentence-Graph Reranking"]
    C --> D["Structured Context Construction"]
    D --> E["Ranked evidence units"]
    E --> F["Downstream generator"]
```

The diagram shows inference-time data flow. Relevance rankings and soft role labels used to fit the model are not inference inputs.

### Key Designs

**1. Role-Aware Local Scoring: Similar wording does not imply the same function**

A shared Transformer jointly encodes the query and all sentences in one passage, then mean-pools the token spans of the query and individual sentences. This gives each sentence access to its local context and allows the query representation to vary with the passage rather than fixing one intent for the entire pool. The query-intent and sentence-role heads each predict a soft distribution over background, method, and result, so a sentence describing both a method and a result need not be forced into one category.

The scorer multiplies the two soft distributions element by element and projects the product, explicitly exposing dimensions in which both the query and the sentence receive high weight. It concatenates this interaction feature with the original query and sentence representations, then applies an MLP and a sigmoid. The score therefore retains semantic information rather than reducing relevance to a handcrafted role match. Sentences within the same passage share its passage-conditioned query intent and can be scored in parallel.

**2. Global Sentence-Graph Reranking: Rank each sentence using candidate-set relations**

To initialize a node, the model projects the sentence representation, soft role distribution, and local score separately, sums them, and applies layer normalization. Directed in-passage edges follow the source order; hard labels from the most probable role distinguish one same-role continuity type and six directed transitions between different roles. Cross-passage edges require the same predicted role: a pair is ineligible if the cosine similarity of its sentence representations falls below $\tau_{\mathrm{sim}}$ or the local-score gap exceeds $\delta$. Each node takes its top $k$ eligible candidates by similarity; retained pairs are then connected in both directions with a single shared similarity type. In-passage edges preserve narrative order, while cross-passage constraints limit propagation between sentences that share a topic but differ in function or relevance.

The multilayer relation-aware graph attention encoder normalizes each head's weights over the receiving node's incoming neighbors. Attention uses the sender and receiver states and an edge-type embedding; the message itself uses the transformation for that edge type. A method-to-result edge within a passage is thus not treated as interchangeable with a link between similar results in different passages. An MLP scores the propagated node representations, and all valid sentences are sorted by descending global score. Local evidence enters through node initialization and message passing, not through a handcrafted average of local and global outputs.

**3. Structured Context Construction: Restore the evidence needed to interpret each anchor**

The top $K$ sentences by global score become anchors. Under the paper's setting, each unit takes two in-passage neighbors and the two most similar cross-passage neighbors from the corresponding edge sets. A unit carries the source sentence, its identifier, its predicted role, and both kinds of context; units remain ordered by anchor score. Neighbors supply context for an anchor rather than competing for a separate place in the top $K$. Even a lower-scoring neighbor can therefore preserve a condition that readers need to interpret the main evidence.

The similarity-neighbor limit $k$ used during graph construction is distinct from the output anchor budget $K$. The former shapes connectivity during propagation, while the latter sets how many evidence centers are presented; fixing the latter does not fix the generator's token count.

### A Worked Example

Consider the illustrative question, “At which training-set sizes are two image-classification augmentation strategies more stable?” A result sentence comparing performance can score highly locally, even though a nearby methods sentence is the one that specifies the training-set size. Another passage can contain a semantically similar result with a compatible role and local score. If the graph retains these edges, neighborhood information can inform the result sentence's rank, and the same neighbors can accompany it if it becomes an anchor. This is not a benchmark example; the similarity edge does not decide whether the two studies agree or conflict.

### Loss & Training

The authors draw 25,915 question-answering examples from OpenScholar, use Qwen3-Max to label passage rankings and in-passage sentence rankings, filter fragments, and normalize ranks. UniFAR supplies soft role labels for the retained sentences. Appendix B, Table 6, reports 256,896 nonempty passages and 2,138,904 sentences. These are training signals, not services required at inference time.

The local stage applies softmax to negative ranks divided by a temperature to obtain in-passage soft targets. It applies a separate in-passage softmax to the predicted logits and uses listwise cross-entropy against the targets, adding KL divergence from the target to the predicted role distribution with weight 0.5. The local component is then frozen, and graph construction still uses its predicted roles and scores. The global stage updates only the graph encoder and global scorer; a preferred sentence is drawn from a higher-ranked passage and must have an in-passage rank at least as good as that of the other sentence. The loss is the negative log of the sigmoid of the preferred sentence's global logit minus the other's. This learns in-passage ranks and cross-passage preferences separately rather than treating raw ranks from different passages as a global ordering.

The local encoder is `gte-reranker-modernbert-base`. Global graph attention uses two layers, four heads, and a hidden dimension of 256. Similarity edges default to $k=8$, $\tau_{\mathrm{sim}}=0.75$, and $\delta=0.25$; see Appendix C, Table 9, for sensitivity to the graph settings.

## Key Experimental Results

### Main Results

ScholarQABench-Rerank inserts missing gold or curated evidence into retrieved pools and keeps 50 passages per query. Table 1 evaluates the top 10 passages, assigning each passage the maximum of its sentence scores for sentence-level methods. Recall@10 is the fraction of positives recovered in the top ten, MAP@10 averages truncated average precision over queries, and nDCG@10 discounts later hits and normalizes by the ideal ordering. Scholar-Bio and Scholar-Neuro lack reference evidence and are evaluated only for generation. Table 2 uses the same OS-8B generator with each method's native top 10 units, without matching token budgets.

The table below selects results from Tables 1–2 and uses the strongest baseline for each metric; gains are point differences on the original scales. Rub-Acc weights general quality and question-specific checklist criteria by 0.4 and 0.6, respectively. Rub-Score averages Prometheus coverage, relevance, and organization. Citation F1 is the harmonic mean of citation support precision and recall.

| Dataset | Metric | Ours | Strongest baseline | Gain |
|---|---|---:|---:|---:|
| SciFact | MAP@10 | 67.85 | CoRank 66.49 | +1.36 |
| QASA | nDCG@10 | 66.81 | CoRank 67.10 | −0.29 |
| Scholar-CS | Recall@10 | 95.75 | CoRank 95.75 | 0.00 |
| Scholar-Multi | MAP@10 | 30.46 | SentGraph 29.15 | +1.31 |
| QASA | ROUGE-L | 20.38 | EXIT 19.48 | +0.90 |
| QASA | Citation F1 | 47.76 | CoRank 46.24 | +1.52 |
| Scholar-CS | Rub-Acc | 62.44 | OS-Reranker 61.72 | +0.72 |
| Scholar-Multi | Rub-Score | 4.006 | GTE-Reranker 3.975 | +0.031 |

LoG-Reranker leads 14 of 15 reranking comparisons, including 1 tie, but trails CoRank on QASA nDCG@10. On all 7 generation tasks, its task score and citation F1 are both the highest reported in the table.

### Ablation Study

The Scholar-Multi results below are selected from Table 3. The three scores are Prometheus dimensions for the generated answers, not retrieval metrics.

| Config | Coverage | Relevance | Organization | Note |
|---|---:|---:|---:|---|
| Full model | 3.713 | 4.222 | 4.084 | Local scoring, graph reranking, neighbor expansion |
| w/o Local | 3.365 | 3.793 | 3.803 | Replaces sentence nodes with passage nodes and similarity edges; removes role-aware local scoring |
| w/o Global | 3.407 | 3.917 | 3.806 | Retains sentence candidates and ranks by local score alone |
| w/o Structured | 3.602 | 4.176 | 3.898 | Keeps the full sentence ranking but supplies a flat list without neighbors |

### Key Findings

- Removing the local stage reduces mean coverage by 0.360 across the four multi-paper tasks. This variant also changes node granularity, so the loss cannot be attributed to the role head alone. Appendix D, Table 12, separately reports that removing cross-passage edges reduces nDCG@10 by 2.81 points on Scholar-CS and 2.64 on Scholar-Multi.
- Flattening the same anchor ranking reduces organization by an average of 0.203, coverage by 0.184, and relevance by 0.105 (Table 3 analysis). Neighbor expansion helps beyond anchor selection, but the experiment does not isolate organization from the additional tokens supplied.
- With 50 candidates, reranking takes 2.426 seconds per Scholar-CS query on average, slower than GTE-Reranker at 0.524 seconds but faster than both sentence-graph baselines in the table (Appendix D, Table 10). These timings exclude answer generation, and some baselines call remote APIs.

## Highlights & Insights

- Separating anchors from supporting neighbors lets an important experimental condition survive even when it would not outrank a result sentence on its own. Evidence selection for long-form answers need not choose between keeping entire passages and presenting isolated snippets.
- The same graph revises relevance and restores context downstream. In a technical survey, a generator could receive a result alongside the text explaining the comparison conditions while preserving the original sources, instead of having to locate those conditions anew in full papers.

## Limitations & Future Work

- The reranking pool is supplemented with missing evidence. Results measure the ability to order a given set of candidates, not to find all necessary evidence in an open corpus. An evaluation without reference insertion would test the latter setting more directly.
- The same-role restriction can remove weak links but may miss cross-passage pairs where a method explains a result or where conflicting claims use different wording. Similarity edges also do not encode entailment or contradiction. Separate tests for complementary cross-role evidence and conflicting evidence could preserve source citations while exposing these failures.
- Generation comparisons fix the generator and the unit count, not the token count, so formatting gains cannot be cleanly separated from gains due to added evidence. Matched token budgets and multiple generators would help, along with tracking missed citations and spurious neighbor links.

## Related Work & Insights

- **vs OS-Reranker**: Both target scientific literature. OS-Reranker scores queries against passages; LoG-Reranker selects at sentence level and refines scores using candidate-set relations, at higher inference cost.
- **vs EXIT**: EXIT preserves contextual dependencies within retrieved text during extractive compression. LoG-Reranker also models cross-passage relations and can restore context after selecting anchors.
- **vs SentGraph**: SentGraph uses rhetorical relations, topic subgraphs, and cross-document entity bridges for path expansion. LoG-Reranker uses query-conditioned sentence representations and constrained edges to learn a global ranking within a fixed retrieved pool.

## Rating

- Novelty: 4/5. It combines soft role matching, a typed sentence graph, and evidence packaging in a single reranker.
- Experimental Thoroughness: 4/5. Includes main results, detailed ablations, and multiple seeds, but omits matched-token comparisons and comparisons across generators.
- Writing Quality: 4/5. The three inference stages and two training stages have distinct roles, and the appendix makes key evaluation definitions traceable.
- Value: 4/5. The method provides a testable design for scientific RAG that needs traceable evidence under context constraints.
