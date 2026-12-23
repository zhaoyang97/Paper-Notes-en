---
title: >-
  [Paper Note] PRISM: Agentic Retrieval with LLMs for Multi-Hop Question Answering
description: >-
  [EMNLP 2026][LLM Reasoning] Proposes PRISM, an agentic retrieval framework for multi-hop question answering that decouples evidence gathering into a Question Analyzer, a precision-oriented Selector, and a recall-oriented Adder in an iterative loop. It achieves state-of-the-art retrieval recall and end-to-end QA accuracy across HotpotQA, 2WikiMultiHopQA, MuSiQue, and MultiHopRAG while drastically reducing token cost and context noise.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Multi-Hop QA"
  - "Agentic Retrieval"
  - "Information Retrieval"
  - "Precision-Recall Balance"
  - "Context Pruning"
date: 2026-11-10
content_hash: 9f803c716e2ef983
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/prism_agentic_retrieval_with_llms_for_multi_hop_question_answering_1764/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/prism_agentic_retrieval_with_llms_for_multi_hop_question_answering_1764/) for clean math rendering, diagrams, and cross-venue search.

# PRISM: Agentic Retrieval with LLMs for Multi-Hop Question Answering

**Conference**: EMNLP 2026  
**Paper**: [https://aclanthology.org/2026.emnlp-main.1764/](https://aclanthology.org/2026.emnlp-main.1764/)  
**Code**: [https://github.com/mahadi-nahid/PRISM](https://github.com/mahadi-nahid/PRISM)  
**Area**: LLM Reasoning  
**Keywords**: Multi-Hop Question Answering, Agentic Retrieval, Iterative Refinement, Precision-Recall Balance, Context Optimization  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/prism_agentic_retrieval_with_llms_for_multi_hop_question_answering_1764/](https://en.papernotes.org/EMNLP2026/llm_reasoning/prism_agentic_retrieval_with_llms_for_multi_hop_question_answering_1764/)  

## TL;DR

Proposes a training-free agentic retrieval framework named PRISM that decomposes multi-hop evidence selection into a collaborative loop between a Question Analyzer, a precision-focused Selector, and a recall-focused Adder, consistently outperforming full-context and strong iterative baselines across four major multi-hop QA benchmarks with 46% fewer tokens and 73% smaller context size.

## Background & Motivation

Multi-hop question answering requires synthesizing dispersed and interconnected pieces of evidence across multiple documents to answer complex queries. However, standard retrieval pipelines relying on dense embeddings or lexical matching face a fundamental dilemma when confronted with multi-hop reasoning. Because the intermediate hops often exhibit severe lexical gaps and semantic divergence from the initial question, conventional top-$k$ retrievers fail to capture critical bridging facts while simultaneously flooding the candidate pool with distractor passages that merely share superficial lexical overlap with the query. Although modern large language models feature expanded context windows, simply supplying all retrieved candidates—the full-context setting—frequently exacerbates performance degradation due to the lost-in-the-middle phenomenon and hallucination induced by irrelevant context.

To break the recall bottleneck of single-pass retrieval, recent paradigms such as IRCoT incorporate chain-of-thought reasoning to interleave query formulation with iterative search, while ReAct equips models with tool-use capabilities. Nevertheless, these iterative approaches almost exclusively adopt monotonic accumulation strategies: they progressively add candidate documents across reasoning steps with little to no mechanism to discard spurious noise. This accumulation results in bloated, distractor-heavy context sets that derail downstream reasoning. Conversely, single-pass rerankers and context-pruning methods lack mechanisms to recover essential evidence if it is erroneously filtered out or omitted during initial selection. Furthermore, fine-tuned or reinforcement-learning-based retrieval agents incur prohibitive computational costs and suffer from limited transferability across domains.

The central tension in multi-hop evidence construction lies in the direct conflict between strict filtering to eliminate distractors and broad coverage to capture elusive bridging facts. This paper addresses this challenge by reframing evidence selection as an active, multi-agent cooperative refinement process driven by off-the-shelf LLMs without any task-specific fine-tuning. **Core idea: decompose the retrieval selection process into a multi-agent collaborative loop featuring a Question Analyzer, a precision-oriented Selector, and a recall-oriented Adder, where alternating strict filtering and gap-filling recovery constructs a compact yet comprehensive evidence set for robust downstream reasoning.**

## Method

### Overall Architecture

PRISM (Precision–Recall Iterative Selection Mechanism) is a fully LLM-based, training-free retrieval framework designed for the second stage of information retrieval. Given a complex multi-hop question and an initial candidate pool (e.g., 10 candidate passages in HotpotQA or 20 in MuSiQue), PRISM outputs a compact and complete set of gold supporting facts for a zero-shot Answer Generator Agent.

The pipeline comprises two primary stages. First, the Question Analyzer Agent parses the intricate query structure into a sequential list of atomic sub-questions that define the reasoning trajectory. Second, the framework initiates the Selector $\Leftrightarrow$ Adder Refinement Loop, which iteratively refines the candidate pool over a fixed number of iterations ($N=3$). The deduplicated union of selected evidence is then delivered to the downstream reader.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Q["Original Multi-Hop Question + Candidate Pool"] --> QA["Question Decomposition: Structuring the Reasoning Trajectory"]
    QA --> SQ["Structured Sub-Question Sequence"]
    subgraph Loop ["Selector-Adder Collaborative Refinement Loop (N=3)"]
        direction TB
        SQ & EC["Current Evidence Set"] --> SA["Precision Selection: Aggressive Distractor Pruning"]
        SA -->|Pruned Evidence| AA["Recall Addition: Targeted Bridging Fact Recovery"]
        AA -->|Augmented Evidence| EC
    end
    Loop --> FE["Compact Deduplicated Final Evidence Set"]
    FE --> RG["Downstream Answer Generation"]
```

### Key Designs

**1. Question Decomposition: Structuring the Reasoning Trajectory**

Multi-hop questions interleave multiple entities, comparative constraints, and temporal conditions into a single statement, often misleading retrievers to latch onto dominant entities while skipping intermediate steps. The Question Analyzer Agent mitigates this risk by prompting an LLM to explicitly break down the complex question into an ordered sequence of focused, unambiguous sub-questions. Each sub-question targets an isolated factual unit necessary for completing the overall reasoning chain. For example, for the query "Which painter who shared a house with Vincent van Gogh was married to a Danish ceramist?", the analyzer outputs sub-questions identifying who shared a house with Van Gogh and whom that person married. This decomposition provides downstream agents with explicit search targets, preventing the system from pursuing tangential candidates. Manual error analysis demonstrates that only 8% of failure cases originate from decomposition inaccuracies.

**2. Precision Selection: Aggressive Distractor Pruning**

Candidate passage pools retrieved from large corpora inevitably contain numerous surface-level distractors that derail the reader model and squander context tokens. The Selector Agent serves as an uncompromising precision filter with a high inclusion threshold. Prompted with the original question, all generated sub-questions, the candidate list, and the currently selected evidence set, the Selector is strictly instructed to eliminate any candidates that are clearly irrelevant to answering every sub-question. By retaining only those passages with explicit, direct evidential grounding, this agent dramatically purges distracting noise and shields the downstream reader from hallucinations and mid-context neglect. However, this aggressive pruning inherently risks discarding less obvious or bridging facts whose relevance only becomes apparent in conjunction with other passages.

**3. Recall Addition: Targeted Bridging Fact Recovery**

Overly strict precision filtering inevitably introduces false negatives, particularly in complex multi-hop scenarios where a reasoning step requires combining disparate pieces of evidence across documents. The Adder Agent acts as a recall-oriented counterpart to rectify these omissions. Operating with a global view of what the Selector has already retained, the Adder re-examines the unselected candidates specifically looking for missing pieces that bridge logical gaps between known facts and unresolved sub-questions. It identifies supplementary information, entity definitions, and implicit relationships that complement the selected set. By coupling the strict filter with a gentle recovery filter, PRISM recovers critical evidence overlooked by the Selector, while any extraneous items admitted by the Adder are subsequently re-audited in the next iteration.

### Refinement Loop and Answer Generation Protocol

The interaction between the Selector and Adder agents iterates for $N=3$ cycles. Sensitivity analysis confirms that the output evidence sets converge by the third iteration, yielding virtually identical selections in iterations 3 and 4 while maintaining a predictable budget of 8 LLM calls per query (1 decomposition + $3 \times 2$ refinement passes + 1 QA). Following convergence, the evidence items collected across iterations are merged and deduplicated. The resulting compact evidence set is provided alongside the original query to a zero-shot Answer Generator Agent instructed to output concise, factual answers strictly grounded in the provided context, completely free from task-specific fine-tuning or in-context demonstrations.

## Key Experimental Results

### Main Results

PRISM was evaluated on 500 representative instances from each of four standard multi-hop benchmarks: HotpotQA, 2WikiMultiHopQA, MuSiQue, and MultiHopRAG. Evaluation measures passage-level Precision and Recall (P/R) as well as end-to-end question answering Exact Match (EM) and token-level F1 scores using GPT-4o as the default backbone.

**Table 1: Main passage retrieval and end-to-end QA performance comparison across benchmarks**

| Dataset | Metric | Full Context (w/o retrieval) | IRCoT (Trivedi et al., 2023) | SETR-CoT & IRI (Lee et al., 2025a) | PRISM + QA (Ours) | Relative Gain vs Full Context |
|---|---|---|---|---|---|---|
| **HotpotQA** | Retrieval Recall (%) | - | 72.8 | - | **90.9** | +18.1% (vs IRCoT) |
| | QA EM / F1 | 44.18 / 58.28 | 49.30 / 60.70 | 39.16 / 40.49 | **54.20 / 66.96** | +10.02 / +8.68 |
| **2WikiMultiHopQA** | Retrieval Recall (%) | - | 90.7 | - | **91.1** | +0.4% (vs IRCoT) |
| | QA EM / F1 | 43.20 / 52.11 | **57.70 / 68.00** | 35.68 / 31.09 | 48.60 / 56.97 | +5.40 / +4.86 |
| **MuSiQue** | Retrieval Recall (%) | - | 57.1 | - | **83.2** | +26.1% (vs IRCoT) |
| | QA EM / F1 | 19.77 / 29.42 | 26.50 / 36.50 | 12.33 / 16.91 | **31.17 / 41.78** | +11.40 / +12.36 |
| **MultiHopRAG** | Retrieval Prec. / Rec. | - | - | 22.68 / 36.69 | **28.18 / 42.22** | +5.50 / +5.53 (vs SETR) |
| | QA Accuracy (%) | 44.37 | - | 47.14 | **49.16** | +4.79 |

*Note: On 2WikiMultiHopQA, IRCoT utilizes few-shot in-context demonstrations, whereas PRISM operates strictly in a zero-shot setting, substantially outperforming all non-demonstration baselines.*

**Table 2: MultiHopRAG retrieval performance on complex multi-hop news corpus**

| Method | Precision (%) | Recall (%) |
|---|---|---|
| BM25 (Robertson and Zaragoza, 2009) | 11.09 | 24.13 |
| bge-large-en-v1.5 (Xiao et al., 2023) | 16.12 | 32.32 |
| RankGPT (GPT-4o) (Sun et al., 2023) | 17.99 | 36.01 |
| SETR-CoT & IRI (Lee et al., 2025a) | 22.68 | 36.69 |
| **PRISM (Ours)** | **28.18** | **42.22** |

### Ablation Study

To isolate the contributions of the Question Analyzer and the complementary dynamics of the Selector and Adder, comprehensive ablations were conducted across three multi-hop benchmarks.

**Table 3: Ablation analysis across HotpotQA, 2WikiMultiHopQA, and MuSiQue**

| Variant | HotpotQA P/R (%) | HotpotQA #Pssg | 2Wiki P/R (%) | 2Wiki #Pssg | MuSiQue P/R (%) | MuSiQue #Pssg |
|---|---|---|---|---|---|---|
| **PRISM Full Model** | **83.0 / 90.9** | 2.67 | **83.2 / 91.1** | 2.74 | 47.7 / **83.2** | 6.15 |
| w/o Question Analyzer | 78.9 / 86.8 | 2.88 | 90.6 / 85.8 | 2.68 | 36.2 / 68.8 | 7.68 |
| w/o Adder (Selector Only) | 86.9 / 79.7 | 2.63 | 92.1 / 80.5 | 2.71 | 77.4 / 69.3 | 2.82 |
| w/o Adder (no-op Adder) | 87.9 / 80.0 | 2.62 | 92.3 / 80.5 | 2.72 | 78.2 / 67.7 | 2.84 |

### Key Findings

1. **The Adder agent is vital for preventing false-negative drop-off**: Removing the Adder (or replacing it with a no-op) leads to a severe drop in recall across all datasets (dropping from 90.9% to 79.7% on HotpotQA and 83.2% to 69.3% on MuSiQue). This demonstrates that aggressive precision filtering alone discards non-trivial bridging facts, which must be recovered through explicit recall-driven re-examination.
2. **Question decomposition is critical for deep reasoning chains**: On MuSiQue, which features 2–4 hop questions specifically constructed to minimize reasoning shortcuts, omitting the Question Analyzer reduces recall by 14.4 points (83.2% $\to$ 68.8%) while bloating the retained context to 7.68 passages, verifying that sub-questions are essential for navigating complex hop dependencies.
3. **Substantial token savings and latency reduction**: Compared to IRCoT on HotpotQA, PRISM cuts average token usage from 26k to 14k per query (a 46.2% reduction) and drops inference latency from 16.0s to 8.6s. Furthermore, it achieves a 73.3% reduction in context size delivered to the QA agent.
4. **Generalization across LLMs and hallucination mitigation**: The framework transfers seamlessly to Gemini-2.5-Flash-Lite and DeepSeek-Chat backends, maintaining recall above 83%–97%. Manual analysis of 100 sampled instances revealed that PRISM-retrieved contexts reduce unsupported answers from 37% to 24% on HotpotQA and 48% to 37% on MuSiQue compared to providing full uncurated candidate sets.

## Highlights & Insights

- **Explicit precision-recall decoupling**: Instead of forcing a single ranking prompt or metric to balance precision and recall simultaneously, PRISM introduces a game-theoretic dynamic between a strict gatekeeper (Selector) and a diligent auditor (Adder), enabling near-optimal convergence within three cycles.
- **Training-free parity with supervised and RL approaches**: Operating entirely at inference time with prompt engineering, PRISM achieves end-to-end QA results (e.g., 66.96 F1 on HotpotQA, 41.78 F1 on MuSiQue) that rival or exceed expensive fine-tuned systems like CoRAG and RL-trained search agents like O2-Searcher.
- **Robustness on multi-document enterprise RAG**: The performance leap on MultiHopRAG highlights PRISM's practical applicability to real-world knowledge corpora where supporting facts are scattered across heterogeneous news articles.

## Limitations & Future Work

- **Multi-call inference overhead**: While PRISM reduces overall token counts and latency relative to iterative CoT baselines, a fixed 3-iteration loop requires 8 LLM invocations per query, which may pose challenges for ultra-low-latency real-time applications. Developing dynamic early-stopping criteria could optimize call efficiency.
- **Dependence on initial candidate pool quality**: PRISM functions primarily as a set-selection and evidence-refinement mechanism over an existing candidate pool. If the first-stage retriever suffers from catastrophic misses over massive corpora, PRISM cannot retrieve facts that are completely absent from the initial candidates.
- **Sensitivity on highly connected entity-linking graphs**: On benchmarks like 2WikiMultiHopQA where broad entity neighborhoods provide auxiliary support, aggressive pruning slightly hinders downstream generation compared to few-shot recall-heavy baselines. Incorporating explicit graph-relational signals into the Adder could resolve this trade-off.

## Related Work & Insights

- **vs IRCoT (Trivedi et al., 2023)**: IRCoT relies on monotonic evidence accumulation guided by Chain-of-Thought reasoning, which progressively accumulates distractors; PRISM establishes a bidirectional balance of pruning and addition, achieving higher recall with 46% fewer tokens.
- **vs SetR (Lee et al., 2025a)**: While SetR pioneered set-wise document selection to replace independent passage ranking, it performs single-pass selection without recourse for false negatives; PRISM's iterative loop provides an explicit recovery mechanism via the Adder, yielding substantial gains on MultiHopRAG (+5.5 precision and recall).
- **vs CoRAG (Wang et al., 2025) and RECOMP (Xu et al., 2024)**: Whereas CoRAG and RECOMP require specialized supervised fine-tuning or custom compressor models, PRISM operates purely at inference time on off-the-shelf LLMs, ensuring portability and architecture independence.

## Rating

- Novelty: ⭐⭐⭐⭐ [Decoupling precision and recall into a symmetric multi-agent iterative loop offers an elegant and conceptually sound formulation]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across four multi-hop benchmarks, multiple LLM backends, sentence-level fact metrics, and granular error analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural organization, crisp motivation, and thorough exploration of efficiency and error modes]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, training-free, and high-efficiency blueprint for agentic RAG and complex knowledge retrieval systems]
