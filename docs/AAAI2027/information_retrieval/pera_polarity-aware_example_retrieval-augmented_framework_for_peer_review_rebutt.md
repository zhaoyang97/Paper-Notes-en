---
title: >-
  [Paper Note] PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation
description: >-
  [AAAI 2027][Information Retrieval & RAG][Peer Review] PERA retrieves historical rebuttals by score-change polarity and review context, improving BLEU across five backbones while leaving an evidence-validity gap relative to author responses.
tags:
  - AAAI 2027
  - Information Retrieval & RAG
  - Peer Review Rebuttals
  - Outcome Polarity
  - Hierarchical Retrieval
content_hash: 68082a3e7fba6bc1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt/) for clean math rendering, diagrams, and cross-venue search.

# PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10478](https://arxiv.org/abs/2612.10478)  
**Area**: Information Retrieval & RAG  
**Keywords**: peer review rebuttals, retrieval-augmented generation, outcome polarity, hierarchical retrieval  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt/](https://en.papernotes.org/AAAI2027/information_retrieval/pera_polarity-aware_example_retrieval-augmented_framework_for_peer_review_rebutt/)  

## TL;DR

PERA labels historical rebuttals by changes in review scores and retrieves them by score pattern, paper topic, and specific reviewer concerns; the resulting drafts improve BLEU across five backbones, but human raters still find their evidence considerably less valid than that in actual author responses.

## Background & Motivation

A rebuttal does not restate the abstract: it identifies which evidence answers each concern and what still needs clarification. Ordinary few-shot prompting supplies a model response, but a fixed exemplar may not suit the review at hand. Topic similarity is not enough either: two papers in the same area might receive questions about baseline fairness and notation, respectively. These questions call for different response structures.

Even when past reviewers raised similar concerns, not all responses are equally useful as examples. Public review records offer a signal available at scale: whether the same reviewer's score changed between the initial review and the final decision. A change does not establish that the reply caused it, but it does let the system separate examples by observed outcome and ask which ones are relevant to the current concern. **Core idea: retrieve historical rebuttals to similar concerns under comparable review conditions, then use the direction of score change to distinguish patterns to learn from and patterns to avoid.**

## Method

### Overall Architecture

The polarity-labeled example bank is built offline. At inference time, the target paper's metadata and initial reviews go through score pattern matching to narrow the candidate pool, followed by two-level semantic retrieval to find past papers with similar topics and reviews with similar concerns. Polarity-aware prompting presents those examples and the target inputs to a large language model (LLM), which drafts a rebuttal for author verification. Historical score changes are used only to build the bank; future scores for the target case are not part of generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    H["Historical reviews<br/>and rebuttals"] --> P["Polarity-Labeled<br/>Example Bank"]
    T["Target paper<br/>and initial reviews"] --> M["Score Pattern<br/>Matching"]
    P --> M
    M --> S["Two-Level<br/>Semantic Retrieval"]
    S --> G["Polarity-Aware<br/>Prompting"]
    T --> G
    G --> R["Rebuttal draft"]
```

### Key Designs

**1. Polarity-Labeled Example Bank: separate relevance from observed outcomes**

Semantic similarity indicates whether the concerns are alike, not whether the prior response is worth emulating. The authors collected public ICLR 2022–2025 records from OpenReview, with 26,082 papers and 102,397 reviews after cleaning. Only records with rebuttals receive polarity labels. For each review, the initial score is compared with the score recorded at the final decision: an increase is positive, a decrease is negative, and no change is zero. One paper can appear in multiple pools because different reviewers' scores need not move in the same direction.

A decrease and an unchanged judgment are distinct observations. An unchanged score does not prove a response was ineffective: for example, a high initial score may leave little room for an increase. The labels help select historical writing examples; they are not ground truth for response adequacy, and the system does not use them to predict how the target reviewer will revise their score.

**2. Score Pattern Matching: filter by review context before ranking by topic**

A threshold of $\tau=6$ divides a paper's reviews into accept-leaning and reject-leaning groups, and the system counts each group. This captures a paper-level score pattern; it neither labels an individual rebuttal's polarity nor predicts acceptance. With equal numbers of reviews, similarity depends on the difference in accept-leaning counts. When the counts of reviews differ, the prose describes a comparison of accept-leaning proportions. The cached text does not clearly render the second branch of Equation (2), so its exact formula is not reconstructed here.

The similarity threshold is applied separately to each polarity pool. Thus, even papers with nearly identical topics need not become examples if the historical paper's score pattern differs substantially from the target's. Conversely, falling back to proportions when reviewer counts differ can preserve comparable cases without demanding identical vote counts.

**3. Two-Level Semantic Retrieval: narrow from the research topic to an individual concern**

Within each polarity pool, PERA filters by score pattern, ranks papers by topic, and finally matches specific concerns using the weaknesses and questions in the reviews. At the paper level, it concatenates title, keywords, and abstract, encodes the text into a 1024-dimensional BGE-M3 vector, and keeps the top 100 papers per pool by cosine similarity. This limits the topical scope of the second search. At the review level, it encodes the reviewer's stated weaknesses and questions when available and falls back to the full review otherwise, so lengthy background or general assessments are less likely to obscure the issue that needs a reply.

The second search returns reviews and corresponding rebuttals, not another list of paper titles. Different reviews of the same target paper can therefore receive different examples. The main text reports review-level retrieval of the top $K_r=5$, whereas the Appendix E sensitivity analysis reports $K_r=50$ as optimal for DeepSeek-V3. The paper does not clearly establish whether the two values refer to different candidate depths, so they should not be combined into a single default.

**4. Polarity-Aware Prompting: examples provide response structure, not evidence about the target paper**

Each exemplar retains historical paper metadata, original review fields, and the author's rebuttal. The prompt places the task instruction first, followed by positive, negative, and zero-score-change examples, then the target input. Positive examples illustrate how to answer points individually and connect claims with evidence. Negative examples highlight patterns not to imitate, and zero-score-change examples offer a separate reference category with no observed improvement. Figure 2 illustrates a 3:1:1 prompt allocation, and generation uses a temperature of 0.3. The examples are supplied at inference time rather than used to fine-tune the model.

This setup separates how to organize a reply from which facts are available for the current paper. Numbers, experimental commitments, and conclusions from a historical reply do not transfer to the target paper. The reported system drafts a reply without a separate automatic fact-verification stage; authors still need to verify that the evidence exists.

### A Worked Example

Suppose a paper receives 2 accept-leaning and 2 reject-leaning initial reviews, and one reviewer questions whether baseline comparisons are fair. Score pattern matching first favors historical papers with a similar 2:2 configuration and can consider the same proportion, such as 1:1, if candidates are scarce. Paper-level retrieval narrows to similar tasks; review-level retrieval prioritizes concerns about consistent comparison settings over notation or phrasing concerns in the same field.

A positive example might show how to specify the data and compute budgets on both sides. A negative example might warn against calling a setting fair without explaining how it was checked. The draft uses that structure only: if the authors do not have the relevant comparison, it should identify the gap rather than borrow numbers from historical examples. This illustrates the mechanism; it is not an experimental observation from the paper.

## Key Experimental Results

### Main Results

The main ICLR test set holds out 10% of the positive pool and contains 1,824 samples after filtering. The authors report using the remaining positive examples and all negative and zero-score-change examples as the retrieval bank. Each baseline uses the same backbone as its PERA comparison. BLEU and ROUGE measure lexical overlap, and BERTScore measures semantic similarity to the reference. None of these metrics verifies factual claims in the response.

| Dataset | Backbone | Metric | Matched-backbone baseline | PERA |
|---|---|---|---:|---:|
| ICLR | GPT-4.1 | BLEU | 0.0252 | 0.0445 |
| ICLR | Gemini 2.5 Flash | BLEU | 0.0648 | 0.0693 |
| ICLR | Kimi K2 | BLEU | 0.0117 | 0.0273 |
| ICLR | DeepSeek-V3 | BLEU | 0.0122 | 0.0214 |
| ICLR | DeepSeek-R1 | BLEU | 0.0116 | 0.0161 |
| NeurIPS-500 | GPT-4.1 | BLEU | 0.0238 | 0.0389 |
| NeurIPS-500 | DeepSeek-V3 | BLEU | 0.0114 | 0.0189 |

These results come from Tables 2 and 3. Table 2 reports a 6.92% relative BLEU gain for Gemini 2.5 Flash, outside the 39.28%–132.84% range stated in the prose. GPT-4.1 has a BERTScore of 0.8610 in both conditions, so not every metric improved. The NeurIPS 2025 experiment retains one representative review per paper for 500 papers. All four automatic metrics improve on both backbones, but these cross-venue results do not replace human quality assessment.

### Ablation Study

| DeepSeek-V3 config | BLEU | ROUGE-2 | ROUGE-L | BERTScore |
|---|---:|---:|---:|---:|
| Full PERA | 0.0214 | 0.0746 | 0.1316 | 0.8559 |
| Only positive | 0.0213 | 0.0742 | 0.1317 | 0.8549 |
| Only negative and zero-score-change | 0.0196 | 0.0717 | 0.1293 | 0.8552 |
| Baseline | 0.0122 | 0.0656 | 0.1228 | 0.8538 |
| Fixed positive exemplar, same task instruction | 0.0213 | 0.0735 | 0.1310 | 0.8495 |
| Without score pattern matching | 0.0204 | 0.0731 | 0.1302 | 0.8539 |

In the DeepSeek-V3 ablation, using only positive examples yields 0.0213 BLEU, close to the full model's 0.0214; omitting score pattern matching gives 0.0204. The first four rows come from Table 6, and the last two from Appendix D, Table 12. Positive-only ROUGE-L is slightly higher than the full model's, but Table 6 prints its relative change as negative; the raw scores are preserved here without using that percentage to infer direction. The negative-and-zero condition improves on the baseline but cannot isolate the contribution of either category.

### Key Findings

- In the criteria-guided pairwise judgment in Table 1, GPT-5.2 identifies the positive example in 68.67% of random pairs and 75.33% of retrieval-matched pairs. This measures discrimination of historical labels, not whether a generated reply changes a score. The main text says the contrasting example can be negative or zero-score-change, whereas Appendix B.3 describes positive–negative pairs specifically. The table cannot establish how well positive and zero-score-change examples can be distinguished on their own.
- The model judges in Table 5 rate response completeness, logical rebuttal strength, evidence validity, academic dialogue appropriateness, and balance between disciplinary consensus and innovation on a 10-point scale. The last criterion asks whether a response is grounded in accepted disciplinary knowledge while making the work's novel contribution clear. The five criteria assess the quality of the response as presented, not subsequent acceptance rates.
- Three human annotators assessed all three response types on the same 1,824 items. In Table 4, logical rebuttal strength is 6.961 for real author responses, 7.995 for PERA, and 4.188 for the baseline. Evidence validity is 9.143, 5.558, and 2.440, respectively. A better-organized argument is not equivalent to providing the firsthand evidence available to the authors.

## Highlights & Insights

- The score pattern is a paper-level condition, whereas the score change is a review-level label. Keeping these separate allows the system to compare review contexts while assigning distinct exemplary roles to responses with different outcomes within the same paper.
- The fixed-positive comparison is closer than the no-retrieval baseline to PERA's intended question: does dynamic selection help, rather than merely including an example in the prompt? However, it uses one fixed positive exemplar and does not jointly match exemplar count and polarity allocation.

## Limitations & Future Work

- Score revisions may reflect paper quality, other reviewers' views, and room to move from the initial score. They are not causal labels for response effectiveness. A paper- and year-disjoint test could stratify cases by initial score and compare polarities under a matched exemplar budget.
- The main ICLR test holds out only historical positives, and the NeurIPS study uses only two backbones and automatic metrics. Additional human comparisons across venues and historical outcomes could separate writing quality, evidence verifiability, and real-world usefulness.
- A draft could be required to link evidential claims to author-provided passages, tables, or confirmed supplementary results, marking gaps explicitly where no source exists. Historical examples cannot replace sources, and the draft should not be submitted automatically.

## Related Work & Insights

- **vs APE (Cheng et al., 2020)**: APE extracts argument pairs from reviews and rebuttals; PERA retrieves other papers' reviews and rebuttals as examples for generating a target response. The pairing approach could help verify that a draft addresses the questions raised in the current review.
- **vs NLPeer (Dycke et al., 2023)**: NLPeer provides resources for computational research on peer review; PERA focuses on organizing and selecting examples by historical outcomes rather than introducing a general evaluation benchmark.

## Rating

- Novelty: 4/5. Outcome-based pools and dynamic retrieval for individual reviewer concerns form a distinctive combination.
- Experimental Thoroughness: 4/5. Multiple backbones, human evaluation, and retrieval ablations are included, but cross-venue evidence is limited.
- Writing Quality: 3/5. The pipeline and comparisons are clear, but some reported percentages and retrieval depths are inconsistent.
- Value: 4/5. The method is useful for organizing drafts and shows where evidence still needs human verification.
