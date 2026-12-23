---
title: >-
  [Paper Note] Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?
description: >-
  [AAAI 2027][Multimodal VLM][Visual RAG] ECF probes first-step answer-block entropy against a matched blank and uses retrieval rank to admit additional visual evidence before denoising.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Visual RAG
  - Diffusion language models
  - Evidence admission
content_hash: deb8282ec0de79e4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif/) for clean math rendering, diagrams, and cross-venue search.

# Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?

**Conference**: AAAI 2027 (Main Technical Track acceptance is author-reported and not independently verified)  
**arXiv**: [2608.07006](https://arxiv.org/abs/2608.07006)  
**Code**: [https://github.com/wjkuser/ECF](https://github.com/wjkuser/ECF)  
**Area**: Information Retrieval & RAG  
**Keywords**: visual retrieval-augmented generation, diffusion language models, evidence admission, source coherence  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif/](https://en.papernotes.org/AAAI2027/information_retrieval/does_more_retrieved_evidence_help_visual_retrieval-augmented_generation_with_dif/)  

## TL;DR

A larger retrieval pool improves answer-page recall, but passing every candidate to a diffusion language model can hurt accuracy; ECF screens evidence using first-step answer-block entropy against a matched blank and retrieval rank, beating the strongest fixed top-k setting per model–dataset pair by 2.62 percentage points on average across three models and five benchmarks.

## Background & Motivation

Visual retrieval-augmented generation (RAG) retrieves page images directly, preserving cues such as chart axes, table structure, and text layout. But retrieving the answer page does not guarantee clean evidence for the generator: a page can contain unrelated material, and another highly ranked page can answer a question about a different entity using nearly the same layout. A larger pool helps recover pages missed by retrieval, but feeding every added page to the generator also creates more interference.

Diffusion language models (DLMs) can predict several unrevealed answer positions from the same masked state. If two pages support different coherent answers, a position-wise proposal can take part of each and form an answer supported by neither. This can happen even when each position's marginal probabilities are accurate: the failure is to preserve a source choice across positions, not necessarily to read the wrong page at a particular position. Since the first forward pass exposes distributions at multiple positions before committing an answer, screening need not wait for complete candidate answers.

**Core idea: separate the size of the retrieval pool from the size of the generation context, and use the target DLM's first-step entropy difference between a real candidate and a same-size blank to decide whether to admit another image.**

## Method

### Overall Architecture

Given a question and a page corpus, multi-granularity evidence construction retains full pages and, on selected datasets, adds layout-derived slices. A VisRAG-style retriever then produces a ranked pool. ECF probes candidates below rank one with blank-controlled entropy probing and uses rank-prior admission to decide whether to keep only the first candidate or add a companion. The default admits at most two images; the probes commit no answer tokens, and only the selected context goes through full denoising to produce a short text answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Page corpus"] --> B["Multi-granularity<br/>evidence construction"]
    B --> C["Ranked retrieval"]
    Q["Question"] --> C
    C --> D["Blank-controlled<br/>entropy probing"]
    D --> E["Rank-prior admission"]
    E --> F["Full denoising and short answer"]
```

### Key Designs

**1. Multi-granularity evidence construction: reduce irrelevant content within candidates**

DocVQA, InfoVQA, and TATDQA index both full pages and layout-derived slices; ChartQA and InfoChartQA use the original images without slicing. Appendix C uses the surya-ocr layout predictor to detect regions and pads their boxes by 8 pixels. Regions covering less than 3% of the page or with a side shorter than 96 pixels are merged with their nearest region, and further merging leaves at most 3 regions. A page therefore contributes at most 4 candidate images. Full pages preserve relationships across regions, while slices let the question retrieve a small part of a dense page directly. Slicing happens when building the corpus, not after the model reads the question; it targets noise within an image and does not replace admission across images.

**2. Blank-controlled entropy probing: measure a candidate's effect before committing the first answer token**

Why examine the whole answer block? Section 3.3 gives a restricted two-source model: suppose the correct and conflicting pages support answers that differ at $r$ positions, all conflict positions should share one source choice, and the competing source has probability $\epsilon$. Multiplying source choices across the conflict positions, even with exact single-position marginals, assigns probability to hybrid answers supported by neither page:

$$
\Phi_r(\epsilon)=1-(1-\epsilon)^r-\epsilon^r.
$$

At fixed $\epsilon$, there is no hybrid for $r=1$, and the hybrid mass strictly increases thereafter. If only the correct source is accepted, an exact chain factorization picks a source first and then follows it, giving risk $\epsilon$. The independent proposal succeeds only if every position selects the correct source, giving risk $1-(1-\epsilon)^r$. This comparison isolates dependence loss: it does not imply that actual autoregressive models are always correct, and it is not a theorem about full-vocabulary or final multi-step generation. Appendix F further shows that a single update touching at most one conflict position produces no hybrid mass in that proposal.

In the actual probe, ECF holds the first candidate $c_1$ fixed and runs one first-step forward pass with the real candidate in the second image slot and one with a white image of the same dimensions. It computes Shannon entropy over the full vocabulary at each masked answer position, then uses $\alpha_m=\exp(-\lambda m)/\sum_{j=1}^{M}\exp(-\lambda j)$ to form the weighted mean $H$. Here $M$ is the answer-block length and $\lambda=0.5$, so earlier positions receive greater weight. Looking only at the first position can mistake confidence in a standard prefix or format for confidence in the answer. The blank preserves the image count and token layout without adding the semantics of another real page, making it a better-matched reference than the one-image context.

$$
G_i=H(q,(c_1,\operatorname{blank}(c_i)))-H(q,(c_1,c_i)).
$$

$G_i>0$ only says that the real image yields lower block entropy than its matched blank. Proposition 3 in Section 4.2 additionally requires both contexts to share conflict positions, source-token pairs, and weights, have equal residual entropy outside the restricted source process, and assign at least as much probability to the correct source as to the competing source. Under those local conditions and $r\ge 2$, positive gain is equivalent to reductions in competing-source mass, hybrid mass, and first-step sampling error risk. Appendix F gives a sufficient guarantee when $G_i>\delta$ if the absolute residual difference is only known to be bounded by $\delta$. Matched geometry does not guarantee equal residuals, and low entropy can reflect confidence in the wrong page.

**3. Rank-prior admission: treat rank two as the default expansion, not as an equal among candidates**

ECF always retains the top-ranked $c_1$ and considers a companion only if the second-ranked candidate's matched-blank gain is strictly positive. If no second candidate exists or $G_2\le 0$, it returns the first candidate without trying lower ranks. Once rank two passes the gate, it is the default companion. A lower-ranked candidate can replace it only if its gain exceeds the current best and the block entropy with its real image is lower than with $c_1$ alone. Ties favor the higher rank. Rank two itself need not pass the comparison against the one-image context, so this policy is not a simple sort by entropy gain.

The rule uses retrieval order rather than raw retriever scores. With a pool of size $k\ge 2$ and reuse of the real-pair entropy, it requires at most $2k-1$ first-step forward probes and one full answer generation; it can stop early if rank two is rejected. It neither trains a new selector nor changes the backend's native denoising schedule. Within each backend, probing and generation use the same 8-token answer region, but LLaDA2.0-Uni uses 32 denoising updates, while LLaDA-V and Dream-VL each use 8 steps (Appendix A).

### A Worked Example

Consider a document question whose first candidate is a full page, whose second is another page with a similar layout, and whose third is a table slice. If the real pair at rank two does not have lower entropy than its blank pair, the algorithm answers using the first candidate alone, even if the third would have helped. If rank two passes, the third must both provide a larger blank-controlled gain than the current companion and lower the block entropy relative to the first image alone to enter the final context. Blank images are used only for probing and never enter final generation. This example illustrates the flow; it is not an experimental case from the paper.

## Key Experimental Results

### Main Results

Table 3 uses a unified relaxed answer-matching rule rather than pooling the datasets' official scores. When available, 2,500 questions are sampled per benchmark from the test split and each configuration is evaluated once on its fixed subset. Text answers use exact or constrained substring matching, while numbers use exact or bounded edit-distance matching (Appendices A and B). The table shows macro-average accuracy (%) over the five benchmarks. Fixed inputs use full pages; ECF uses $k=3$ and additionally indexes slices on the three dense-document benchmarks.

| Backend | Fixed top-1 | Fixed top-2 | Fixed top-3 | ECF |
|---|---:|---:|---:|---:|
| LLaDA2.0-Uni | 23.90 | 23.22 | 21.47 | 30.11 |
| LLaDA-V | 19.69 | 13.77 | 10.14 | 21.22 |
| Dream-VL | 30.27 | 32.41 | 31.45 | 33.58 |

ECF has the highest macro-average on each backend and beats every fixed top-k setting in 10 of the 15 model–dataset pairs. Choosing the strongest fixed setting separately for each pair yields an average gain of +2.62 percentage points; this is not calculated from the best macro-average in each row. With LLaDA2.0-Uni, ECF beats the strongest training-free alternative per dataset by 2.37 percentage points on average in Table 2, but trails UOVES on DocVQA (36.72% vs. 37.16%). Of the five paired comparisons in Appendix I, Table S11, only InfoVQA and TATDQA are significant after Holm correction. These baselines use full pages, so the entire gain cannot be attributed to the admission policy.

### Ablation Study

Figure 5 and Appendix E, Table S1: slicing and admission ablation with LLaDA2.0-Uni on three dense-document tasks (accuracy in %, gains in percentage points).

| Candidate corpus | Admission rule | DocVQA | InfoVQA | TATDQA | Macro-average | vs. full-page top-1 |
|---|---|---:|---:|---:|---:|---:|
| Full pages | Fixed top-1 | 27.32 | 30.20 | 11.60 | 23.04 | 0.00 |
| Full pages and slices | Fixed top-1 | 28.72 | 36.04 | 16.12 | 26.96 | +3.92 |
| Full pages | ECF admission | 35.52 | 35.08 | 10.60 | 27.07 | +4.03 |
| Full pages and slices | ECF admission | 36.72 | 42.60 | 18.96 | 32.76 | +9.72 |

Slicing and admission separately improve the macro-average, but admission alone does not help every task: on full-page TATDQA it falls below fixed top-1. Holding the full-page-plus-slice corpus fixed, ECF still beats the strongest fixed top-k by 2.96, 4.00, and 1.72 percentage points on the three document tasks, respectively (Table S2). Yet adding slices also lets UOVES overtake ECF on all three tasks and Answer-UQ overtake it on InfoVQA and TATDQA (Table S10). The two controls answer different questions: the former isolates fixed input versus selective admission, and the latter shows that a system-level gain does not imply that its selector beats every alternative.

### Key Findings

- Source conflict is visible before denoising: in naturally retrieved ChartQA cases, adding a conflicting page lowers first-step answer-block accuracy from 65.0% to 41.1% and produces the largest Jensen–Shannon divergence from the correct-only first-step distribution (Section 3.4, Figure 2). The first-step score uses an answer assembled from the 8 per-position argmax tokens; it is not final-answer accuracy.
- In a same-weight controlled comparison, LLaDA's parallel proposal assigns restricted hybrid masses of 0.3017 and 0.5842 at conflict widths 2 and 4, while the source-conditioned sequential proposal gives 0.1530 and 0.2574 (Table 1). In the free-generation test in Appendix G, 11 of 48 conditions with at least two conflict positions yield hybrids. Committing one token per update also produces 11 hybrids, so changing commit order alone need not remove conflict from the masked conditionals.
- Candidate availability is not evidence usage. Recall@k requires an answer page in the candidate pool; answer-page usage requires one in the admitted context. Slices are counted by parent page, so neither metric checks that a given slice contains the answer. With a two-image cap and pool sizes from 3 to 5, LLaDA2.0-Uni records macro-average accuracies of 30.11%, 30.19%, and 30.32%, but not every dataset improves monotonically (Tables 4 and 5, Appendix D).

## Highlights & Insights

- Separating retrieval budget from generation exposure explains how recall can rise while accuracy falls. Reporting coverage, actual exposure, and answer correctness separately is more informative than reporting the final score alone.
- The geometry-matched control changes the question from whether adding an image makes the model more confident to whether real content in the same slot is more helpful than a blank. The probe better matches the context in which the candidate would be used without generating a complete candidate answer.
- The rank prior has measurable trade-offs. On ChartQA at $k=3$, direct maximum-gain selection yields higher answer-page usage (40.28% vs. 39.60%) but lower accuracy (30.08% vs. 31.12%, Table S3). Maximizing coverage is not a substitute for validating generation quality.

## Limitations & Future Work

- The theory describes only a restricted two-source process at the first step. A white blank does not guarantee the conditions of Proposition 3. Practical evaluation should pay particular attention to wrong top-ranked evidence, additional evidence that can correct it, and lower entropy pointing to a wrong source.
- Default admission retains the first candidate and skips later ranks when the second fails, so useful low-ranked evidence can be missed. Future evaluations could stratify examples by first-candidate quality and whether complementary information across pages is needed, rather than choosing a gate based on one aggregate score.
- Larger pools incur linear probe cost. On an H200, ECF is faster than fixed top-3 on all three backends, but LLaDA2.0-Uni is slower than fixed top-2 (3.63 s vs. 3.17 s; Appendix J, Table S12). It is therefore not uniformly faster than top-2. Separately, the admission-cap study in Appendix E gives 30.18% for five candidates with a two-image cap, while main Table 5 gives 30.32% for the default five-candidate setting. The source does not explain the difference between these aggregates, so they should be cited separately.

## Related Work & Insights

- **vs VisRAG and RegionRAG**: VisRAG-style retrieval finds images, while RegionRAG focuses on aligning questions with regions. This paper uses full pages plus slices to expand the available granularity, but its main mechanism decides which already ranked images should enter the generation context together.
- **vs UOVES and Answer-UQ**: UOVES uses a surrogate to assess each image independently and then selects a fixed number. Answer-UQ generates an answer for each candidate and chooses by mean token entropy at commitment. ECF instead probes pairs with the target model given the first image and can decline to expand.
- **vs SPREAD and SARDI**: The former changes token reveal order with fixed evidence, while the latter refreshes the retrieval context using tentative answers. ECF changes the evidence combination before denoising rather than changing the update rule during generation.

## Rating

- Novelty: 4/5. Connects two-source dependence loss to evidence admission that can be performed at the first step.
- Experimental Thoroughness: 4/5. Includes cross-backend comparisons, same-corpus controls, and mechanism validation, though the strongest alternatives do not share the same corpus in every main-table comparison.
- Writing Quality: 4/5. Delimits local theory from actual generation clearly, though the efficiency and admission-cap summaries need to be read alongside the appendices.
- Value: 4/5. Directly informs how to configure retrieval depth and final image count separately in visual DLM-RAG.
