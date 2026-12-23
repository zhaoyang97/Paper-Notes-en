---
title: >-
  [Paper Note] Concise and Sufficient Sub-Sentence Citations for
  Retrieval-Augmented Generation
description: >-
  [EMNLP 2026][Information Retrieval & RAG][Sub-Sentence Citation] Proposes
  concise and sufficient sub-sentence citations for RAG QA, developing a
  double-annotated benchmark, evaluator-filtered synthetic data augmentation,
  and two-stage fine-tuning to cut verification overhead while boosting citation
  F1 to 80.46.
tags:
  - EMNLP 2026
  - Information Retrieval & RAG
  - Retrieval-Augmented Generation
  - Sub-Sentence Citation
  - Fact Verification
date: 2026-11-10
content_hash: 195d8e6b558c674d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/information_retrieval/concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/information_retrieval/concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat/) for clean math rendering, diagrams, and cross-venue search.

# Concise and Sufficient Sub-Sentence Citations for Retrieval-Augmented Generation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1082/)  
**Code**: [https://github.com/chen-kkk/cs-citation](https://github.com/chen-kkk/cs-citation)  
**Area**: Information Retrieval & RAG  
**Keywords**: Retrieval-Augmented Generation, Sub-Sentence Citations, Evidence Alignment, Citation Sufficiency, Data Augmentation  
**Web**: [https://en.papernotes.org/EMNLP2026/information_retrieval/concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat/](https://en.papernotes.org/EMNLP2026/information_retrieval/concise_and_sufficient_sub_sentence_citations_for_retrieval_augmented_generat/)  

## TL;DR
Addressing the cognitive burden of verbose sentence-level citations and incomplete keyword-level attributions in RAG systems, this paper formulates concise and sufficient sub-sentence citation generation, constructs a double-annotated benchmark, and proposes an evaluator-filtered synthetic data augmentation framework with two-stage fine-tuning that boosts citation F1 to 80.46 while significantly cutting user verification time.

## Background & Motivation
Retrieval-augmented generation (RAG) significantly mitigates hallucination issues in large language models by conditioning generation on external retrieved documents. To verify model responses and diagnose unsupported claims, existing systems such as ALCE, LongCite, and ReClaim generate citations linking outputs to supporting evidence. However, existing citation mechanisms predominantly operate at coarse granularities such as paragraphs, fixed-size chunks, or full sentences. For users seeking rapid verification, a complete cited sentence frequently includes non-essential background clauses, modifiers, or tangential descriptions, requiring users to expend substantial cognitive effort filtering out distracting context.

The core tension lies in the structural trade-off between citation conciseness and evidentiary sufficiency. Narrowly cropping citations to minimal keyword phrases or relying on post-hoc token attribution (e.g., ContextCite, RAG-Ex) frequently produces fragmented snippets that lack critical contextual referents—such as pronouns, implicit subjects, or governing clauses—rendering the isolated evidence ambiguous and incapable of independently verifying the claim. Conversely, retaining complete sentences to guarantee self-containment inevitably re-introduces significant irrelevant material. This persistent conflict between fragmented under-citation and verbose over-citation represents a fundamental bottleneck in user-facing answer verification.

This paper tackles this bottleneck by redefining the foundational unit of citation: moving beyond fixed sentence boundaries to extract minimal, self-contained, and naturally readable sub-sentence spans that explicitly retain antecedent entities when necessary. **Core idea: formulate sub-sentence citation principles balancing conciseness, sufficiency, and readability, construct a high-agreement double-annotated benchmark, and deploy an evaluator-filtered synthetic data augmentation pipeline with two-stage fine-tuning to teach LLMs to generate minimal and self-contained evidence spans.**

## Method

### Overall Architecture
The framework formulates the task of sub-sentence citation generation for question answering: given a user question $q$ and retrieved context $C$, the model simultaneously generates an answer $a$ and an exact set of supporting sub-sentence evidence spans $E = \{e_1, e_2, \dots, e_m\}$ copied from $C$. The overall pipeline proceeds through four coordinated stages: establishing rigorous human annotation guidelines to construct a double-annotated gold benchmark categorized into three citation types; fine-tuning an initial model on human data to generate synthetic candidate citations over a broad unlabeled QA pool; passing synthetic candidates through a dual-stage quality control funnel combining deterministic rule checks and multi-dimensional LLM evaluator scoring; and executing two-stage fine-tuning (synthetic pre-training followed by human calibration) on open-source LLMs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Question and Retrieved Context"] --> B["Three-Type Sub-Sentence Benchmark Construction<br/>Double annotation and strict agreement filtering"]
    B --> C["Candidate Synthetic Annotation Generation<br/>LLM annotator fine-tuned on human data"]
    C --> D["Two-Stage Quality Control and Filtering<br/>Deterministic rule filtering + evaluator scoring"]
    D --> E["Two-Stage Fine-Tuning Generator Training<br/>Synthetic pre-training + manual data refinement"]
    E --> F["Output: Answer and Minimal Self-Contained Citations"]
```

### Key Designs

**1. Three-Type Sub-Sentence Benchmark Construction: Eliminating Coarse Verbosity and Semantic Incompleteness**

To resolve the deficiency of full-sentence redundancy and isolated keyword fragmentation, the benchmark establishes three explicit criteria: sufficiency (the evidence must verify the answer independently without external context, preserving necessary subjects or antecedents), conciseness (excluding clauses, examples, or modifiers not required for verification), and readability (preserving natural phrase boundaries rather than scattered tokens). Candidate instances drawn from XOR QA, SQuAD, and HotpotQA are annotated independently by two annotators under a double-blind protocol, achieving 95% inter-annotator agreement; ambiguous instances with span discrepancies are strictly discarded. The resulting 2,000 instances (1K train / 1K test) are partitioned into three distinct linguistic structures: Type-1 (20%), where the entire sentence is already concise and sufficient; Type-2 (30%), where irrelevant clauses are stripped to isolate the core answer-bearing sub-sentence; and Type-3 (50%), where the answer clause contains pronouns or implicit subjects, requiring explicit concatenation with antecedent spans or multiple supporting fragments to achieve self-containment.

**2. Candidate Synthetic Annotation Generation: Overcoming Data Scarcity and Syntactic Bottlenecks**

Because manual sub-sentence span annotation is labor-intensive and costly, training directly on small-scale human sets risks poor generalization across diverse discourse structures. This design fine-tunes an open-source LLM annotator on the 1K human training set and applies it to an expansive unlabeled open-domain QA pool. The generator ingests question-context pairs and outputs structured JSON predictions containing the candidate answer along with line-indexed supporting facts. This scales training supervision to 10K instances, introducing widespread variations in antecedent attachment, multi-hop fragment combination, and non-essential clause pruning.

**3. Two-Stage Quality Control and Filtering: Suppressing Synthetic Hallucinations and Span Drift**

Unfiltered synthetic data inevitably contains invalid output formatting, incorrect answers, hallucinated spans, or excessive lengths. The framework introduces a cascading verification funnel. The first tier performs rule-based validation checking JSON integrity, answer consistency via fuzzy matching against reference targets (requiring exact match, containment, or similarity $\ge 0.85$), exact span presence in context, and citation length ratio $r = L_c / L_x$ (penalizing $r > 0.60$ or citation counts $> 5$). Instances passing rule score $s_h \ge 0.50$ proceed to the second tier, where a dedicated evaluator model assigns integer ratings across factual fidelity $f_f$, answer correctness $f_a$, sufficiency $f_s$, conciseness $f_c$, coherence $f_r$, and overall score $f_o$ (normalized to $[0, 1]$):

$$s_e = 0.25f_f + 0.25f_a + 0.20f_s + 0.15f_c + 0.05f_r + 0.10f_o$$

The final composite quality score is formulated as:

$$S = 100 \times (0.40s_h + 0.60s_e)$$

Only instances satisfying $S \ge 80$ are retained, filtering out structural noise while preserving high-quality synthetic supervision.

**4. Two-Stage Fine-Tuning Generator Training: Decoupling Structural Learning from Standard Calibration**

Directly pooling noisy synthetic instances with gold manual data into a single-stage training mixture dilutes the fine-grained boundary standards established by human annotators. This design decouples learning into a two-stage fine-tuning curriculum: the model is first pre-trained on 10K evaluator-filtered synthetic instances to acquire broad syntactic extraction capabilities and format adherence, parameterized via LoRA ($r=8, \alpha=32$ with LoRA+ setting B-matrix learning rate ratio to 16). Subsequently, the model undergoes precision refinement on the 1K human-annotated dataset, aligning span boundaries strictly with human standards of sufficiency, conciseness, and natural phrase termination.

### A Worked Example
Consider a representative Type-3 historical query:
- **Question**: "When was the Colosseum completed?"
- **Retrieved Context**: "Line 0: The Colosseum in Rome could hold 50,000–80,000 spectators. Line 1: Completed in 80 AD under Emperor Titus, it hosted gladiatorial contests and public spectacles."
- **Standard Sentence-Level Citation**: Extracts entire Line 1 (over 100 characters, containing irrelevant details about gladiatorial spectacles, while the pronoun "it" lacks an explicit local referent).
- **Isolated Keyword Attribution**: Extracts merely "in 80 AD" (identifies the temporal expression but fails to identify what was completed).
- **Sub-Sentence Output**: Generates two coordinated spans: `[["The Colosseum in Rome", 0], ["Completed in 80 AD", 1]]`. In deployment, the system applies a two-level highlighting interface: the full supporting sentences are lightly shaded to provide orienting macro-context, while the extracted sub-sentence spans are prominently highlighted, enabling instant, verified comprehension without extraneous reading.

### Loss & Training
Both training stages utilize standard autoregressive sequence cross-entropy loss over structured JSON targets specifying `answer` and `supporting_facts` tuples. Models are optimized using AdamW with an initial learning rate of $5 \times 10^{-5}$ and a cosine decay schedule, trained for 4 epochs with gradient clipping at maximum norm 1.0. Experiments leverage bf16 mixed precision, per-GPU batch size 2, and 8 gradient accumulation steps, applied uniformly across Llama-3.1-8B, Qwen2.5-7B, and GLM-4-9B.

## Key Experimental Results

### Main Results
Evaluation is conducted on the 1K human-annotated test set using Precision (P), Recall (R), and Citation F1 computed from line-aligned character 3-gram best-match overlap, alongside ROUGE-L, BLEU, and average Citation Length (CL, non-space characters). The method is benchmarked against zero-shot base models, single-source fine-tuning configurations, competitive attribution and citation baselines (LongCite, ALCE, RAG-Ex 2.0, ContextCite, LAQuer), and few-shot prompting models.

| Model / Method | Strategy / Data Setup | Recall | Precision | Citation F1 | ROUGE-L | BLEU | Citation Length (CL) ↓ |
|---|---|---|---|---|---|---|---|
| **Llama-3.1-8B** | Base (Zero-shot) | 26.85 | 18.09 | 20.61 | 58.49 | 43.87 | 142.21 |
| Llama-3.1-8B | Synthetic Only (10K) | 77.81 | 79.33 | 77.86 | 86.40 | 78.35 | 69.15 |
| Llama-3.1-8B | Manual Only (0.5K) | 75.28 | 76.13 | 74.84 | 85.51 | 77.68 | 70.07 |
| Llama-3.1-8B | Manual Only (1K) | 77.23 | 78.50 | 77.15 | 86.26 | 77.97 | 67.56 |
| Llama-3.1-8B | Full Method (10K+0.5K) | 78.10 | 78.30 | 77.53 | 86.17 | 77.90 | 65.12 |
| Llama-3.1-8B | **Full Method (10K+1K)** | **81.20** | **80.98** | **80.46** | **87.75** | **80.72** | **66.72** |
| **Qwen2.5-7B** | Base (Zero-shot) | 27.57 | 28.71 | 27.89 | 63.83 | 50.09 | 137.07 |
| Qwen2.5-7B | Synthetic Only (10K) | 77.80 | 79.17 | 77.67 | 86.28 | 78.23 | 68.30 |
| Qwen2.5-7B | Manual Only (1K) | 75.46 | 75.55 | 74.74 | 84.95 | 76.75 | 70.05 |
| Qwen2.5-7B | **Full Method (10K+1K)** | **78.58** | **77.46** | **77.81** | **86.01** | **77.64** | **67.52** |
| **GLM-4-9B** | Base (Zero-shot) | 34.47 | 35.77 | 34.74 | 59.63 | 47.81 | 128.32 |
| GLM-4-9B | Synthetic Only (10K) | 73.91 | 74.76 | 73.70 | 83.58 | 75.38 | 75.20 |
| GLM-4-9B | Manual Only (1K) | 71.42 | 72.57 | 71.99 | 82.45 | 73.44 | 73.74 |
| GLM-4-9B | **Full Method (10K+1K)** | **74.23** | **73.58** | **73.90** | **83.45** | **75.57** | **71.12** |
| **Baselines** | LongCite-Llama-3.1-8B | – | – | 45.29 | – | – | 248.96 |
| Baselines | ALCE | – | – | 52.46 | – | – | – |
| Baselines | ContextCite | – | – | 47.70 | – | – | 143.28 |
| Baselines | LAQuer | – | – | 70.04 | – | – | **58.97** |
| Baselines | LongCite + GPT-4o refine | – | – | 53.61 | – | – | 73.86 |
| Baselines | GPT-4o Few-shot (10-shot) | – | – | 65.26 | – | – | – |
| Baselines | GPT-5.4 prompting | – | – | 67.42 | – | – | 70.60 |

### Ablation Study
Ablations validate the critical necessity of evaluator-based filtering, compare two-stage training against mixed training, assess performance across fine-grained citation types, and conduct human verification time studies.

| Module / Evaluation Aspect | Configuration | Citation F1 | Citation Length (CL) ↓ | Key Observation |
|---|---|---|---|---|
| **Evaluator Filtering Impact** | Manual Only 1K | 77.15 | 67.56 | Clean baseline on gold human data |
| (Llama-3.1-8B backbone) | Synthetic 10K w/o filtering | 73.24 | – | Unfiltered synthetic noise degrades performance below Manual Only |
| | Synthetic 10K w/ evaluator filtering | 77.86 | 69.15 | Filtering eliminates noise and outperforms pure human supervision |
| | **Synthetic 10K w/ filter + Manual 1K** | **80.46** | **66.72** | Two-stage synergy attains optimal F1 and compact length |
| **Training Regimen Comparison** | 1K Manual Only | 77.15 | 67.56 | Human data baseline |
| (1K Manual setting) | 10K Synthetic + 1K Manual Shuffled | 78.35 | – | Single-stage mixing dilutes human calibration gradients |
| | **Two-Stage Fine-Tuning** | **80.46** | **66.72** | Sequential pre-training + refinement yields +2.11 F1 gain |
| **Type-wise Performance** | Type-1 (Sentence concise/sufficient, 176) | 88.40 | 79.94 | Full sentences preserved; lowest extraction complexity |
| (Full Method test) | Type-2 (Irrelevant context pruned, 305) | 79.94 | 62.64 | Successfully removes non-essential clauses; short CL |
| | Type-3 (Antecedent / multi-span, 519) | 66.91 | 67.23 | Major bottleneck; accounts for the majority of residual errors |
| **Human Verification Study** | ContextCite (100 sampled instances) | Suf: 60.0% / Con: 33.0% | Time: 23.5 min | Severe token fragmentation leads to highest reading latency |
| (Sufficiency / Conciseness / Readability) | LAQuer (100 sampled instances) | Suf: 75.0% / Con: 70.5% | Time: 16.5 min | Overly aggressive pruning omits referents, lowering sufficiency |
| | **Ours (100 sampled instances)** | **Suf: 84.5% / Con: 78.0%** | **Time: 13.9 min** | Readability reaches 81.5%, cutting verification time by 40.8% |

### Key Findings
- **Quality control is indispensable for synthetic attribution**: Training on unfiltered synthetic annotations causes Citation F1 to plunge from 77.15 to 73.24, showing that noisy boundaries actively confuse the model. Applying the multi-dimensional evaluator filter reverses this, elevating F1 to 77.86.
- **Two-stage sequencing prevents gradient dilution**: Direct data mixing achieves only 78.35 F1, whereas pre-training on 10K filtered synthetic data followed by human calibration reaches 80.46 F1, demonstrating the importance of separating structural feature learning from fine-grained calibration.
- **Type-3 instances represent the primary frontier**: Type-3 spans constitute 51.9% of the benchmark, and their F1 (66.91) lags substantially behind Type-1 (88.40), confirming that the central challenge in fine-grained citation is contextual antecedent restoration rather than simple clause pruning.
- **Robust out-of-domain and noisy context transfer**: When contexts are expanded with noise up to 500 and 1,000 words, the model sustains 78.26 and 76.49 F1. On zero-shot transfer to ASQA and ELI5, it achieves 41.82 and 42.44 F1 with concise lengths of 36.11 and 47.93 CL, consistently outperforming LAQuer and ContextCite.

## Highlights & Insights
- **Formalized sub-sentence citation standard balancing conciseness and sufficiency**: Rather than treating citation as an all-or-nothing sentence extraction or token-level heatmap, the paper establishes actionable grammatical principles that ensure extracted clauses remain independently verifiable.
- **Cascading rule and multi-dimensional evaluator filtering funnel**: By combining deterministic syntax checks with a weighted six-dimensional LLM evaluator score ($s_e$), the pipeline automates high-precision dataset curation without extensive manual labor.
- **Two-level visual highlighting paradigm for production interfaces**: The proposed dual-highlighting scheme (light background shading for sentence context + dark highlight for sub-sentence spans) offers an effective blueprint for commercial search engines and enterprise RAG systems.

## Limitations & Future Work
- **Author-admitted limitations**: The benchmark primarily addresses short-form question answering; it does not fully encompass long-form multi-claim generation where citations must be interwoven across complex, interdependent argumentative paragraphs.
- **Potential blind spots**: The strict agreement filtering protocol discarded 5% of candidate annotations exhibiting inter-annotator divergence, which guarantees benchmark cleanliness but may exclude valid alternative interpretations in syntactically ambiguous contexts.
- **Future directions**: Integrating coreference resolution models or lightweight dependency parsing to bolster antecedent span identification in Type-3 instances, and exploring reinforcement learning via direct preference optimization (DPO) to reduce offline filtering compute costs.

## Related Work & Insights
- **vs LongCite (Zhang et al., 2025)**: LongCite constructs coarse-to-fine sentence-level citations for long contexts; prompting GPT-4o to refine LongCite sentences yields only 53.61 F1, proving that post-hoc shortening fails to recover necessary cross-sentence antecedent entities.
- **vs LAQuer (Hirsch et al., 2025)**: LAQuer targets localized user attribution queries, extracting very short spans (58.97 CL) but suffering from frequent under-citation (70.04 F1); our approach retains necessary antecedent spans, achieving an F1 gain of +10.42.
- **vs ContextCite (Cohen-Wang et al., 2024)**: ContextCite employs contextual ablation to compute token-level attribution, producing disjointed highlights that degrade human readability (42.0%) and inflate human verification time (23.5 min); our sub-sentence spans are fluent and cut verification time to 13.9 min.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pioneers a formalized sub-sentence citation paradigm that systematically resolves the tension between conciseness and sufficiency.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three open-source LLMs, multiple baselines, detailed ablations, noise robustness, out-of-domain transfer, and human verification studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous task formulation, clear motivations, transparent filtering mathematics, and insightful empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Directly addresses user verification friction in enterprise RAG products and generative search engines, offering immediate practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Counterfactual Reasoning for Retrieval-Augmented Generation](../../ICLR2026/information_retrieval/counterfactual_reasoning_for_retrieval-augmented_generation.md)

</div>

<!-- RELATED:END -->
