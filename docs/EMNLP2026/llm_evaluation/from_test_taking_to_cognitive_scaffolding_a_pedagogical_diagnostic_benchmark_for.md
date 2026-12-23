---
title: >-
  [Paper Note] From Test-taking to Cognitive Scaffolding: A Pedagogical Diagnostic Benchmark for LLMs on English Standardized Tests (ESTBOOK)
description: >-
  [EMNLP 2026][LLM Evaluation][Cognitive Diagnosis] Introduces ESTBOOK, a multimodal pedagogical diagnostic benchmark spanning 10,576 questions across five major English standardized tests (SAT/GRE/GMAT/TOEFL/IELTS), identifying the widespread "Integration Bottleneck" at step 2 of reasoning trajectories and providing actionable cognitive scaffolds that yield up to 55% performance gains.
tags:
  - EMNLP 2026
  - LLM Evaluation
  - Cognitive Diagnosis
  - Standardized Tests
  - Pedagogical Scaffolding
  - Distractor Analysis
date: 2026-11-08
content_hash: b2204cab3786cb87
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_evaluation/from_test_taking_to_cognitive_scaffolding_a_pedagogical_diagnostic_benchmark_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_evaluation/from_test_taking_to_cognitive_scaffolding_a_pedagogical_diagnostic_benchmark_for/) for clean math rendering, diagrams, and cross-venue search.

# From Test-taking to Cognitive Scaffolding: A Pedagogical Diagnostic Benchmark for LLMs on English Standardized Tests

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.149/)  
**Area**: LLM Evaluation  
**Keywords**: cognitive diagnostic benchmark, English standardized tests, multimodal reasoning, distractor rationale analysis, pedagogical scaffolding  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_evaluation/from_test_taking_to_cognitive_scaffolding_a_pedagogical_diagnostic_benchmark_for/](https://en.papernotes.org/EMNLP2026/llm_evaluation/from_test_taking_to_cognitive_scaffolding_a_pedagogical_diagnostic_benchmark_for/)  

## TL;DR
This paper introduces ESTBOOK, a formalized pedagogical diagnostic benchmark spanning 10,576 multimodal questions across five major English standardized exams (SAT, GRE, GMAT, TOEFL, IELTS), which models test-solving as structured cognitive trajectories to pinpoint LLMs' "Integration Bottleneck" and validates lightweight, diagnostic-guided cognitive scaffolds that achieve dramatic performance gains.

## Background & Motivation
As large language models (LLMs) and vision-language models become deeply embedded into educational tools, academic and industry evaluations have focused overwhelmingly on binary outcome accuracy across English Standardized Tests (ESTs) such as TOEFL, IELTS, GRE, GMAT, and SAT. However, for an intelligent educational assistant or AI tutor, raw answering capability is fundamentally insufficient. In instructional practice, a reliable AI tutor must produce a faithful reasoning trajectory, clearly articulate the pedagogical strategy aligned with human problem-solving norms, and diagnose why specific distractive options are incorrect by identifying the cognitive misconceptions they represent. An LLM that arrives at the correct answer through hallucinated intermediate steps, or one incapable of explaining why a distractor represents an alluring cognitive trap, exhibits high score performance but zero pedagogical utility.

The core tension underlying existing monolithic benchmarking is that standardized test-taking is not an atomic black-box operation, but a progression through a structured graph of cognitive sub-skills. In psychometrics and educational measurement, cognitive diagnosis models (CDMs) and evidence-centered design (ECD) have long demonstrated that answering complex questions requires traversing discrete sub-competencies—such as modeling real-world context, translating text into mathematical equations, and executing arithmetic computation. Conventional evaluation frameworks treat this progression as an opaque single step, making it impossible to isolate the exact reasoning stage at which an LLM fails, or to determine whether a failure stems from a factual knowledge gap, an alignment error, or an execution breakdown.

To resolve this gap, the authors frame standardized test-solving as a structured traversal through a cognitive framework. **The core idea is to formalize EST problem-solving as a sequential cognitive trajectory across 10,576 multimodal questions in a new benchmark called ESTBOOK, annotating both stepwise solution paths and distractor rationales via a deterministic NLP pipeline, thereby diagnosing fine-grained reasoning bottlenecks and deploying targeted cognitive scaffolds to eliminate critical intermediate failure modes.**

## Method

### Overall Architecture
ESTBOOK reformulates the evaluation of English standardized test problem-solving from black-box accuracy into step-by-step cognitive trajectory traversal. The end-to-end framework takes multimodal exam problems—incorporating text, LaTeX mathematical formulas, charts, tables, and Whisper-transcribed audio—and routes them through pre-formalized cognitive graphs. The architecture consists of four interconnected components: multimodal taxonomy formalization across three overarching pedagogical categories, deterministic non-generative trajectory and distractor annotation, isolated step-level metric evaluation, and bottleneck-targeted cognitive elicitation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal EST Question Input<br/>(SAT/GRE/GMAT/TOEFL/IELTS)"] --> B["Cognitive Trajectory Modeling<br/>Three categories / six sub-skill paths"]
    B --> C["Deterministic Annotation & Distractor Taxonomy<br/>IE & dependency parsing + 4-tier traps"]
    C --> D["Stepwise Bottleneck Diagnosis<br/>Isolated node scoring & Integration Bottleneck"]
    D --> E["Targeted Cognitive Scaffolding<br/>Evidence-anchored / Syntax-first / Symbolic CAS"]
    E --> F["Pedagogically Reliable Solution Output"]
```

The system organizes 29 distinct test types into three pedagogical categories, maps each problem to a designated sequence of cognitive sub-skill nodes, and assigns incorrect options to a formalized four-type distractor taxonomy. Tailored diagnostic metrics evaluate model behavior at each individual node in isolation, revealing exact points of vulnerability where lightweight cognitive scaffolds can intervene.

### Key Designs

**1. Cognitive Trajectory Modeling: Formalizing Monolithic Test-Taking into Sequential Cognitive Graphs**

Conventional test benchmarks score only the final option, masking where and why models stumble along the reasoning chain. To provide precise pedagogical diagnostics, ESTBOOK models the solution of each question $Q$ as traversing an ordered sequence of cognitive sub-skill nodes $C = (c_1, c_2, \dots, c_n)$, categorized into three distinct pedagogical paradigms:
- **Knowledge-intensive Retrieval (Lexical & Structural)**: Targets internalized grammatical rules and lexical mastery. It comprises structural reasoning trajectories ($c_{\text{syntax\_parse}} \to c_{\text{rule\_match}} \to c_{\text{predict}}$, e.g., GRE Text Completion) and semantic reasoning trajectories ($c_{\text{semantic\_parse}} \to c_{\text{logical\_scope}} \to c_{\text{resolve}}$, e.g., GRE Sentence Equivalence), requiring models to verify syntactic anchors and local discourse boundaries before predicting missing elements.
- **Reasoning-intensive Execution (Multimodal & Quantitative)**: Requires minimal external world knowledge but demands strict multi-step procedural logic. It encompasses data interpretation trajectories ($c_{\text{analytical\_goal}} \to c_{\text{visual\_parse}} \to c_{\text{analyze}}$, reading charts, coordinate systems, and legends) and numeric calculation trajectories ($c_{\text{model}} \to c_{\text{formulate\_eq}} \to c_{\text{compute}}$, translating verbal descriptions into symbolic equations and performing arithmetic).
- **Hybrid Integration (Semantic Extraction & Inference)**: Bridges dense context comprehension and deductive logic. It includes evidence finding trajectories ($c_{\text{intent}} \to c_{\text{perceive\_text}} \to c_{\text{extract}}$, locating explicit textual or lecture proof) and comparative inference trajectories ($c_{\text{entities}} \to c_{\text{constraints}} \to c_{\text{evaluate}}$, evaluating logical sufficiency and flaws in GMAT Critical Reasoning).

This formalization separates conceptual problem formulation from mechanical execution, allowing researchers to evaluate whether an error is caused by flawed initial comprehension or downstream symbolic collapse.

**2. Deterministic Annotation & Distractor Taxonomy: High-Fidelity Curation Without Generative Contamination**

Using generative LLMs to synthesize benchmark ground truths risks introducing hallucinations, stylistic shortcuts, and data contamination. ESTBOOK establishes an entirely deterministic NLP extraction pipeline to ground trajectories directly in official test-preparation rationales (ETS, GMAC, College Board):
- **Trajectory Extraction via Syntactic Parsing**: Official explanations undergo sentence segmentation and dependency parsing (using spaCy). The pipeline extracts sequential imperative verb-object pairs and maps them to cognitive nodes through a curated lexicon of triggers (e.g., phrases like "line 12 states" map deterministically to $c_{\text{perceive\_text}}$, while algebraic declarations like "let $x$ be" map to $c_{\text{formulate\_eq}}$).
- **Four-tier Distractor Rationale Taxonomy**: Grounded in pedagogical practice, incorrect options are classified into: **Type I: Direct Contradiction** (asserts the exact opposite of established premises); **Type II: Out of Scope** (relies on unstated outside assumptions); **Type III: Partial Truth / Faulty Premise** (accurately quotes context but misapplies it to question scope); and **Type IV: Execution / Calculation Error** (reflects arithmetic blunders or intermediate calculation halts).
- **Non-Generative Classification Techniques**: The pipeline applies TF-IDF lexical overlap to detect high-overlap Type III traps, uses syntactic negation parsing (e.g., detecting "not", "fails to") to identify Type I contradictions, and applies Named Entity Recognition (NER) paired with regex to match intermediate algebraic quantities to Type IV execution errors. On a stratified human validation set of 300 questions, the deterministic pipeline achieves substantial inter-annotator agreement ($\kappa = 0.87$) and matches LLM-based annotation quality ($p = 0.31$) without compromising benchmark reproducibility.

**3. Targeted Cognitive Scaffolding: Diagnostic-Guided Mitigation at the Integration Bottleneck**

Isolated node evaluations revealed a universal "V-shaped" performance curve across frontier models: LLMs consistently succeed at Step 1 (conceptual task identification, scoring 84%–97%) and perform respectably at Step 3 (symbolic calculation given correct formulas), but suffer a severe collapse at Step 2 (binding constraints, mapping multimodal data, and formulating equations). To repair this diagnosed "Integration Bottleneck" without parameter fine-tuning, the authors introduce four targeted cognitive elicitation scaffolds:
- **Evidence-Anchored CoT**: In dense reading comprehension tasks, models are forced to quote verbatim textual evidence spans before generating high-level interpretations, suppressing Type III partial-truth hallucinations.
- **Syntax-First CoT**: In sentence completion, models must explicitly declare syntactic dependencies, clause boundaries, and contrast markers (e.g., "although", "despite") before evaluating candidate vocabulary, preventing models from conflating semantic fluency with grammatical validity.
- **Symbolic Verification Layer**: In quantitative tasks, verbal word problems must be converted into explicit line-by-line algebraic equations verified via a Computer Algebra System (CAS like SymPy) before arithmetic execution, preventing intermediate formulation drift.
- **Table-Alignment Constraint**: In multimodal integrated reasoning, models are required to output an explicit lookup plan—specifying target rows, columns, and metric units—before performing mathematical operations, eliminating spatial misalignments across disparate modalities.

### A Worked Example
Consider a multimodal quantitative problem involving equilateral triangles $PQR$ and $LMN$ to determine angle $k$ in terms of angles $x$ and $y$:
- **Step 1: Model Problem ($c_{\text{model}}$)**: The system recognizes that equilateral triangles have internal angles of $60^\circ$ ($\angle PRQ = 60^\circ$ and $\angle LMN = 60^\circ$).
- **Step 2: Formulate Equation ($c_{\text{formulate\_eq}}$)**: Formulating exterior relationships around collinear vertices yields:
  $$\text{At point } R: x + 60^\circ + \angle QRN = 180^\circ \implies \angle QRN = 120^\circ - x$$
  $$\text{At point } N: \angle LNR = 120^\circ - y$$
  The angle equality across the intercepting lines gives $k = \angle QRN + \angle LNR - 60^\circ$. Baseline LLMs frequently fail at this formulation node by misattributing angle indices, picking distractor B ($120^\circ - 2x + y$).
- **Step 3: Perform Computation ($c_{\text{compute}}$)**: Substituting the expressions:
  $$k = (120^\circ - x) + (120^\circ - y) - 60^\circ = 180^\circ - x - y$$
  The model correctly arrives at option D ($180^\circ - x - y$).

## Key Experimental Results

### Main Results
ESTBOOK benchmarked leading frontier and open-weight models using In-Context Learning (ICL), Chain-of-Thought (CoT), and Tree-of-Thought (ToT) alongside five human test-takers who had recently prepared for these exams. Table 1 summarizes accuracy across representative sections from the five standardized tests.

| Exam | Section / Task | Human | GPT-4V (CoT) | GPT-5 (CoT) | Claude-S-4 (CoT) | Qwen-VL-Max (CoT) | Gemini-2.5 (CoT) |
|---|---|---|---|---|---|---|---|
| SAT | Information & Ideas (II) | 82.1 | 75.6 | 82.2 | 85.4 | 89.2 | 87.3 |
| SAT | English Conventions (EC) | 89.0 | 89.3 | 92.2 | 74.2 | 77.2 | 90.6 |
| SAT | Math Algebra (AG) | 55.1 | 44.0 | 53.2 | 52.6 | 50.1 | 52.7 |
| GRE | Text Completion (TC) | 76.2 | 77.4 | 73.4 | 75.5 | 73.1 | 80.2 |
| GRE | Sentence Equivalence (SE) | 81.5 | 81.0 | 86.5 | 82.1 | 73.2 | 74.8 |
| GRE | Reading Comprehension (RC) | 70.2 | 77.8 | 87.1 | 69.3 | 76.2 | 73.2 |
| GRE | Numeric Entry (NE) | 73.7 | 38.0 | 33.9 | 25.0 | 28.1 | 33.0 |
| GRE | Data Interpretation (DI) | 55.5 | 56.0 | 36.5 | 25.7 | 40.5 | 47.2 |
| GMAT | Critical Reasoning (CR) | 66.2 | 77.9 | 70.1 | 79.5 | 75.6 | 74.4 |
| GMAT | Problem Solving (PS) | 73.7 | 34.3 | 31.1 | 24.5 | 25.6 | 28.3 |
| GMAT | Data Sufficiency (DS) | 52.0 | 26.8 | 32.4 | 16.0 | 21.0 | 13.5 |
| GMAT | Integrated Reasoning (IR) | 59.2 | 13.8 | 16.0 | 15.0 | 11.2 | 14.4 |
| TOEFL | Reading Factual Info (FI) | 86.5 | 86.3 | 93.2 | 83.9 | 70.5 | 84.1 |
| TOEFL | Listening Factual Info (FI) | 93.1 | 95.7 | 93.2 | 86.5 | 70.8 | 92.5 |
| IELTS | Matching Sentences (MS) | 93.6 | 85.1 | 83.0 | 81.0 | 71.2 | 82.5 |

### Ablation Study
To verify whether the diagnosed bottlenecks are actionable, the authors evaluated targeted mitigation prompts (+Mit.) against baseline CoT across representative bottleneck tasks.

| Task & Applied Mitigation Strategy | Targeted Failure Mode | GPT-4V Base | GPT-4V +Mit. | GPT-5 Base | GPT-5 +Mit. | Claude-S-4 Base | Claude-S-4 +Mit. |
|---|---|---|---|---|---|---|---|
| **GRE-RC** (Evidence-Anchored CoT) | Paraphrase Hallucination / Partial Truth | 77.8 | 93.5 (+15.7) | 87.1 | 90.4 (+3.3) | 69.3 | 84.1 (+14.8) |
| **TOEFL-FI** (Evidence-Anchored CoT) | Local Matching Drift | 86.3 | 91.2 (+4.9) | 93.2 | 96.5 (+3.3) | 83.9 | 88.4 (+4.5) |
| **GRE-TC** (Syntax-First CoT) | Semantic Drift / Fluency Bias | 79.5 | 84.2 (+4.7) | 73.4 | 78.1 (+4.7) | 61.0 | 76.7 (+15.7) |
| **SAT-CS** (Syntax-First CoT) | Cross-Clause Logical Inversion | 77.4 | 83.1 (+5.7) | 82.7 | 88.5 (+5.8) | 70.2 | 78.4 (+8.2) |
| **GRE-NE** (Symbolic Verification Layer) | Flawed Equation Formulation | 38.0 | 55.4 (+17.4) | 33.9 | 62.1 (+28.2) | 25.0 | 48.7 (+23.7) |
| **GMAT-PS** (Symbolic Verification Layer) | Missing Mathematical Model | 34.3 | 48.2 (+13.9) | 31.1 | 53.6 (+22.5) | 24.5 | 41.0 (+16.5) |
| **SAT-AG** (Symbolic Verification Layer) | Constraint Substitution Error | 44.0 | 61.5 (+17.5) | 53.2 | 74.8 (+21.6) | 52.6 | 65.2 (+12.6) |
| **GMAT-IR** (Table-Alignment Constraint) | Cross-Modal Column/Row Misalignment | 13.8 | 59.7 (+45.9) | 16.0 | 71.9 (+55.9) | 15.0 | 69.4 (+54.4) |
| **GRE-DI** (Table-Alignment Constraint) | Visual Coordinate / Axis Confusion | 56.0 | 72.5 (+16.5) | 36.5 | 68.4 (+31.9) | 25.7 | 52.1 (+26.4) |

### Key Findings
- **Catastrophic Performance Gaps in Multimodal & Quantitative Reasoning**: While models compete with or exceed humans on purely linguistic comprehension (e.g., GRE-RC and TOEFL-FI), they severely lag behind human test-takers on quantitative tasks requiring precise symbolic formulation (GRE Numeric Entry: 25.0%–38.0% vs. 73.7% human; GMAT Integrated Reasoning: 11.2%–16.0% vs. 59.2% human).
- **The Integration Bottleneck is Universal**: Isolated node evaluations demonstrate that LLMs excel at initial task identification ($c_{\text{model}}$, $c_{\text{intent}}$, $c_{\text{syntax\_parse}}$) with accuracies up to 97%, but experience a severe performance drop at the intermediate binding and formulation step ($c_{\text{formulate\_eq}}$, $c_{\text{visual\_parse}}$), dropping to 30%–55%.
- **Dissociation Between Answering and Discriminative Robustness**: Evaluating models on distractor rejection reveals that generative accuracy does not imply pedagogical robustness. When presented with distractors engineered with high lexical overlap (Type III: Partial Truth), models exhibit "plausible rationalization," fabricating justifications for incorrect choices rather than rejecting them.
- **Diagnostic Scaffolds Yield Dramatic Improvements**: Enforcing structural constraints targeted at the diagnosed failure points yields massive improvements across all frontier models. Most notably, the Table-Alignment constraint boosts GPT-5 on GMAT-IR from 16.0% to 71.9% (+55.9%). Evaluations on 1,200 newly authored, strictly non-public questions confirm consistent gains (1.63%–4.84%), verifying that the scaffolds resolve actual cognitive bottlenecks rather than recovering memorized pretraining data.

## Highlights & Insights
- **From Black-box Scoring to Pedagogical Cognitive Diagnostics**: Adapting cognitive diagnosis models from psychometrics transforms LLM evaluation on standardized tests into a transparent, node-level audit, establishing an actionable paradigm for analyzing educational agents.
- **Deterministic, Contamination-Free Diagnostic Annotation**: Extracting formal cognitive trajectories and distractor rationales via rule-based dependency parsing, TF-IDF lexical overlap, and negation detection produces a clean benchmark ($\kappa = 0.87$) without relying on potentially biased or hallucinated generative LLM annotations.
- **Neuro-Symbolic Modular Scaffolding for Tutoring Systems**: The finding that models excel at understanding context (Step 1) but collapse during symbolic formulation (Step 2) implies that future AI tutors should not rely on monolithic scaling, but should integrate lightweight external verifiers (CAS engines, explicit tabular lookups) at diagnosed cognitive bottlenecks.

## Limitations & Future Work
- **Oracle Assumption in Stepwise Breakdown**: The stepwise diagnostic analysis feeds ground-truth intermediate inputs into downstream nodes to isolate sub-skills, which does not simulate real-world error cascading where upstream mistakes compound.
- **Restricted to Objective Test Formats**: ESTBOOK evaluates multiple-choice and deterministic numeric-entry questions to ensure verifiable ground truths, omitting open-ended productive modalities such as essay writing and conversational speaking.
- **Coverage of Specialized Educational Agents**: Evaluation was conducted on leading general-purpose multimodal LLMs; commercial systems with proprietary domain-specific fine-tuning or specialized agentic architectures were not evaluated due to quota and access constraints.

## Related Work & Insights
- **vs. MathVista & ScienceQA**: Prior multimodal benchmarks rely predominantly on synthetic problems or isolated math visual tasks with simple answer scoring. ESTBOOK grounds evaluation in authentic, internationally standardized exams, featuring five distinct modalities and formal cognitive trajectory DAGs.
- **vs. General CoT / ToT Prompting**: Standard Tree-of-Thought (ToT) prompting frequently causes path explosion and branch pruning failures in standardized tests due to extraneous cognitive overhead. In contrast, ESTBOOK's diagnosis-guided scaffolds (e.g., Table-Alignment, Syntax-First) enforce deterministic structural invariants with minimal token overhead, consistently outperforming ToT.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of cognitive diagnosis models to multimodal LLM evaluation on standardized exams, backed by a deterministic annotation methodology.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across five major exams, 10,576 questions, 29 task types, multi-model comparisons, isolated step-level metrics, distractor analysis, and held-out non-public verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, mathematically and conceptually rigorous formulations, and tight alignment between diagnostic findings and actionable mitigation.
- Value: ⭐⭐⭐⭐⭐ Provides profound insights into LLM reasoning failure modes, establishing a practical roadmap for building safe, faithful, and pedagogically robust AI educational tutors.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Teaching Language Models to Check Grounded Claim Factuality with Human Test-Taking Strategies](../../ACL2026/llm_evaluation/teaching_language_models_to_check_grounded_claim_factuality_with_human_test-taki.md)
- [\[ACL 2026\] Are They Lovers or Friends? Evaluating LLMs' Social Reasoning in English and Korean Dialogues](../../ACL2026/llm_evaluation/are_they_lovers_or_friends_evaluating_llms39_social_reasoning_in_english_and_kor.md)
- [\[NeurIPS 2026\] CAREBench: Evaluating LLMs' Emotion Understanding by Assessing Cognitive Appraisal Reasoning](../../NeurIPS2026/llm_evaluation/carebench_evaluating_llms_emotion_understanding_by_assessing_cognitive_appraisal.md)

</div>

<!-- RELATED:END -->
