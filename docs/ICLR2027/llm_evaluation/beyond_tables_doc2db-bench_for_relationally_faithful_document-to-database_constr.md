---
title: >-
  [Paper Note] Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction
description: >-
  [ICLR 2027][LLM Evaluation][Document-to-Database] Doc2DB-Bench evaluates LLMs on constructing multi-table relational databases from long documents via a two-pillar taxonomy and controllable DB2Doc reverse synthesis.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Document-to-Database
  - Relational Information Extraction
  - Benchmark Synthesis
date: 2026-12-19
content_hash: 8873a0f22a0d8343
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction

**Conference**: ICLR 2027  
**arXiv**: [2608.08459](https://arxiv.org/abs/2608.08459)  
**OpenReview**: [https://openreview.net/forum?id=XOELT3GRtB](https://openreview.net/forum?id=XOELT3GRtB)  
**Code**: [https://github.com/SetonLiang/Doc2DB-Bench](https://github.com/SetonLiang/Doc2DB-Bench)  
**Area**: LLM Evaluation  
**Keywords**: Document-to-Database Construction, Relational Information Extraction, Reverse Data Synthesis, Capability Taxonomy, Long-Document Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/](https://en.papernotes.org/ICLR2027/llm_evaluation/beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/)  

## TL;DR
This paper introduces Doc2DB-Bench, a benchmark of 203 long documents across 7 domains and 42 schemas built via a two-pillar capability taxonomy and a controllable DB2Doc reverse-synthesis pipeline, showing that frontier LLMs still struggle with cross-table alignment, multi-hop structural reasoning, and relational integrity constraints despite strong localized entity extraction.

## Background & Motivation
Long, heterogeneous documents such as financial filings, clinical notes, commercial contracts, and enterprise records hold much of an organization's operational knowledge, yet downstream BI dashboards, compliance audits, and SQL analytics require normalized relational databases rather than raw text. Existing structured information extraction benchmarks—including Rotowire, LiveSum, InstructIE, StructText, and DTBench—mostly evaluate Document-to-Table (Doc2Table) extraction into a single flat table. Flattening multi-entity evidence into one wide table duplicates entities, obscures many-to-many relationships, introduces sparse `NULL`-heavy records, and never tests whether extracted facts satisfy schema-level keys and integrity constraints; even SQUiD, which explores text-to-relational database generation, focuses on logical view recovery from brief descriptions rather than long-context aggregation and database-level faithfulness.

Building a realistic Document-to-Database (Doc2DB) benchmark has remained difficult for two practical reasons. Direct human annotation does not scale: annotators must gather long documents, design normalized multi-table ER schemas, and manually populate both entity and relationship ground-truth tables without breaking referential integrity. At the same time, real-world database construction interleaves diverse reasoning demands—unit normalization, coreference disambiguation, multi-hop composition, temporal state updates, and negative-evidence exclusion—which are hard to control or diagnose in naturally collected corpora alone.

Leveraging mature real-world relational databases from BIRD and Spider alongside long-context LLMs, the authors invert the data-collection workflow: instead of hand-annotating databases from raw text, they anchor on verified relational databases and reverse-synthesize stylistically authentic long documents under explicit capability controls, closing the quality loop with deterministic coverage tracing and re-extraction consistency checks. **Core idea: combine a two-pillar intra-table and inter-table capability taxonomy, a five-stage controllable DB2Doc reverse-synthesis pipeline, and a primary-key-free database-level evaluation protocol to establish Doc2DB-Bench as a diagnostic testbed for relationally faithful document-to-database construction.**

## Method

### Overall Architecture
Given a target database specification $\mathcal{S}=(E,\Sigma)$—consisting of entity tables $\mathcal{E}$, relationship tables $\mathcal{R}$, and relational plus application constraints $\Sigma=\Sigma_{\mathrm{rel}}\cup\Sigma_{\mathrm{app}}$—and a document collection $F$, the Doc2DB task requires constructing a database instance $D$ that satisfies $D \models \Sigma$ and matches the ground truth $D^*$. To build a scalable, diagnostic benchmark, the paper uses a DB2Doc reverse-synthesis paradigm: starting from 42 curated real multi-table databases from BIRD and Spider, the pipeline applies a two-pillar capability taxonomy $\mathcal{H}$ through capability routing and joint evidence decomposition, controllable serialization and style-conditioned iterative generation, and dual inverse validation, yielding 203 long documents (averaging 43,326 tokens) that satisfy completeness, exclusiveness, and capability awareness. At evaluation time, a primary-key-free global maximum weight matching protocol and an oracle-entity relation setting diagnose model accuracy at both the cell level and the database-integrity level.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    S0["Real Relational Databases<br/>BIRD / Spider (42 Schemas) + Domain Reference Docs"] --> C1["Two-Pillar Capability Taxonomy<br/>Intra-Table (Pillar 1) + Inter-Table (Pillar 2)"]
    C1 --> C2["Capability Routing & Joint Evidence Decomposition<br/>Labeling Agent → Refiner Decomposition + 4-Dim Checklist"]
    C2 --> SG1
    subgraph SG1["Controllable Serialization, Style-Conditioned Generation & Dual Validation"]
        direction TB
        N1["Serializer Strategy<br/>Horizontal / Vertical / Stochastic Vertical"] --> N2["Writer Sliding-Window Generation<br/>Length / Noise / Domain Style Controls"]
        N2 --> N3["Verifier Dual Inverse Validation<br/>Fragment Coverage + Re-Extraction Isomorphism"]
        N3 -->|Fail: rewrite with error feedback| N2
    end
    N3 -->|Pass + 7 CS PhD Review| M0["Doc2DB-Bench<br/>203 Long Docs · 117 Entity Tables · 132 Relation Tables"]
    M0 --> C4["Primary-Key-Free Database-Level Evaluation<br/>Global Max-Weight Matching + Oracle Relation Eval + Integrity Metrics"]
```

### Key Designs

**1. Two-Pillar Capability Taxonomy: Separating Intra-Table Value Construction from Inter-Table Relational Reasoning**

Conventional Doc2Table metrics report whether a cell is right or wrong without revealing whether a model failed at unit conversion, cross-paragraph coreference, or foreign-key constraints. To enable fine-grained diagnosis, the authors organize Doc2DB into two orthogonal pillars. Pillar 1 (Intra-Table Capabilities) governs what values populate an entity record: Transformative Alignment (TA, e.g., normalizing "18,524 in thousands" to `18,524,000`), Reasoning & Inference (RI, deriving unstated figures from reported quantities), Target Discrimination (TD, selecting the intended figure over historical or distracting mentions), and Evidence Faithfulness (EF, keeping unreported attributes as `NULL`). Pillar 2 (Inter-Table Capabilities) governs how entity records connect: Identity Resolution (IDR: entity disambiguation and cross-sentence coreference), Relationship Linking (RL: one-to-many allocation, multi-entity binding, and conditional foreign-key linkage), Structural Reasoning (SR: transitive inference, global multi-span aggregation, and dynamic temporal change), and Integrity Constraints (IC: null-relation / referential integrity and mutual exclusion).

This taxonomy serves both as a controllable synthesis knob and as an evaluation coordinate system. In Doc2DB-Bench, more than 25% of cells (11,205) and over 40% of rows (3,129) carry explicit capability annotations, while unannotated entries correspond to verbatim extraction, reflecting the uneven mix of routine facts and hard reasoning found in real operational documents.

**2. Capability Routing & Joint Evidence Decomposition: Turning Database Cells into a Verified Atomic Evidence Pool**

Prompting an LLM to write a document directly from an entire database produces formulaic key-value prose and often drops subtle reasoning cues. DB2Doc decouples what to test from how it is narrated. First, a Labeling Agent acts as a semantic router that inspects each cell value, its schema attribute context, and its enclosing tuple to assign a composable multi-label capability set (for example, `{RI-AR, TA-UT}` when a cell requires both arithmetic summation and currency conversion). Second, a Refiner Agent decomposes each annotated cell into atomic evidence items forming a global evidence pool, executing jointly over both attribute-level (Pillar 1) and row-level (Pillar 2) constraints.

To prevent factual drift or unfulfilled capability labels during decomposition, the Refiner runs a checklist-based LLM-as-a-verifier loop across four criteria: value and relation correctness, label faithfulness, schema and primary/foreign-key linkage, and data integrity plus null faithfulness (forbidding fabricated attributes or materialized `NULL`s). Failed items receive actionable diagnostic feedback and are iteratively revised until they pass or hit the retry limit.

**3. Controllable Serialization, Style-Conditioned Generation & Dual Validation: Synthesizing Realistic, Uniquely Recoverable Long Documents**

How evidence is ordered across a long document directly governs cross-paragraph aggregation difficulty. A Serializer Agent indexes each atomic evidence item by entity $i$ and attribute $j$ and orders the pool using $V(e)=(\pi_1,\pi_2,\epsilon)$ with stochastic tie-breaker $\epsilon \sim U(0,1)$, supporting three strategies: Horizontal $(i,j,\epsilon)$ grouping facts by entity, Vertical $(j,i,\epsilon)$ grouping by attribute across entities, and Stochastic Vertical $(\pi(j),i,\epsilon)$ randomly permuting attribute order to mimic interleaved real-world reporting. A Writer Agent then drafts the document block by block through a context-aware sliding window (current evidence block plus bounded prior text) for fluent transitions and consistent coreference, steered by plug-and-play controls for document length, noise level ($\in [0,1]$ for irrelevant background, formatting artifacts, and headers/footers), and domain style anchored to real reference documents from DocBench, MMLongBench, MMDocRAG, and LongDocURL.

To enforce completeness and exclusiveness—guaranteeing that the ground-truth database is uniquely recoverable—a Verifier Agent executes a closed-loop dual-validation pass. Coverage verification uses explicit boundary tags (`<frag_i>...</frag_i>`) injected during generation to deterministically trace spans back to every source atom, catching omissions or distortions. Extraction consistency re-extracts a database instance from the synthesized document and checks structural isomorphism and value equivalence against the ground truth. Any document with hallucinated relations, missing facts, or referential conflicts is routed back to the Writer with error feedback for targeted rewriting, and all retained cases undergo final domain review by seven computer science PhD candidates.

**4. Primary-Key-Free Database-Level Evaluation: Isolating Entity Alignment, Relational Reasoning, and Integrity**

Evaluating Doc2DB via naive row order breaks under a single missing or inserted tuple (cascading misalignment), while matching on primary keys is equally invalid because system-generated surrogate keys rarely appear in source documents and differ arbitrarily across models. The authors therefore align predicted and ground-truth rows using shared non-key attributes through a four-stage Global Maximum Weight Matching algorithm. First, it builds a composite similarity matrix over all ground-truth/predicted row pairs:

$$s(r_i^*, r_j) = \frac{1}{|\mathcal{K}|}\sum_{k \in \mathcal{K}} \mathrm{sim}\bigl(r_i^*[k],\, r_j[k]\bigr)$$

where numeric values require exact equality after normalization and strings use normalized Levenshtein similarity. Next, all candidate pairs with $s(r_i^*, r_j) \ge \tau$ ($\tau=0.3$) are sorted globally in descending order and greedily assigned via double-locking (once matched, both rows are locked to enforce strict one-to-one mapping and prevent duplicate-row score inflation). Cell-level Precision, Recall, and F1 are then settled within matched pairs (exact numeric match or $\ge 90\%$ string similarity), with unmatched ground-truth and predicted rows counted as misses and hallucinations respectively. This is complemented by a GPT-4o semantic quality score (LLM Score, 0–100), an oracle-entity relation setting $T_{\text{rel}}=\mathcal{M}(D,S,E^*)$ that isolates relational reasoning from upstream entity errors, and database-level Entity Coverage, Relation Coverage, and Reference Integrity Rate (RRIR).

## Key Experimental Results

### Main Results
All 14 evaluated models and specialized IE systems—3 open-weight LLMs, 7 proprietary LLMs, and 4 specialized IE frameworks (all using GPT-5.4 as backbone except LlamaExtract, which uses its proprietary model)—are tested on Doc2DB-Bench (203 documents, 42 schemas, 117 entity tables, 132 relationship tables, 41,935 cells) with identical prompts and greedy decoding at temperature 0. Table 3 summarizes the main results:

| Model / System | Category | Entity F1 | Relation F1 (Oracle) | Overall F1 | LLM Score |
|---|---|---|---|---|---|
| Qwen2.5-14B-Ins | Open-source | 44.07 | 28.92 | 32.97 | 39.39 |
| LLaMA-3.1-70B-Ins | Open-source | 17.25 | 16.97 | 14.29 | 22.76 |
| Qwen2.5-72B-Ins | Open-source | 45.03 | 31.98 | 36.07 | 39.53 |
| GPT-4o | Proprietary | 70.30 | 50.68 | 59.05 | 47.52 |
| DeepSeek-V4-Flash | Proprietary | 67.30 | 48.93 | 57.06 | 49.05 |
| Qwen3-Max | Proprietary | 75.77 | 55.96 | 63.44 | 52.48 |
| Gemini-2.5-Flash | Proprietary | 74.21 | 59.50 | 65.99 | 53.74 |
| Gemini-2.5-Pro | Proprietary | 78.13 | 65.46 | 70.81 | 57.19 |
| Claude-opus-4-6 | Proprietary | **84.93** | 63.17 | 73.60 | 61.95 |
| GPT-5.4 | Proprietary | 80.09 | **72.33** | **75.25** | **69.02** |
| LangExtract | Specialized IE | 33.49 | 22.00 | 28.72 | 23.55 |
| LlamaExtract | Specialized IE | 56.58 | 47.39 | 49.10 | 40.26 |
| LangChain | Specialized IE | 69.09 | 36.33 | 53.83 | 44.14 |
| DocETL | Specialized IE | 74.91 | 41.51 | 60.82 | 49.87 |

### Ablation Study
To pinpoint specific inter-table bottlenecks, Table 4 breaks down cell-level F1 across Pillar 2 sub-capabilities (Referential Integrity has no per-capability F1 column in Table 4 due to pervasive hallucinated dependencies and is evaluated via overall RRIR in Appendix D.1):

| Inter-Table Category | Sub-Capability | Qwen2.5-14B | LLaMA-3.1-70B | GPT-4o | Qwen3-Max | Claude-opus-4-6 | Gemini-2.5-Pro | GPT-5.4 |
|---|---|---|---|---|---|---|---|---|
| Identity Resolution (IDR) | Entity Disambiguation | 51.58 | 59.92 | 69.24 | 64.57 | 72.96 | **80.03** | 79.49 |
| Identity Resolution (IDR) | Coreference Resolution | 37.84 | 50.13 | 61.14 | 56.76 | 67.61 | 77.71 | **82.18** |
| Relationship Linking (RL) | One-to-Many Allocation | 49.06 | 51.90 | 65.63 | 64.77 | 70.38 | 78.18 | **81.83** |
| Relationship Linking (RL) | Multi-Entity Binding | 47.65 | 53.85 | 60.18 | 58.57 | 64.82 | 67.26 | **82.97** |
| Relationship Linking (RL) | Conditional Linkage | 52.02 | 57.47 | 69.10 | 61.80 | 69.64 | 75.81 | **79.16** |
| Structural Reasoning (SR) | Transitive Inference | 40.80 | 57.83 | 65.51 | 53.78 | 59.48 | 70.82 | **78.47** |
| Structural Reasoning (SR) | Global Aggregation | 49.23 | 48.30 | 71.59 | 62.15 | 64.25 | 73.03 | **82.20** |
| Structural Reasoning (SR) | Dynamic Change | 36.51 | 51.83 | 58.11 | 58.36 | 66.26 | 78.69 | **79.27** |
| Integrity Constraint (IC) | Mutual Exclusion | 36.41 | 56.94 | 60.18 | 54.61 | 61.96 | 70.39 | **74.46** |

### Key Findings
- **Relation construction lags far behind entity extraction, and specialized IE pipelines degrade cross-table performance**: Even when provided ground-truth entity tables in the oracle setting, every model drops sharply on relation tables (e.g., Claude-opus-4-6 leads entity F1 at 84.93 but drops to 63.17 on relations, while GPT-5.4 leads relation F1 at 72.33). Notably, specialized IE frameworks backed by GPT-5.4—DocETL (60.82), LangChain (53.83), and LangExtract (28.72)—trail direct GPT-5.4 prompting (75.25), indicating that chunking and flat-table extraction pipelines fracture the global cross-table context needed for relational alignment.
- **Capability annotations measurably increase difficulty, exposing structural reasoning and integrity constraints as core bottlenecks**: Comparing capability-annotated versus unannotated documents (Fig. 5), entity F1 falls from 74.15 to 56.75 for GPT-5.4 and from 66.70 to 52.37 for Qwen3-Max, with consistent drops at the relation level (GPT-5.4: 67.77 to 58.69). Across Pillar 2 sub-capabilities, even SOTA models stay below 80% on Mutual Exclusion (74.46), Transitive Inference (78.47), and Dynamic Change (79.27), while 14B open-weight models fall under 40%.
- **High coverage does not guarantee relational validity, and document length alone does not drive difficulty**: In Appendix D.1, Entity Coverage exceeds Relation Coverage by 12.17–24.52 points across all models, and Gemini-2.5-Pro posts strong coverage yet the lowest Reference Integrity Rate (RRIR) due to broken foreign-key pointers. Across domains (Table 6), Transportation has the longest documents (53,091 tokens on average) yet achieves the highest average accuracy (63.25) because its schemas are compact (3.6 tables, 1.2 relation tables), whereas tuple-dense Education (276.7 rows and 8.0 tables per DB) scores lowest (47.03), showing that tuple volume, schema width, and relation density (e.g., Finance's 1.70 relation-to-entity ratio) dominate task difficulty.
- **Synthesized documents closely match human-written references in fluency and detector distributions**: On a 5-point rubric covering lexical richness, logical consistency, textual coherence, and genre fidelity, DeepSeek-V3.2 rates Doc2DB-Bench at 4.38 on average and five graduate-student annotators rate 50 sampled documents at 4.03. Commercial AI detector FastGPT scores Doc2DB-Bench at 37.50%, nearly identical to real reference documents at 35.38% (ZeroGPT: 35.20% vs. 23.12%).

## Highlights & Insights
- **Breaking the annotation bottleneck with DB2Doc reverse synthesis**: Manually annotating multi-table databases from 40K-token documents is practically unscalable; inverting the process from real BIRD and Spider databases via capability routing, joint decomposition, controllable serialization, and dual validation offers a clean recipe reusable for document-to-knowledge-graph or workflow extraction benchmarks.
- **Closed-loop quality control via fragment tracing and re-extraction isomorphism**: Embedding deterministic `<frag_i>...</frag_i>` boundary tags during drafting turns coverage checking into exact atom-level traceability, while inverse re-extraction catches hallucinated relations before human review.
- **Primary-key-free global maximum weight matching**: Aligning tables on shared non-key attributes with double-locked greedy assignment solves both cascading row misalignment and arbitrary surrogate-key mismatch while blocking duplicate-row gaming—making it a strong drop-in evaluation primitive for multi-table extraction.

## Limitations & Future Work
- **Dependence on a single generator backbone and manual filtering**: All synthesis agents rely on Gemini-2.5-Pro followed by human verification from seven PhD candidates, which may introduce subtle generator-specific stylistic biases and limits fully automated scaling to thousands of schemas.
- **Text-only input assumption and incomplete table reporting**: The benchmark assumes low-level OCR and layout parsing are already solved, leaving multimodal PDF layouts, cross-page tables, and visual charts outside its scope; additionally, Table 4 leaves the Referential Integrity row blank (`-`) rather than reporting per-capability violation rates alongside Appendix D.1's aggregate RRIR.
- **Concrete next steps**: Extending Doc2DB-Bench to multimodal PDFs and execution-based SQL evaluation (running BIRD/Spider SQL queries directly on extracted databases to verify end-to-end query equivalence) would further tighten alignment with production analytics, alongside developing constraint-aware decoding and iterative verification agents tailored to Doc2DB.

## Related Work & Insights
- **vs DTBench**: DTBench also uses capability-aware synthetic evaluation, but stays within single-table Doc2Table extraction; Doc2DB-Bench extends its intra-table dimensions into Pillar 1 while adding Pillar 2 inter-table reasoning and multi-table database-level evaluation.
- **vs SQUiD**: SQUiD explores text-to-relational database synthesis, yet focuses on logical relational view recovery from short descriptions without long-context aggregation or fine-grained capability labels; Doc2DB-Bench scales documents to ~43K tokens and isolates multi-hop reasoning and integrity constraint failures.
- **vs Specialized IE Systems (DocETL, LangChain, LlamaExtract, LangExtract)**: Although engineered for structured document extraction, these frameworks underperform direct long-context GPT-5.4 prompting on Doc2DB-Bench even when powered by the same backbone, highlighting that future Doc2DB systems must incorporate schema-level global planning rather than chunk-and-merge extraction.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Advances document extraction from flat tables to relationally faithful multi-table database construction with a well-engineered two-pillar taxonomy and controllable DB2Doc pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 14 models/systems across entity, oracle-relation, fine-grained capability, cross-domain, database-integrity, and human/detector authenticity dimensions.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, synthesis stages, and matching algorithm, with only minor reporting discrepancies (e.g., Claude entity F1 cited as 84.95 in prose vs. 84.93 in Table 3).
- Value: ⭐⭐⭐⭐⭐ Directly addresses a major gap in auditable, SQL-ready LLM data pipelines, releasing both an open benchmark and a reusable primary-key-free multi-table evaluation protocol.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding](../../ACL2025/llm_evaluation/kitab-bench_a_comprehensive_multi-domain_benchmark_for_arabic_ocr_and_document_u.md)
- [\[ACL 2026\] StratMem-Bench: Evaluating Strategic Memory Use in Virtual Character Conversation Beyond Factual Recall](../../ACL2026/llm_evaluation/stratmem-bench_evaluating_strategic_memory_use_in_virtual_character_conversation.md)
- [\[ICML 2026\] BuildArena: A Physics-Aligned Interactive Benchmark of LLMs for Engineering Construction](../../ICML2026/llm_evaluation/buildarena_a_physics-aligned_interactive_benchmark_of_llms_for_engineering_const.md)
- [\[ACL 2025\] READoc: A Unified Benchmark for Realistic Document Structured Extraction](../../ACL2025/llm_evaluation/readoc_a_unified_benchmark_for_realistic_document_structured_extraction.md)
- [\[ICCV 2025\] ForCenNet: Foreground-Centric Network for Document Image Rectification](../../ICCV2025/llm_evaluation/forcennet_foreground-centric_network_for_document_image_rectification.md)

</div>

<!-- RELATED:END -->
