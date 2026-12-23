---
title: >-
  [Paper Note] TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases
description: >-
  [ICLR 2027][Time Series][Text-to-Query] Introduces TQTS-Bench, a 6,125-QA benchmark spanning 97 operational TSDBs, 23 query syntaxes, 22 domains, and 4 time-specific intents, showing frontier LLMs reach at most 48.98% EX versus 87.34% for humans.
tags:
  - ICLR 2027
  - Time Series
  - Text-to-Query
  - Time-Series Databases
  - Benchmark
date: 2026-12-19
content_hash: 585f971443d49715
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/) for clean math rendering, diagrams, and cross-venue search.

# TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases

**Conference**: ICLR 2027  
**arXiv**: [2609.34783](https://arxiv.org/abs/2609.34783)  
**OpenReview**: [https://openreview.net/forum?id=OADdTIfM0m](https://openreview.net/forum?id=OADdTIfM0m)  
**Code**: [https://anonymous.4open.science/r/TQTS-Bench-00CD](https://anonymous.4open.science/r/TQTS-Bench-00CD)  
**Area**: Code Intelligence  
**Keywords**: Time-Series Databases, Text-to-Query, Multi-Syntax Benchmark, LLM Evaluation, Temporal Query Intents  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/](https://en.papernotes.org/ICLR2027/code_intelligence/tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases/)  

## TL;DR
This paper introduces **TQTS-Bench**, a multi-syntax text-to-query benchmark over time-series databases (TSDBs) comprising 6,125 human-verified QA pairs across 97 operational TSDBs, 23 query syntaxes, 22 domains, and 4 time-specific intents, revealing that even the strongest evaluated model (Claude-Opus-5) reaches only 48.98% execution accuracy compared with 87.34% for human experts.

## Background & Motivation
Large language models (LLMs) have pushed natural language querying over relational databases (RDBs) close to human performance on benchmarks such as Spider and BIRD. In real-world high-frequency data workloads—including the Internet of Things (IoT), AIOps, and cloud service monitoring—organizations instead rely on specialized time-series databases (TSDBs). Although recent studies such as PromCopilot and TEFD have begun exploring Text-to-Query over TSDBs (TQTS), the field lacks a comprehensive, standardized benchmark comparable to Spider or BIRD, leaving the practical boundaries of modern LLMs and text-to-query frameworks largely unmeasured.

Extending relational Text-to-SQL benchmarks to TSDBs is non-trivial because the two paradigms diverge along three structural axes. First, relational databases share a unified SQL syntax with minor dialect variations, whereas TSDB query languages are fundamentally heterogeneous—ranging from pipeline-oriented Flux in InfluxDB and nested functional expressions in Prometheus's PromQL to heavily extended SQL dialects like QuestDB. Second, RDB benchmarks emphasize general domains such as finance, healthcare, and education, rarely capturing continuous high-frequency telemetry domains with massive schemas. Third, RDB queries predominantly express time-agnostic filtering, sorting, and aggregation, whereas TSDB workloads center on time-specific intents such as window resampling, temporal change analysis, time localization, and cross-series relationship analysis.

To bridge this gap, the authors draw on the DB-Engines TSDB ranking, real-world datasets, and domain experts to build an end-to-end operational benchmark backed by a custom visual analytics annotation system and dual cross-validation. **Core idea: establish TQTS-Bench as the first multi-syntax, multi-domain, operational TSDB text-to-query benchmark—combining 97 live TSDBs across 23 syntaxes, a 9-class query intent taxonomy, dual-annotator blind cross-validation with adjudication, and a format-normalized execution accuracy protocol—to systematically expose LLM bottlenecks in syntax heterogeneity, temporal intent reasoning, and large-scale schema linking.**

## Method

### Overall Architecture
TQTS-Bench formalizes the TQTS task as generating an executable query that accurately retrieves the requested data given a natural-language question, database schema, target TSDB engine, and domain context. The benchmark construction and evaluation pipeline proceeds through four core stages: curating and instantiating 97 operational TSDBs with customized contexts across 23 syntaxes, distilling a syntax-agnostic taxonomy of 9 query intents from seed QAs, producing 6,125 verified QA pairs via a human-centric AI-assisted workflow with blind dual cross-validation, and evaluating frontier LLMs alongside specialized RDB and TSDB methods under a TSDB-aware execution accuracy (EX) protocol.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DB-Engines Ranking & Public Sources<br/>427 Candidate Datasets + 1,405 Seed QAs"] --> B["Multi-Syntax Operational TSDB Curation<br/>97 Live TSDBs / 23 Syntaxes / 41.68 GB"]
    A --> C["Nine-Class Query Intent Taxonomy<br/>4 Time-Specific + 5 Time-Agnostic Intents"]
    B --> D["Human-AI Construction & Dual Cross-Validation<br/>LLM Draft → Blind Dual Rewrite → Adjudication"]
    C --> D
    D -->|6,125 Verified QA Pairs| E["TSDB-Aware EX Evaluation Protocol<br/>Intent-Based Difficulty + Format Match Policy"]
    E --> F["Evaluation & Error Diagnosis of LLMs & Methods"]
```

### Key Designs

**1. Multi-Syntax Operational TSDB Curation: Moving Beyond Single-Syntax Static CSV Simulators**

Prior text-to-query datasets are often distributed as static CSV files or locked to a single engine (such as Flux or PromQL), failing to capture genuine execution semantics or cross-syntax generalization. Drawing from the DB-Engines TSDB ranking while accounting for open accessibility (excluding license-restricted engines such as kdb+), the authors select 23 representative TSDB management systems—including InfluxDB OSS v2, Prometheus, TimescaleDB, DolphinDB, QuestDB, Apache Druid, TDengine, and Apache IoTDB. From 427 candidate public datasets, they manually filter for data authenticity and schema complexity to retain 97 real-world datasets totaling 41.68 GB across 22 application domains, and instantiate every dataset inside its native operational TSDB engine.

Unlike relational databases that uniformly rely on tables and columns, these 97 operational databases span seven distinct logical schema organizations: relational tables, time-dimension-metric tables, tagged time-series tables, measurement-based organizations, metric-label series, device trees, and property graphs. To ground questions in realistic analytical workflows, each TSDB is paired with a customized context specification (for example, specifying fixed benchmark timestamps and Kubernetes, node, Loki, and PostgreSQL telemetry backgrounds for Prometheus instances).

**2. Nine-Class Query Intent Taxonomy: Establishing a Syntax-Agnostic Semantic Backbone**

Because the 23 query languages span fundamentally different paradigms (pipeline transformations, functional range-vector expressions, and temporal SQL extensions), constructing questions directly from syntax templates risks superficial pattern matching rather than genuine temporal analysis. Collaborating with domain experts, the authors analyze 1,405 seed QAs gathered from official documentation, forums, and technical posts to identify 9 representative query intents: 4 time-specific intents (I1: Window aggregation & resampling, I2: Temporal change analysis, I3: Time localization, and I4: Relationship analysis) and 5 time-agnostic intents (I5: Conditional filtering, I6: Statistical computation, I7: Sort & rank, I8: Metadata query, and I9: Domain knowledge dependency, such as 15-minute OHLC pricing).

Most real-world queries decompose into a single intent or a composition of multiple intents. This syntax-independent abstraction enables consistent question construction across heterogeneous engines while providing a fine-grained coordinate system for calibrating difficulty and diagnosing temporal reasoning failures.

**3. Human-AI Construction & Dual Cross-Validation: Guaranteeing Both Executability and Semantic Fidelity**

In multi-syntax TSDB environments, syntactic executability does not imply semantic correctness, yet authoring over 6,000 queries across 23 syntaxes purely from scratch is prohibitively expensive. The authors build a visual analytics annotation tool governed by three quality requirements—answer correctness beyond execution success (R1), question naturalness and clarity (R2), and alignment with query intents and TSDB context (R3). During construction, an LLM (e.g., GPT-5.6-Sol) drafts candidate questions from target intents, schemas, and contexts; annotators review and refine phrasing for clarity and intent alignment before prompting the LLM to generate candidate executable queries.

Every candidate QA pair then undergoes blind dual cross-validation. Two annotators independently inspect the question, schema, and context—with the candidate query and peer solution hidden—and hand-write executable queries in an integrated editor. A pair is accepted only if both annotators obtain execution outputs matching the candidate answer and confirm answerability. Any mismatch, ambiguity, or unanswerable flag escalates to an adjudicator, who reviews both annotator queries, execution results, and feedback, revises the QA pair, and triggers another verification round or finalizes the entry. Across the dataset, annotators invested over 600 hours and executed 30,774 queries (averaging ~6 minutes and 5 executions per QA pair) to verify 6,125 QA pairs.

**4. TSDB-Aware EX Evaluation Protocol: Controlling for Multi-Syntax Length and Output Reshaping**

To ensure fair cross-syntax evaluation, the benchmark adapts both difficulty stratification and execution matching to TSDB realities. Because gold query token counts vary drastically across languages for identical semantics, difficulty is defined by the number of constituent query intents rather than query length: 1–3 intents as Easy (31.72%), 4–5 as Medium (44.33%), and 6–9 as Hard (23.95%), directly capturing compositional complexity.

For correctness scoring, TQTS-Bench extends the Execution Accuracy (EX) criterion of Spider 2.0. In TSDBs, semantically equivalent queries frequently return the same underlying data in different tabular layouts (for instance, with or without a Flux `pivot` operator), which would trigger false negatives under rigid column matching. The authors introduce a TSDB-specific output transformation and match policy prior to gold-column verification, reducing false negatives without inflating false positives.

## Key Experimental Results

### Main Results
The authors evaluate 4 open-source LLMs, 3 closed-source frontier LLMs, 5 representative RDB Text-to-SQL frameworks, and 1 specialized TSDB method (PromCopilot) on TQTS-Bench. All RDB and TSDB methods use GPT-4o-mini as a unified backbone for controlled comparison, while human performance (`*`) is measured on a randomly sampled 10% subset via the visual analytics tool.

| Category | Method / Model | Easy EX (%) | Medium EX (%) | Hard EX (%) | Overall EX (%) |
|----------|----------------|-------------|---------------|-------------|----------------|
| Human Baseline | Human performance* | 95.71 | 85.52 | 81.94 | 87.34 |
| Open-Source | Qwen3.8-Flash | 43.75 | 20.07 | 17.79 | 27.04 |
| Open-Source | DeepSeek-V4-Pro | 39.89 | 15.87 | 11.79 | 22.51 |
| Open-Source | GLM-5.3-Flash | 54.30 | 28.88 | 19.15 | 34.61 |
| Open-Source | Kimi-K3 | 58.26 | 37.24 | 34.08 | 43.15 |
| Closed-Source | GPT-6-Sol | 62.74 | 40.63 | 35.38 | 46.38 |
| Closed-Source | **Claude-Opus-5** | 62.79 | **42.91** | **41.92** | **48.98** |
| Closed-Source | Gemini-3.7-Flash | **63.25** | 37.68 | 32.92 | 44.65 |
| RDB Methods | DeepEye-SQL | 14.82 | 1.92 | 1.16 | 5.83 |
| RDB Methods | OpenSearch-SQL | 16.37 | 1.84 | 1.09 | 6.27 |
| RDB Methods | RSL-SQL | 11.99 | 1.33 | 0.95 | 4.62 |
| RDB Methods | DAIL-SQL | 1.34 | 0.26 | 0.00 | 0.54 |
| RDB Methods | DIN-SQL | 12.25 | 2.17 | 1.23 | 5.14 |
| TSDB Methods | PromCopilot | 1.80 | 0.22 | 0.07 | 0.69 |

### Ablation Study
To isolate the effect of heterogeneous query syntax from inherent question difficulty, the authors select failure cases whose sole error type is a syntax error, keep the natural-language questions unchanged, convert the underlying TSDBs into relational databases (e.g., SQLite) formatted like BIRD with manually verified SQL gold queries, and compare EX against standard RDB benchmarks:

| Setting / Benchmark | Target Syntax | EX (%) | Note |
|---------------------|---------------|--------|------|
| Original (syntax-error-only subset) | Diverse TSDB | 0.00 | Failing cases under native TSDB syntaxes |
| w/ conversion (TSDB → RDB) | Standard SQL | 32.21 | Substantial recovery on identical questions |
| BIRD (reference) | Standard SQL | 56.91 | General-purpose RDB benchmark |
| Spider 2.0-lite (reference) | Standard SQL | 22.94 | Enterprise-scale RDB benchmark |

Additionally, the authors manually inspect 600 randomly sampled DeepSeek-V4-Pro examples to break down failure modes (multiple error types may co-occur per case) and test PromCopilot's domain transferability:

| Diagnostic Axis | Subcategory | Proportion / EX | Key Mechanism & Cause |
|-----------------|-------------|-----------------|-----------------------|
| Error Taxonomy | Query syntax errors | 75.29% | Structure errors 42.50% (e.g., operator order) + Function/keyword misuse 32.79% |
| Error Taxonomy | Intent understanding errors | 61.43% | Time-specific intents cause 65.41% of intent errors (I1–I4: 26.31%/25.19%/7.52%/6.39%) |
| Error Taxonomy | Schema linking errors | 17.09% | Failing cases average 381k schema tokens vs. 115k tokens for other errors |
| TSDB Transfer | PromCopilot (Targeted domains) | 3.03% EX | Cloud services and AIOps monitoring only |
| TSDB Transfer | PromCopilot (Other domains) | 0.00% EX | Knowledge graph & prompts tightly coupled to Kubernetes/Prometheus |

### Key Findings
- **A wide gap remains between frontier LLMs and human experts**: Claude-Opus-5 leads overall at 48.98% EX (dominating Medium and Hard splits, while Gemini-3.7-Flash edges out Easy at 63.25%), and the top open-source model Kimi-K3 reaches 43.15%. All models remain nearly 38+ percentage points behind human performance (87.34%), with sharp degradation as intent count grows.
- **Specialized RDB and TSDB frameworks fail to transfer**: Strong BIRD frameworks collapse on TQTS-Bench (DeepEye-SQL achieves 5.83% EX; all RDB methods stay under 6.3%) because their prompts and refinement stages are hardcoded to SQL—even emitting SQL when PromQL is requested. Similarly, PromCopilot drops from 3.03% EX in its targeted cloud/AIOps domains to 0.00% elsewhere due to Kubernetes-specific knowledge graphs and prompts.
- **Syntax heterogeneity is the primary bottleneck rather than question comprehension**: Converting syntax-error-only TSDB cases into standard SQL lifts EX from 0.00% to 32.21% (exceeding Spider 2.0-lite's 22.94%). An appendix case study confirms that the model successfully generates a 766-token SQL query while failing on an equivalent 255-token Flux query, highlighting scarce pretraining coverage of specialized TSDB syntaxes.
- **Temporal intent reasoning and massive schemas compound the difficulty**: Time-specific intents account for 65.41% of all intent errors (led by window aggregation/resampling and temporal change analysis), while schema linking failures concentrate in ultra-long schemas averaging 381k tokens (versus 115k for other errors), amplified by lost-in-the-middle effects and tag/field ambiguities across 7 schema types.

## Highlights & Insights
- **Live multi-engine execution with format-normalized EX**: Rather than approximating TSDBs with static CSVs or SQLite tables, deploying 97 real databases (41.68 GB) across 23 live engines alongside a pivot-aware match policy sets a rigorous template that can be directly transferred to other non-relational Text-to-Query domains such as graph databases (Cypher/Gremlin) or log query engines (KQL/SPL).
- **Syntax-agnostic intent taxonomy paired with blind dual adjudication**: Distilling 9 domain-grounded intents from 1,405 real-world seed QAs decouples semantic difficulty from language verbosity, while hiding candidate answers during dual human re-execution eliminates subtle "executes-without-error-but-wrong-answer" noise.
- **Controlled TSDB-to-SQL ablation**: Holding the exact questions fixed while swapping only the target engine from diverse TSDB syntaxes to SQLite cleanly isolates syntax unfamiliarity as the dominant failure driver, pointing directly toward syntax-aware retrieval augmentation, multi-syntax post-training, and intermediate query representations.

## Limitations & Future Work
- **Backbone mismatch between specialized methods and direct LLMs**: In Table 1, all 5 RDB methods and PromCopilot are evaluated with GPT-4o-mini, whereas the direct LLM rows evaluate much newer frontier models (Claude-Opus-5, GPT-6-Sol, Kimi-K3) without reporting a zero-shot GPT-4o-mini baseline or running the frameworks on frontier backbones, partially entangling framework transfer failure with backbone capability gaps.
- **Error analysis restricted to a single weaker model**: Both the 600-example error breakdown (Section 4.3) and the SQL conversion ablation (Section 4.4) are conducted on DeepSeek-V4-Pro (22.51% EX). While this exposes abundant failure cases, the relative error distribution of top models like Claude-Opus-5 (48.98% EX) across syntax, temporal intent, and schema linking may differ.
- **Exclusion of licensed engines and single-turn evaluation**: Commercial engines requiring licenses (such as kdb+, widely used in quantitative finance) are omitted for accessibility; moreover, evaluation is single-turn (with head-truncation for long contexts) and does not yet benchmark agentic workflows equipped with execution feedback, documentation RAG, or iterative debugging.
- **Future directions**: Promising paths include compiling a syntax-agnostic temporal intermediate representation (IR) into target TSDB dialects, documentation-grounded syntax retrieval, schema pruning tailored to the 7 non-unified TSDB schema structures, and execution-guided multi-turn query repair agents.

## Related Work & Insights
- **vs Spider / BIRD / Spider 2.0**: These foundational RDB benchmarks drove Text-to-SQL progress across cross-domain generalization, external knowledge, and enterprise workflows, but remain anchored in unified SQL syntax and predominantly time-agnostic queries; TQTS-Bench expands the evaluation surface to 23 heterogeneous TSDB syntaxes, high-frequency telemetry domains, and 4 time-specific query intents.
- **vs TEFD / PromCopilot**: Prior TSDB benchmarks and systems focus on single engines and narrow domains—Flux for InfluxDB in TEFD and PromQL for cloud-native monitoring in PromCopilot; TQTS-Bench subsumes multi-syntax and multi-domain evaluation across 23 systems and 22 domains, revealing severe cross-domain and cross-syntax brittleness in specialized methods.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First comprehensive multi-syntax benchmark over 97 operational TSDBs and 23 query languages, with a well-grounded temporal intent taxonomy and format-normalized EX metric.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates frontier open/closed LLMs, RDB/TSDB baselines, and human experts alongside a 600-case error taxonomy and SQL conversion ablation; adding matched-backbone framework runs and top-model error breakdowns would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-structured exposition with crisp motivation, transparent annotation tool details, and concrete error examples.
- Value: ⭐⭐⭐⭐⭐ Directly addresses an under-evaluated industrial workload (IoT, AIOps, cloud monitoring) and provides actionable diagnostic signals for multi-syntax code generation, long-context schema linking, and database agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)
- [\[ACL 2025\] CoCo-Bench: A Comprehensive Code Benchmark for Multi-task Large Language Model Evaluation](../../ACL2025/code_intelligence/coco-bench_a_comprehensive_code_benchmark_for_multi-task_large_language_model_ev.md)
- [\[ACL 2025\] FEA-Bench: A Benchmark for Evaluating Repository-Level Code Generation for Feature Implementation](../../ACL2025/code_intelligence/feabench_repo_code_gen.md)
- [\[ACL 2025\] TeXpert: A Multi-Level Benchmark for Evaluating LaTeX Code Generation by LLMs](../../ACL2025/code_intelligence/texpert_a_multi-level_benchmark_for_evaluating_latex_code_generation_by_llms.md)
- [\[ICLR 2027\] DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis](datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis.md)

</div>

<!-- RELATED:END -->
