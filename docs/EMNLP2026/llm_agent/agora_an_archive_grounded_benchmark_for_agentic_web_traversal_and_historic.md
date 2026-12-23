---
distinctions: [Oral]
date: 2026-11-10
content_hash: f924da073f7d03c7
description: '[EMNLP 2026][LLM Agent] AGORA establishes an archive-grounded benchmark
  for workplace document reasoning comprising 9,664 authentic documents (372M tokens)
  across eight professional domains and 362 multi-hop queries with deterministic numeric
  answers, revealing significant agentic exploration bottlenecks with top models achieving
  only 59.39% accuracy.'
tags:
- EMNLP 2026
- LLM Agent
- benchmark
- document reasoning
- archive-grounded reasoning
- multi-hop QA
- tool-use
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/agora_an_archive_grounded_benchmark_for_agentic_web_traversal_and_historic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/agora_an_archive_grounded_benchmark_for_agentic_web_traversal_and_historic/) for clean math rendering, diagrams, and cross-venue search.

# AGORA: An Archive-Grounded Benchmark for Agentic Workplace Document Reasoning

**Conference**: EMNLP 2026  
**Paper**: [https://aclanthology.org/2026.emnlp-main.1237/](https://aclanthology.org/2026.emnlp-main.1237/)  
**Code**: [https://github.com/KYLN24/Agora](https://github.com/KYLN24/Agora)  
**Area**: LLM Agent  
**Keywords**: benchmark, document reasoning, archive-grounded reasoning, multi-hop QA, tool-use  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/agora_an_archive_grounded_benchmark_for_agentic_web_traversal_and_historic/](https://en.papernotes.org/EMNLP2026/llm_agent/agora_an_archive_grounded_benchmark_for_agentic_web_traversal_and_historic/)  

## TL;DR
AGORA establishes an archive-grounded, cross-domain benchmark for agentic workplace document reasoning containing 9,664 authentic documents (372M tokens) across eight professional domains and 362 deterministic numeric queries, demonstrating that frontier LLM agents struggle to navigate messy corporate archives with even the strongest model reaching only 59.39% accuracy.

## Background & Motivation
As large language models transition from conversational chatbots into autonomous agents capable of tool interaction and code execution, their core utility in enterprise environments shifts toward complex knowledge-work over internal organizational archives. In critical domains such as financial due diligence, legal analysis, and public policy formulation, analysts routinely sift through extensive, disorganized collections of internal files to verify disparate figures, harmonize conflicting definitions, convert heterogeneous reporting units, and execute multi-step numerical calculations. The defining difficulty of these workflows is not passive reading comprehension over a single clean document, but active, deliberate navigation and verification across a massive, messy corpus where critical evidence is sparse and surrounded by distractor material.

However, existing QA and agentic evaluation benchmarks fail to capture this enterprise setting due to severe paradigm gaps. Multi-hop QA benchmarks (such as HotpotQA, MuSiQue, and FRAMES) operate primarily over homogeneous, clean corpora like Wikipedia with explicit supporting fact annotations, omitting the file-format diversity and unstructured sprawl of corporate storage. Specialized document and table QA benchmarks (such as TAT-QA and FinanceBench) frame tasks as reading comprehension over pre-extracted snippets or single PDFs, bypassing active filesystem exploration and script-based computation. Meanwhile, modern web and OS agent benchmarks (such as GAIA, BrowseComp, and WebArena) target open-web browsing or live operating system interactions, which introduce non-reproducible web drift and lack static archive-grounded constraints. Even OfficeQA Pro, which combines retrieval with computation, derives from a single external data source (U.S. Treasury bulletins), limiting its domain generalizability and file diversity.

To bridge this fundamental gap, there is an urgent need for a benchmark that simultaneously enforces archive-groundedness (preventing parametric memorization or web drift), cross-domain breadth (testing generalization across varied institutional styles), deliberate agentic exploration (demanding long-range evidence chaining under finite context windows), and deterministic evaluation. **Core idea: construct an archive-grounded, cross-domain workplace document reasoning benchmark (AGORA) spanning 8 professional domains, 9,664 authentic documents, and 372M tokens paired with 362 deterministic numeric tasks, created through an automated agentic pipeline featuring cross-document bridging synthesis, leakage-preventing obfuscation, and dual-subagent trajectory verification.**

## Method

### Overall Architecture
AGORA grounds agent evaluation in authentic enterprise document archives using a modular three-phase construction pipeline: Multi-Domain Data Collection and Preprocessing (Phase Ⅰ), Agentic Task Synthesis (Phase Ⅱ), and Quality Control & Verification (Phase Ⅲ). During evaluation, agents are deployed in an isolated Linux sandbox (mini-swe-agent) equipped with standard Bash utilities. The agent must autonomously traverse mounted directory collections under `/workspace/documents/`, parse heterogeneous files (PDFs, Markdown, spreadsheets, CSVs), reconcile conflicting metrics and units via Python scripts, and produce an exact numeric result enclosed in `<answer> ... </answer>` tags.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Domain Document Collection<br/>8 occupational domains · PDF/Markdown/Excel/CSV"] --> B["Information-Density Scoring & Hierarchical Indexing<br/>numeric/temporal/table heuristics · Top-100 seed chunks"]
    B --> C["Cross-Document Task Synthesis & Obfuscation<br/>vector bridging · lexical/structural leakage removal"]
    C --> D["Three-Tier Quality Control & Dual-Subagent Audit<br/>parametric filtering · blind vs guided trajectory check"]
    D --> E["Sandbox Bash Agent Evaluation<br/>isolated container · deterministic exact match verification"]
```

### Key Designs

**1. Information-Density Scoring & Hierarchical Indexing: Overcoming Archive Clutter and Seed Selection Bottlenecks**

Authentic enterprise archives (spanning Agriculture & Resources, Architecture & Facilities, Business & Marketing, Education & Academia, Finance & Economics, Healthcare & Medicine, Law, and Technology & Manufacturing) contain vast amounts of low-information content such as table-of-contents, title pages, and sparse text fragments. The authors convert raw PDFs into Markdown via dots.ocr and process all documents into standardized chunks (5-page PDF windows, 8,000-token sliding Markdown windows with 800-token overlap, and structured profile summaries for Excel/CSV sheets). To guide task synthesis toward computationally rich material without expensive exhaustive LLM scans, an additive heuristic scoring formula quantifies information density:
$$S(c) = \min\left(30, 5000 \cdot \frac{|N(c)|}{|c|}\right) + \min\left(20, \frac{\text{tokens}(c)}{50}\right) + S_{\text{type}}(c)$$
where $|N(c)|/|c|$ measures numeric token density, and length rewards the capacity for multi-row data. Spreadsheets receive bonuses for row counts ($\text{rows}/100$, capped at 15), column counts (capped at 10), numeric columns, and year spans $2 \cdot (\text{year}_{\max} - \text{year}_{\min})$; Markdown and PDF chunks receive up to 12 points for embedded tables. Chunks with fewer than 20 tokens or leading directory keywords are discarded. The top-100 scoring chunks per domain are retained as synthesis seeds and embedded into a vector database alongside hierarchical summaries (chunk, document, and domain levels) generated by GPT-5.5 to enable multi-granularity retrieval.

**2. Cross-Document Task Synthesis & Obfuscation: Enforcing Multi-Hop Traversal while Suppressing Leakage**

A generator agent uses the seed chunks and vector search to identify cross-document bridging facts across disjoint files, formulating multi-step questions that mandate evidence integration, a reference reasoning chain, and Python verification code. However, raw synthesized questions often suffer from "lexical leakage" (rare technical terms that allow instant grep retrieval) or "structural leakage" (explicitly stating intermediate target entities, bypassing preliminary hops). AGORA implements a rigorous obfuscation phase: an adversarial suite simulates 1-to-2 turn agent searches; any exposed entity or revealing keyword is systematically rewritten into role-based functional descriptions or business-context circumlocutions (e.g., transforming a specific scheme name into "the project presented as the technology-specific capital-buildout exception"). The rewritten query preserves the multi-file dependency graph while forcing the agent to infer intermediate entities through semantic reasoning.

**3. Three-Tier Quality Control & Dual-Subagent Audit: Eliminating Ambiguity and Guaranteeing Hardness**

To ensure every task is unsolvable by shortcuts yet reliably solvable via rigorous reasoning, AGORA applies a three-tier filter. First, DeepSeek-V4-Pro evaluates questions in a closed-book mode (no documents mounted); any task answered correctly from parametric memory alone is discarded. Second, a three-model panel (GPT-5.5, DeepSeek-V4-Flash, DeepSeek-V4-Pro) attempts the tasks in the full sandbox; items solved by all three are eliminated to enforce sufficient difficulty. Third, an impartial Task Reviewer deploys two independent solving agents: Subagent A (Blind Solve, given only the question) and Subagent B (Guided Solve, given the question and reference reasoning chain without the final answer). The reviewer inspects their full trajectory logs, file access patterns, and code execution to confirm that the evidence is complete, the reasoning chain is valid, and no ambiguity exists. Surviving candidates undergo final human expert verification, yielding 362 curated benchmark tasks.

### Benchmark & Evaluation Protocol
Evaluations run inside an isolated E2B Docker container (2 vCPUs, 4GB RAM, no internet access, 3,600-second timeout) pre-installed with Python 3, scientific libraries (pandas, numpy, scipy), parsing packages (openpyxl, lxml, pdfplumber), and command-line tools (ripgrep, jq, fd, tree). Agents interact through mini-swe-agent with a maximum budget of 200 turns, executing bash commands and terminating upon emitting the `<answer> ... </answer>` tag. Performance is measured using Exact Match Accuracy (Acc, %) against ground-truth numeric targets with standardized formatting normalization.

## Key Experimental Results

### Main Results: Frontier and Open-Weight Model Performance Across Eight Domains
Eight frontier proprietary and open-weight models were evaluated under identical mini-swe-agent harnesses and maximum reasoning effort. The results demonstrate a sharp two-tier performance split:

| Model | Agri (71) | Arch (29) | Biz (50) | Edu (49) | Fin (39) | Health (34) | Law (35) | Tech (55) | Overall (%) |
|---|---|---|---|---|---|---|---|---|---|
| **Gemini-3.1-Pro** | **66.20** | **68.97** | **72.00** | **59.18** | 41.03 | **64.71** | 51.43 | 49.09 | **59.39** |
| **GPT-5.5** | 60.56 | 58.62 | 38.00 | 48.98 | 53.85 | 52.94 | **62.86** | **61.82** | 54.70 |
| **GLM-5.1** | 59.15 | 58.62 | 38.00 | 34.69 | **56.41** | 50.00 | 51.43 | 52.73 | 50.00 |
| **DeepSeek-V4-Pro** | 43.66 | 55.17 | 42.00 | 38.78 | 46.15 | 50.00 | 51.43 | 47.27 | 45.86 |
| **DeepSeek-V4-Flash** | 45.07 | 41.38 | 34.00 | 46.94 | 38.46 | 44.12 | 31.43 | 36.36 | 40.06 |
| **Qwen3.5-35B-A3B** | 7.04 | 6.90 | 12.00 | 12.24 | 2.56 | 17.65 | 17.14 | 16.36 | 11.33 |
| **Gemini-3.1-Flash-Lite**| 4.23 | 6.90 | 2.00 | 10.20 | 5.13 | 5.88 | 2.86 | 12.73 | 6.35 |
| **Qwen3.5-9B** | 2.82 | 0.00 | 8.00 | 2.04 | 0.00 | 0.00 | 5.71 | 3.64 | 3.04 |

### Ablation Study: Document Scope and Agent Harness Variations
To analyze retrieval complexity and scaffold dependence, the authors conducted controlled ablations on a 104-task representative subset (13 tasks per domain):

| Setting / Scope | Model | Agri | Arch | Biz | Edu | Fin | Health | Law | Tech | Overall (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Paired domain (Default)** | GPT-5.5 | 61.54 | 61.54 | 38.46 | 46.15 | 53.85 | 53.85 | 61.54 | 61.54 | 54.81 |
| **Paired domain (Default)** | DeepSeek-V4-Pro | 46.15 | 53.85 | 38.46 | 38.46 | 46.15 | 53.85 | 46.15 | 46.15 | 46.15 |
| **All domains, foldered** | GPT-5.5 | 61.54 | 38.46 | 53.85 | 38.46 | 61.54 | 46.15 | 76.92 | 76.92 | 56.73 |
| **All documents, flat** | GPT-5.5 | 53.85 | 30.77 | 23.08 | 23.08 | 53.85 | 38.46 | 46.15 | 38.46 | **38.46** |
| **All documents, flat** | DeepSeek-V4-Pro | 30.77 | 53.85 | 30.77 | 30.77 | 46.15 | 38.46 | 23.08 | 46.15 | **37.50** |
| **Harness: OpenHands** | GPT-5.5 | 61.54 | 69.23 | 76.92 | 76.92 | 69.23 | 53.85 | 76.92 | 61.54 | **68.27** |
| **Harness: OpenHands** | DeepSeek-V4-Pro | 46.15 | 69.23 | 46.15 | 30.77 | 61.54 | 53.85 | 46.15 | 61.54 | 51.92 |
| **Harness: OpenClaw** | GPT-5.5 | 69.23 | 53.85 | 53.85 | 61.54 | 76.92 | 61.54 | 46.15 | 61.54 | 60.58 |

### Key Findings
- **Severe Frontier Ceiling and Tier Stratification**: Even the highest-performing model, Gemini-3.1-Pro, achieves only 59.39% overall accuracy, confirming that archive-grounded workplace reasoning is far from solved. Models partition sharply into a frontier tier (40%–60%) and an underperforming lower tier (3%–11%), separated by an enormous 28.73-point chasm.
- **Cross-Domain Rank Inversions**: Aggregate scores mask dramatic per-domain performance variance. While Gemini-3.1-Pro leads overall and dominates Business (72.00% vs GPT-5.5's 38.00%), it plummets to 41.03% on Finance, where it is outperformed by GLM-5.1 (56.41%), GPT-5.5 (53.85%), and DeepSeek-V4-Pro (46.15%). GPT-5.5 achieves its highest scores on Law (62.86%) and Tech (61.82%). This demonstrates that agentic competence is strongly domain-dependent.
- **Evidence-Centric Failures and Diminishing Returns of Search**: Annotation of failure traces reveals that frontier model errors are overwhelmingly driven by evidence grounding issues (Incomplete Inspection, Evidence Misidentification, and Instruction Non-Following), whereas hallucination remains below 12% (compared to ~40% for smaller models). Trajectory analysis shows that correct solutions concentrate within 10–40 turns; trajectories extending past 60 turns suffer from persistent direction loss and rarely succeed.
- **Search Space Expansion Penalty**: Flattening the document repository into a single unorganized directory drops GPT-5.5's accuracy from 54.81% to 38.46%, highlighting that unguided retrieval across uncurated files poses a severe operational hurdle.

## Highlights & Insights
- **Adversarial Obfuscation for Leakage Prevention**: Rewriting explicitly identifiable entities into functional operational roles eliminates trivial keyword searches while maintaining the authentic relational structure of complex enterprise tasks.
- **Dual-Subagent Trajectory Auditing**: Employing blind-solve and reference-guided subagents in parallel to audit task solvability, file necessity, and reasoning validity offers an effective methodological framework for high-integrity automated data generation.
- **Domain-Specific Fragility of Frontier Reasoners**: The empirical finding that the strongest model exhibits the widest cross-domain spread (30.97 points) underscores that high general reasoning capability does not guarantee consistent cross-vertical reliability.

## Limitations & Future Work
- **Non-Exhaustive Enterprise Verticals**: While AGORA spans eight major occupational domains derived from formal taxonomy standards, specialized industrial settings (e.g., hardware telemetry, CAD engineering archives) remain unrepresented.
- **Risk of Pretraining Corpus Contamination**: As web-scale corpora continue to ingest public corporate records, closed-book filtering guarantees may erode over time, necessitating continuous synthetic dataset refresh cycles.
- **Text-Centric Intermediate Representation**: Translating non-textual office artifacts into post-OCR Markdown and table profiles simplifies tool-use evaluation but abstracts away raw visual and spatial multi-modal perception.

## Related Work & Insights
- **vs OfficeQA Pro**: OfficeQA Pro evaluates grounded reasoning over enterprise material, but is restricted to U.S. Treasury bulletins. AGORA expands coverage to eight diverse domains, multi-format sources, and multi-source cross-referencing.
- **vs GAIA & BrowseComp**: GAIA and BrowseComp evaluate open-web agents where environments are subject to web drift and non-deterministic outcomes. AGORA enforces a bounded, immutable sandbox environment with deterministic numeric verification.
- **vs TAT-QA & FinanceBench**: Traditional document QA datasets provide pre-selected contexts or evaluate single documents as reading comprehension. AGORA requires agents to explore thousands of files across hundreds of millions of tokens under tight context budgets.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates archive-grounded agentic reasoning with rigorous anti-leakage obfuscation and dual-subagent validation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 8-model evaluation, failure taxonomy breakdown, scope ablations, and a 40-item human baseline (82.5%).
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, rigorous technical prose, and insightful behavioral analysis of agent failure modes.
- Value: ⭐⭐⭐⭐⭐ An indispensable benchmark for testing autonomous enterprise agents against real-world, disorganized document collections.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] WARC-Bench: Web Archive based Benchmark for GUI Subtask Executions](../../ICLR2026/llm_agent/warc-bench_web_archive_based_benchmark_for_gui_subtask_executions.md)

</div>

<!-- RELATED:END -->
