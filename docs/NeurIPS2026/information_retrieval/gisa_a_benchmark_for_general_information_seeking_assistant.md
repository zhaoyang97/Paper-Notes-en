---
title: >-
  [Paper Note] GISA: A Benchmark for General Information Seeking Assistant
description: >-
  [NeurIPS 2026][Information Retrieval & RAG][Search Agents] Addressing key flaws in current search agent benchmarks—such as reverse-engineered queries, artificial separation of depth and breadth, static answers vulnerable to pre-training contamination, and unstable LLM judges—GISA introduces a human-crafted benchmark featuring four structured answer types, dynamic live subsets, and complete human search trajectories for process-level supervision.
tags:
  - "NeurIPS 2026"
  - "Information Retrieval & RAG"
  - "Search Agents"
  - "Benchmark Evaluation"
  - "Information Retrieval"
  - "Deterministic Evaluation"
  - "Human Search Trajectories"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/information_retrieval/gisa_a_benchmark_for_general_information_seeking_assistant/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/information_retrieval/gisa_a_benchmark_for_general_information_seeking_assistant/) for clean math rendering, diagrams, and cross-venue search.

# GISA: A Benchmark for General Information Seeking Assistant

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08543](https://arxiv.org/abs/2602.08543)  
**Code**: [https://github.com/RUC-NLPIR/GISA](https://github.com/RUC-NLPIR/GISA)  
**Area**: Information Retrieval & RAG  
**Keywords**: Search Agents, Benchmark Evaluation, Information Retrieval, Deterministic Evaluation, Human Search Trajectories  
**Web**: [https://en.papernotes.org/NeurIPS2026/information_retrieval/gisa_a_benchmark_for_general_information_seeking_assistant/](https://en.papernotes.org/NeurIPS2026/information_retrieval/gisa_a_benchmark_for_general_information_seeking_assistant/)  

## TL;DR
Addressing key flaws in current search agent benchmarks—such as reverse-engineered queries, artificial separation of depth and breadth, static answers vulnerable to pre-training contamination, and unstable LLM judges—GISA introduces a human-crafted benchmark featuring four structured answer types, dynamic live subsets, and complete human search trajectories for process-level supervision.

## Background & Motivation
Large language model (LLM)-driven search agents have rapidly become foundational to next-generation information retrieval systems, evolving from passive single-turn question-answering pipelines into sophisticated autonomous agents capable of dynamic multi-turn web browsing and synthesis (e.g., OpenAI Deep Research and Gemini Deep Research). However, the benchmarks used to systematically evaluate general-purpose information-seeking capabilities suffer from deep structural limitations. Predominant benchmarks such as BrowseComp frequently rely on reverse-engineering tasks backward from pre-selected answers. While this design artificially manufactures challenging tasks, the resulting queries diverge sharply from authentic human curiosity and information needs, and some are even unsolvable via natural forward exploration.

Furthermore, current benchmarks routinely segregate search dimensions into an artificial dichotomy: benchmarks like InfoDeepSeek and xbench-DeepSearch assess vertical deep search (navigating through multiple hyperlinks to unearth a specific needle in a haystack), whereas benchmarks like WideSearch emphasize horizontal breadth (broad atomic information gathering and tabular compilation). Real-world information retrieval organically couples both dimensions. Compounding these issues, existing datasets predominantly rely on static answer keys. As newer foundation models absorb increasingly current pre-training web snapshots, benchmarks risk measuring mere parametric memorization rather than autonomous search competence. Additionally, relying on LLM-as-a-judge scoring frameworks introduces substantial subjectivity, randomness, and formatting bias.

This paper addresses these gaps by grounding benchmark creation in genuine human browsing curiosity, crafting tasks that unify horizontal aggregation and vertical deep reasoning, and employing strict structured schemas to enable deterministic programmatic evaluation. **Core idea: construct GISA through a four-stage "brainstorming, query refinement, trajectory collection, and quality checking" pipeline containing 373 authentic queries formatted into item, set, list, and table structures for deterministic metric-based evaluation, partitioned into stable and live subsets to counteract memorization, and accompanied by complete human search trajectories.**

## Method

### Overall Architecture
GISA is designed as a human-centered benchmark construction and evaluation pipeline balancing task complexity, authenticity, and reproducibility. The overall architecture spans a four-stage curation workflow, rigorous schema constraints for structured answer types, and an automated normalization and deterministic scoring engine. The workflow originates from expert exploration across 10 broad topic domains, filters out trivial or pre-aggregated answers, captures fine-grained human search interactions, and evaluates model outputs converted into TSV format within Markdown code blocks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Authentic Web Browsing & Exploration"] --> B["Stage 1: Curiosity-Driven Seed Query Generation"]
    B --> C["Stage 2: Schema Refinement & Structured Formatting"]
    C --> D["Stage 3: Browser-Logged Trajectory & Ground-Truth Annotation"]
    D --> E["Stage 4: Consistency Checks, Fact Verification & Memorization Filtering"]
    E --> F["Deterministic Metric Evaluation & Process Behavioral Analysis"]
```

### Key Designs

**1. Curiosity-Driven Forward Formulation and Dual-Dimension Task Refinement**
To circumvent the unnaturalness and insolvability of reverse-engineered benchmarks, GISA employs an open-ended browsing strategy grounded in cognitive curiosity models. Fifteen graduate students specializing in information retrieval explore 10 diverse domains (ranging from Politics and History to Science and Technology) and record authentic inquiries triggered by live web pages. During refinement, annotators perform a preliminary feasibility search to eliminate trivial queries whose answers already exist in pre-aggregated snippets. For instance, rather than asking for the total count of South Korean presidents, annotators formulate a schema requiring a table of all presidents alongside whether each declared martial law during their tenure. This formulation forces agents to perform both wide aggregation (identifying the complete roster of presidents) and deep reasoning (conducting independent historical investigations into each individual's record), unifying horizontal summarization and vertical verification into a single realistic task.

**2. Four Structured Answer Schemas and Deterministic Evaluation**
To eliminate the subjectivity, prompt sensitivity, and hallucinations of LLM judges, GISA restricts all target outputs into four structured schemas: items, sets, lists, and tables. Models must encapsulate predictions in TSV format within Markdown code blocks, which pass through a multi-tiered regex and normalization pipeline that standardizes column headers, strips currency/percentage symbols, normalizes punctuation and whitespace, and rounds floating-point numbers. In addition to universal Exact Match (EM), GISA applies tailored metrics per format: set-level $F_1$ for unordered sets; and for ordered lists, standard $F_1$ for content precision/recall alongside an order-aware Sequence Matcher score:
$$\text{Order Score} = \frac{2M}{T}$$
where $M$ denotes the count of elements matching both content and position within contiguous sequences, and $T$ is the total number of items across both lists. For tabular queries, GISA assesses precision and recall via row-level $F_1$ (requiring complete row consistency) and item-level $F_1$ (evaluating individual cell correctness), guaranteeing fully reproducible, code-level deterministic evaluation.

**3. Anti-Contamination Live Subset Partitioning and Memorization Auditing**
To prevent evaluation decay as LLM training cutoffs advance, GISA categorizes queries into a stable subset (223 queries immutable for at least three years) and a live subset (150 queries subject to real-world updates), which the authors maintain and refresh monthly. Before final benchmark inclusion, every candidate undergoes a strict parametric memorization check using DeepSeek-V3.2 with web browsing and chain-of-thought disabled. Any query perfectly answered using only internal weights is deemed contaminated by pre-training data and discarded. The final 373 queries (comprising 22 items, 50 sets, 48 lists, and 253 tables) strictly demand real-time or external retrieval.

**4. Process-Level Human Search Trajectory Logging and Behavioral Profiling**
Unlike existing benchmarks that treat evaluation as a black-box mapping from prompt to final answer, GISA logs full millisecond-level human search trajectories via a custom browser extension. The tool captures issued Google queries, SERP contents, page click-through sequences, and navigation timestamps while explicitly forbidding annotators from using AI summaries or external LLMs. Verifiers cross-check that every corrected answer is strictly deducible from the recorded interaction path. These trajectories serve as gold-standard references for process reward modeling (PRM) and behavioral cloning, while enabling quantitative behavioral comparisons across search similarity, search diversity, and browsing similarity.

## Key Experimental Results

### Main Results
The authors evaluate a broad suite of ReAct-based agents (powered by Google Serper and Jina Reader, capped at 30 tool calls) and leading commercial search and research systems. All systems share identical prompt instructions and format specifications.

| Model / System | Architecture Mode | Item EM (%) | Set F1 (%) | List Order (%) | Table Row-F1 (%) | Overall EM (%) | Avg. Tool Calls (Search / Browse) |
|---|---|---|---|---|---|---|---|
| Claude 4.5 Sonnet | ReAct (thinking) | 63.64 | 64.86 | 56.42 | 49.92 | **19.30** | 7.57 / 4.63 |
| Qwen3-Max | ReAct (thinking) | 59.09 | 63.45 | 64.08 | 48.48 | 17.96 | 11.50 / 8.94 |
| Claude 4.5 Sonnet | ReAct (non-thinking) | 59.09 | 60.87 | 57.78 | 47.85 | 16.36 | 10.11 / 5.67 |
| GPT-5.2 | ReAct (thinking) | 63.64 | 62.70 | 53.17 | 43.04 | 15.82 | 8.14 / 13.78 |
| Kimi K2.5 | ReAct (thinking) | **68.18** | 61.71 | 48.81 | 45.19 | 15.55 | 13.02 / 7.89 |
| Gemini 3 Pro (high) | ReAct (thinking) | 50.00 | 62.66 | 60.12 | 47.01 | 15.28 | 11.87 / 5.79 |
| DeepSeek-V3.2 | ReAct (thinking) | 63.64 | 60.79 | 60.41 | 43.44 | 14.47 | 12.14 / 12.35 |
| Google Search AI Mode | Commercial Search | 31.82 | 46.34 | 39.36 | 31.15 | 9.38 | - / - |
| OpenAI o4-mini DeepResearch | Commercial Deep Research | 18.18 | 63.03 | 52.59 | 36.78 | 7.78 | 69.88* / - |
| Perplexity Sonar Pro Search | Commercial Search | 22.73 | 47.04 | 33.16 | 34.76 | 7.51 | - / - |
| GPT-4o Search Preview | Commercial Search | 13.64 | 38.70 | 36.00 | 29.59 | 5.63 | 1.00* / - |

### Ablation Study & Detailed Analyses
The benchmark includes detailed analyses across reasoning modes, live vs. stable subset contamination, human-versus-model behavioral divergence, and test-time compute scaling.

| Analysis Dimension / Model | Evaluated Configurations | Key Metrics & Numerical Results | Core Findings & Mechanisms |
|---|---|---|---|
| Thinking Mode Benefit (Claude 4.5) | non-thinking vs. thinking | Overall EM: 16.36% → 19.30% | Thinking enables structured planning, self-correction, and more disciplined tool invocation |
| Thinking Mode Benefit (DeepSeek-V3.2) | non-thinking vs. thinking | Overall EM: 11.53% → 14.47% | Thinking mode noticeably improves table formatting adherence and multi-row verification |
| Contamination Audit (Kimi K2.5) | Stable subset vs. Live subset | Overall EM: 18.39% vs. 11.33% | Late-release models display inflated performance on stable queries due to pre-training memorization |
| Contamination Audit (Claude 4.5) | Stable subset vs. Live subset | Overall EM: ~19% vs. ~19% | Older baseline exhibits balanced performance, verifying true retrieval-grounded capability |
| Human vs. Agent Search Patterns | Humans vs. Claude 4.5 (T) | Queries: 3.53 vs. 7.57; Pages browsed: 19.03 vs. 4.63 | Humans prioritize deep reading of few queries; agents over-query search engines and skim few pages |
| Inference-Time Scaling (Qwen3-Max) | $k=1$ to $k=16$ (Best@k) | Best@k: 8.90% → 22.22% (2.5× gain) | High latent problem-solving potential exists across random seeds, but majority voting lags behind |

### Key Findings
- **Substantial ceiling for search agents**: Even top-performing Claude 4.5 Sonnet (thinking) achieves only 19.30% overall EM, and its performance drops sharply to 13.04% on table tasks, revealing acute bottlenecks in multi-step task planning, link traversal, and schema-constrained information assembly.
- **Commercial deep research engines struggle on strict schemas**: Commercial systems like OpenAI o4-mini Deep Research and Perplexity Sonar Pro show pronounced deficiencies in instruction following, generating tabular formatting deviations that heavily degrade exact matching. Single-turn engines like GPT-4o Search Preview are structurally incapable of handling multi-hop tasks.
- **Tool efficiency trumps sheer volume**: Claude 4.5 tops the benchmark with modest tool usage (7.57 searches, 4.63 browses, averaging $1.37/query). Conversely, models like DeepSeek-V3.2 and GLM-4.7 issue over 20 tool calls and process 500k+ input tokens, where accumulated retrieved noise degrades synthesis accuracy.

## Highlights & Insights
- **Authentic curiosity eliminates artificial hardness**: Grounding query generation in natural human browsing breaks away from reverse-engineered QA puzzles, setting a realistic standard for general-purpose information assistants.
- **Deterministic scoring bypasses LLM-judge subjectivity**: Enforcing item, set, list, and table outputs with normalized text cleaning and Sequence Matcher metrics ensures 100% objective, scriptable, and reproducible evaluation without LLM bias.
- **Human search trajectories unlock process-level interpretability**: Logging millisecond-accurate clickstreams and query evolutions provides an invaluable gold-standard dataset for process reward modeling, exposing the core behavioral gap between human deep reading and agent over-querying.

## Limitations & Future Work
- **Benchmark scale and multimodality**: With 373 instances requiring >1 human hour per task, GISA is optimized for evaluation rather than massive supervised fine-tuning. Furthermore, it operates purely on text and web links, omitting multimodal charts, video analysis, and direct visual GUI interactions.
- **Fixed tool invocation horizon**: A fixed ceiling of 30 tool calls per query prematurely terminates information collection on certain massive horizontal tables, pointing to the need for dynamic inference budget allocation.

## Related Work & Insights
- **vs. BrowseComp / BrowseComp-ZH**: BrowseComp pioneered web browsing evaluation but relies on backward-engineered trivia queries focused narrowly on deep vertical hops. GISA builds forward from human curiosity and balances vertical reasoning with horizontal tabular synthesis.
- **vs. WideSearch / DeepWideSearch**: WideSearch concentrates solely on broad collection without forward-feasibility verification, while DeepWideSearch merges datasets without human search traces. GISA provides unified depth-and-breadth tasks, anti-contamination live subsets, and complete human search trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves the reverse-engineering dilemma, eliminates LLM-judge instability, and provides complete human interaction trajectories.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 frontier models and commercial engines with thorough ablations on thinking mode, contamination, and search patterns.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous four-stage methodology, transparent annotation protocols, and precise mathematical metric formulations.
- Value: ⭐⭐⭐⭐⭐ Delivers an authoritative, reproducible benchmark and process supervision dataset for autonomous search agent research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] AIR-Bench: Automated Heterogeneous Information Retrieval Benchmark](../../ACL2025/information_retrieval/air-bench_automated_heterogeneous_information_retrieval_benchmark.md)
- [\[ACL 2025\] CoIR: A Comprehensive Benchmark for Code Information Retrieval Models](../../ACL2025/information_retrieval/coir_a_comprehensive_benchmark_for_code_information_retrieval_models.md)
- [\[ACL 2025\] Atomic LLM: A Fine-Grained Information Retrieval Evaluation Benchmark for Language Models](../../ACL2025/information_retrieval/atomic_llm_a_fine-grained_information_retrieval_evaluation_benchmark_for_languag.md)
- [\[ACL 2026\] PL-MTEB: Polish Massive Text Embedding Benchmark](../../ACL2026/information_retrieval/pl-mteb_polish_massive_text_embedding_benchmark.md)
- [\[ACL 2025\] HoH: A Dynamic Benchmark for Evaluating the Impact of Outdated Information on Retrieval-Augmented Generation](../../ACL2025/information_retrieval/hoh_a_dynamic_benchmark_for_evaluating_the_impact_of_outdated_information_on_ret.md)

</div>

<!-- RELATED:END -->
