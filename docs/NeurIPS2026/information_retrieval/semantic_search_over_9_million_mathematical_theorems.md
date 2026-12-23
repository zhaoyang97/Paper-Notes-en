---
date: 2026-10-28
content_hash: dfe0d6416f588940
description: '[NeurIPS 2026][Information Retrieval & RAG][semantic search] By extracting
  a 9.2-million theorem corpus from arXiv and 7 open-source texts, this work formulates
  theorem retrieval as an asymmetric task via LLM-generated natural-language slogans
  and a two-stage vector index, achieving a 45.0% theorem-level Hit@20 on expert mathematician
  queries.'
tags:
- NeurIPS 2026
- Information Retrieval & RAG
- semantic search
- mathematical information retrieval
- theorem retrieval
- text embeddings
- large language models
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems/) for clean math rendering, diagrams, and cross-venue search.

# Semantic Search over 9 Million Mathematical Theorems

**Conference**: NeurIPS 2026  
**arXiv**: [2602.05216](https://arxiv.org/abs/2602.05216)  
**OpenReview**: [https://openreview.net/forum?id=GcmwQESSmp](https://openreview.net/forum?id=GcmwQESSmp)  
**Paper**: [https://arxiv.org/abs/2602.05216](https://arxiv.org/abs/2602.05216)  
**Code**: [https://github.com/uw-math-ai/theorem-search](https://github.com/uw-math-ai/theorem-search)  
**Area**: Information Retrieval & RAG  
**Keywords**: semantic search, mathematical information retrieval, theorem retrieval, text embeddings, large language models  
**Web**: [https://en.papernotes.org/NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems/](https://en.papernotes.org/NeurIPS2026/information_retrieval/semantic_search_over_9_million_mathematical_theorems/)  

## TL;DR
By extracting a 9.2-million theorem corpus from arXiv and 7 open-source texts, this work formulates theorem retrieval as an asymmetric task via LLM-generated natural-language slogans and a two-stage vector index, achieving a 45.0% theorem-level Hit@20 on expert mathematician queries.

## Background & Motivation
Mathematical knowledge is fundamentally organized around discrete modular statements: theorems, lemmas, propositions, and corollaries. When research mathematicians establish a new deduction or when AI agents conduct automated formal proof synthesis, their goal is typically to verify whether a specific lemma or theorem already exists in the vast literature rather than locate an entire paper. Studies of retracted preprints reveal that approximately 2.5% of withdrawn arXiv papers are retracted specifically because the main results had already been proved in earlier works; similarly, leading LLM reasoners regularly re-prove decades-old lemmas due to a lack of targeted literature grounding. Yet existing academic discovery tools, including Google Scholar, arXiv advanced search, and web-grounded commercial LLMs, operate strictly at the level of whole papers, forcing scholars to manually scan dozens of pages to locate an isolated statement.

The core tension underlying theorem-level search is the vast semantic gap between the symbolic, macro-heavy LaTeX syntax used in paper bodies and the high-level, informal conceptual language mathematicians naturally use when framing queries. Standard dense passage retrieval models trained on general prose perform poorly on symbol-dense equations, while existing formal math retrieval tools (e.g., LeanSearch over Mathlib4) cover only formal libraries containing tens to hundreds of thousands of statements—a tiny fraction of human mathematical knowledge. Scaling semantic search to informal, multi-author LaTeX literature requires overcoming three intertwined bottlenecks: brittle macro expansion across heterogeneous LaTeX environments, the failure of direct symmetric embedding on raw LaTeX symbols, and the requirement for interactive sub-second query latency across millions of high-dimensional vectors.

This paper tackles these challenges by transforming theorem search into an asymmetric informal-to-formal retrieval problem using LLM-synthesized natural-language descriptions called "slogans." **Core idea: construct a unified 9.2-million theorem corpus via multi-strategy cascading LaTeX extraction, represent each theorem by an LLM-generated natural-language slogan conditioned on paper context, and deploy a two-stage binary-quantized HNSW and cosine reranking architecture for interactive web-scale retrieval.**

## Method

### Overall Architecture
The theorem search engine consists of an offline corpus construction and slogan representation pipeline coupled with an online two-stage vector indexing and ranking service. Offline, the system deploys a three-level fallback parsing pipeline across arXiv and seven open-source graduate mathematics repositories to extract 9.2 million theorem statements and author-defined notes. It then prompts a large language model with the theorem body and paper introduction to generate a concise, declarative ASCII slogan free of symbolic notation. Slogans are embedded via Qwen3-Embedding-8B into 4096-dimensional vectors and binary-quantized into PostgreSQL using the pgvector extension with an HNSW index. Online, incoming natural-language queries undergo length-based repetition augmentation, are mapped to the shared embedding space, coarsely retrieved via Hamming distance over binary signatures, and finally reranked in real time using exact cosine similarity with optional citation boosting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Mathematical Corpora<br/>arXiv + 7 open-source math texts"] --> B["Multi-Strategy Cascading Parser<br/>plasTeX AST → TeX Logging → Regex fallback"]
    B --> C["Context-Aware Slogan Generation<br/>Theorem body + paper introduction via LLM"]
    C --> D["Two-Stage Hybrid Retrieval & Reranking<br/>Binary-quantized HNSW Hamming pool + Cosine & citation score"]
    D --> E["Precise Theorem-Level Results<br/>Statement name, LaTeX body, paper link, verification"]
```

### Key Designs

**1. Multi-Strategy Cascading Parser: robust statement extraction across millions of heterogeneous LaTeX sources**
Because authors define theorem environments using arbitrary macros, styling packages, and custom counters, no single parsing technique can achieve both high accuracy and comprehensive recall across arXiv. The authors design a hierarchical three-stage fallback extraction pipeline. The primary engine uses the Python library plasTeX to parse LaTeX sources into a structured Document Object Model (DOM) abstract syntax tree, extracting the statement type (Theorem, Lemma, Proposition, Corollary), reference number, optional note (e.g., "Theorem 3.9 (Shokurov reduction)"), and body while expanding author-defined preamble macros (such as `\R \to \mathbb{R}`). For documents where plasTeX fails due to unknown LaTeX packages, the pipeline seamlessly falls back to a custom TeX Logging package that records theorem metadata at compiler level. If TeX compilation also fails, a regex-based parser acts as a final safety net over environment delimiters. This cascading strategy extracted 9.2 million theorems from arXiv alongside 38,974 statements from curated open-source texts like the Stacks Project, ProofWiki, and the HoTT Book, with automated heuristic filtering to discard truncated or corrupted statements.

**2. Context-Aware Slogan Generation: bridging the symbolic gap via asymmetric natural-language representation**
Embedding raw LaTeX strings directly produces poor semantic similarity because dense encoders struggle with mathematical syntax and mathematicians formulate queries in conceptual natural language (e.g., "a rational variety is simply connected"). To resolve this representation mismatch, the system prompts large language models (such as DeepSeek-V3 or Claude 3.5 Sonnet) to synthesize an accurate, plain-ASCII natural-language "slogan" of at most four sentences for each theorem, explicitly stripping away raw symbols, proof steps, and document-specific numbering. Furthermore, recognizing that mathematical lemmas are often opaque when isolated from the overarching definitions and objectives of a paper, the prompt supplies the LLM with the theorem body alongside the paper's first section (introduction). Conditioned on this rich global context, the LLM produces slogans that capture the functional role and technical significance of auxiliary lemmas, creating informative representations that align cleanly with user queries in the shared embedding space.

**3. Two-Stage Hybrid Retrieval & Reranking: sub-second interactive search over 9.2 million theorem vectors**
Performing full-rank floating-point cosine comparisons against 9.2 million 4096-dimensional vectors would incur prohibitive computational latency for interactive web applications. The authors implement a two-stage retrieval architecture within PostgreSQL using pgvector. Each 4096-dimensional embedding generated by Qwen3-Embedding-8B is binary quantized into a 4096-bit signature and indexed with a Hierarchical Navigable Small World (HNSW) graph. At query time, the system performs fast bitwise Hamming distance calculations to retrieve an adaptive candidate pool:
$$\text{pool\_size} = \text{clamp}(\max(200, 12 \times k), 200, 800)$$
where $k$ is the requested number of results. These top candidates are subsequently rescored using exact cosine similarity on their original full-precision embeddings. When enabled, a composite ranking function integrates scholarly authority into semantic relevance:
$$\text{score} = \cos(\mathbf{q}, \mathbf{d}) + \lambda \cdot \log(\max(\text{citations}, 1))$$
where $\lambda$ governs the citation boost. Additionally, because the embedding model expects multi-sentence inputs, short keyword queries (e.g., "Landau equation") risk getting drowned out by generic context tokens; the search pipeline automatically applies query duplication for short inputs, substantially sharpening key semantic signals.

### A Worked Example
Consider a mathematician querying: "over an algebraically closed field, any abelian p-Lie algebra splits as a torus and a sum of nilpotent cyclic Lie algebras."
1. **Query Processing**: The query receives the retrieval instruction `Instruct: Given a math search query, retrieve theorems mathematically equivalent to the query.\nQuery: ...` and is encoded into a 4096-dimensional vector $\mathbf{q}$ using Qwen3-Embedding-8B, which is then quantized to a 4096-bit binary string.
2. **HNSW Hamming Candidate Retrieval**: Within PostgreSQL, pgvector computes the Hamming distance between the query bitstring and 9.2 million indexed theorem signatures, surfacing 200 candidate theorems in approximately 50 milliseconds.
3. **Full Cosine Reranking**: The 200 candidates are rescored using exact full-precision cosine similarity combined with the logarithmic citation weight.
4. **Result Delivery & Verification**: The top result accurately returns Theorem 2.7 from Usefi (2009). The user interface displays the theorem's plain-English slogan, the fully rendered LaTeX statement, author metadata, and a direct URL to the source paper on arXiv, completing the end-to-end lookup in approximately 3 seconds (compared to 60+ seconds for search-grounded LLMs).

## Key Experimental Results

### Main Results
Retrieval performance was evaluated on a benchmark of 111 distinct mathematical queries authored by three professional research mathematicians across 14 arXiv subject tags (predominantly Algebraic Geometry, Analysis of PDEs, and Classical Analysis). Baselines include filtered Google Search (`site:arxiv.org`), arXiv advanced search, and web-search-grounded LLMs (ChatGPT 5.2 and Gemini 3 Pro). Results are reported as theorem-level / paper-level retrieval metrics.

| Method / System | Hit@1 | Hit@10 | Hit@20 | MRR@20 |
|---|---|---|---|---|
| Google Search (site:arxiv.org)† | – / 0.162 | – / 0.378 | – / 0.378 | – / 0.237 |
| arXiv Advanced Search† | – / 0.009 | – / 0.018 | – / 0.027 | – / 0.011 |
| ChatGPT 5.2 w/ Search | 0.117 / 0.117 | 0.180 / 0.180 | 0.198 / 0.198 | 0.139 / 0.139 |
| Gemini 3 Pro | 0.171 / 0.171 | 0.252 / 0.252 | 0.270 / 0.270 | 0.196 / 0.196 |
| Gemma 0.3B (Raw LaTeX) | 0.027 / 0.054 | 0.090 / 0.117 | 0.090 / 0.135 | 0.041 / 0.070 |
| Gemma 0.3B (Slogans) | 0.081 / 0.108 | 0.189 / 0.225 | 0.252 / 0.306 | 0.118 / 0.154 |
| Qwen3 0.6B (Slogans) | 0.081 / 0.153 | 0.234 / 0.342 | 0.270 / 0.351 | 0.132 / 0.215 |
| Qwen3 8B (Slogans) | 0.171 / 0.243 | 0.387 / 0.505 | 0.450 / 0.568 | 0.243 / 0.328 |
| Qwen3 8B w/ Reranker (0.6B) | **0.189** / **0.324** | **0.432** / **0.613** | **0.450** / **0.631** | **0.270** / **0.416** |

*Note: † Paper-level only; existing search engines cannot target individual theorem environments.*

### Ablation Study
On a controlled subset of 7,356 theorems in Algebraic Geometry (math.AG) across 8 target authors, the authors systematically evaluated the impact of contextual window sizes during slogan synthesis and the choice of generator LLMs (all embedded using Qwen3-8B).

| Configuration / Model | Hit@1 | Hit@10 | Hit@20 | MRR@20 |
|---|---|---|---|---|
| **Context Window Ablation (DeepSeek-V3)** | | | | |
| Body Only | 0.342 | 0.658 | 0.737 | 0.451 |
| Body + Abstract | 0.316 | 0.645 | 0.737 | 0.429 |
| Body + First Section (Introduction) | **0.368** | **0.737** | **0.763** | **0.496** |
| **Slogan Generator Ablation (Body+Abstract)** | | | | |
| DeepSeek-V3.1 | 0.316 | 0.645 | 0.737 | 0.429 |
| DeepSeek-R1 | 0.276 | 0.671 | 0.697 | 0.388 |
| Gemini 3 Pro | 0.368 | 0.750 | 0.816 | 0.507 |
| Claude Opus 4.5 | **0.395** | **0.776** | **0.842** | **0.536** |

### Key Findings
- **Sloganization yields massive performance leaps**: Embedding natural-language slogans rather than raw LaTeX improves Gemma 0.3B's theorem Hit@20 from 9.0% to 25.2%—nearly a threefold gain—demonstrating that textual abstraction is critical for mathematical semantic search.
- **Introduction context provides vital technical grounding**: Generating slogans with access to the paper's first section improves Hit@10 from 65.8% to 73.7% and MRR@20 from 0.451 to 0.496 over body-only inputs, confirming that local lemmas require broader paper-level context to be summarized accurately.
- **Frontier LLMs yield superior representations**: Slogans generated by Claude Opus 4.5 achieve 84.2% Hit@20 and 0.536 MRR@20, substantially outperforming open-weight models and reflecting stronger semantic comprehension of advanced mathematics.
- **Commercial LLMs suffer from "paper clustering"**: When answering theorem queries via web search, ChatGPT and Gemini cluster multiple consecutive citations from the same paper, returning an average of only 10.98 distinct papers per query compared to 16.89 for Qwen3-8B, which severely reduces candidate diversity.

## Highlights & Insights
- **Theorems as first-class retrieval entities**: Shifts the academic search paradigm from coarse paper-level indexing down to discrete, functional mathematical units across 9.2 million statements.
- **Extremely cost-effective pipeline**: The complete dataset curation and slogan generation for 9.2M theorems cost only ~$6,000 USD total ($4,000 in LLM API calls and $2,000 in compute and storage), establishing a practical recipe for large-scale scientific corpus transformation.
- **Agentic reasoning via MCP integration**: Beyond the public web UI, the release includes a standard REST API and Model Context Protocol (MCP) server, enabling theorem search to serve as a real-time retrieval-augmented tool that eliminates hallucinations in LLM mathematical reasoning.

## Limitations & Future Work
- **Author-admitted limitations**: Occasional parsing truncations occur when papers rely on highly unusual macros; dense vector similarity alone can occasionally struggle with exact rare algebraic notations compared to sparse lexical matching.
- **Evaluation breadth & structure**: The validation set of 111 queries, while standard for MathIR benchmarks, is heavily concentrated in Algebraic Geometry and PDEs; furthermore, text slogans flatten the topological structure of complex commutative diagrams and constructive proofs.
- **Future directions**: Integrating hybrid sparse-dense retrieval (BM25+embeddings) or late-interaction mechanisms (ColBERT) to improve exact symbol sensitivity, and integrating theorem retrieval into formal proof assistants (Lean 4, Isabelle) for automated premise selection.

## Related Work & Insights
- **vs LeanSearch / LeanDojo**: LeanSearch operates exclusively over formal Lean 4 libraries (Mathlib4, ~230k declarations); this work scales informal semantic search to 9.2M LaTeX theorems from arXiv, expanding the accessible theorem universe by orders of magnitude.
- **vs Google Scholar / arXiv Search**: Traditional academic search engines index only paper-level metadata and abstracts, making it nearly impossible to discover technical auxiliary lemmas buried in later sections; this approach indexes every statement independently.
- **vs ChatGPT / Gemini Web Grounding**: General LLMs rely on multi-hop web scraping and full-paper parsing during inference, resulting in 60+ second response latencies and high hallucination rates on specific theorem numbers; the specialized vector index responds in ~3 seconds with grounded source citations.

## Rating
- Novelty: ⭐⭐⭐⭐ [Pioneering study and infrastructure scaling theorem-level semantic search to 9.2M statements]
- Experimental Thoroughness: ⭐⭐⭐⭐ [Carefully designed 111-query expert validation set, comprehensive ablations, and real-world RAG case studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary clarity, mathematically rigorous, with detailed engineering and prompt transparency]
- Value: ⭐⭐⭐⭐⭐ [Invaluable infrastructure for research mathematicians and a foundational tool for autonomous mathematical AI agents]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Lean Finder: Semantic Search for Mathlib That Understands User Intents](../../ICLR2026/information_retrieval/lean_finder_semantic_search_for_mathlib_that_understands_user_intents.md)
- [\[NeurIPS 2026\] Can Language Models Actually Retrieve In-Context? Drowning in Documents at Million Token Scale](https://en.papernotes.org/NeurIPS2026/information_retrieval/can_language_models_actually_retrieve_in_context_drowning_in_documents_at_millio/)
- [\[NeurIPS 2026\] Cluster with Auctions for Vector Search](https://en.papernotes.org/NeurIPS2026/information_retrieval/cluster_with_auctions_for_vector_search/)
- [\[ICLR 2026\] Mapping Semantic & Syntactic Relationships with Geometric Rotation](../../ICLR2026/information_retrieval/mapping_semantic_syntactic_relationships_with_geometric_rotation.md)
- [\[NeurIPS 2026\] Knowledge-Graph Paths as Intermediate Supervision for Self-Evolving Search Agents](https://en.papernotes.org/NeurIPS2026/information_retrieval/knowledge_graph_paths_as_intermediate_supervision_for_self_evolving_search_agent/)

</div>

<!-- RELATED:END -->
