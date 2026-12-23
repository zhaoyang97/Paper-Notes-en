---
title: >-
  [Paper Note] Diagnosing and Repairing Citation Failures in Generative Engine Optimization
description: >-
  [NeurIPS 2026][Others][Generative Engine Optimization] Reframes GEO from generic text rewriting to diagnostic repair by establishing an end-to-end failure taxonomy and an agentic framework (AgentGEO) that achieves >40% relative citation gains with only 5% content edits.
tags:
  - NeurIPS 2026
  - Others
  - Generative Engine Optimization
  - Citation Attribution
  - Agentic Systems
  - Benchmark
date: 2026-10-29
content_hash: 8c842ebb237d4a5a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/information_retrieval/diagnosing_and_repairing_citation_failures_in_generative_engine_optimization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/information_retrieval/diagnosing_and_repairing_citation_failures_in_generative_engine_optimization/) for clean math rendering, diagrams, and cross-venue search.

# Diagnosing and Repairing Citation Failures in Generative Engine Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2603.09296](https://arxiv.org/abs/2603.09296)  
**Code**: [https://github.com/zhihuat/agentgeo](https://github.com/zhihuat/agentgeo)  
**Area**: Information Retrieval & RAG  
**Keywords**: generative engine optimization, citation attribution, agentic systems, failure taxonomy, structured benchmarking  
**Web**: [https://en.papernotes.org/NeurIPS2026/information_retrieval/diagnosing_and_repairing_citation_failures_in_generative_engine_optimization/](https://en.papernotes.org/NeurIPS2026/information_retrieval/diagnosing_and_repairing_citation_failures_in_generative_engine_optimization/)  

## TL;DR
This paper reframes Generative Engine Optimization (GEO) from generic text rewriting into a diagnostic repair paradigm, proposing a full-pipeline taxonomy of citation failures alongside AgentGEO, an agentic framework that achieves over 40% relative citation rate improvement while modifying merely 5% of webpage content.

## Background & Motivation
The emergence of generative engines (GEs)—such as Google AI Overviews, Perplexity, and ChatGPT search mode—has fundamentally altered the digital information landscape. Rather than delivering a ranked list of hyperlinks, these platforms synthesize direct answers, which drastically reduces organic click-through rates. Recent findings reveal that fewer than 1% of users click source links when an AI summary is shown (compared to 15% in traditional search). However, referred visitors from generative search convert up to 23 times better than traditional organic traffic. Under this new paradigm, source citations serve as the sole viable bridge from synthesized answers back to creators, making the binary event of being cited a make-or-break threshold.

Despite its importance, existing research on Generative Engine Optimization (GEO) suffers from two fundamental limitations. First, evaluation has predominantly focused on continuous "contribution" metrics, such as word count or response position, which conflate attribution volume with citation presence. In reality, empirical data demonstrates that 43% of topically relevant retrieved webpages receive zero citations under baseline conditions—meaning the primary hurdle is non-citation rather than citation volume. Second, state-of-the-art GEO baselines (e.g., AutoGEO and manual GEO-Bench heuristics) rely on uniform, global rewriting rules, injecting authoritative jargon, quotes, or statistics throughout the entire text. Such blind rewriting causes severe semantic drift (altering 25% of content on average) and completely overlooks the heterogeneous nature of citation failures across the engine pipeline. If a document fails due to excessive HTML boilerplate, JavaScript rendering issues, or context-window truncation, superficial prose polishing provides no benefit and can actively degrade long-tail domain content.

To address these shortcomings, this work shifts the paradigm from asking "what generic rewriting rules might boost model preference?" to investigating "why did this webpage fail to be cited against winning competitors for this query?" **The core idea is to establish an end-to-end taxonomy of citation failure modes across the ingestion and generation pipeline, and build an agentic system (AgentGEO) that diagnoses failure causes against cited competitors, executes targeted tool-based repairs, and aggregates query-specific edits into robust, localized chunk-level updates.**

## Method

### Overall Architecture
The AgentGEO framework operates through three synchronized stages: first, for each training query, a Diagnose-then-Repair Loop simulates engine execution, diagnoses uncited vulnerabilities by contrasting against the top cited competitor, and iteratively applies tool-based repairs with memory constraints; second, a Cross-Query Batch Aggregation stage maps individual edit proposals onto a frozen DOM chunk index space and resolves structural conflicts using severity and confidence scores; third, Localized Chunk-Level Editing applies surgical replacements exclusively to designated structural chunks, maintaining semantic integrity and DOM stability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Target Webpage and Training Query Set"] --> B["Stage 1: Multi-Stage Failure Taxonomy and Contrastive Diagnosis<br/>Contrast uncited webpage against top cited competitor"]
    B --> C["Stage 2: Memory-Guided Hierarchical Tool Selection and Closed-Loop Repair<br/>Iteratively generate candidate chunk-level HTML edit proposals"]
    C --> D["Stage 3: Cross-Query Batch Aggregation and Conflict Arbitration<br/>Map candidate edits onto frozen DOM index space and arbitrate"]
    D --> E["Stage 4: Structure-Aware Localized Chunk-Level Rendering and Update<br/>Surgically patch target chunks while preserving remaining DOM"]
    E --> F["Output Robust Optimized Webpage"]
```

### Key Designs

**1. Full-Pipeline Citation Failure Taxonomy and Contrastive Diagnosis: Pinpointing Causal Flaws**
Generic content optimizers treat generative engines as opaque text processors, ignoring failures occurring at upstream ingestion stages. Based on an empirical analysis of 949 uncited-versus-cited contrastive pairs across 10 diverse domains, this paper introduces the first systematic taxonomy spanning the entire GE pipeline across four core dimensions: Technical Integrity (10.1% of failures, comprising access blocking, dynamic JavaScript rendering issues, parser crashes, and low signal-to-noise ratios due to navigation chrome); Semantic Alignment (62.2%, including intent divergence, entity terminology gaps, outdated facts, and localization mismatches); Content Quality (27.1%, consisting of information scarcity, unstructured walls of text, and high verbosity); and Systemic Exclusion (0.6%, stemming from competitive redundancy against authoritative sources like Wikipedia or context-window truncation). For any query $q$, the engine evaluates binary citation status $\mathcal{V}(q, d, \mathcal{G}) \in \{0, 1\}$. If uncited, the diagnostic module isolates the vulnerability $v_q^{(t)}$ by contrasting the target against the top cited competitor.

**2. Memory-Constrained Hierarchical Tool Selection: Preventing Oscillations and Escalating Strategy**
To systematically repair diagnosed vulnerabilities without triggering infinite loops, AgentGEO employs a curated library $\Omega$ of 9 specialized tools across four functional groups: Information Augmentation (`entity_injection` for micro-inserting missing entities with `<strong>` tags; `data_serialization` for transforming narrative figures into standard HTML `<table>` elements); Structural Enhancement (`structure_optimization` for injecting `<h3>` headers and lists into dense prose; `noise_isolation` for wrapping boilerplate in `<aside>` or geo-noise containers); Content Positioning (`bluf_optimization` for placing a "Bottom Line Up Front" summary box at the document top; `content_relocation` for surfacing truncated points; `intent_realignment` for rewriting opening sentences to directly answer queries); and Persuasive Refinement (`persuasive_rewriting` for adopting authoritative tone and counter-arguments; `historical_redteam` for temporal anchoring). The selection policy $\pi(v_q^{(t)}, \mathcal{M}_q, \Omega)$ tracks query-specific history $\mathcal{M}_q = \{(v_q^{(k)}, \omega^{(k)})\}_{k=1}^{t-1}$ under three safeguards:
- Idempotency Guard: masks any tool $\omega$ that previously yielded the identical vulnerability $v_q$;
- Budget Threshold: restricts any single operator to at most 3 invocations per query trajectory;
- Stability Pruning: permanently disqualifies an operator if it causes citation failure across two consecutive optimization cycles.
When initial operators fail to resolve vulnerabilities, escalation protocols dynamically shift strategy (e.g., escalating from entity injection to persuasive rewriting, or from structural refactoring to BLUF summary boxes).

**3. Cross-Query Batch Aggregation and Conflict Arbitration: Preventing Single-Query Overfitting**
Optimizing a webpage against a single query risks prompt-specific overfitting that degrades performance on alternative formulations of the same search intent. AgentGEO partitions training queries into batches of size $B=5$ and executes the diagnose-and-repair loop on temporary, isolated DOM copies. Each query yields at most one edit proposal $s_q = (v_q, i, \Delta h)$, where $i$ denotes a structural chunk index and $\Delta h$ represents the replacement HTML fragment. To maintain structural consistency, the document DOM is partitioned into a frozen chunk index space before batch execution. Aggregation groups candidate proposals targeting chunk $i$ into subset $\mathcal{E}_i \subseteq \mathcal{E}_{batch}$. When conflicting edits target the same chunk, a diagnosis-aware arbiter selects the single highest-scoring proposal:
$$edit^* = \arg\max_{e \in \mathcal{E}_i} \text{Score}(e)$$
This filters idiosyncratic query noise and distills query-invariant enhancements that generalize across unseen test queries.

**4. Structure-Aware Localized Editing: Enforcing Semantic Fidelity**
Full-document rewriting with LLMs frequently corrupts HTML syntax, drops critical domain nuances, and introduces hallucinations. AgentGEO implements localized chunk-level editing based on structural HTML tags (paragraphs, lists, tables, metadata containers). All unmodified chunks remain strictly untouched, ensuring byte-level preservation of the site's styling and core narratives. By limiting modifications to targeted chunks, AgentGEO modifies only ~5% of original content, sustaining a TF-IDF similarity above 94% and a Jaccard token overlap of 82.40%, effectively overcoming the context degradation typical of long-document rewriting.

### Loss & Training
The overall optimization objective maximizes expected citation across the query distribution $\mathcal{Q}$ subject to a semantic preservation threshold $\tau$:
$$d^* = \arg\max_{d'} \mathbb{E}_{q \sim \mathcal{Q}} \left[ \mathcal{V}(q, d', \mathcal{G}) \right] \quad \text{s.t.} \quad \text{Sim}(d, d') \geq \tau$$
Algorithm 1 executes this via greedy batch iteration with inner step budget $T_{max}$ and outer batch size $B=5$, skipping diagnostic cycles whenever a document is already cited ($\mathcal{V}=1$).

## Key Experimental Results

### Main Results
Evaluations were conducted on the newly curated document-centric benchmark MIMIQ (204 ClueWeb22 webpages, 60 queries per page split into 20 training and 40 test queries, totaling 12,240 queries). Experiments covered both In-context and Pre-hoc (Attribute-first-then-generate) attribution paradigms against competitive heuristics and AutoGEO.

| Evaluation Setting & Method | In-context Citation Rate (CR %) | In-context Word Contribution (%) | In-context Jaccard Fidelity (%) | Pre-hoc Citation Rate (CR %) | Pre-hoc Word Contribution (%) | Pre-hoc Jaccard Fidelity (%) |
|---|---|---|---|---|---|---|
| Vanilla (Unoptimized) | 56.58 | 16.28 | - | 60.20 | 23.69 | - |
| Technical Terms | 55.84 | 14.78 | 21.37 | 57.33 | 22.25 | 21.98 |
| Keyword Stuffing | 62.44 | 17.83 | 30.04 | 65.62 | 28.09 | 28.39 |
| Authoritative | 59.14 | 17.45 | 25.15 | 63.46 | 26.86 | 26.02 |
| Easy-to-Understand | 71.11 | 19.73 | 30.26 | 65.34 | 28.44 | 30.41 |
| Statistics Addition | 60.52 | 17.41 | 69.31 | 59.46 | 24.15 | 69.38 |
| Fluency Optimization | 60.60 | 16.52 | 48.98 | 62.22 | 25.44 | 49.21 |
| AutoGEO | 68.80 | 17.87 | 17.97 | 65.97 | 33.96 | 19.77 |
| **AgentGEO (Ours)** | **79.52** | **20.29** | **82.40** | **70.00** | **34.18** | **82.66** |

### Ablation Study
Ablations on MIMIQ investigate the necessity of the memory-guided tool selection policy and the impact of aggregation batch sizes:

| Configuration | Citation Rate (CR %) | Word Contribution (%) | TF-IDF Fidelity (%) | Jaccard Fidelity (%) | Note |
|---|---|---|---|---|---|
| Vanilla | 56.58 | 16.28 | - | - | Baseline unoptimized webpage |
| w/o Memory | 75.94 | 22.21 | 96.89 | 84.51 | Lacks history masking and escalation |
| **w/ Memory (Full System)** | **79.32** | 22.69 | 96.95 | 84.86 | Prevents loops; +3.38% citation gain |
| Batch 1 (Sequential Updates) | 74.53 | 25.56 | 93.41 | 77.05 | Overfits individual queries; lower generalization |
| **Batch 5 (Default Setting)** | **80.86** | 23.39 | 96.87 | 83.35 | Optimal balance between generality and specificity |
| Batch 10 (Large Batch) | 75.84 | 22.69 | 96.57 | 83.76 | Dilutes document-specific signals |
| Batch 20 (Very Large Batch) | 75.38 | 22.58 | 97.77 | 86.19 | Overly conservative updates reduce citation gain |

### Key Findings
- **Targeted diagnosis substantially outperforms global rewriting with minimal disruption**: AgentGEO achieves a 79.52% citation rate in in-context generation, outperforming AutoGEO by 10.72% absolute and Vanilla by 22.94% absolute (over 40% relative boost). Crucially, AgentGEO alters only ~5% of original content (Jaccard similarity of 82.40%), whereas AutoGEO alters over 80% (Jaccard drops to 17.97%).
- **Generic rules actively harm long-tail topics**: In topic-specific analyses, webpages with high baseline citation rates (~80% in health) suffer performance degradation under AutoGEO because generic rules strip away essential domain terminology. In contrast, AgentGEO's conditioned diagnosis preserves niche information and avoids negative optimization.
- **Superior OOD generalization and HTML robustness**: On MIMIQ-OOD (tested on entirely held-out user personas), AgentGEO achieves a 70.62% citation rate (versus 64.18% for AutoGEO). On MIMIQ-HTML (featuring noisy DOM structures and boilerplate), AgentGEO achieves 67.19% citation rate, vastly outpacing all text-only baselines.
- **Unrecoverable systemic exclusion as an optimization boundary**: Across failure cases, 163 queries remained uncited after optimization. For instance, a university machine learning course page was repeatedly passed over in favor of authoritative platforms like Coursera and edX despite comprehensive content enhancements, confirming that engine-level domain authority introduces biases that content optimization alone cannot overcome.

## Highlights & Insights
- Reframes GEO from blind text rewriting to causal failure diagnosis, emphasizing citation rate over continuous contribution metrics as the primary economic driver.
- Unveils the first comprehensive failure taxonomy spanning fetching, parsing, content quality, and systemic exclusion, addressing structural HTML barriers previously ignored by NLP-focused methods.
- Establishes MIMIQ, the first document-centric benchmark with explicit train/test query splits across personas, validating optimization generalization.

## Limitations & Future Work
- The framework was evaluated in controlled RAG simulations using GPT-4.1-mini and Claude-Haiku-4-5 rather than live commercial search APIs (e.g., Google AI Overview production pipelines), which are closed-box and lack reproducible attribution logging.
- The multi-turn agentic diagnosis loop incurs significant LLM inference overhead during training; future work should explore model distillation to train compact, single-pass diagnostic verifiers.

## Related Work & Insights
- **vs GEO-Bench (Aggarwal et al., 2024)**: GEO-Bench uses manual, static rewriting rules and single-query evaluation; this work proves that generic rules damage long-tail content and introduces multi-query document-centric generalization benchmarks.
- **vs AutoGEO (Wu et al., 2025)**: AutoGEO mines global preference rules and rewrites entire documents, leading to severe semantic drift (Jaccard ~18%); AgentGEO employs localized chunk-level editing, preserving 95%+ of original structure and content while delivering superior citation rates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the causal diagnostic paradigm and full-pipeline citation failure taxonomy for GEO.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 12,240 queries, OOD splits, HTML noise sets, and rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, logical structure, and thorough empirical transparency.
- Value: ⭐⭐⭐⭐⭐ Crucial practical guidance for creators navigating AI search visibility and fair traffic distribution.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] IF-GEO: Conflict-Aware Instruction Fusion for Multi-Query Generative Engine Optimization](../../ACL2026/information_retrieval/if-geo_conflict-aware_instruction_fusion_for_multi-query_generative_engine_optim.md)
- [\[NeurIPS 2026\] Learning to Align Generative Appearance Priors for Fine-grained Image Retrieval](https://en.papernotes.org/NeurIPS2026/information_retrieval/learning_to_align_generative_appearance_priors_for_fine_grained_image_retri/)
- [\[ACL 2026\] CiteGuard: Faithful Citation Attribution for LLMs via Retrieval-Augmented Validation](../../ACL2026/information_retrieval/citeguard_faithful_citation_attribution_for_llms_via_retrieval-augmented_validat.md)
- [\[NeurIPS 2026\] Is Dimensionality a Barrier for Retrieval Models?](https://en.papernotes.org/NeurIPS2026/information_retrieval/is_dimensionality_a_barrier_for_retrieval_models/)
- [\[NeurIPS 2026\] MCGI: Manifold-Consistent Graph Indexing for Billion-Scale Disk-Resident Vector Search](https://en.papernotes.org/NeurIPS2026/information_retrieval/mcgi_manifold_consistent_graph_indexing_for_billion_scale_disk_resident_vec/)

</div>

<!-- RELATED:END -->
