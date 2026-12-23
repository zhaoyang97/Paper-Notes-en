---
title: >-
  [Paper Note] Database Context Compression for Text-to-SQL on Real-World Large Databases
description: >-
  [ICLR 2027][Code Intelligence][Text-to-SQL] DbCC introduces Support-Gain Component Factorization (SGCF) to compress enterprise database schemas, semantics, and documents into a reversible two-phase view, cutting Large Spider 2.0-Snow inputs from 2.6M to 34.7K tokens and lifting strict recall from 0% to 56.5%–63.1%.
tags:
  - ICLR 2027
  - Code Intelligence
  - Text-to-SQL
  - Database Context Compression
  - Schema Linking
date: 2026-12-19
content_hash: 055f91017dd03e27
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/database_context_compression_for_text-to-sql_on_real-world_large_databases/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/database_context_compression_for_text-to-sql_on_real-world_large_databases/) for clean math rendering, diagrams, and cross-venue search.

# Database Context Compression for Text-to-SQL on Real-World Large Databases

**Conference**: ICLR 2027  
**arXiv**: [2606.28601](https://arxiv.org/abs/2606.28601)  
**Code**: [https://github.com/MrBlankness/SchemaCompression](https://github.com/MrBlankness/SchemaCompression)  
**Area**: Code Intelligence  
**Keywords**: Text-to-SQL, database context compression, schema linking, large enterprise databases, Support-Gain Component Factorization  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/database_context_compression_for_text-to-sql_on_real-world_large_databases/](https://en.papernotes.org/ICLR2027/code_intelligence/database_context_compression_for_text-to-sql_on_real-world_large_databases/)  

## TL;DR
This paper introduces DbCC, a database-side context compression middleware built on a unified Support-Gain Component Factorization (SGCF) principle that rewrites schemas, column semantics, and external documents in two phases, shrinking Large Spider 2.0-Snow inputs from 2.6M to 34.7K tokens while raising schema-linking strict recall from 0% to 56.5%–63.1%.

## Background & Motivation
While LLM-based Text-to-SQL systems achieve high accuracy on classical academic benchmarks, their performance drops sharply on real enterprise benchmarks such as BIRD and especially Spider 2.0. Enterprise databases are not merely scaled-up versions of academic schemas; their physical size is dominated by engineering artefacts with low information density. Denormalized wide tables repeat identical groups of audit or status columns, time- and region-sharded tables form large families of isomorphic schemas, semi-structured columns (`VARIANT`, `JSON`, `STRUCT`) hide discriminative fields inside nested structures, opaque machine-generated identifiers rely on verbose external descriptions, and lengthy data dictionaries contain only tiny question-relevant fragments surrounded by noise.

Existing remedies—spanning token-level schema linkers (RAT-SQL, RESDSQL, RSL-SQL), retrieval-based subsetting (Crush4SQL, LinkAlign), and iterative agentic explorers (CHESS, ReFoRCE, AutoLink)—implicitly assume that the raw database representation is adequate and focus on query-aware filtering atop it. However, structural redundancy across wide or sharded tables and semantic verbosity in column descriptions are intrinsic to the database rather than the user question. Repeatedly filtering raw, multi-million-token contexts per query either overflows LLM context windows outright or degrades accuracy through the Lost-in-the-Middle effect.

Drawing on the classical database paradigm of building indexes and materialized views once to accelerate every subsequent query, this work shifts the intervention from query-side filtering to database-side rewriting. **Core idea: formalize structural, semantic, and external-knowledge compression under a single Support-Gain Component Factorization (SGCF) objective, and realize it in DbCC—a two-phase middleware combining offline query-agnostic lossless re-encoding with online query-aware evidence purification—pluggable into any Text-to-SQL pipeline.**

## Method

### Overall Architecture
DbCC models raw database context as a triple $D = (S, M, E)$ consisting of the physical schema $S$ (tables, typed columns, keys), column-level semantics $M$ (natural-language descriptions, types, sample values), and external knowledge $E$ (data dictionaries, metric glossaries, business notes). The goal is to rewrite $D$ into a compact, reversible view $D'(q) = (S', M', E'(q))$ that drastically reduces input token cost while preserving or improving downstream schema-linking and SQL-generation utility.

All operators are unified under the **SGCF (Support–Gain Component Factorization)** objective. Each information layer is abstracted as a set of carrier objects $\mathcal{O}$ carrying information units drawn from a vocabulary $\mathcal{V}$. For any candidate shared component $X \subseteq \mathcal{V}$ with support $s(X) = |\{o \in \mathcal{O} : X \subseteq U(o)\}|$ and width $w(X) = |X|$, factoring $X$ out into a single shared definition plus per-carrier references yields net gain:

$$\mathrm{gain}(X) = s(X)\cdot w(X) - \bigl(s(X) + w(X)\bigr)$$

DbCC greedily maximizes $\sum_{X \in \mathcal{X}} \mathrm{gain}(X)$ on each layer subject to layer-specific constraints. Because the three layers draw from disjoint vocabularies (column signatures, keyword tags, evidence spans), their gains are largely orthogonal. Architecturally, DbCC splits execution into two phases: Phase I runs offline and query-agnostically once per database to cache a reusable compressed view $(S', M')$, amortizing LLM semantic extraction across queries; Phase II runs online per question $q$ to purify external documents into schema-anchored evidence atoms $E'(q)$, delivering $D'(q)$ to any downstream pipeline without modifying its internals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Raw Database Context D = (S, M, E)"] --> B
    A --> C
    subgraph P1["Phase I: Offline Query-Agnostic Rewrite (Cached per DB)"]
        direction TB
        B["Column-Group Factorization<br/>Inverted index for repeated wide-table groups"] --> D["Template Hierarchy<br/>Parent-delta inheritance for sharded tables (S → S')"]
        C["Semantic-Tag Componentization<br/>Hierarchical keywords + frequency-priority sweep (M → M')"]
    end
    D --> V["Cached Compressed View (S', M')"]
    C --> V
    subgraph P2["Phase II: Online Query-Aware Purification (Per Question)"]
        direction TB
        Q["User Question q + External Docs E"] --> E["Question-Relevant Evidence Purification<br/>Four typed schema-anchored atoms E'(q)"]
    end
    V --> F["Compact Context View D'(q) = (S', M', E'(q))"]
    E --> F
    F --> G["Downstream Text-to-SQL System<br/>Plug-in pre-linking and/or pre-generation"]
```

### Key Designs

**1. Column-Group Factorization: eliminating horizontal redundancy across wide tables**

Enterprise wide tables repeatedly copy identical audit (`created_at`, `updated_at`, `updated_by`) or monetary status column groups, inflating schema tokens linearly with table count. Naive subset enumeration over hundreds of columns is exponential and intractable. DbCC avoids this combinatorial blow-up via an inverted index that maps each column signature to its supporting table set and groups columns sharing the exact same support set into equivalence classes—since SGCF gain increases monotonically with width at a fixed support, the maximal co-occurring group per equivalence class is the only candidate worth scoring.

Candidates passing minimum support, width, and gain thresholds ($\tau_s, \tau_w, \tau_g$) are sorted by $(\mathrm{gain}, s, w)$ descending and greedily selected as mutually disjoint components while respecting a per-table reference quota ($K=8$) to keep rendered tables readable. Because components are stored as explicit references rather than dropped, the rewrite is completely lossless and deterministically expandable whenever a downstream module requires full table definitions.

**2. Template Hierarchy: compressing vertical redundancy across homogeneous partitions**

While column-group factorization removes horizontal repetition across distinct tables, time-, region-, or version-sharded databases contain large families of physical tables with identical or near-identical schemas. DbCC groups tables sharing identical column signatures into template buckets, sorts buckets by column count ascending, and assigns each bucket the largest subset parent whose cluster size meets a minimum threshold $\tau_p$, storing only the parent template once plus the incremental column delta $\Delta_i$ for derived templates.

To prevent unreadable "forced" inheritance chains, an inheritance link is accepted only when $\mathrm{gain} \ge \tau_g$ and the relative delta ratio satisfies $|\Delta_i| / |\mathrm{Sig}(B_i)| \le \tau_r$; otherwise the bucket remains a root. Pilot experiments confirmed that dropping $\tau_r$ saves extra tokens at the expense of readability, hurting downstream schema linking. Operating on disjoint carriers (column groups vs. table clusters), factorization and template hierarchy complement each other across wide-heavy and partition-heavy databases.

**3. Semantic-Tag Componentization: normalizing descriptions and factoring shared semantic backbones**

Even after structural compression, verbose column descriptions, types, and sample values remain token-heavy, with synonymous concepts phrased differently across tables (e.g., "timestamp of the last update" vs. "last-update epoch milliseconds"). DbCC first performs LLM-driven hierarchical keyword extraction—starting at the database level when inputs fit, falling back to table and chunk levels with explicit vocabulary propagation—so synonymous concepts across tables map to unified semantic tags. Normalized type tags such as `type:variant` and `type:struct` are also surfaced explicitly so downstream models need not parse nested type expressions.

Because per-column keyword sets are short, DbCC enumerates candidate keyword subsets up to width cap $w_{\max}$ and applies a frequency-priority greedy sweep sorted by $(s(X), \mathrm{gain}(X), w(X))$ descending under default thresholds $(\tau_s, \tau_w, \tau_g) = (2, 2, 1)$. Selecting high-support components first builds a thick shared backbone whose definition cost amortizes best; after each acceptance, covered keywords are removed from affected columns and overlapping candidates are recomputed, rewriting each column into compact component references plus inline residual tags.

**4. Question-Relevant Evidence Purification: converting long documents into schema-anchored atoms**

Unlike schemas and column descriptions, external documents are internally non-redundant; their low density stems from question-dependent irrelevance and therefore cannot be compressed offline. In Phase II, DbCC runs a lightweight LLM typed extraction step followed by deterministic schema anchoring (enforced with a JSON schema and rule-based fallback) to distill raw documents into four atom types that directly govern SQL synthesis: concept-to-element mappings (`net revenue` $\to$ `REVENUE.NET_AMT`), metric definitions (e.g., MoM growth formulas), value constraints (e.g., `STATUS=3` for `completed`), and domain definitions expanding question terms without direct columns (e.g., `EU` $\to$ country codes over `COUNTRY_CD`).

Whereas standard passage retrieval still leaves unstructured prose for the LLM to parse, schema-anchored atoms deliver explicit disambiguation cues directly consumable by schema linkers. To verify economic viability, the paper derives the break-even query count $N^* = \lceil c_{\mathrm{I}}(\mathcal{D}) / (\Delta c - c_{\mathrm{II}}) \rceil$, relating offline Phase I cost $c_{\mathrm{I}}(\mathcal{D})$, per-query Phase II cost $c_{\mathrm{II}}$, and per-query downstream token savings $\Delta c$.

## Key Experimental Results

### Main Results
Evaluations are conducted on **Spider 2.0-Snow** (152 enterprise databases, 547 questions, partitioned into Small `<1K`, Medium `1K–10K`, and Large `≥10K` column buckets) and the full **BIRD** development set (95 databases, 1,534 questions), reporting Strict Recall Rate (SRR), Non-Strict Recall/Precision (NSR/NSP), average input tokens (Tok), and end-to-end Execution Accuracy (EX).

**Table 1: Comparison and stacking with query-aware schema-linking baselines on Spider 2.0-Snow (GPT-4o)**

| Method | SRR (%) | NSR (%) | NSP (%) | Tok | EX (%) |
|--------|---------|---------|---------|-----|--------|
| Raw (uncompressed) | 38.2 | 56.6 | 55.7 | 925K | 14.6 |
| Crush4SQL | 47.5 | 67.4 | 58.1 | 102K | 17.9 |
| RSL-SQL | 49.5 | 70.1 | 61.7 | 96K | 18.6 |
| LinkAlign | 51.0 | 71.5 | 60.4 | 86K | 19.0 |
| **DbCC (standalone)** | 60.9 | 81.0 | 67.4 | 18.0K | 22.3 |
| **DbCC + Crush4SQL** | 62.0 | 82.4 | **68.9** | 19.4K | 22.9 |
| **DbCC + LinkAlign** | **63.6** | **83.5** | 68.5 | **17.6K** | **23.6** |

**Table 2: End-to-end plug-in integration (Spider 2.0-Snow >5,000 columns, DeepSeek-V3.2) and cross-benchmark generalization (BIRD, GPT-4o)**

| Setting / System | Context Config | EX (%) | Tok | Gain |
|------------------|----------------|--------|-----|------|
| AutoLink (Spider 2.0-Snow >5K) | Raw → **+ DbCC** | 19.6 → **21.4** | 61.0K → **26.2K** | EX +1.8%, Tok -57.0% |
| ReFoRCE (Spider 2.0-Snow >5K) | Raw → **+ DbCC** | 16.1 → **17.9** | 16.6K → **4.4K** | EX +1.8%, Tok -73.5% |
| Apex-SQL (Spider 2.0-Snow >5K) | Raw → **+ DbCC** | 43.7 → **45.6** | 48.3K → **19.5K** | EX +1.9%, Tok -59.6% |
| Full BIRD Dev Set (GPT-4o) | Raw → **+ DbCC** | 53.6 → **58.2** | 38.6K → **12.4K** | EX +4.6%, SRR 53.2→60.5% |

### Ablation Study
Full $2^3$ ablation on Spider 2.0-Snow (DeepSeek-V3.2) toggling structural compression (S, template hierarchy), semantic compression (Sem, frequency-priority), and external-knowledge purification (EK):

| S | Sem | EK | Small SRR / Tok / EX | Medium SRR / Tok / EX | Large SRR / Tok / EX |
|---|-----|----|----------------------|-----------------------|----------------------|
| ✗ | ✗ | ✗ | 61.1 / 9.6K / 28.6 | 44.8 / 166.0K / 9.4 | 0.0 / 2.6M / 0.0 |
| ✗ | ✗ | ✓ | **62.3** / 9.4K / 29.0 | 45.8 / 165.4K / 9.9 | 4.3 / 2.6M / 1.0 |
| ✗ | ✓ | ✗ | 60.6 / 5.1K / 29.1 | 49.0 / 43.6K / 14.2 | 8.7 / 712.4K / 2.6 |
| ✓ | ✗ | ✗ | 60.6 / 7.5K / 30.4 | 50.0 / 29.9K / **17.2** | 47.8 / 100.7K / **11.6** |
| ✗ | ✓ | ✓ | 60.0 / 5.0K / 29.3 | 47.9 / 43.1K / 12.7 | 13.0 / 716.3K / 3.4 |
| ✓ | ✗ | ✓ | 59.1 / 7.4K / 30.3 | 51.0 / 29.3K / 14.6 | 43.5 / 100.6K / 9.4 |
| ✓ | ✓ | ✗ | 61.1 / 4.7K / 30.7 | 55.2 / 14.9K / 16.4 | 52.2 / 34.9K / 11.0 |
| ✓ | ✓ | ✓ | 61.7 / **4.5K** / **31.2** | **56.3** / **14.3K** / **17.2** | **56.5** / **34.7K** / **11.6** |

### Key Findings
- **Structural compression unlocks Large databases and composes additively**: Uncompressed Large schemas (2.6M tokens) exceed context limits and yield 0.0% SRR across every tested LLM. Structural compression alone cuts tokens by 96.1% and lifts SRR to 47.8%, while adding semantic and external-knowledge operators reaches 56.5% SRR at 34.7K tokens (98.7% reduction). On Medium databases, the orthogonality index confirms additive gains for $\mathrm{Orth}(\text{S}, \text{Sem}) = 1.24$ and $\mathrm{Orth}(\text{S}, \text{EK}) = 1.00$, whereas Sem+EK without structural compression is mildly antagonistic ($-1.10$) because both rely on clean column-level alignment first.
- **Non-monotone cost-utility curve and cross-LLM robustness**: Sweeping thresholds on Large databases reveals an inverted-U trade-off peaking around 34.7K tokens; over-compressing below $\lesssim 10\text{K}$ tokens drops recall as discriminative columns get folded into overly tight components. Across LLMs, GPT-4o and Claude-Opus-4.7 mirror DeepSeek-V3.2, jumping from 0.0% to 60.7% and 63.1% SRR (13.4% and 14.5% EX) on Large schemas, confirming that DbCC resolves an input-side bottleneck independent of model capacity.
- **Rapid offline amortization**: Although Phase I incurs an upfront LLM cost for keyword extraction (Small: 14K tokens / 26s; Medium: 138K / 240s; Large: 2.0M / 3,500s), massive per-query savings (152K on Medium, 2.57M on Large) yield a break-even of just $N^* = 1$ query on Medium and Large databases, and $N^* = 4$ on Small databases.
- **Evidence purification works by focusing attention rather than shortening prompts**: On the documented Spider 2.0-Snow subset, prompt-level tokens barely move (229.2K $\to$ 228.1K), yet purified schema-anchored atoms raise SRR by 2.7%, NSR by 14.7%, and EX by 2.6%.

## Highlights & Insights
- **Materialized-view thinking for LLM database interfaces**: Reframing large-database Text-to-SQL as an offline database-side rewrite unified by SGCF decouples reusable structural/semantic compression from per-query filtering, delivering lossless reversibility and single-query amortization.
- **Clean algorithmic pragmatism**: Using inverted-index equivalence classes turns exponential wide-table subset search into a tractable greedy pass, while the relative-delta threshold $\tau_r$ explicitly guards human/LLM readability in template inheritance against pathological over-compression.
- **Transferable layered compression paradigm**: The SGCF support-gain formulation and offline/online split can transfer naturally to repository-scale code context compression (factoring repeated config/class templates and normalized API tags), large enterprise knowledge-graph QA, and multi-tool agent schema compression.

## Limitations & Future Work
- **Discriminative-column absorption and cross-table tag drift**: Failure analysis attributes 62.7% of residual schema-linking errors to two sources—audit-style columns that happen to be query-discriminative losing salience when folded into frequent components, and synonymous keywords failing to fully align across tables when extraction falls back from database level to table level.
- **Large parent templates and operator selection**: When a parent template is very wide, semi-structured or composite columns sitting in a derived table's delta $\Delta_i$ are easily overlooked; additionally, the default full-DbCC ablation uses template hierarchy alone for the structural layer rather than automatically combining factorization and hierarchy per database fingerprint.
- **Downstream bottlenecks cap end-to-end EX gains**: Plugging DbCC into three modern systems yields modest 1.8%–1.9% absolute EX gains compared to the large schema-linking jump, showing that once context fits cleanly, SQL planning, Snowflake dialect quirks, and execution error recovery become the limiting factors.
- **Future directions**: Introducing lightweight query-aware selective expansion to re-surface folded discriminative columns, and extending SGCF to additional database-side layers such as integrity constraints, data lineage, access policies, and historical query logs.

## Related Work & Insights
- **vs Query-Aware Schema Linking (Crush4SQL / LinkAlign / RSL-SQL)**: Prior linkers filter or align over raw schemas per query; DbCC performs query-agnostic lossless rewriting on the database side, outperforming standalone linkers by ~10% SRR at ~5× fewer tokens and stacking additively with LinkAlign up to 63.6% SRR.
- **vs Prompt Compression & Schema Summarization (LLMLingua / Schemonic)**: LLMLingua prunes arbitrary prompt tokens and Schemonic writes lossy natural-language schema summaries; DbCC exploits relational structural regularities for lossless, reversible rewriting that preserves the complete candidate space and can complement residual text summarization.
- **vs Agentic Text-to-SQL Frameworks (AutoLink / ReFoRCE / Apex-SQL)**: Agentic pipelines explore raw databases iteratively across turns; inserting DbCC upstream requires zero controller changes while cutting token usage by 57%–73.5% and adding 1.8%–1.9% end-to-end EX across all three systems.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reframing enterprise Text-to-SQL around database-side context compression under a unified SGCF principle is fresh, principled, and grounded in real warehouse artefacts.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning $2^3$ ablations, orthogonality metrics, three frontier LLMs, cross-benchmark BIRD transfer, three plug-in Text-to-SQL systems, amortization analysis, and error breakdowns.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation with tight alignment between the three challenges, four operators, and empirical validation.
- Value: ⭐⭐⭐⭐⭐ Model-agnostic, reversible, plug-and-play, and profitable after a single query on medium/large enterprise databases—high practical impact.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] PV-SQL: Synergizing Database Probing and Rule-based Verification for Text-to-SQL Agents](../../ACL2026/code_intelligence/pv-sql_synergizing_database_probing_and_rule-based_verification_for_text-to-sql_.md)
- [\[ICLR 2027\] DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis](datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis.md)
- [\[ACL 2026\] R$^3$-SQL: Ranking Reward and Resampling for Text-to-SQL](../../ACL2026/code_intelligence/r3-sql_ranking_reward_and_resampling_for_text-to-sql.md)
- [\[ICLR 2027\] TQTS-Bench: A Multi-Syntax Benchmark for Text-to-Query over Time-Series Databases](tqts-bench_a_multi-syntax_benchmark_for_text-to-query_over_time-series_databases.md)
- [\[ACL 2025\] STaR-SQL: Self-Taught Reasoner for Text-to-SQL](../../ACL2025/code_intelligence/star-sql_self-taught_reasoner_for_text-to-sql.md)

</div>

<!-- RELATED:END -->
