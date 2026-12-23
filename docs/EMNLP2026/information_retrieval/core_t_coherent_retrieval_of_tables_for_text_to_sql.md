---
title: >-
  [Paper Note] CORE-T: COherent REtrieval of Tables for Text-to-SQL
description: >-
  [EMNLP 2026][Information Retrieval & RAG] CORE-T addresses distractor proliferation and broken join paths in open-book multi-table Text-to-SQL via offline purpose enrichment and key-constraint compatibility caching, combined with single-shot LLM coherent selection and two-step additive adjustment.
tags:
  - "EMNLP 2026"
  - "Information Retrieval & RAG"
  - "Table Retrieval"
  - "Text-to-SQL"
  - "Open-Book Retrieval"
  - "Schema Coherence"
  - "Compatibility Cache"
date: 2026-11-04
content_hash: 1f292f5aa59d0396
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/information_retrieval/core_t_coherent_retrieval_of_tables_for_text_to_sql/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/information_retrieval/core_t_coherent_retrieval_of_tables_for_text_to_sql/) for clean math rendering, diagrams, and cross-venue search.

# CORE-T: COherent REtrieval of Tables for Text-to-SQL

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.89/)  
**Code**: [https://github.com/UKPLab/emnlp2026-core-t](https://github.com/UKPLab/emnlp2026-core-t)  
**Area**: Information Retrieval & RAG  
**Keywords**: table retrieval, text-to-SQL, open-book retrieval, schema coherence, compatibility cache  
**Web**: [https://en.papernotes.org/EMNLP2026/information_retrieval/core_t_coherent_retrieval_of_tables_for_text_to_sql/](https://en.papernotes.org/EMNLP2026/information_retrieval/core_t_coherent_retrieval_of_tables_for_text_to_sql/)  

## TL;DR
To tackle distractor proliferation and broken join paths in open-book multi-table text-to-SQL, CORE-T introduces offline table purpose enrichment with key-constraint compatibility caching, combined with single-shot LLM coherent subset selection and two-step additive adjustment, boosting multi-table execution accuracy while drastically pruning candidate tables and LLM token overhead.

## Background & Motivation
In practical text-to-SQL workflows over relational databases, the vast majority of analytical queries require composing evidence across normalized tables via multi-table joins. Most prior benchmarks and retrieval systems operate under a closed-book assumption where queries target a known database identifier (db_id) or a compact, pre-scoped schema graph. However, in enterprise data lakes and cross-domain data warehouses, tables are pooled from disparate sources without explicit scoping boundaries, forcing the system to operate in a realistic open-book setting where relevant and joinable tables must be identified from large, heterogeneous collections.

Under this pooled open-book regime, standard retrieval paradigms exhibit severe deficiencies. Dense retrieval (DR) based purely on query-table semantic similarity achieves high individual recall, but because it is join-agnostic and unconstrained by db_id, it floods candidate sets with cross-domain distractor tables (e.g., disconnected `buildings` tables from unrelated schemas), compelling the downstream SQL generator to hallucinate joins or drop constraints. Conversely, join-aware approaches such as JAR and ARM construct join graphs solved via mixed-integer programming (MIP), making them fragile to spurious join edges induced by ubiquitous generic columns (e.g., `id`, `name`) in pooled collections; they also assume db_id scoping and incur prohibitive multi-draft LLM verification latency. Meanwhile, pure column-similarity expansion frameworks such as REAR frequently suffer from false-positive expansions across semantically similar yet non-joinable tables.

The critical challenge in open-book multi-table retrieval is that the retrieved set must be both semantically relevant and structurally coherent. **The core idea is to shift heavy schema understanding and key-constrained compatibility analysis offline, keeping online inference lightweight via dense candidate pre-filtering, a single LLM coherent subset selection pass, and a two-step additive adjustment stage.**

## Method

### Overall Architecture
The CORE-T architecture decouples reusable schema understanding into offline caching from lightweight online inference. Offline, the system enriches each table with an LLM-generated purpose summary and indexes the concatenation of a 5-row Markdown snapshot with this purpose text in a dense vector index; simultaneously, it computes column-pair compatibility scores governed by strict relational key-foreign-key constraints (uniqueness and subset containment) to pre-materialize an offline table-table compatibility cache.

During online inference for a natural language query $q$, the pipeline executes three sequential stages: first, dense retrieval on the enriched index yields a high-recall candidate set of Top-$K$ tables (default $K=10$); second, a single LLM call acting as a schema analyst inspects the query, candidate snapshots, and cached compatibility edges to group joinable tables and select a compact, coherent subset; third, a two-step additive adjustment stage utilizes the precomputed cache to recover join-critical bridge tables that were over-pruned, delivering a compact and join-ready schema slice $S(q)$ to the downstream SQL generator.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    subgraph Offline["Offline Processing & Compatibility Caching"]
        direction TB
        A["Pooled Relational Tables"] --> B["Purpose Metadata Enrichment & Markdown Indexing"]
        A --> C["Key-Constrained Column Compatibility & Cache Building"]
    end
    D["User Natural Language Query"] --> E["Dense Retrieval of Top-K Candidates"]
    B -.->|Dense Index| E
    E --> F["Single-Shot LLM Coherent Grouping & Selection"]
    C -.->|Compatibility Cache| F
    F --> G["Two-Step Additive Adjustment & Greedy Recovery"]
    C -.->|Compatibility CS| G
    G --> H["Coherent Schema Slice S(q) → Text-to-SQL Generator"]
```

### Key Designs

**1. Purpose Metadata Enrichment & Markdown Indexing**
Conventional table retrieval either indexes only table and column names (losing crucial schema context) or encodes large raw table dumps (triggering context length overflow and latency issues). CORE-T serializes each table into a compact representation consisting of column headers, a 5-row sample uniformly drawn without replacement, and an LLM-generated concise purpose summary detailing core entities, key attributes, and analytical utility. The concatenated Markdown snapshot and purpose text are embedded via a universal table encoder $f_{\mathrm{tbl}}$ to produce representation $e_t$ stored in a FAISS index. This design maintains strict token efficiency while equipping candidate tables with autonomous semantic grounding and cross-domain disambiguation capability in the absence of db_id.

**2. Key-Constrained Column Compatibility & Cache Building**
To reliably infer joinability across pooled databases without gold foreign-key annotations, CORE-T precomputes a lightweight column-level compatibility cache. For any cross-table column pair $(c_i, c_j)$, it evaluates exact lexical and embedding-based semantic header similarity $name(c_i, c_j) = \frac{1}{2}ex(c_i, c_j) + \frac{1}{2}sem(c_i, c_j)$ alongside Jaccard value overlap $jac(c_i, c_j)$, while enforcing hard relational key-foreign-key constraints requiring at least one column to be strictly unique $u(\cdot)=1$ and non-null values to satisfy subset containment $sub(c_i, c_j)=1$:

$$valid(c, c') \equiv (\max\{u(c), u(c')\} = 1) \land (sub(c, c') = 1)$$

$$s(c, c') = \mathbb{I}[valid(c, c')] \cdot \left(\frac{1}{2}jac(c, c') + \frac{1}{2}name(c, c')\right)$$

The overall pairwise table compatibility score $CS(t_i, t_j)$ corresponds to the maximal valid column-pair score, caching the corresponding argmax join columns:

$$CS(t_i, t_j) = \max_{c \in C(t_i), c' \in C(t_j), valid(c, c')} s(c, c')$$

These structural validity constraints suppress spurious matches from common columns like `id` and `name` across heterogeneous databases, yielding vastly superior join edge precision compared to unconstrained similarity baselines.

**3. Single-Shot LLM Coherent Grouping & Selection**
Although dense retrieval produces a high-recall candidate pool $T_K(q)$, it contains loosely related distractors. CORE-T invokes a single LLM call prompted as a SQL schema analyst following human cognitive workflows, receiving the query, indexed candidate tables (with 5-row snapshots and purpose metadata), and cached pairwise compatibility evidence for pairs with $CS(t_i, t_j) > 0$. The model identifies query entity requirements, evaluates candidate relevance, forms connected groups where all members share valid join paths under cached edges, and selects the most relevant, coherent subset $T_K'(q)$ under a conservative pruning instruction ("when in doubt, retain the table"). This single-shot selection eliminates the iterative tool-calling overhead of ReAct and the multi-draft combinatorial MIP search of ARM.

**4. Two-Step Additive Adjustment & Greedy Recovery**
Because LLM selection adopts conservative pruning, it may inadvertently discard join-critical "bridge tables" that exhibit low semantic similarity to the query yet are structurally required to connect schema fragments. CORE-T executes a two-step additive adjustment:
- **Seeded Augmentation**: Treating the LLM-selected set $T_K'(q)$ as seed group $G_0$, it queries the cached $CS$ scores among Top-$K$ candidates to retrieve the strongest compatible neighbor for each seed table exceeding threshold $\tau_{\mathrm{comp}}$ (default 0.5), sorting newly added tables by query relevance;
- **Greedy Expansion**: Starting from $G \leftarrow G_0$, it iteratively inspects eligible candidates $E(G) = \{t \in T_K(q) \setminus G : \max_{t' \in G} CS(t, t') > 0\}$ and computes marginal gain:

$$\Delta(t; G) = \frac{1}{2}\Delta CS(t; G) + \frac{1}{2}\Delta RS(t; G)$$

where $\Delta CS(t; G) = CS(G \cup \{t\}) - CS(G)$ represents the change in mean pairwise compatibility, and $\Delta RS(t; G) = RS(q, G \cup \{t\}) - RS(q, G)$ denotes the change in mean dense retrieval relevance. If the maximum gain $\Delta(t^\star; G) > 0$, candidate $t^\star$ is added to $G$, repeating until no candidate yields positive gain, producing the final coherent schema slice $S(q)$.

## Key Experimental Results

### Main Results
Evaluated on pooled open-book versions of BIRD, SPIDER, MMQA, and enterprise data warehouse benchmark BEAVER (all without database identifiers). Dense retrieval utilizes UAE-Large-V1, and selector LLMs include Llama-3.1-8B-Instruct and Qwen-2.5-7B-Instruct.

| Dataset | Metric | DR@5 | ReAct | JAR@5 / REAR | CORE-T (Ours) | Absolute/Relative Gain |
|---|---|---|---|---|---|---|
| **BIRD** (Llama-3.1-8B Selector) | Table Selection F1 (%) | 49.4 | 55.6 | 50.1 / 51.0 | **62.3** | +11.3% (vs REAR) |
| BIRD (Llama-3.1-8B Selector) | Perfect Recall PR (%) | 83.0 | 86.1 | 86.0 / 88.3 | **90.0** | +1.7% (vs REAR) |
| BIRD (Llama-3.1-8B Selector) | Avg. Returned Tables ↓ | 5.0 | 4.8 | 5.0 / 5.0 | **4.1** | -18.0% more compact |
| **SPIDER** (Llama-3.1-8B Selector) | Table Selection F1 (%) | 43.9 | 52.2 | 44.2 / 42.1 | **53.8** | +1.6% (vs ReAct) |
| SPIDER (Llama-3.1-8B Selector) | Perfect Recall PR (%) | 95.6 | 92.8 | 96.7 / 90.8 | **96.6** | +3.8% (vs ReAct) |
| **MMQA** (Qwen-2.5-7B Selector) | Table Selection F1 (%) | 43.0 | 50.4 | — / 39.2 | **56.4** | +6.0% (vs ReAct) |
| MMQA (Qwen-2.5-7B Selector) | Perfect Recall PR (%) | 51.0 | 55.4 | — / 47.8 | **59.4** | +4.0% (vs ReAct) |
| **BEAVER** (Qwen-2.5-7B Selector) | Table Selection F1 (%) | 37.3 | 25.3 | — / 35.5 | **43.0** | +7.5% (vs REAR) |
| BEAVER (Qwen-2.5-7B Selector) | Perfect Recall PR (%) | 14.8 | 16.3 | — / 8.1 | **17.7** | +1.4% (vs ReAct) |
| **SPIDER** (Llama-3.2-3B Generator) | Multi-Table Exec Acc EX_MT (%) | 10.0 | 12.4 | 10.9 / 26.4 | **34.4** | +8.0% (vs REAR) |
| **MMQA** (Llama-3.2-3B Generator) | Multi-Table Exec Acc EX_MT (%) | 2.1 | 2.5 | — / 8.4 | **18.9** | +10.5% (vs REAR) |

In inference token efficiency, total selection tokens on BIRD measure 52.4M for ARM (4.20×) and 44.5M for ReAct (3.57×), whereas CORE-T requires only 12.5M (1.0×), cutting LLM token costs by over 4-fold.

### Ablation Study
Step-wise ablation across retrieval stages using UAE-Large-V1 embeddings (with Qwen-2.5-7B selector):

| Pipeline Stage | BIRD F1 / PR (Avg Tabs) | SPIDER F1 / PR (Avg Tabs) | MMQA F1 / PR (Avg Tabs) | BEAVER F1 / PR (Avg Tabs) |
|---|---|---|---|---|
| **DR@10** (Dense Retrieval Baseline) | 31.0% / 94.3% (10.0) | 25.7% / 99.3% (10.0) | 29.0% / 66.7% (10.0) | 33.3% / 25.8% (10.0) |
| **+ Selection** (Single LLM Pass Only) | 80.0% / 79.0% (2.4) | 81.1% / 90.8% (2.1) | 63.3% / 51.3% (2.9) | 43.6% / 15.3% (4.6) |
| **+ Adjustment (Full CORE-T)** | 72.3% / 87.0% (3.1) | 66.8% / 94.9% (3.0) | 56.4% / 59.4% (4.1) | 43.0% / 17.7% (5.3) |

Compatibility scoring fidelity evaluation (Table 7):

| Method | BIRD Join Acc (%) | BIRD Col-Pair Acc (%) | SPIDER Join Acc (%) | SPIDER Col-Pair Acc (%) |
|---|---|---|---|---|
| JAR-style (Header Sim + Value Overlap) | 77.2% | 35.2% | 73.5% | 41.4% |
| **CORE-T Constrained Scoring** (Unique + Subset) | **97.3%** | **84.5%** | **89.1%** | **69.0%** |

### Key Findings
- **Selection drives compactness, Adjustment guards recall**: Stage-wise ablations indicate that LLM selection eliminates distractors and boosts F1, slashing candidate counts from 10.0 down to 2-4 tables; Adjustment serves as a targeted recall repair net, recovering PR from 79.0% to 87.0% on BIRD and from 51.3% to 59.4% on MMQA, restoring critical join paths.
- **Pronounced execution gains on weaker generators and multi-table queries**: Clean, join-coherent schema slices prevent weaker models (e.g., Llama-3.2-3B, Gemma-3-4B) from getting lost in distractor tables, improving EX_MT by up to 24.4 points on SPIDER. For commercial models like GPT-4o-mini, distractor reduction still yields consistent gains across BIRD, SPIDER, and MMQA.
- **Strict relational constraints suppress false join edges**: Unconstrained JAR-style heuristics incur severe join classification errors (>25%); adding uniqueness and subset containment hard constraints elevates column-pair accuracy from 35.2% to 84.5% and reduces absolute score error by over 64%.

## Highlights & Insights
- **Decoupled offline/online computational architecture**: Shifting expensive schema analysis and key-compatibility precomputation offline enables online inference to evaluate compatibility in lightweight $O(K^2)$ candidate space, avoiding expensive online combinatorial optimization.
- **Synergistic hard and soft structural constraints**: Enforcing strict relational key-foreign-key validity during scoring eliminates false join edges, while greedy expansion employs smooth marginal gains to flexibly balance structural coherence and query relevance.
- **Transferable structural graph prior**: The methodology of extracting lightweight key-value compatibility graphs and driving LLM subgraph pruning can be readily generalized to data lake entity matching, automated reporting, and multi-source table integration.

## Limitations & Future Work
- **Sensitivity to dirty and anonymized enterprise data**: Strict uniqueness and subset containment rules degrade when enterprise tables contain duplicate rows, heavy null values, or aggressive anonymization (as observed in BEAVER's empty tables). Future work could introduce ratio-based soft relaxation constraints.
- **Restriction to single-column equi-joins**: The current compatibility cache models only single-column equi-joins, omitting composite multi-column keys, range joins, and self-joins.
- **Monolingual benchmarks and static schema assumptions**: All evaluated benchmarks are English-only with static schemas; evaluating multilingual data lakes and designing incremental cache maintenance under evolving schemas remain open challenges.

## Related Work & Insights
- **vs JAR / ARM**: Both baselines require known database boundaries (db_id) and solve combinatorial MIPs for connected subgraphs, with ARM incurring heavy multi-draft LLM generation overhead. CORE-T targets open-book pooled corpora without db_id, using a single LLM pass and key-constrained caching to slash token costs by up to 4.2× while improving robustness against noise.
- **vs REAR**: REAR uses an LLM-free retrieve-expand-refine pipeline based on column-embedding proximity, making it susceptible to generic column names (e.g., `id`, `name`) across pooled databases. CORE-T integrates table purpose disambiguation with strict relational compatibility constraints, outperforming REAR in both selection F1 and execution accuracy.

## Rating
- Novelty: ⭐⭐⭐⭐ [Introduces an offline purpose enrichment and key-constrained compatibility caching system for open-book text-to-SQL, elegant and training-free]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluation across 4 major benchmarks, 5 baselines, and 3 SQL generators, with thorough statistical significance testing and ablation studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, rigorous mathematical formulation, and well-structured empirical analysis]
- Value: ⭐⭐⭐⭐⭐ [Provides a scalable, low-latency, and production-ready solution for enterprise data lake querying]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Retrieve Only Relevant Tables Whether Few or Many: Adaptive Table Retrieval Method](../../ACL2026/information_retrieval/retrieve_only_relevant_tables_whether_few_or_many_adaptive_table_retrieval_metho.md)
- [\[ICLR 2026\] Beyond Text-Only: Towards Multimodal Table Retrieval in Open-World](../../ICLR2026/information_retrieval/beyond_text-only_towards_multimodal_table_retrieval_in_open-world.md)
- [\[ACL 2025\] MT-RAIG: Novel Benchmark and Evaluation Framework for Retrieval-Augmented Insight Generation over Multiple Tables](../../ACL2025/information_retrieval/mt-raig_novel_benchmark_and_evaluation_framework_for_retrieval-augmented_insight.md)

</div>

<!-- RELATED:END -->
