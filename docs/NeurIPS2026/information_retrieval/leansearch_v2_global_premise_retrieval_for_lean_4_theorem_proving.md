---
title: >-
  [Paper Note] LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving
description: >-
  [NeurIPS 2026][Others][Theorem Proving] Proposes a two-mode retrieval system with an informalized embedding-reranker substrate and an iterative sketch-retrieve-reflect loop to recover full premise groups for formal mathematics.
tags:
  - NeurIPS 2026
  - Others
  - Lean 4
  - Theorem Proving
  - Premise Retrieval
date: 2026-10-30
content_hash: 490a4826941db829
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/) for clean math rendering, diagrams, and cross-venue search.

# LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13137](https://arxiv.org/abs/2605.13137)  
**OpenReview**: [https://openreview.net/forum?id=5RERl0ybCa](https://openreview.net/forum?id=5RERl0ybCa)  
**Code**: [https://github.com/frenzymath/LeanSearch-v2](https://github.com/frenzymath/LeanSearch-v2)  
**Area**: Information Retrieval & RAG  
**Keywords**: Lean 4, global premise retrieval, Mathlib, theorem proving, reasoning retrieval  
**Web**: [https://en.papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/](https://en.papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/)  

## TL;DR
Addressing the challenge of locating scattered, non-vocabulary-overlapping supporting lemmas in Lean 4 formalization, LeanSearch v2 introduces a two-mode system combining a hierarchy-informalized embedding–reranker substrate (standard mode) and an iterative sketch-retrieve-reflect loop (reasoning mode), substantially advancing global premise recall and downstream proof success.

## Background & Motivation
In Lean 4 interactive theorem proving and its central mathematical library Mathlib, locating and reusing existing library theorems is both an indispensable lever for proof efficiency and the formalization community's strict coding norm. Reusing generic lemmas collapses lengthy proof derivations into concise tactic invocations and avoids redundant local proofs. However, formalizing graduate-level and research-level mathematics presents a major hurdle: a complete proof frequently depends on a handful of premises scattered across distant, seemingly unrelated Mathlib modules. Crucially, these supporting lemmas rarely share vocabulary or surface notation with the target problem statement; instead, their relevance is mediated entirely by the logical architecture of an overarching proof strategy.

Existing retrieval paradigms fail to address this global premise retrieval challenge. Classical Mathlib search engines operate on single natural-language or syntactic queries to retrieve individual declarations, lacking an awareness of the holistic dependency set required across an entire formal proof. Conversely, premise-selection methods condition strictly on local proof states to predict immediate tactic arguments step by step, incapable of steering the strategic transformations needed to bridge the gap to high-level library machinery. Furthermore, reasoning-intensive retrieval benchmarks in natural language evaluate document relevance independently, neglecting settings where multiple lemmas from disparate mathematical domains must jointly close a deductive loop.

To close this gap, this paper formulates global premise retrieval as recovering the logically coherent set of library lemmas required by an entire theorem. The core idea is to **decouple the task into an iterative "sketch-retrieve-reflect" reasoning loop (reasoning mode) built on top of an informalized, kind-aware embedding–reranker substrate (standard mode), enabling strategic proof exploration and set-valued premise recovery without domain-specific fine-tuning.**

## Method

### Overall Architecture
LeanSearch v2 is structured into two complementary modes. Standard mode operates as a standalone semantic search engine and the foundational retrieval substrate: it extracts declarations from Mathlib, translates them bottom-up into a dependency-aware informalized corpus, and executes two-stage embedding and reranking. Reasoning mode sits atop standard mode, treating it as an immutable retrieval tool: given a target theorem, it coordinates proof sketch generation, per-step retrieval, candidate filtering, and feasibility judgment in an iterative loop to assemble a logically complete premise set.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Target Theorem Input<br/>Formal Statement + Informal Description"] --> B["Sketch Generation & Revision<br/>Decompose into Proof Steps & Sub-Queries"]
    B --> C["Stepwise Standard-Mode Retrieval<br/>Hierarchy-Informalized Corpus + Kind-Aware Rerank"]
    C --> D["Document Filtering<br/>Per-Candidate Vetting with Empty-Set ∅ Signal"]
    E{"Feasibility Judge<br/>Is Overall Proof Supported?"}
    D --> E
    E -->|Rejected / Structured Feedback| B
    E -->|Accepted / Revision Cap Reached| F["Rank-Discount Aggregation<br/>Final Premise Candidate Set"]
```

### Key Designs

**1. Hierarchy-informalized corpus and kind-aware reranking: building a robust single-query retrieval substrate**

Standard mode resolves the acute vocabulary mismatch between formal Lean signatures and mathematical concepts. Using the static analysis tool Jixia, the system extracts Mathlib declarations along with compiler-generated hidden constants and elaborated reference graphs. By topologically sorting this reference DAG, declarations are informalized bottom-up using Qwen3-32B (with Gemini 2.5 Pro fallback), ensuring that high-level concepts explicitly inherit the informalized semantics of their prerequisites. For retrieval, candidates are embedded via Qwen3-Embedding-8B and initially retrieved via cosine similarity. The top-50 candidates are subsequently refined by Qwen3-Reranker-8B scoring relevance via classification probability $P(\text{yes})$. To eliminate historical failure modes on non-theorem items, the reranker incorporates kind-aware prompting and includes the value field of definitions, classes, and instances, achieving state-of-the-art retrieval accuracy without fine-tuning on Mathlib.

**2. Sketch-retrieve-reflect loop: elevating search from tactic-level steps to proof-level strategy**

Reasoning mode addresses multi-premise interdependence by elevating search into a strategic planning dialogue. The sketch generator (powered by Claude Sonnet 4.5) decomposes the formal theorem into mathematical sub-goals and formulates natural-language sub-queries tailored to standard mode, deliberately abstaining from writing raw Lean code or guessing exact lemma names. Each sub-query is executed against standard mode, and candidate declarations are audited by a document filter (powered by Kimi K2 Instruct). Crucially, the filter is permitted to return an empty set $\emptyset$ when no candidate genuinely supports a planned step. The feasibility judge inspects the global filtered map: if a critical step is left unsupported or encounters contradictory type constraints, the judge issues structured feedback to the sketch reviser, steering the proof strategy toward viable alternatives before finalizing candidates.

**3. Rank-discount score aggregation: multi-source list fusion without score calibration drift**

Once the feasibility judge accepts a sketch (or the loop exhausts its cap of three revisions), reasoning mode must aggregate the per-sub-query filtered candidate lists into a single ranked recommendation set. Because raw similarity scores and reranker probabilities $P(\text{yes})$ vary widely across disparate sub-query instructions and embedding distributions, directly comparing or maximizing continuous scores across lists introduces severe calibration artifacts. The system discards raw model scores entirely and implements an nDCG-style logarithmic positional discount:

$$s(d) = \sum_{j: d \in L_j} \frac{1}{\log_2(i_j(d) + 2)}$$

where $i_j(d)$ denotes the zero-indexed rank of declaration $d$ within the filtered list $L_j$ of sub-query $j$. When a core bridging lemma appears across multiple proof steps, its score naturally accumulates. This position-only rule eliminates cross-query calibration discrepancies, significantly boosting candidate precision in the critical top-5 to top-10 retrieval brackets.

### A Worked Example
Consider proving the irreducibility of $(x^p - 1)/(x - 1)$ over $\mathbb{Q}$. In the initial round, the sketch generator might outline an elementary proof strategy via variable substitution $x = y + 1$ and Eisenstein's criterion. When standard mode is queried for a direct algebraic criterion lemma matching this specific form, the document filter discovers no suitable Mathlib declaration and returns an empty set $\emptyset$ for that step. The feasibility judge diagnoses the failure, rejects the sketch, and instructs the reviser to adopt a cyclotomic polynomial strategy. In the second round, sub-queries successfully retrieve the definition of cyclotomic polynomials, the irreducibility theorem for cyclotomic polynomials, and the algebraic equivalence between $(x^p - 1)/(x - 1)$ and $\Phi_p(x)$. All supporting lemmas pass the filter, the judge approves the coherent premise set, and the aggregated output enables downstream tactics to discharge the goal immediately.

## Key Experimental Results

### Main Results
Evaluation spans two newly curated benchmarks: MathlibQR (evaluating standard mode on 810 fair-subset queries across 6 query styles) and MathlibMPR (evaluating reasoning mode on 69 research-level theorems from merged PRs, averaging 2.96 premise groups per theorem).

On the MathlibQR search benchmark, standard mode with reranking comprehensively outperforms existing Mathlib search engines:

| System | nDCG@1 | nDCG@5 | nDCG@10 | Recall@10 | Recall@50 | Recall@100 | LLM Judge Mean Rank (↓) |
|---|---|---|---|---|---|---|---|
| LeanExplore | 0.246 | 0.358 | 0.393 | 0.569 | 0.743 | 0.789 | 3.32 |
| LeanFinder | 0.370 | 0.514 | 0.533 | 0.698 | 0.824 | 0.875 | 2.87 |
| LeanSearch v2 (retriever-only) | 0.340 | 0.472 | 0.494 | 0.657 | 0.790 | 0.830 | 2.18 |
| **LeanSearch v2 (rerank)** | **0.470** | **0.601** | **0.623** | **0.780** | **0.847** | **0.858** | **1.63** |

On the MathlibMPR global premise retrieval task, reasoning mode substantially exceeds both reasoning-intensive retrieval pipelines and Lean premise-selection baselines:

| Family / System | Recall@5 (group) | Recall@10 (group) | Recall@20 (group) | Covered@5 | Covered@10 | Covered@20 |
|---|---|---|---|---|---|---|
| **Reasoning Retrieval Baselines** | | | | | | |
| INF-X-Retriever | 21.2% | 28.2% | 33.9% | 15.9% | 18.8% | 21.7% |
| INF-X (+ query rewriter) | 13.2% | 17.4% | 25.2% | 10.1% | 10.1% | 17.4% |
| ReasonIR | 23.9% | 26.9% | 33.3% | 17.4% | 18.8% | 20.3% |
| DIVER (full pipeline) | 27.7% | 38.0% | 46.6% | 18.8% | 24.6% | 29.0% |
| **Premise Selection Baselines** | | | | | | |
| ReProver | 3.0% | 5.5% | 7.6% | 0.0% | 1.4% | 2.9% |
| LeanPremise | 4.1% | 4.8% | 8.0% | 1.4% | 1.4% | 4.3% |
| LeanStateSearch | 6.5% | 9.3% | 12.5% | 2.9% | 2.9% | 7.2% |
| **Ours** | | | | | | |
| **LeanSearch v2 (reasoning mode)** | **36.7%** | **46.1%** | **50.8%** | **27.5%** | **30.4%** | **34.8%** |

In the downstream Prove evaluation (under a fixed 8-round simple reflection loop), retrieval quality propagates directly to formal proof generation: on FATE-H (100 problems), the success rate rises from 4.0% (no retrieval) and 16.0% (INF-X) to **20.0%** (LeanSearch v2 reasoning mode); on MathlibMPR-Prop (50 problems), reasoning mode achieves **14.0%**, surpassing all competitors.

### Ablation Study
The ablation evaluates the additive contributions of the reranker, kind-aware prompts, and reasoning reflection cycles:

| Configuration / Stage | Overall R@10 | Overall nDCG@10 | def nDCG@10 | instance nDCG@10 | Note |
|---|---|---|---|---|---|
| Embedding only (no rerank) | 0.657 | 0.494 | 0.657 | 0.839 | Baseline dense retriever (Qwen3-Embedding-8B) |
| Rerank, no kind | 0.774 | 0.598 | 0.720 | 0.825 | Adds Qwen3-Reranker-8B; delivers ~75% of total gain |
| Production (rerank + kind) | **0.780** | **0.623** | **0.764** | **0.846** | Kind-aware prompt adds +0.044 nDCG@10 on definitions |

In the reflection rounds ablation on FATE-H:
- **No reflection (rfl = 0, judge bypassed)**: Solves 16 problems (16.0% success rate);
- **Production loop (rfl = 3, up to 3 revisions)**: Solves **20 problems (20.0% success rate)**, demonstrating a net +4.0% gain from the judge-guided sketch revision mechanism.

### Key Findings
- **Reranking and kind-awareness form a critical synergy**: Reranking accounts for the vast majority of retrieval gains across all declaration categories, while kind-aware instruction specifically remedies longstanding weaknesses on definitions (def) and type classes (instance).
- **Scope mismatch paralyzes tactic-level premise selection**: ReProver and LeanStateSearch achieve under 10% group recall and near-zero coverage because they are trained strictly on local tactic states, failing to recover strategic premises required across an entire proof.
- **Upstream retrieval gains transfer without attenuation**: The strict system ordering observed in offline premise recall is preserved in end-to-end Lean compiler verification rates, demonstrating that retrieval quality is a primary determinant of automated formal proving.

## Highlights & Insights
- **Decoupled reasoning architecture**: By treating standard-mode retrieval as an external black-box tool, reasoning mode preserves modularity and avoids costly fine-tuning, allowing both tiers to independently absorb foundation model upgrades.
- **Empty-set filtering as a strategic signal**: Allowing the candidate filter to return $\emptyset$ provides an explicit signal that a mathematical route lacks library support, enabling the reviser to pivot proof strategies intelligently rather than forcing false positives.
- **Dimensionless rank aggregation**: Replacing disparate similarity scores with an nDCG-style logarithmic positional discount resolves cross-query score calibration drift, ensuring robust multi-list candidate fusion.

## Limitations & Future Work
- **Evaluation restricted to Lean 4 / Mathlib**: While the methodology is conceptually language-agnostic, empirical validation on other interactive theorem provers such as Isabelle, Coq, or HOL Light remains to be demonstrated.
- **Simplified downstream proof workflow**: Downstream experiments utilize a minimal reflection loop for single-theorem proofs; evaluating how global premise retrieval interacts with complex, repository-level multi-agent systems remains unexplored.
- **Focus limited to proof construction**: Retrieval workflows tailored for type-class hierarchy navigation or canonical definition discovery during statement formulation were not studied.

## Related Work & Insights
- **vs. LeanExplore / LeanFinder**: LeanExplore and LeanFinder focus on single-turn human natural-language or syntactic queries, requiring fine-tuning; LeanSearch v2 standard mode achieves superior accuracy zero-shot via dependency informalization and kind-aware reranking, and introduces a multi-turn reasoning mode.
- **vs. ReProver / LeanStateSearch**: Premise selection tools predict tactic-level premises conditioned on local proof states; LeanSearch v2 operates globally from the theorem statement, discovering multi-premise combinations across distant modules before proving commences.
- **vs. BRIGHT / DIVER**: General reasoning retrieval benchmarks evaluate independent document relevance on informal text; LeanSearch v2 targets formal mathematics where multiple premises must jointly form a sound deductive proof.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates global premise retrieval in formal mathematics, introducing an iterative sketch-retrieve-reflect loop and rank-discount fusion.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Curates MathlibQR and MathlibMPR, evaluating across single-query search, premise group recall, and end-to-end proof compilation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous, clear mathematical motivation, and comprehensive ablations across all design dimensions.
- Value: ⭐⭐⭐⭐⭐ Bridges reasoning retrieval and automated formal mathematics, providing open-source benchmarks and highly practical tools for the formalization community.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Lean Finder: Semantic Search for Mathlib That Understands User Intents](../../ICLR2026/information_retrieval/lean_finder_semantic_search_for_mathlib_that_understands_user_intents.md)
- [\[ICLR 2026\] Deep Global-sense Hard-negative Discriminative Generation Hashing for Cross-modal Retrieval](../../ICLR2026/information_retrieval/deep_global-sense_hard-negative_discriminative_generation_hashing_for_cross-moda.md)
- [\[CVPR 2025\] GOAL: Global-Local Object Alignment Learning](../../CVPR2025/information_retrieval/goal_global-local_object_alignment_learning.md)
- [\[ICLR 2026\] KaLM-Embedding-V2: Superior Training Techniques and Data Inspire A Versatile Embedding Model](../../ICLR2026/information_retrieval/kalm-embedding-v2_superior_training_techniques_and_data_inspire_a_versatile_embe.md)
- [\[NeurIPS 2026\] Is Dimensionality a Barrier for Retrieval Models?](https://en.papernotes.org/NeurIPS2026/information_retrieval/is_dimensionality_a_barrier_for_retrieval_models/)

</div>

<!-- RELATED:END -->
