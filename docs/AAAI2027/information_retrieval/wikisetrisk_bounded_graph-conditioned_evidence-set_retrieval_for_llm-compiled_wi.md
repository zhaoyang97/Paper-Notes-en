---
title: >-
  [Paper Note] WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for LLM-Compiled Wikis
description: >-
  [AAAI 2027][LLM (Other)][Evidence-set retrieval] Selective link exposure improves complete evidence acquisition before page reading on the prospective MuSiQue evaluation.
tags:
  - AAAI 2027
  - LLM (Other)
  - evidence-set retrieval
  - compiled Wiki
  - graph routing
content_hash: 3e6b63acbf9672ff
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi/) for clean math rendering, diagrams, and cross-venue search.

# WikiSetRisk: Bounded Graph-Conditioned Evidence-Set Retrieval for LLM-Compiled Wikis

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.09466](https://arxiv.org/abs/2612.09466)  
**Area**: Information Retrieval & RAG  
**Keywords**: multi-hop retrieval, evidence sets, compiled Wiki, graph routing, read budget  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi/](https://en.papernotes.org/AAAI2027/information_retrieval/wikisetrisk_bounded_graph-conditioned_evidence-set_retrieval_for_llm-compiled_wi/)  

## TL;DR

WikiSetRisk selects evidence pages before reading public Wiki content and requests one graph-aware alternative only when the initial selection has sparse internal links, raising page-level evidence completeness from 58.29% to 62.86% in the prospective MuSiQue evaluation.

## Background & Motivation

Compiling public sources into a linked Wiki lets a retriever organize candidates by people, places, or events, but a navigable directory does not make the right pages easy to choose. Multi-hop questions require pages that work together: a person page identifies a birthplace, and the place page supplies its population. With a fixed page budget, ranking titles independently can fill the set with relevant-looking but redundant entries. Expanding along links is no guarantee either, because structural centrality cannot substitute for relevance to the question.

The retriever must commit to a set before it can read any of those pages. SetR and related methods already work with sets rather than individual items, but they can inspect passage content before selection. Here the primary selector sees only titles and page roles. Exposing links increases prompt cost and can reveal a bridge that titles obscure, but it can also favor a tightly connected yet irrelevant neighborhood. The decision is when an extra link-aware call is worth paying for and whether its proposed set should replace the original.

**Core Idea: select pages jointly from the directory, use missing internal edges to decide whether to request one graph proposal, and replace the initial set only with a valid alternative that has more internal edges.**

## Method

### Overall Architecture

The inputs are a question, a title–role directory with anonymous IDs, the compiled page graph, and a read budget $B$. Joint Page Selection produces a draft, Cardinality Repair turns it into a valid primary set, and Structural Opportunity Routing checks its internal links within the controller. Only a triggered query exposes links to the selector and proceeds to Constraint-Checked Graph Refinement. The output is a set of page IDs for a downstream reader, not an answer; the controller reads no page content and makes no changes to the Wiki.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Question, directory, and budget"] --> B["Joint Page Selection"]
    B --> C["Cardinality Repair"]
    C --> D["Structural Opportunity Routing"]
    D -->|Triggered| E["Constraint-Checked Graph Refinement"]
    D -->|Not triggered: keep primary| F["Final evidence-page set"]
    E -->|Adopt proposal or keep primary| F
```

### Key Designs

**1. Joint Page Selection: make the action a set rather than a ranking**

The order of the directory is fixed by a random permutation. The primary selector sees only the question and the directory's anonymous IDs, titles, and page roles, with neither page content nor links. It emits a compact JSON action with page IDs and a confidence value. The target size is $K=\min(B,|V_q|)$, where $V_q$ is the candidate page set for the question. The prompt asks for pages that jointly cover the information needs, rather than the top $K$ entries by individual relevance; several variants of one place name should not crowd out a page that serves a different information need.

Confidence is recorded and can support control policies, but it does not trigger graph proposals in the main method. The selector is not fine-tuned, and the joint objective in the prompt does not imply exhaustive search over candidate sets.

**2. Cardinality Repair: distinguish returning too few pages from retrieving the wrong pages**

The controller validates IDs, removes duplicates, and truncates overflow. If fewer than $K$ valid pages remain, it makes at most one call to fill the missing slots from the remaining IDs, then uses a deterministic fallback if necessary. The repaired set $S_0$ is the starting point for routing and replacement, so a failed graph proposal still leaves a valid set ready to read.

The paper logs the primary action, model repair, and deterministic fallback separately. Its main model-only metrics do not count pages added by deterministic fallback as model hits, but the cost total includes all calls made. Scoring the final policy with fallback is a separate sensitivity analysis.

**3. Structural Opportunity Routing: use missing edges to decide when links are worth exposing**

A primary set can contain individually plausible titles with no connections between them. The controller counts the undirected edges $e(S_0)$ induced by $S_0$ in the existing graph. For $K>1$, a connected graph requires at least $K-1$ edges, so the method normalizes the shortfall against that necessary condition:

$$
R_G(S_0)=1-\frac{\min\{e(S_0),K-1\}}{K-1}.
$$

When $K\le 1$, the controller returns the primary set directly; otherwise, it triggers only when $R_G(S_0)\ge 0.75$. For MuSiQue at $K=5$, this means at most 1 internal edge; for HotpotQA at $K=2$, it means no internal edge. The rule was frozen before graph proposal calls in mechanism development and then carried into the prospective evaluation. A positive score only certifies disconnection: a set with enough edges can still have an isolated node, and a connected set can still miss evidence. The score is neither a probability of missing evidence nor a guarantee that another call will help.

**4. Constraint-Checked Graph Refinement: replace the primary set only with a valid, better-linked alternative**

On a trigger, the model sees anonymous neighbor IDs alongside the title–role directory and submits one full replacement set instead of adding pages through successive link hops. The controller again validates IDs, deduplicates, and truncates overflow, but this time it does not repair or fill slots. A normalized graph proposal is adopted only if it contains exactly $K$ distinct valid IDs and has strictly more internal edges than the primary set; otherwise, the primary set is kept. More internal edges do not guarantee more complete evidence. They supply a replacement criterion that uses neither gold labels nor page content.

The selector receives at most 3 calls: the primary action, optional repair, and optional graph proposal. Rejected calls still count toward cost. The main implementation can serialize the candidate directory and links for the graph proposal. The size stress test instead gives the graph proposal and no-link control the same candidate frontier, built from primary pages, one-hop neighbors, and stable-order fill, capped at 40 pages. The cap bounds proposal-side context; the primary selector still sees the full directory.

### A Worked Example

Figure 1 traces a public-knowledge question about the population of Francis Watson's birthplace. The primary set of 5 pages includes the cricketer's page but omits Saint Helena. Its 0 internal edges give $R_G=1$, triggering a graph proposal.

The proposal includes both required pages, still has 5 valid IDs, and raises the internal edge count from 0 to 1, so it is adopted. Page Complete@5 moves from 0 to 1 in this example. The gold labels are used for scoring afterward, not for the decision.

## Key Experimental Results

### Main Results

The prospective MuSiQue evaluation froze 360 previously unused questions, balanced across 2-, 3-, and 4-hop strata. GLM-5.2 received source material grouped by question but did not see the questions or support labels. Of the compiled artifacts, 350 passed the prespecified graph-evaluability check. The read budget was 5 pages, and the main evaluation used the Qwen3.7-Plus provider alias, not the dated snapshot in the mechanism bank below.

Page Complete@5 requires every gold page; partial coverage does not count, whereas recall measures the fraction of gold pages retrieved. Span requires every supporting source span to be covered by at least one selected page that explicitly references it. Human uses a frozen blind-review overlay for 24 records requiring adjudication to determine whether a page preserves the fact or the mapping is invalid. The table reports model-only scores and mean API tokens per question.

| Policy | Page (%) | Span (%) | Human (%) | API tokens |
|---|---:|---:|---:|---:|
| Listwise-Dir-K (added after confirmation) | 55.43 | 57.71 | 58.29 | 458.1 |
| SetR-inspired Dir-K | 56.29 | 59.43 | 59.71 | 773.8 |
| SetNav-CR | 58.29 | 61.43 | 61.43 | 495.3 |
| WikiSetRisk | 62.86 | 64.86 | 65.43 | 747.6 |

Relative to SetNav-CR, WikiSetRisk improves Page Complete@5 by 4.57 percentage points, with a paired 95% confidence interval of [2.00, 7.43], 20 wins, and 4 losses. Span and Human improve by 3.43 and 4.00 points, respectively; including deterministic fallback preserves the direction. Completeness is a retrieval endpoint, not answer accuracy.

### Ablation Study

The dated-snapshot mechanism bank records primary, graph, and no-link self-refinement actions on the same 350 artifacts for offline routing replay. EdgeGate-Self and EdgeGate trigger on the same questions, testing whether the gains arise merely from asking the model again. The API actions in this bank are not the ones in the prospective table above.

| Config | Page (%) | Trigger rate (%) | API tokens | Note |
|---|---:|---:|---:|---|
| NeverGraph | 58.00 | 0.00 | 490.5 | Repaired primary only |
| AlwaysGraph | 65.71 | 100.00 | 1106.8 | Graph proposal on every question |
| RandomGate | 61.35 | 42.57 | 752.9 | Rate-matched random routing |
| ConfidenceGate | 61.14 | 42.57 | 748.6 | Rate-matched confidence routing |
| EdgeGate-Self | 59.14 | 42.57 | 704.0 | Same call opportunity without links |
| EdgeGate | 63.43 | 42.57 | 748.0 | Structural routing with graph proposals |

### Key Findings

- In the mechanism bank, EdgeGate beats matched-call no-link self-refinement by 4.29 percentage points (95% CI [2.00, 6.86]). It uses 32.4% fewer mean tokens than AlwaysGraph, but its page completeness point estimate is also lower. The intervals for its advantages over random and confidence routing both cross 0.
- Validity-only acceptance adopts 149 proposals; adding the edge-gain constraint reduces that to 71. Page completeness is 63.71% versus 63.43%, with Span and Human unchanged. The main text supports treating edge gain as a structural safeguard, not the main source of accuracy gains.
- The pooled Graph-minus-Self gain is 3.05 percentage points across three frozen candidate orders and 6.04 points across expansions from 20 to 200 pages, although Graph completeness itself falls from 59.17% to 49.17%. On HotpotQA, Page Complete@2 rises from 78.33% to 83.33%; with DeepSeek-V4-Pro on MuSiQue, Page Complete@5 rises from 53.71% to 58.00%.

## Highlights & Insights

- Separating when to call, what the call sees, and how its result is accepted prevents a better proposal from being mistaken for a better router. The most informative comparison holds the call opportunity fixed and changes whether links are visible, rather than simply comparing against a weaker retriever.
- Constraint-checked graph refinement makes the guarantees auditable: the controller can verify valid cardinality and internal edge growth for each question, while evidence completeness requires independent labels. This separation also applies to cross-referenced public technical manuals.

## Limitations & Future Work

- Organizing source material by question narrows the candidate pool in advance. Even when the compiler does not see the question, this setup does not exercise indexing and retrieval from a shared corpus. Expansion to 200 pages likewise does not establish web-scale performance.
- The evaluation uses read budgets of 2 and 5, and the mechanism bank observes just one API realization per action. The 240-question comparison with new questions and a different compiler has an interval that crosses 0. Gains for a fixed downstream reader remain unresolved; the local cache does not include supplementary material, so the detailed human audit and reader results were not verified for this note.
- A follow-up could measure candidate recall, conditional gains from graph proposals, and reader answer quality separately on a shared public corpus, using repeated calls to distinguish order sensitivity from model sampling variation.

## Related Work & Insights

- **vs SetR / OptiSet**: WikiSetRisk also selects evidence combinations, but it neither reads passage content first nor trains a specialized set selector. Its decision is which candidates to commit to before reading.
- **vs GraphRAG / A2RAG**: GraphRAG focuses on structured retrieval, while A2RAG explores iterative evidence acquisition. Restricting graph interaction to one proposal helps isolate the value of links from that of another call, but precludes repeated attempts to find missing evidence.

## Rating

- Novelty: 4/5. It frames graph retrieval as a bounded pre-read action and tests routing and proposal value separately.
- Experimental Thoroughness: 4/5. Matched-call controls and cross-model checks are useful, but shared-corpus performance and answer gains remain unverified.
- Writing Quality: 4/5. The main endpoint is separated from mechanism and sensitivity analyses, with detailed adjudication relegated to supplementary material.
- Value: 4/5. It offers an auditable quality–cost trade-off for retrieving public knowledge under a fixed page budget.
