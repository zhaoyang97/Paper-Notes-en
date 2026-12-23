---
title: >-
  [Paper Note] QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval
description: >-
  [AAAI 2027][Information Retrieval & RAG][Tool Retrieval] QS-Graph enriches an offline tool index with query examples and graph relationships, improving retrieval on ToolBench and ToolRex without fine-tuning the embedding model.
tags:
  - AAAI 2027
  - Information Retrieval & RAG
  - Tool Retrieval
  - Intent Prototypes
  - Residual Graph Propagation
content_hash: 9b5e1d1e4e5ee703
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t/) for clean math rendering, diagrams, and cross-venue search.

# QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.04768](https://arxiv.org/abs/2612.04768)  
**Area**: Information Retrieval & RAG  
**Keywords**: tool retrieval, query-shots, intent prototypes, residual graph propagation  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t/](https://en.papernotes.org/AAAI2027/information_retrieval/qs-graph_query-shot_augmentation_and_graph_hyperlink_expansion_for_large-scale_t/)  

## TL;DR

QS-Graph puts query-shots and tool relationships into an offline index, surpassing a supervised ToolBench baseline at small candidate budgets without fine-tuning the embedding model and improving retrieval in all three ToolRex domains with synthetic shots.

## Background & Motivation

In a large tool catalog, users describe what they want to accomplish, while catalog documents are organized around names, capabilities, and parameters. Even when both refer to the same capability, the two expressions need not be neighbors in embedding space. Figure 1 reports that direct document matching with BGE-base-en-v1.5 on ToolBench G1 ranks the hardest negative above the relevant tool in 62.4% of relevant query–tool pairs. Re-Invoke narrows this gap by enriching documentation with example requests, but pooling different uses into one vector may obscure the use that matters most for a given request.

Another problem is that users do not necessarily name every relevant tool. A request for historical weather at a particular location may directly match a weather service, while the tool that resolves the location ranks much lower because its documentation does not discuss weather. Independent matching cannot see their relationship, but simply mixing in neighboring vectors can dilute semantics that already align with the query. When the candidate budget is small, ranking one obvious tool highly is not enough to recover the whole required set.

**Core idea: preserve multiple document-anchored request intents for a tool, then add only the information introduced by graph propagation to each intent rather than replacing the prototypes with a graph-level tool average.**

## Method

### Overall Architecture

Given a natural-language request and a catalog of candidate tools, the system returns the top $K$ tools by relevance, not a tool invocation plan. Offline, Query-Shot Augmentation builds document-anchored intent prototypes and Graph Hyperlink Expansion writes relational signals into them. Online, Support-Aware Scoring encodes the request once with the same encoder, searches the vectors, and aggregates prototype scores per tool.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Tool catalog and shot sources"] --> B["Query-Shot Augmentation"]
    B --> C["Graph Hyperlink Expansion"]
    C --> D["Offline prototype index"]
    D --> E["Support-Aware Scoring"]
    Q["Online request: encode once"] --> E
    E --> F["Top K tools"]
```

### Key Designs

**1. Query-Shot Augmentation: one tool can be requested in more than one way**

At cold start, the system synthesizes query-shots from tool documentation. If historical data are available, it associates each training request with every tool labeled relevant and collects the requests per tool; it does not sample from the test split. Both kinds of evidence are prepared at index time, and the same frozen encoder embeds documents and shots separately. Rather than concatenating those texts into one long document, the method uses spherical $K$-means to cluster each tool's shots by vector direction. The normalized sum of vectors in a cluster is its candidate intent prototype.

For each candidate cluster count, the coverage score is the average, over a tool's shots, of each shot's cosine similarity to its closest prototype. The method selects the first count that reaches $\gamma$, or uses the largest admissible count if none does; the search is capped by the number of shots and $K_{\max}$. It mixes the unit document vector $d_i$ and each prototype $e_{ik}$ with weights $\alpha$ and $1-\alpha$, then normalizes to obtain $d^*_{ik}$. Similar phrasings can thus share a prototype without averaging distinct uses together, while the document anchor keeps example wording from defining the tool on its own. Appendix C specifies a fallback to one document vector with unit support if there are no valid shot vectors.

**2. Graph Hyperlink Expansion: write only the propagation increment back to each intent**

The graph has domain, category, and tool nodes linked by membership edges. Collaboration edges are assessed offline only for tool pairs in the same category, avoiding a catalog-wide all-pairs comparison. A tool node aggregates its document-anchored prototypes in proportion to cluster support. Domain and category nodes combine their own text vectors with the mean of their descendant tool vectors and normalize. Collaboration edges have unit weight; hierarchy edges use the larger of zero and the cosine similarity of the initial endpoint vectors. Symmetric degree normalization is then applied to the adjacency matrix, so more semantically aligned membership edges can carry more signal than weak ones.

At each layer, a node keeps its current vector and adds a neighborhood aggregate scaled by $\lambda$. This avoids adding a self-loop whose effective self-weight would vary with node degree. Let $H^{(0)}_{t_i}$ and $H^{(L)}_{t_i}$ denote the tool node before propagation and after $L$ layers, respectively. The update to a prototype is:

$$
h^*_{ik}=\operatorname{norm}\!\left(d^*_{ik}+\beta\left(H^{(L)}_{t_i}-H^{(0)}_{t_i}\right)\right).
$$

Here $\operatorname{norm}$ denotes $L_2$ normalization. The final injection weight $\beta$ is distinct from $\lambda$, which controls each propagation layer. All intents for a tool share the difference between the propagated and initial vectors, but each retains its own document-anchored prototype. Adding the entire propagated vector would inject the original tool-level semantics a second time. Domain and category nodes are not indexed for online retrieval.

**3. Support-Aware Scoring: let the closest intent lead without treating rare phrasings as equally reliable**

The online query is encoded once and compared with indexed tool prototypes. Let $z_{ik}=q^\top h^*_{ik}$ be the cosine similarity between normalized vectors and $p_{ik}$ be the fraction of valid shots assigned to intent cluster $k$ for tool $i$. The within-tool aggregation is:

$$
s(q,t_i)=\sum_k \operatorname{softmax}_k\!\left(z_{ik}/\tau+\log p_{ik}\right)z_{ik}.
$$

A lower temperature $\tau$ favors the closest prototypes more strongly; when similarities are comparable, the prototype with higher support receives more weight. With one prototype, the score is just its cosine similarity. The output ranks tools rather than prototypes. The experimental implementation in Appendices A and C.3 scores all valid prototypes in batches; it does not establish a latency benefit for approximate vector search at matched retrieval quality.

### A Worked Example

The baseline query in Figure 1 requires resolving a place and fetching its historical weather. Direct retrieval puts `historical_weather` at rank 2 (cosine 0.706) but `find_places` at rank 105 (0.601).

The example illustrates how the index could help: Query-Shot Augmentation lets the catalog match weather intent in the user's own terms; if the relationship graph connects the two tools, Graph Hyperlink Expansion can give the place tool's prototype some of that context in advance. Support-Aware Scoring then aggregates each tool's own matches. The online retriever need not find the weather tool and then visit its neighbors. The two ranks in Figure 1 are a baseline diagnosis, not a reranking result for QS-Graph.

### Loss & Training

The method does not optimize a retrieval loss and keeps encoder weights fixed. Synthetic shots and collaboration judgments still require offline model computation, while the sampled variant uses training query–tool labels. In Appendix Table 9, the ToolBench synthetic setting uses 3 shots per tool and $K_{\max}=1$, whereas the sampled setting uses all available shots and $K_{\max}=8$. The headline synthetic results are therefore not direct evidence that multiple prototypes outperform a single prototype.

## Key Experimental Results

### Main Results

ToolBench G1 searches the entire catalog of 10,439 APIs; 94.4% of its 797 test queries require multiple labeled APIs. ToolRex has 5,230 Web, 1,749 Code, and 982 Customized test queries sharing one pool of 44,453 candidate tool documents. The ToolRex comparisons below use 4B encoders.

Recall measures the fraction of labeled tools retrieved, Precision measures the fraction of returned tools that are relevant, and NDCG gives higher weight to relevant items earlier in the ranking. Completeness@K is the fraction of queries whose top $K$ includes every labeled tool. All four metrics are computed per query and then averaged.

| Dataset | Metric | QS-Graph (%) | Baseline (%) | Difference (pp) |
|---|---|---:|---:|---:|
| ToolBench G1 | Completeness@5, sampled | 82.43 | 73.90 (ToolLLM Retriever) | +8.53 |
| ToolBench G1 | Completeness@10, sampled | 91.47 | 87.95 (ToolLLM Retriever) | +3.52 |
| ToolBench G1 | Completeness@20, sampled | 94.35 | 94.60 (ToolLLM Retriever) | -0.25 |
| ToolRex Web | Recall@10, synthetic | 66.21 | 62.65 (Tool-Embed-4B) | +3.56 |
| ToolRex Code | Recall@10, synthetic | 65.57 | 46.18 (Tool-Embed-4B) | +19.39 |
| ToolRex Customized | Recall@10, synthetic | 45.49 | 41.03 (Tool-Embed-4B) | +4.46 |

Numbers are from Tables 1–2. In ToolBench Table 1, the sampled variant beats ToolLLM Retriever on all four metrics at $K=5$ and $K=10$. The text says all four metrics rank second at $K=20$, but that conflicts with the NDCG@20 entries of 86.48 versus 84.07; this note follows the reported numbers.

### Ablation Study

These results use $K=10$ on ToolBench G1, from Table 3. Graph expansion alone starts from document representations; shot augmentation alone does not propagate graph relationships.

| Config | Recall@10 (%) | Precision@10 (%) | NDCG@10 (%) | Completeness@10 (%) |
|---|---:|---:|---:|---:|
| Dense baseline | 72.44 | 15.90 | 61.23 | 59.85 |
| Graph expansion only | 76.23 | 16.85 | 64.49 | 70.51 |
| Shot augmentation only (synthetic) | 77.61 | 17.03 | 66.79 | 65.12 |
| Shot augmentation only (sampled) | 91.30 | 20.55 | 83.65 | 88.46 |
| Full model (synthetic) | 83.42 | 18.63 | 72.76 | 77.54 |
| Full model (sampled) | 92.52 | 20.90 | 85.63 | 91.47 |

### Key Findings

- On ToolBench G1, enabling graph expansion raises Completeness@10 by 12.42 percentage points for synthetic shots and 3.01 points for sampled shots. The extra graph signal contributes less when historical queries are already strong, but the settings also differ in configuration, so the gap cannot be attributed solely to shot source.
- With graph expansion disabled and the shots and encoder held fixed, sampled Intent Fusion reaches 88.46% Completeness@10 in Table 4, versus 80.18% for text concatenation. This supports the combined fusion design, but does not isolate the contributions of clustering and document anchoring.
- In ToolRex Table 2, the 4B synthetic model improves Recall@10 and NDCG@10 over the 0.6B synthetic model in all three domains, but Customized Completeness@10 falls from 26.48% to 26.37%. Better average tool rankings need not mean more queries retrieve their complete tool set.

## Highlights & Insights

- A tool can have one node in the graph and several prototypes in the index. The former avoids building a separate graph representation for each phrasing; the latter preserves differences in intent during retrieval.
- Completeness reflects the purpose of multi-tool candidate lists more directly than Recall alone. It only measures set coverage, however, not whether the tools compose successfully or are invoked in the right order.
- An internal document catalog with categories and co-usage records could likewise index example questions alongside resource relationships. Evaluation should examine rare intents separately to check whether cluster support suppresses legitimate long-tail requests.

## Limitations & Future Work

- Restricting pair judgments to a category keeps offline work manageable but cannot add direct collaboration edges for cross-category pairs. Misclassification or incorrect relation judgments may also push irrelevant context into prototypes.
- Avoiding online large language model calls does not make index construction cheap: generating shots, judging tool relationships, and storing multiple prototypes all have costs. The authors leave efficient indexing for dynamic catalogs to future work; incremental update cost and retrieval quality after tool additions or removals are worth measuring.
- The sampled ToolBench variant uses labeled training queries and does not represent cold-start performance. The retrieval results also do not show that better candidates improve tool execution success.

## Related Work & Insights

- **vs Re-Invoke**: Both add user phrasing on the document side. Re-Invoke concatenates and pools embeddings into a single vector, whereas QS-Graph embeds shots separately, retains document-anchored intents, and scores at the tool level.
- **vs Tool Graph Retriever (TGR)**: TGR uses parameter-free graph convolution with self-loops. QS-Graph preserves the initial representation through an explicit residual path and writes only the added component into indexed prototypes.
- **vs GRAFT**: GRAFT exposes tool dependencies to a downstream planner, while QS-Graph determines which tools enter the candidate list before planning.

## Rating

- Novelty: 4/5 — Prototypes and graph propagation are established ideas, but the design clearly specifies how to inject only the residual shared by a tool's intents.
- Experimental Thoroughness: 4/5 — Two benchmarks and component ablations are provided; approximate online retrieval and index update costs remain unquantified.
- Writing Quality: 4/5 — The method and appendix complement each other, but a written ranking claim differs from the corresponding table.
- Value: 4/5 — Useful for catalog retrieval where candidate budgets are tight and multiple tools must be recovered together.
