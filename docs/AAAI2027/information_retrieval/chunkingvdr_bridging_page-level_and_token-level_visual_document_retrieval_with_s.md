---
title: >-
  [Paper Note] ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks
description: >-
  [AAAI 2027][Multimodal VLM][Visual document retrieval] ChunkingVDR indexes each page and its axial crops separately, raising average NDCG@10 from 58.99 to 61.09 on ViDoRe v3 for the 8B backbone.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Visual document retrieval
  - Axial chunking
  - Residual alignment
content_hash: 99caefbefee7fedc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s/) for clean math rendering, diagrams, and cross-venue search.

# ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.07150](https://arxiv.org/abs/2612.07150)  
**Code**: [https://github.com/zellee1998/ChunkingVDR.git](https://github.com/zellee1998/ChunkingVDR.git)  
**Area**: Information Retrieval & RAG  
**Keywords**: visual document retrieval, axial chunking, residual alignment, two-route scoring  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s/](https://en.papernotes.org/AAAI2027/information_retrieval/chunkingvdr_bridging_page-level_and_token-level_visual_document_retrieval_with_s/)  

## TL;DR

ChunkingVDR represents each page with its full image and 14 structured crops, raising the 8B page-level baseline's average NDCG@10 from 58.99 to 61.09 on ViDoRe v3 while using 1.99% of the strongest token-level competitor's embedding storage.

## Background & Motivation

Visual document retrieval (VDR) aims to find pages containing relevant evidence, not to generate answers. A vision-language model (VLM) can encode page screenshots directly, retaining text alongside its tables, figures, and layout. But when Qwen3-VL-Embedding returns only one vector per page, the page's overall topic can dominate the ranking even when relevance hinges on a single table row or a short passage.

Token-level methods such as ColPali tackle the problem from the opposite direction: each query token looks for matches among visual patches, and late interaction aggregates those matches. This relieves a single page vector of having to represent every detail, but requires storing many patch vectors per page and comparing more vectors per query. A retrieval unit between these extremes cannot simply be a smaller crop: a grid may put parts of the same table row or legend in neighboring cells, leaving neither crop intelligible on its own.

The paper therefore changes how evidence is organized in the index rather than retraining a document backbone. **Core idea**: encode a small set of multiscale horizontal bands and vertical columns as individual vectors, use page-level labels to align local embeddings, and select evidence by axis and scale for ranking.

## Method

### Overall Architecture

The system takes a text query and a collection of page images and returns pages ranked by relevance. Offline, the axial chunking pyramid produces page views, which pass through a frozen encoder and the residual alignment adapter before indexing. Online, the same adapter transforms the encoded query, and two-route multi-scale retrieval scores each page. The adapter is trained on page-level supervision before indexing; serving neither evaluates the training loss nor recrops pages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    D["Page images"] --> ACP["Axial chunking pyramid"]
    ACP -->|Frozen image encoder| A["Residual alignment adapter"]
    Q["Text query"] -->|Frozen text encoder| A
    L["Training: page relevance labels"] -.->|Multi-node contrastive learning| A
    A -->|Offline: store page views| I["Page-view index"]
    A -->|Online: query vector| T["Two-route multi-scale retrieval"]
    I --> T
    T --> O["Ranked pages"]
```

### Key Designs

**1. Axial chunking pyramid: preserve complete lines or columns within a crop**

For each page, the system retains the full image and independently partitions it into equal horizontal bands and vertical columns. A horizontal-band crop spans the full width; a vertical-column crop spans the full height. The scale is the number of divisions along the corresponding axis. Splits into 2, 3, and 4 bands yield 9 crops, while splits into 2 and 3 columns yield 5. Each crop and the full page pass independently through the same single-vector image encoder, rather than pooling patch representations from an already encoded full page. The index records page ID, axis, and scale for grouped scoring online.

Horizontal bands avoid severing horizontal text lines and can keep adjacent text and table columns in view. Vertical columns may isolate one column's contents from the neighboring column. Both sets are different views of the original page: the system neither cuts bands into columns nor relies on a layout detector to find semantic blocks. Coarser views retain context and finer ones emphasize local detail, but neither guarantees continuity when a cut bisects a figure or a merged cell.

**2. Residual alignment adapter: calibrate similarity between the query and page views**

The same frozen encoder processes full pages and crops, but their embeddings need not be equally suited to matching a text question. The adapter adds a learnably scaled residual to each normalized base embedding and normalizes again. It shares parameters across queries, full pages, and crops. Its residual branch uses LayerNorm, a linear layer, GELU, dropout, and another linear layer. The last layer starts at zero, making the initial transformation an identity on normalized embeddings. The 8B configuration uses 4096 → 2048 → 4096; both linear maps in the 2B configuration use 2048 → 2048.

Page relevance labels do not identify which crop contains evidence, so treating all crops from a positive page as positive instances would be misleading. Multi-node InfoNCE (MN-InfoNCE) excludes the full page, keeps only the highest $K$ local similarities per page, and aggregates them smoothly with a temperature. The loss sees a page-level score, but gradients concentrate on the local views most likely to be relevant. This is more targeted than averaging all crops and does not require labeling any single crop as the evidence region.

**3. Two-route multi-scale retrieval: give each scale one selected view**

Online scoring first computes cosine similarity between the query and each view. Two-route multi-scale retrieval independently selects the top-scoring view at every scale for horizontal bands and vertical columns, and inserts the full page into both evidence routes. Winners from adjacent scales need not overlap or have a parent–child relationship; a poor coarse match therefore does not remove any fine-scale candidates. Each route combines its maximum and average view similarities with a separate full-page term:

$$
\operatorname{RouteScore}(P)=\max_{t\in P}s_t+\frac{1}{|P|}\sum_{t\in P}s_t+s_{\mathrm{full}}.
$$

Here $P$ already includes the full page, so the full page contributes to the mean and can also supply the maximum if it scores highest. The separate term further emphasizes global relevance. The final score is the higher of the horizontal and vertical route scores, not their sum. Unlike averaging over all crops, this rule does not let a finer scale dominate merely because it has more views. It is still a page-ranking heuristic, not a guarantee that selected views jointly contain complete evidence.

### A Worked Example

Consider a query asking why a particular expense changed in an annual report (illustrative, not measured). On a two-column report page, a horizontal band might preserve a heading spanning both columns, whereas a vertical crop might isolate the right-hand column that explains the change. Both kinds of crop and the full page already have their own vectors. Instead of producing candidates by full-page ranking and then reranking, the reported protocol scores all 15 indexed views per page in the corresponding subset.

The horizontal route keeps a winner at each of its 3 scales and adds the full page, for 4 nodes; the vertical route retains winners from its 2 scales and the full page, for 3 nodes. If the vertical route scores higher, its aggregate determines that page's rank. The reader receives a report page, not a generated explanation of the expense change.

### Loss & Training

Training samples 50,000 ColPali page–query pairs, giving each query one relevant page and two hard negatives. The appendix retrieves pages from the same data source by similarity to the query and by similarity to the positive page: it uses the intersection if it contains at least two pages and the union otherwise. Qwen3-VL-32B-Instruct then scores whether candidates look plausible but lack the necessary evidence, and the two highest-scoring pages are retained. This mining step is used only for training, not online retrieval.

Let $D$ be the local views of a candidate page and $T_K(q,D)$ its highest $K$ query–view similarities. Equation (2) defines the training score as:

$$
S(q,D)=\tau_s\log\left(\frac{1}{K}\sum_{a\in T_K(q,D)}\exp(a/\tau_s)\right).
$$

Lower temperatures bring the score closer to the maximum; higher temperatures give greater weight to the other selected views. A softmax over the positive and two negative scores, scaled by the contrastive temperature, yields a negative log-probability loss for the positive page. Defaults are $K=2$, both temperatures at 0.1, an initial residual weight of 0.1, dropout of 0.5, 2 training epochs, a batch size of 32, and a learning rate of $10^{-4}$. Inference uses the final checkpoint. The training score deliberately does not reuse the full-page and route terms: training targets local matching, while serving ranks whole pages in the collection.

## Key Experimental Results

### Main Results

ViDoRe v3 has 8 English and French subsets, 14,514 queries, and 19,252 pages. The paper macro-averages NDCG@10 across subsets: after normalization against an ideal ranking, a relevant page contributes more when placed higher. The appendix uses average NDCG@5 over 4 subsets for ViDoRe v2, so the absolute scores are not comparable across benchmarks. The table selects matched-backbone comparisons from Table 1 and Appendix Table 8; gains are in points.

| Dataset | Metric | Ours | Matched page-level baseline | Gain |
|---|---|---|---|---:|
| ViDoRe v3 | Average NDCG@10 | ChunkingVDR-8B: 61.09 | Qwen3-VL-Embed-8B: 58.99 | +2.10 |
| ViDoRe v3 | Average NDCG@10 | ChunkingVDR-7B: 51.53 | Ops-MM-Embed-v1-7B: 47.27 | +4.26 |
| ViDoRe v3 | Average NDCG@10 | ChunkingVDR-2B: 55.89 | Qwen3-VL-Embed-2B: 52.80 | +3.09 |
| ViDoRe v2 | Average NDCG@5 | ChunkingVDR-8B: 70.88 | Qwen3-VL-Embedding-8B: 70.77 | +0.11 |
| ViDoRe v2 | Average NDCG@5 | ChunkingVDR-7B: 61.65 | Ops-MM-Embed-v1-7B: 58.96 | +2.69 |
| ViDoRe v2 | Average NDCG@5 | ChunkingVDR-2B: 66.96 | Qwen3-VL-Embedding-2B: 66.36 | +0.60 |

On ViDoRe v3, ChunkingVDR-8B scores 61.09, retaining 95.90% of Nemotron-ColEmbed-8B's 63.70 while using 1.99% of its embedding storage and 12.05% of its query time. Figure 3 reports absolute costs of 2.22 GB and 13.79 ms versus 111.72 GB and 114.42 ms. ChunkingVDR still costs more than its own page-level baseline, at 0.149 GB and 8.2 ms. The protocol uses precomputed BF16 embeddings for exhaustive matching within each subset on one NVIDIA A800. Timing includes ranking and metric evaluation, but excludes offline encoding; it is not end-to-end production latency.

### Ablation Study

Selected average NDCG@10 scores from Tables 2–4. The table preserves the absolute scores as reported. The paper gives the 8B adapter gain as +0.42 (Table 2 and Appendix Table 10); subtracting the displayed endpoints 60.66 and 61.09 instead gives +0.43. The appendix specifies that the reported gain is calculated before rounding.

| Config | 2B | 8B | Note |
|---|---:|---:|---|
| Page-level baseline | 52.80 | 58.99 | Stores only the full-page vector |
| Grid | 44.64 | 49.41 | Uniform 3 × 3 grid |
| OCR-Region | 43.03 | 46.75 | Layout candidates filtered by area and text length |
| Axial chunking pyramid | 54.76 | 60.38 | Adds axial views |
| Add two-route multi-scale retrieval, no training | 55.56 | 60.66 | Adds aggregation by axis and scale |
| Add adapter with standard InfoNCE | 55.28 | 60.69 | Contrastive learning baseline |
| Full model with MN-InfoNCE | 55.89 | 61.09 | Axial views, two-route scoring, and residual alignment |
| Full model, horizontal route only | 55.20 | 60.70 | Other modules unchanged |
| Full model, vertical route only | 53.36 | 59.13 | Other modules unchanged |
| Ungrouped Max+Mean | 52.72 | 58.41 | Maximum plus mean over all 15 views |
| Two-route scoring without the extra full-page term | 55.82 | 60.89 | Table 4 values; the like-named Figure 4(b) entry reports 55.71 and 60.90 |

### Key Findings

- Adding axial views gives the largest gain; grid and OCR-region alternatives score below full-page retrieval on the same task. Refining the 8B grid from 3 × 3 to 5 × 5 in the appendix reduces the score from 49.41 to 39.24, so finer is not necessarily better.
- The horizontal route alone outperforms the vertical route alone, but using both works better. Ungrouped Max+Mean trails two-route scoring even without the extra full-page term, supporting the role of grouped selection rather than just an added full-page score.
- The adapter brings a small additional gain, not the bulk of the improvement. The paired analysis in Appendix Table 10 gives 95% intervals of [0.1837, 0.4845] for 2B and [0.2904, 0.5533] for 8B. Figure 4(a) shows that the best training $K$ for 2B is 1, so the default of 2 is not optimal for both backbones.

## Highlights & Insights

- Page partitioning and scoring are coupled: the axis and scale determine both which views are stored and which candidates can contribute to each route. This expresses a layout prior that a plain maximum over a bag of crop embeddings would not capture.
- Supervision and serving can use different scores. Removing the full page during training prevents easy matches on global topics from masking local evidence; adding it at serving acknowledges that a high crop score does not necessarily make its page relevant.

## Limitations & Future Work

- Equal divisions do not detect real column boundaries and may cut through tables, angled content, or annotations spanning columns. A follow-up could adjust crop boundaries using layout cues at a fixed view budget and evaluate unusual layouts and evidence split across crops separately.
- The experiments measure retrieval of relevant pages, not answer correctness or region-localization coverage. Figure 5 illustrates local responses in selected cases; index build time and latency with approximate search on larger collections are not reported, limiting deployment-cost comparisons.
- Some ViDoRe v2 gains are small, and the 8B model drops from 72.07 to 68.72 on Bio. When the page-level baseline already captures the evidence, extra views and scoring may not be worth the cost.

## Related Work & Insights

- **vs Qwen3-VL-Embedding**: Both directly encode document images. The baseline uses one global vector per page and ranks by cosine, keeping storage lower. ChunkingVDR retains the backbone and makes crops independently scorable, at the cost of more vectors and online aggregation.
- **vs ColPali / Nemotron-ColEmbed**: Token-level late interaction can use different patches to match individual query tokens. ChunkingVDR scores page views with one query vector, cutting index and matching costs substantially without providing an equivalent fine-grained interaction.

## Rating

- Novelty: 4/5. The main contribution is coupling axial view construction with scale-grouped scoring; the components themselves are simple.
- Experimental Thoroughness: 4/5. Includes two benchmarks, efficiency measurements, ablations, and paired statistics, but lacks deployment and downstream evaluation.
- Writing Quality: 4/5. The equations and appendix pseudocode describe the main steps, although some ablation values are reported inconsistently.
- Value: 4/5. Offers a bounded-cost way to expose local evidence in systems already using page-level embeddings.
