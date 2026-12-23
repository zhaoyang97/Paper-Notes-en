---
title: >-
  [Paper Note] Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction
description: >-
  [AAAI 2027][Multimodal VLM][Visual Document Retrieval] ReLI retrieves pages through a sparse index and reconstructs only shortlisted page tokens for dense reranking.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Visual Document Retrieval
  - Late Interaction
  - Sparse Autoencoder
content_hash: f633f0d32c239636
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/information_retrieval/efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/information_retrieval/efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi/) for clean math rendering, diagrams, and cross-venue search.

# Efficient yet Effective: Visual Document Retrieval via Plug-and-Play Reconstructive Late Interaction

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.10866](https://arxiv.org/abs/2612.10866)  
**Code**: [https://github.com/FFFFFFUN/ReLI](https://github.com/FFFFFFUN/ReLI)  
**Area**: Information Retrieval & RAG  
**Keywords**: visual document retrieval, late interaction, sparse autoencoder, reranking  
**Web**: [https://en.papernotes.org/AAAI2027/information_retrieval/efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi/](https://en.papernotes.org/AAAI2027/information_retrieval/efficient_yet_effective_visual_document_retrieval_via_plug-and-play_reconstructi/)  

## TL;DR

ReLI retrieves document pages through a sparse index and reconstructs token vectors only for reranking shortlisted pages, staying within 1.24 nDCG@5 points of the uncompressed baseline across eight backbone–suite pairs on ViDoRe.

## Background & Motivation

Visual document retrieval treats pages as images, preserving charts, layout, and spatial relationships between text elements that text extraction can discard. ColPali-style multi-vector retrieval keeps a set of local token vectors per page, so different query tokens can match different regions rather than relying on one global vector to retain every detail. The cost is that vector storage grows with page count, token count, and embedding dimension, and exhaustive MaxSim has to read and compare page tokens across the corpus for each query.

Methods such as SSR compress each token with a sparse autoencoder (SAE) and perform final matching directly in the sparse space. This reduces the cost per comparison but still requires corpus-wide token-level scoring. Coordinates that activate together in a compressed representation also need not capture the original vector similarities. In the paper's fixed-code control, changing only whether the codes are decoded before scoring improves ranking. Sparse similarity can therefore be useful without serving as the final relevance score.

**Core idea: use sparse codes to find potentially relevant pages, then use reconstructed dense vectors to distinguish candidates rather than asking one representation to serve both stages.**

## Method

### Overall Architecture

ReLI takes page and query token vectors produced by a frozen retrieval backbone and outputs pages ranked by relevance. Offline, dual-budget encoding builds a page-level sparse index and a token-level recovery store. Online, sparse candidate retrieval returns the top $M$ page IDs for candidate reconstruction and reranking. The original dense query vectors are retained for the final scoring step. Recovery-oriented training learns the SAE offline, with no relevance judgments needed online.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    T["Recovery-oriented<br/>training"] -.->|Learn SAE| A["Dual-budget encoding"]
    P["Offline: page tokens"] --> A
    A --> I["Sparse page index"]
    A --> S["Token recovery store"]
    Q["Online: query tokens"] --> B["Sparse candidate retrieval"]
    I --> B
    B -->|Candidate IDs| C["Candidate reconstruction<br/>and reranking"]
    S -->|Shortlisted codes only| C
    Q -->|Original dense vectors| C
    C --> O["Ranked pages"]
```

### Key Designs

**1. Recovery-oriented training: preserve matching evidence at deployment budgets**

Uniform reconstruction at a single sparsity budget minimizes average error, but MaxSim may depend on only a few page tokens, and the same SAE may be deployed at different recovery budgets. Boundary-adaptive supervision (BA) linearly lowers the current Top-K budget to a backbone-specific endpoint and holds it there. It also computes reconstruction losses at a larger companion budget, only when strictly larger than the current budget, and at selected fixed budgets. The companion term trains the dictionary to reconstruct with more coordinates retained; the fixed budgets directly cover deployment settings. The target is always the original page vector, not a teacher score for the smaller budget to imitate.

Evidence-Guided Reconstruction (EGR) draws on positive query–page pairs from the training set. Winner evidence identifies page tokens selected as the strongest positive match for a query token. Response evidence weights a wider set of high-response page tokens by similarity. An elementwise maximum combines the two signals; the result is normalized within each pair, aggregated by page, and scaled by training shard. For evidence score $e_{p,j}$, $w_{p,j}=\min\{w_{\max},1+\beta e_{p,j}\}$ weights the squared reconstruction error, which is normalized by the sum of weights in the batch. Low-evidence tokens still contribute. Training also oversamples evidence-bearing tokens where they are scarce, so EGR in the main ablation changes both sampling and weighting.

**2. Dual-budget encoding: separate index sparsity from vector fidelity**

Each frozen backbone gets one Top-K SAE. A single set of ranked latent activations per page token yields at most $K_a$ and $K_r$ positive activations for the two budgets. Access codes at $K_a$ are pooled into the sparse page index; recovery codes at $K_r$ retain active coordinates and values per token, stored as 16-bit integers and FP16, respectively. The former finds pages cheaply, while the latter preserves token-level detail. Increasing $K_r$ grows the recovery store and decoding work without enlarging the page index. The method compresses each vector without merging or dropping page tokens.

**3. Sparse candidate retrieval: replace corpus-wide token scoring with page-level inverted search**

Query tokens pass through the same SAE and are truncated at $K_a$. For each latent feature, the page and query representations separately sum $\log(1+z)$ across tokens, where $z$ is the feature's truncated activation for that token. Repeated evidence accumulates, but a single large activation is dampened. The implementation retains up to 1,500 page features by weight and 70 query features by weight times inverse document frequency (IDF), then uses weighted BM25 over the sparse inverted index to select the top $M$ pages. The index matches dictionary coordinates, which need not correspond to natural-language terms. Reranking cannot recover pages missed at this stage.

**4. Candidate reconstruction and reranking: recover token matches, not the entire corpus**

ReLI selects candidates using the sparse index, decodes only their token recovery codes, and reranks them with MaxSim against the original dense query tokens. Let $q_i$ be an original query token vector and $\tilde{x}_{p,j}$ a page token vector decoded by the SAE and L2-normalized. Each candidate is scored as follows:

$$
s(Q,p)=\sum_{i=1}^{m}\max_{1\le j\le n_p} q_i^\top \tilde{x}_{p,j}.
$$

Each query token contributes only its strongest match on the page, and those scores are summed. The decoder dictionary atoms are not orthogonal, so matching sparse codes directly ignores similarities between different atoms. Scoring in the backbone's dense space can account for those relationships without approximating the query vectors. The budget $M$ caps the number of pages visited during reranking; actual work also depends on how many tokens those pages contain.

### A Worked Example

Consider searching for a report page containing a particular financial metric. The page index first matches pooled query and page features. If the page makes the default 100-page shortlist, the reranker can use token-level information to match different query tokens to the metric's name and the table region. A page outside the top 100 cannot be recovered by raising the recovery budget. If it makes the shortlist but falls in the final ranking, reconstruction and MaxSim are better places to look than the candidate budget. This is an illustration, not a query measured in the paper.

### Loss & Training

Training freezes the backbone and updates only the SAE. The objective uses ordinary squared reconstruction terms at the current, companion, and fixed budgets. It adds EGR at the current and fixed budgets and an auxiliary loss for inactive latents. Each SAE has a 16,384-feature dictionary and is trained on approximately 49,000 pages. The fixed budgets are $\{8,16,32\}$; the defaults are $K_a=8$ and $M=100$, with $K_r=16$ for ColQwen2.5 and $K_r=32$ for the other backbones. BA requires no relevance judgments, and EGR uses neither evaluation queries nor evaluation relevance judgments.

## Key Experimental Results

### Main Results

ViDoRe V1 and V2 contain 3,871 and 1,152 queries, respectively. Scores are averaged across queries within each dataset, then across datasets with equal weight. The selected configurations below are from Table 1. Cells give nDCG@5 (0–100) / storage compression ratio / latency (ms/query). Compression divides dense baseline storage by method storage. Latency is per-query warm-serving latency from precomputed query vectors to host-side top-five results, excluding backbone encoding, index construction, and initial loading.

| Suite / backbone | Original dense | PLAID (1 bit) | ReLI |
|---|---:|---:|---:|
| V2 / ColQwen2.5 | 60.81 / 1.00 / 79.81 | 61.32 / 8.30 / 14.60 | 59.69 / 3.35 / 10.17 |
| V2 / Argus-9B | 69.15 / 1.00 / 337.39 | 67.55 / 12.82 / 129.64 | 67.91 / 13.43 / 12.84 |
| V2 / Nemotron-4B | 64.46 / 1.00 / 516.77 | 64.09 / 12.70 / 227.77 | 65.10 / 25.03 / 15.75 |
| V1 / Nemotron-8B | 92.71 / 1.00 / 461.58 | 92.16 / 12.87 / 192.15 | 92.17 / 38.87 / 20.23 |

On the full 42,971-page English subset of MIRACL-VISION, ReLI with Nemotron-4B and 1,500 candidates reaches 66.68 nDCG@5, uses 4.78 GB, and takes 243.71 ms/query. Table 2 gives 66.05, 11.69 GB, and 308.88 ms/query for 1-bit PLAID. The uncompressed baseline reaches 66.92, but its 175.57 GB index exceeds the 120 GB host memory, so the latency gap is not a direct measure of algorithmic speedup. ReLI leads PLAID by +0.63 points in Table 2; the separate paired run in Appendix B.3 reports +0.60, with a 95% confidence interval of [0.32, 0.89].

### Ablation Study

Two backbones from Table 3 are shown below; all cells are nDCG@5. The matched uniform control adds the extra reconstruction terms at the same budgets but retains uniform weighting and sampling.

| SAE training configuration | Nemotron-4B V1 | Nemotron-4B V2 | Nemotron-8B V1 | Nemotron-8B V2 |
|---|---:|---:|---:|---:|
| Standard fixed budget | 89.88 | 63.70 | 90.05 | 60.96 |
| BA | 90.31 | 64.18 | 90.80 | 62.35 |
| BA + uniform control | 90.37 | 64.13 | 90.91 | 62.28 |
| BA + EGR | 91.01 | 65.10 | 92.17 | 65.58 |

### Key Findings

- Appendix Table S8 compares direct matching and decoding both sides using the same sparse codes. The equal-backbone mean gains are 1.18 points on V1 and 6.06 on V2. The control scores the full corpus, so it does not conflate decoding with ReLI's candidate filtering.
- At fixed budgets, Stored-Dense reranks the sparse candidates with original page vectors and differs from exhaustive search by at most 0.35 points on ViDoRe. On the full English MIRACL-VISION corpus at $M=100$, Appendix B.3 attributes 3.89 points of the total 4.47-point gap to candidate retrieval. A candidate budget that works on a small corpus need not transfer to a larger one.
- Nemotron-8B rises from 60.96 with standard training to 65.58 with BA + EGR on V2; adding only the uniform terms does not yield a similar gain. Appendix B.4 holds sampling uniform on Nemotron-4B and finds that evidence weighting alone adds 0.38/0.74 points on V1/V2, so the improvements are not solely due to sampling changes.

## Highlights & Insights

- Two useful controls compare scoring rules with the same codes and page representations with the same candidates. The former tests the effect of representation space; the latter isolates differences due to reconstruction more directly than aggregate system scores do.
- The system has two tuning levers: recovery fidelity is set when the store is built, while the online candidate count changes coverage and latency without rebuilding it. Other multi-vector search systems could measure where candidate coverage saturates before allocating more storage to fine matching.

## Limitations & Future Work

- Large-corpus evaluation covers one backbone and the English subset only. The lower-dimensional ColQwen2.5 also trails PLAID on the V2 quality–storage trade-off. Latency should be remeasured on different hardware and storage tiers rather than extrapolated from the reported ratios.
- Appendix A.1 reports 75 exact page duplicates between ViDoRe V1 and training. The sensitivity check excluding affected queries covers only three backbones, and EGR has not been evaluated on domains held out from training.
- Larger shortlists increase decoding cost. One next step is to choose $M$ from the candidate score distribution or query length and test it against a uniform budget under both fixed-latency and fixed-quality constraints.

## Related Work & Insights

- **vs SSR-Tok**: SSR-Tok performs corpus-wide MaxSim in sparse token space. ReLI uses sparse matching only to retrieve candidate pages, then pays for candidate decoding to recover dense matching. This is not simply a larger sparse-code budget.
- **vs PLAID / SPLATE**: PLAID compresses and filters using centroids; SPLATE pairs a sparse first stage with a separate compressed dense index. ReLI uses one dictionary for page access and token recovery without a separate compressed dense index.

## Rating

- Novelty: 4/5. Distinguishes the roles of access and recovery codes within one dictionary.
- Experimental Thoroughness: 4/5. Multiple backbones and matching controls, but limited large-corpus coverage.
- Writing Quality: 4/5. Clear method boundaries and controls, though storage comparisons require attention to accounting scope.
- Value: 4/5. Offers a way to compress high-dimensional multi-vector retrieval without modifying the frozen backbone.
