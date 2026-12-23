---
title: >-
  [Paper Note] CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention
description: >-
  [ICLR 2027][LLM Efficiency][Sparse Attention] CISA retrofits pretrained dense-attention LLMs without gradient updates via per-KV-group chunk indexing, QShare prefill reuse, and paged vLLM execution, achieving 2.29x–2.61x end-to-end throughput at 1M context.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Sparse Attention
  - Long-Context Inference
  - KV Cache
date: 2026-12-19
content_hash: 0918b71fc1af90c3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/) for clean math rendering, diagrams, and cross-venue search.

# CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention

**Conference**: ICLR 2027  
**arXiv**: [2611.03200](https://arxiv.org/abs/2611.03200)  
**OpenReview**: [https://openreview.net/forum?id=UpR5uTu7JV](https://openreview.net/forum?id=UpR5uTu7JV)  
**Area**: LLM Efficiency  
**Keywords**: Sparse Attention, Long-Context Inference, Chunk Indexing, Query Sharing, Paged KV Cache  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/](https://en.papernotes.org/ICLR2027/llm_efficiency/cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention/)  

## TL;DR
CISA retrofits pretrained dense-attention LLMs into chunk-indexed sparse attention models without any gradient updates by combining tensor-parallel-local chunk representatives, prefill cross-position query sharing (QShare), and in-place paged execution in vLLM, delivering 2.29×–2.61× end-to-end serving throughput on Nemotron 3 Ultra at 1M context while keeping long-context and reasoning scores within 1.5 percentage points of dense attention.

## Background & Motivation
Long-context LLMs can now ingest entire codebases and million-token documents directly, yet serving them remains costly. While IO-aware kernels such as FlashAttention minimize on-chip data movement for exact attention, they do not eliminate the linear growth of attended history: prefill queries attend to ever-longer prefixes, and autoregressive decoding repeatedly streams the entire accumulated KV cache, making KV-cache memory traffic the primary latency and throughput bottleneck. Sparse attention aims to break this scaling by attending only to a query-dependent subset of history, but token-level sparse methods such as DeepSeek Sparse Attention (DSA) still scan the full history at fine granularity, incur irregular KV reads, and often require an extra gather buffer before attention, causing realized GPU speedups to lag far behind nominal dot-product savings.

A second tension lies in deployment practicality for existing models. Strong sparse architectures like NSA, DSA, and MiniMax Sparse Attention (MSA) rely on native sparse pretraining or substantial continued training, leaving the large installed base of pretrained dense models unaddressed. Moreover, maintaining a separately projected index-key stream shared across KV groups (as in MSA) forces replication or cross-device communication under tensor parallelism (TP). Turning sparsity into genuine serving throughput without retraining therefore requires solving approximation quality and GPU systems topology—paged KV layout, TP sharding, and FlashAttention tile utilization—together.

From this angle, CISA derives its entire indexing mechanism directly from a dense model's existing query heads and main keys, aligns chunk boundaries with physical KV-cache pages, and amortizes selection across adjacent prefill queries. **Core idea: initialize a per-KV-group chunk indexer from pretrained query projections via calibration-set KL matching without gradient updates, summarize each 16-token chunk with its TP-local mean main key, share one chunk plan across adjacent prefill queries via QShare, and feed the selected physical page IDs directly into vLLM's paged attention kernel in place.**

## Method

### Overall Architecture
CISA targets pretrained grouped-query attention (GQA) dense models through an **offline training-free retrofit** and an **online paged sparse execution** path. Offline, a calibration pass selects one index-query projection per KV group in each converted attention layer while leaving all base-model weights untouched. Online, the runtime caches one mean-key representative per 16-token chunk alongside each local KV shard, scores historical representatives to pick a fixed budget of $k_{\mathrm{chunks}}$ remote chunks (shared across $G$ adjacent prefill queries via QShare), and passes the resulting physical page IDs—together with a fixed recent window and current-chunk tail—straight to vLLM's paged attention kernel over the original Q/K/V states.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Dense GQA Model<br/>+ Calibration Activations"] --> B["Calibration-Based Indexer Initialization<br/>KL matching selects per-KV-group projection"]
    C["Input Sequence & KV Cache"] --> D["Per-KV-Group Chunk Representative Cache<br/>Mean of 16-token main keys"]
    B --> E["QShare Cross-Position Query Sharing<br/>Pool G adjacent index queries in prefill"]
    D --> E
    E -->|Top-k chunks + recent window + tail| F["Paged In-Place Sparse Execution in vLLM<br/>Physical page IDs to FlashAttention"]
    F --> G["Sparse Attention Output"]
```

### Key Designs

**1. Calibration-Based Indexer Initialization: Zero-gradient approximation of dense attention**

Retrofitting existing dense models is impractical if every sparse indexer requires costly continued training. For each converted attention layer and KV group, CISA constructs a small candidate set of $H+1$ query projections: the $H$ existing query-head projections in that group plus their rowwise average, with no backpropagation. Because softmax is nonlinear, the attention distribution produced by the averaged query projection does not automatically match the average of the individual heads' distributions. On a calibration set, CISA therefore defines the target distribution $p^{\star}_{x,t,a}$ as the mean dense attention distribution across the $H$ query heads in KV group $a$, and picks the candidate projection that minimizes expected KL divergence to this target (following DSA's matching criterion):

$$c^{\star}_{a} = \arg\min_{c \in \mathcal{C}_{a}} \mathbb{E}_{(x,t) \sim \mathcal{D}_{\mathrm{cal}}} \left[ D_{\mathrm{KL}}\!\left(p^{\star}_{x,t,a} \,\middle\|\, p^{(c)}_{x,t,a}\right) \right]$$

The chosen weights are copied into the group's indexer while the base-model parameters remain completely frozen. On Nemotron 3 Ultra, the rowwise averaged projection wins in 23 out of 24 layer–KV-group pairs, confirming that lightweight calibration reliably captures group-level attention routing.

**2. Per-KV-Group Chunk Representative Cache: TP-local indexing without a token-level index stream**

Token-level indexers scan every historical position, and cross-group index-key streams like MSA's require replication or communication under tensor parallelism. CISA partitions the token sequence into fixed chunks of $C=16$ consecutive tokens and summarizes each full chunk by the mean of its 16 main key vectors within each KV group, keeping the representative dimension equal to the head dimension ($d_I = d$). Because representatives are derived from and stored with each KV group's local shard, indexing scales strictly with chunk count and requires zero TP communication. One index query per KV group scores eligible historical chunks and selects a single Top-$k_{\mathrm{chunks}}$ set shared by all $H$ query heads in that group; each head then attends to those exact tokens using its own original query and the group's original keys and values.

For a query at position $t$, CISA always includes the causal prefix within the current chunk plus up to $W$ immediately preceding chunks ($W=128$ pages, or 2,048 tokens by default), automatically falling back to exact dense attention whenever all eligible chunks fit within $k_{\mathrm{chunks}}$. With $C=16$ and $d_I=d$, the representative cache adds only $1/(2C) = 1/32$ of the main K+V state capacity while cutting index scan length by 16×.

**3. QShare Cross-Position Query Sharing: Amortizing index scans and filling FlashAttention tiles**

Even with per-group selection, scoring representatives separately at every prefill position leaves substantial indexing overhead; worse, when a model has few query heads per KV head (e.g., $H=4$ on Inkling-Small), a single query position cannot supply enough query rows to fill FlashAttention's $M=128$ tile, wasting GPU compute on loaded KV pages. QShare partitions prefill positions into disjoint groups of $G$ consecutive tokens, averages their projected index queries into one shared query $\bar{q}^I_{m,a}$, and performs a single scoring and Top-$k$ selection over the intersection of historical chunks eligible for all positions in the group. Every position in the group reuses this page plan while retaining its own exact causal mask.

The authors' bandwidth-only traffic model clarifies how $G$ and $k_{\mathrm{chunks}}$ interact: for a query near the end of an $N$-token prefill, CISA's memory-read volume relative to dense attention is approximately

$$\rho_{\mathrm{end}}(N, k_{\mathrm{chunks}}) \approx \frac{k_{\mathrm{chunks}} C}{N} + \frac{d_I}{2 C G d}$$

where the first term reflects selected K/V reads and the second reflects representative scans amortized across $G$ queries. On Ultra ($H=32$), $G=4$ yields $4 \times 32 = 128$ query rows to saturate an $M=128$ tile; on Inkling-Small ($H=4$), $G=4$ produces only 16 rows and severely underfills the tile, requiring $G=32$ to reach 128 rows. Standard single-token autoregressive decoding naturally has $G=1$, so QShare currently accelerates prefill only (while remaining compatible with multi-token prediction, MTP).

**4. Paged In-Place Sparse Execution in vLLM: Zero-gather access over physical KV pages**

Many sparse attention designs lose much of their theoretical speedup by gathering scattered K/V entries into contiguous temporary buffers prior to attention. CISA sets its chunk size $C=16$ to match vLLM's PagedAttention page size one-to-one, so every selected chunk corresponds directly to one physical KV page. At runtime, CISA passes the selected physical page IDs as a query-dependent sparse block table directly to the existing paged attention kernel, reading original K/V states in place with no gather or copy buffer. Whenever eligible history fits within $k_{\mathrm{chunks}}$, the runtime bypasses scoring and Top-$k$ selection entirely; prefill blocks straddling this threshold are split into a dense prefix and a sparse suffix.

### A Worked Example
Consider Nemotron 3 Ultra serving the tail of a $N=1\text{M}$-token prompt under TP2 (local rank has $H_{\mathrm{KV}}=1$, 32 query heads, $d=128$), with $C=16$, $k_{\mathrm{chunks}}=4{,}096$, recent window $W=128$ pages, and QShare $G=4$:
1. **Representative cache**: The 1M-token prefix occupies roughly 65,536 physical 16-token pages, storing one 128-dim mean key per page—only $1/32$ the size of the full K+V cache.
2. **Shared chunk selection**: Four adjacent prefill queries average their index queries into one vector, scan ~65,408 eligible historical representatives once, and select Top-4,096 remote pages (65,536 remote tokens, a 16× remote-history compression).
3. **In-place paged attention**: The 4,096 selected physical page IDs, 128 recent pages, and current-page tail form a sparse block table fed directly to FlashAttention; 4 positions × 32 query heads provide 128 query rows, filling the $M=128$ tile and yielding 11.70× core-attention speedup and 8.61× total GPU-busy speedup in one-layer BF16 benchmarks.

## Key Experimental Results

### Main Results
CISA is evaluated across two hybrid model families: NVIDIA Nemotron 3 Nano (30B-A3B) and Ultra (550B-A55B) (hybrid Mamba–Transformer MoE models, retrofitting their 6 and 12 global-attention layers), and Inkling-Small (retrofitting its 7 global-attention layers while keeping 35 sliding-window layers intact). All sparse runs use $C=16$ and $W=128$.

**Table 1: NVFP4 long-context accuracy and generation-length change** (Ultra uses $G=4$; Inkling-Small uses $G=32$; $\Delta$ is CISA minus dense in percentage points; Verb. $\Delta$ is relative change in mean generated tokens):

| Model & Benchmark | Dense (%) | CISA $k=2048$ | $\Delta$ | Verb. $\Delta$ | CISA $k=4096$ | $\Delta$ | Verb. $\Delta$ |
|-------------------|-----------|---------------|----------|----------------|---------------|----------|----------------|
| Ultra — MRCR | 47.34 | 46.64 | -0.70 | +2.9% | 46.96 | -0.38 | +3.1% |
| Ultra — LongBench v2 | 61.38 | 61.38 | +0.00 | +8.0% | 62.48 | +1.09 | +4.7% |
| Ultra — GraphWalks | 53.42 | 49.84 | -3.59 | +14.1% | 51.93 | -1.49 | +10.6% |
| Inkling-Small — MRCR | 41.46 | 43.33 | +1.87 | -3.8% | 42.41 | +0.94 | -3.6% |
| Inkling-Small — LongBench v2 | 63.27 | 64.31 | +1.04 | +24.3% | 63.37 | +0.10 | +3.9% |
| Inkling-Small — GraphWalks | 57.33 | 56.81 | -0.52 | +128.3% | 57.05 | -0.28 | +78.2% |

In BF16 RULER scaling sweeps from 128K to 1M tokens ($k_{\mathrm{chunks}} \in \{1024, 2048, 4096, 4096\}$, corresponding to 8×–16× fewer remote KV reads), both Nano and Ultra remain within 2.05 percentage points of dense attention across all eight model–length pairs (at 1M context: Nano 85.87 vs 86.60; Ultra 93.70 vs 94.76). On Ultra NVFP4 capability benchmarks, CISA preserves general reasoning and agentic performance across AA-LCR (+0.88), SWE-bench Verified (+0.73), Terminal-Bench 2.0 (+1.40), Terminal-Bench Hard (-0.52), and GDPval (+13.12 Elo).

### Ablation Study
**Table 2: Joint quality, 1M-context serving throughput, and output-length ablation (NVFP4)**. Quality is the equal-weight mean across RULER 1M, MRCR200, GraphWalks-200, and AA-LCR. Base budgets are $\{4096, 4096, 4096, 1024\}$ and Reduced halves them. Measured throughput $S_p$ is evaluated on MRCR200 (~1M prompts, fixed 4K output tokens; Ultra on 4×B300 TP2DP2 at concurrency 32; Inkling-Small on 8×B300 TP8DP1 at concurrency 16); $S_{\mathrm{adj},p} = S_p / R_p$ adjusts for mean output-length inflation:

| Model & Profile | $G$ | 4-Bench Mean (%) | Measured $S_p$ | Output $\Delta L$ | Adjusted $S_{\mathrm{adj},p}$ |
|-----------------|-----|------------------|----------------|-------------------|-------------------------------|
| Ultra — Dense | – | 48.04 | 1.000× | +0.0% | 1.000× |
| Ultra — Base | 4 | 47.68 | 2.285× | +17.9% | 1.939× |
| Ultra — Reduced | 4 | 45.40 | 2.615× | +34.1% | 1.950× |
| Ultra — Base | 8 | 46.77 | 2.594× | +13.9% | 2.277× |
| Inkling-Small — Dense | – | 42.73 | 1.000× | +0.0% | 1.000× |
| Inkling-Small — Base | 4 | 44.65 | 0.898× | +39.7% | 0.643× |
| Inkling-Small — Base | 16 | 44.38 | 1.403× | +38.6% | 1.013× |
| Inkling-Small — Base | 32 | 43.68 | 1.544× | +37.3% | 1.124× |
| Inkling-Small — Reduced | 32 | 44.30 | 1.636× | +76.6% | 0.926× |

### Key Findings
- **Increasing query sharing $G$ beats halving the chunk budget $k_{\mathrm{chunks}}$**: On Ultra, keeping Base budgets while raising $G$ from 4 to 8 (46.77% mean, $S_p=2.594\times$, $S_{\mathrm{adj}}=2.277\times$) dominates halving the recall budget at $G=4$ (45.40% mean, $S_p=2.615\times$, $S_{\mathrm{adj}}=1.950\times$) in quality, conciseness, and verbosity-adjusted throughput.
- **Hardware tile utilization sets the floor for QShare**: Because Inkling-Small has only 4 query heads per KV head, Base at $G=4$ is slower than dense attention (0.898×); raising $G$ to 16 and 32 fills the attention tile and lifts end-to-end throughput to 1.403× and 1.544× (and raises one-layer terminal-prefill GPU-busy speedup from 1.21× to 3.30× and 5.11×).
- **Output-length inflation can erase per-token speedups**: On Inkling-Small GraphWalks, CISA nearly matches dense accuracy (-0.52 / -0.28) yet emits +128.3% / +78.2% more tokens due to longer reasoning and occasional repetition hitting the cap, pulling the Reduced+$G=32$ adjusted proxy down to 0.926× despite a 1.636× fixed-output speedup.
- **Decode bottlenecks shift outside core attention**: In one-layer 1M-context Ultra benchmarks, decode core-attention speedup reaches 12.99×, whereas total GPU-busy speedup drops to 2.98× once representative scoring, Top-$k$ selection, projections, and metadata are counted; coalescing representative loads on Inkling-Small cuts scoring latency from 0.536 ms to 0.057 ms and brings decode speedup to 3.05×.
- **Offline routing diagnostics confirm strong local page overlap**: Across 64 held-out 131K-token Ultra documents, QShare at $G=4$ retains 92.7% of independently selected pages while sacrificing only 0.35 percentage points of total dense attention probability mass.

## Highlights & Insights
- **Tight co-design between sparse approximation and serving topology**: Matching chunk size to vLLM's 16-token page eliminates gather buffers, deriving representatives from local main keys eliminates TP communication, and tuning $G \times H = 128$ saturates FlashAttention tiles—every algorithmic choice maps directly to realized GPU throughput.
- **Verbosity-adjusted speedup proxy ($S_{\mathrm{adj}}$)**: Rather than stopping at fixed-output throughput numbers, the paper exposes how sparse attention can induce longer or repetitive generations that offset faster per-token execution, offering a crucial evaluation practice for long-CoT reasoning models.
- **Simple, transferable training-free initialization**: Selecting the best candidate from $H+1$ existing query projections via KL matching avoids sparse continued training while accounting for softmax nonlinearity, making the recipe directly transferable to other deployed GQA models.

## Limitations & Future Work
- **Reduces KV reads rather than KV memory capacity**: CISA retains the full historical KV cache so later queries can select different chunks (plus a $1/32$ representative cache), so it does not provide KV-cache eviction or memory-capacity compression.
- **QShare does not yet accelerate standard autoregressive decode**: Single-token decode operates at $G=1$ and cannot amortize representative scans across query positions, leaving end-to-end decode speedup (~3×) well below core-attention speedup (~13×); extending QShare to multi-token prediction (MTP) or speculative decoding is left to future work.
- **Calibration dependence and workload sensitivity**: Initialization still requires calibration activations (not data-free), and difficult multi-hop reasoning at extreme lengths remains sensitive—on Ultra NVFP4 $\ge 1\text{M}$ GraphWalks, $k=4096$ still trails dense by 4.62 points (2.46% vs 7.08%). Moreover, all evaluated models are hybrid architectures with relatively few global-attention layers, leaving pure-Transformer full-attention models untested.

## Related Work & Insights
- **vs DeepSeek Sparse Attention (DSA)**: DSA performs token-level indexing with substantial sparse continued training, incurring full-length fine-grained scans and irregular KV reads; CISA adopts a DSA-inspired KL-matching objective but replaces training and token-level indexing with zero-gradient initialization, 16-token paged chunks, and QShare.
- **vs MiniMax Sparse Attention (MSA)**: MSA also selects blocks but relies on a learned, separately projected token-level index-key stream shared across KV groups, requiring replication or communication under tensor parallelism; CISA derives TP-local chunk representatives directly from each KV group's main keys without training.
- **vs Quest**: Quest scores KV pages via coordinatewise key bounds and builds a separate selection plan per query head, which fits MHA but breaks KV reuse across query heads sharing a KV head in GQA; CISA shares one plan per KV group plus cross-position QShare, also outperforming a hybrid Quest-bound + CISA-index control on Nano 1M RULER (85.87 vs 84.95/84.41).

## Rating
- Novelty: ⭐⭐⭐⭐ Strong algorithm–systems co-design; while block-sparse attention is established, combining training-free KL initialization, TP-local mean-key summaries, and tile-aligned QShare is a cohesive engineering contribution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 30B–550B hybrid models, BF16/NVFP4, 128K–1M RULER sweeps, long-context and agentic benchmarks, one-layer microbenchmarks, and 4×/8×B300 serving throughput, with candid analysis of verbosity inflation.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined prose that connects analytical IO-traffic models to measured kernel timings and transparently reports bootstrap intervals and measurement caveats in the appendix.
- Value: ⭐⭐⭐⭐⭐ Directly actionable for serving existing dense-attention LLMs at million-token scale, and its joint analysis of recall budget, query sharing, and output verbosity is broadly valuable for sparse-inference deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)
- [\[ICLR 2027\] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)
- [\[ICLR 2026\] RESA: Bringing Back What Sparse Attention Ignores with Residual Estimation](../../ICLR2026/llm_efficiency/resa_bringing_back_what_sparse_attention_ignores_with_residual_estimation.md)
- [\[ICLR 2026\] Sparse Attention Adaptation for Long Reasoning](../../ICLR2026/llm_efficiency/sparse_attention_adaptation_for_long_reasoning.md)

</div>

<!-- RELATED:END -->
