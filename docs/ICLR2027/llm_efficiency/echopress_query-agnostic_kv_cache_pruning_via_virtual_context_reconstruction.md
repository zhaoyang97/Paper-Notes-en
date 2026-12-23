---
title: >-
  [Paper Note] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction
description: >-
  [ICLR 2027][LLM Efficiency][KV Cache Pruning] EchoPress approximates KVzip reconstruction importance scores directly from RoPE-shifted prefill states and calibrates them per layer and KV head via a single exact first-chunk pass, matching KVzip accuracy at 50-90% eviction while cutting compression overhead by 1.7-19.6x.
tags:
  - ICLR 2027
  - LLM Efficiency
  - KV Cache Pruning
  - Query-Agnostic Compression
  - Virtual Context Reconstruction
  - RoPE
  - Long-Context Inference
date: 2026-12-19
content_hash: 79101f44d249fb64
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/) for clean math rendering, diagrams, and cross-venue search.

# EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction

**Conference**: ICLR 2027  
**arXiv**: [2610.00412](https://arxiv.org/abs/2610.00412)  
**OpenReview**: [https://openreview.net/forum?id=kmxFD1i4br](https://openreview.net/forum?id=kmxFD1i4br)  
**Code**: [https://github.com/ljwljwljwljw/kvpress](https://github.com/ljwljwljwljw/kvpress)  
**Area**: LLM Efficiency  
**Keywords**: KV cache pruning, query-agnostic compression, virtual context reconstruction, RoPE, long-context inference  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/](https://en.papernotes.org/ICLR2027/llm_efficiency/echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction/)  

## TL;DR
EchoPress is a training-free, query-agnostic KV cache pruning method that approximates KVzip's context reconstruction scores directly from RoPE-shifted prefill queries and keys, then performs a single exact first-chunk reconstruction to build per-request, per-layer, per-KV-head quantile calibration maps—matching or exceeding KVzip accuracy at 50%–90% eviction while reducing compression overhead by 1.7–19.6× across 4K–128K contexts.

## Background & Motivation
In long-context large language model (LLM) inference, KV cache memory scales linearly with sequence length and quickly dominates serving cost. Query-aware eviction methods such as SnapKV and PyramidKV rely on attention from a specific question or recent observation window, so a cache compressed for one query often fails when reused across multi-turn conversations, shared prefixes, or multiple questions over the same document. Query-agnostic compression avoids this pitfall by scoring KV pairs solely from the context itself, yet existing approaches face a sharp accuracy-efficiency trade-off. Lightweight prefill-only heuristics based on key norms, key geometry, or expected attention avoid extra forward passes at the expense of lower retention quality, whereas reconstruction-based methods such as KVzip prompt the model to repeat the context chunk by chunk and score each KV pair by its maximum attention during repetition. Although KVzip achieves state-of-the-art compression quality via global thresholding across layers and KV heads, its full-context repetition passes add 2.1–2.2× the time of plain prefill across 4K–128K lengths.

Recent learned alternatives such as KVzap and Fast KVzip replace chunk-by-chunk reconstruction with trained score predictors or eviction gates, cutting runtime overhead but requiring a separate model-specific training stage. This raises a natural question: can prefill states alone approximate reconstruction importance scores without training any predictor? The authors decompose the difference between KVzip reconstruction and causal prefill into three factors: (1) key visibility, where each repetition query attends to all cached keys in the target chunk (including later tokens) while the repeated copy remains causal; (2) RoPE coordinates, where repetition queries sit after the full cached context and therefore undergo a fixed positional shift; and (3) hidden-state conditioning, where reconstruction queries are conditioned on the full context rather than only a causal prefix. Diagnostic experiments show that exposing all chunk keys yields a modest gain, whereas correcting the RoPE shift drives most of the within-head ranking recovery—together with a causal virtual-copy branch, raising mean per-request median Spearman correlation from 0.208–0.237 to 0.720–0.768. However, virtual score scales still drift inconsistently across layers and KV heads, distorting global eviction budgets if left uncalibrated.

**Core Idea: reuse causal prefill queries and keys with exact RoPE position shifts and a causal virtual-copy branch to compute zero-extra-forward virtual reconstruction scores, run exact reconstruction only on the first chunk (where prefix mismatch is largest), and build a per-request, per-layer, per-KV-head empirical quantile map from the paired first-chunk scores to align all subsequent chunks onto the exact scale before global pruning.**

## Method

### Overall Architecture
Consider a decoder with $L$ layers, $H$ query heads, and $H_{kv}$ KV heads (with $G = H / H_{kv}$ query heads sharing each KV head under grouped-query attention) processing an $n$-token context partitioned into chunks of length $m_t \le C$. EchoPress operates in three stages: during standard prefill, each layer computes raw importance scores for all chunks via Virtual Reconstruction Scoring and immediately releases its query tensors; next, Exact First-Chunk Reconstruction runs a single KVzip-style teacher-forced repetition pass over the first chunk alone; finally, Per-Request Per-Layer/Head Quantile Calibration pairs the first chunk's virtual and exact scores to map all later chunks' virtual scores onto the exact scale, after which a single global threshold evicts the lowest-scoring KV pairs across all layers and KV heads.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Standard Long-Context Prefill<br/>Cache Keys/Values & Partition Chunks"] --> B["Virtual Reconstruction Scoring<br/>RoPE Shift + Causal Virtual Copy<br/>Fused Triton Kernel"]
    B --> C["Exact First-Chunk Reconstruction<br/>Single Repetition Pass on Chunk 1<br/>Obtain Exact Reference Scores"]
    B -->|Later-chunk virtual scores| D["Per-Request Per-Layer/Head Quantile Calibration<br/>Fit Quantile Map from Chunk 1 Pairs<br/>Align Later Chunks to Exact Scale"]
    C --> D
    D --> E["Global Threshold Pruning & Compaction<br/>Evict Lowest-Scoring KV Pairs at Ratio r"]
```

### Key Designs

**1. Virtual Reconstruction Scoring: approximating repetition attention from RoPE-shifted prefill states**

KVzip runs a teacher-forced repetition pass for every chunk against the full $n$-token cache, incurring $O(LHdn^2)$ additional attention work. EchoPress instead retains the causal prefill queries $\bm{q}_j^g$ and keys $\bm{k}_j$ for each chunk $\mathcal{C}_t = [a_t, b_t)$ and reproduces the exact RoPE coordinate shift $\Delta_t = n + P_t - a_t$ induced by placing the repeated chunk after the full context and repeat prompt of length $P_t$. Applying the rotary matrix $\bm{R}_{\Delta_t}$ yields virtual reconstruction vectors $\hat{\bm{q}}_j^g = \bm{R}_{\Delta_t}\bm{q}_j^g$ and $\hat{\bm{k}}_j = \bm{R}_{\Delta_t}\bm{k}_j$. Because a shared rotation preserves inner products ($\hat{\bm{q}}_j^g \cdot \hat{\bm{k}}_i = \bm{q}_j^g \cdot \bm{k}_i$), the original cached chunk and its causal virtual copy share a single key tensor—neither a repeated cache nor a forward pass over the repeat prompt is needed, and $P_t$ enters only through the offset $\Delta_t$.

Each shifted query jointly normalizes over two key branches—all cached keys in the target chunk plus initial sink keys $\mathcal{S}_t = [0, \min(4, a_t))$, and the causally visible virtual-copy keys ($v \le j$)—taking the maximum attention probability across chunk query positions and the $G$ query heads sharing each KV head:

$$\hat{s}_i^{\ell h} = \max_{1 \le g \le G,\; j \in \mathcal{C}_t} \frac{\exp(\hat{\bm{q}}_j^g \cdot \bm{k}_i / \sqrt{d})}{\sum_{v \in \mathcal{S}_t \cup \mathcal{C}_t} \exp(\hat{\bm{q}}_j^g \cdot \bm{k}_v / \sqrt{d}) + \sum_{v \in \mathcal{C}_t,\, v \le j} \exp(\bm{q}_j^g \cdot \bm{k}_v / \sqrt{d})}$$

Implemented with fused Triton kernels that never materialize the full attention matrix, virtual scoring computes scalar importance scores layer by layer during prefill and immediately discards query tensors. This reduces additional compression attention complexity from $O(LHdn^2)$ to $O(LHdnC)$—linear in context length $n$, a factor of $n/C$ reduction—while dropping projection and feed-forward overhead from $O(LnD^2)$ to $O(LCD^2)$.

**2. Exact First-Chunk Reconstruction: targeting the highest-mismatch region as a calibration anchor**

Although virtual scoring recovers strong within-head rankings, causal prefill queries lack the full-context conditioning available to true reconstruction queries. Diagnostics on eight LongBench contexts show that the prefill-to-reconstruction query distance ($1 - \cos$) is largest in the first chunk and decreases in later chunks ($0.154 \to 0.141$ on Qwen3-8B; $0.114 \to 0.099$ on Llama-3.1-8B-Instruct), and a prefix-controlled ablation on fixed second-chunk tokens confirms that shorter preceding context directly widens this gap.

Under a 2,048-token reconstruction-input budget, EchoPress therefore runs one exact KVzip reconstruction pass on the first chunk (up to $2{,}048 - P_1$ context tokens so the chunk and repeat prompt fit together), while later chunks hold up to 2,048 context tokens and are scored solely via virtual reconstruction. Whenever the entire context fits inside the first chunk, EchoPress naturally reduces to exact KVzip; for longer contexts, this single exact pass simultaneously replaces the most error-prone chunk with exact scores and generates paired calibration data for the rest of the sequence.

**3. Per-Request Per-Layer/Head Quantile Calibration: fixing cross-head scale distortion for global eviction**

Global eviction applies one threshold across all layers and KV heads, so even accurate within-head rankings fail if virtual scores are systematically scaled differently across heads. Measuring the ratio of exact to virtual $q=0.9$ score quantiles on LongBench reveals pronounced scale distortion varying across both layers and KV heads.

Using the first chunk's sorted virtual scores $\hat{s}_{(1)}^{\ell h} \le \cdots \le \hat{s}_{(m_1)}^{\ell h}$ and exact scores $s_{(1)}^{\ell h} \le \cdots \le s_{(m_1)}^{\ell h}$, EchoPress builds a piecewise-linear empirical quantile map for every layer $\ell$ and KV head $h$ of the current request:

$$M_{\ell h}\big(\hat{s}_{(k)}^{\ell h}\big) = s_{(k)}^{\ell h}, \qquad k = 1, \ldots, m_1$$

Values between knots are linearly interpolated and values outside the endpoints are clipped. Crucially, the exact first-chunk scores are kept untouched while every later virtual score is mapped onto the exact scale ($\text{virtual} \to \text{exact}$); reversing the direction pushes reliable exact scores onto the distorted virtual scale and degrades accuracy severely. Calibration is built from scratch per request with no external data, labels, or stored parameters, costing $O(LH_{kv}C\log C)$ to fit and $O(LH_{kv}n\log C)$ to apply—at most 1.24 ms longer than applying a precomputed map, or less than 1% of 128K compression overhead.

### A Worked Example
Consider Qwen3-8B serving a 128K-token document on a single 80 GB A100 GPU at eviction ratio $r=0.5$ with 2,000-token chunks (roughly 64 chunks). Plain full-context prefill takes 34.23 s. KVzip must then run 64 separate teacher-forced repetition passes against the full 128K cache, adding 77.02 s of compression overhead for a total prefill time of 112.16 s. With EchoPress, fused Triton kernels compute virtual scores for all 64 chunks layer by layer during prefill and immediately free query states; after prefill, only chunk 1 undergoes one exact repetition pass; within ~1 ms, per-layer, per-KV-head quantile maps built from chunk 1 align chunks 2–64 onto the exact scale, and a global threshold compacts away 50% of KV pairs. Compression overhead drops to 3.94 s (19.6× faster), bringing total prefill time down to 38.16 s (2.94× faster).

## Key Experimental Results

### Main Results
Accuracy is evaluated on Qwen3-8B and Llama-3.1-8B-Instruct in KVPress (bf16, SDPA, batch size 1) across 12 English LongBench tasks (contexts truncated to 32K), RULER-4K (13 tasks, 500 examples/task), and RULER-32K/64K (13 tasks, 20 examples/task). Latency is benchmarked in KVzip's official CUDA codebase (bf16, FlashAttention-2, single 80 GB A100 GPU, 50% eviction).

**Table 1: Task-average accuracy on LongBench and RULER-4K across eviction ratios $r \in \{0.5, 0.75, 0.9\}$ (higher is better)**

| Model | Benchmark | Uncompressed ($r=0$) | Method | $r=0.5$ | $r=0.75$ | $r=0.9$ |
|-------|-----------|----------------------|--------|---------|----------|---------|
| Qwen3-8B | LongBench (12) | 47.5 | KVzip | **48.5** | **49.8** | 39.6 |
| Qwen3-8B | LongBench (12) | 47.5 | EchoPress | 48.2 | 49.6 | **41.1** |
| Qwen3-8B | RULER-4K (13) | 95.4 | KVzip | 95.2 | **95.1** | 87.3 |
| Qwen3-8B | RULER-4K (13) | 95.4 | EchoPress | 95.2 | 94.9 | **87.6** |
| Llama-3.1-8B | LongBench (12) | 46.5 | KVzip | 44.0 | 45.3 | 40.4 |
| Llama-3.1-8B | LongBench (12) | 46.5 | EchoPress | **44.3** | **46.1** | **42.1** |
| Llama-3.1-8B | RULER-4K (13) | 95.7 | KVzip | **95.5** | 95.3 | 90.4 |
| Llama-3.1-8B | RULER-4K (13) | 95.7 | EchoPress | 95.4 | 95.3 | **90.7** |

On RULER-32K and 64K (20 examples/task), EchoPress stays within $-2.15$ to $+2.72$ points of KVzip across both models and eviction ratios: at 64K it slightly outperforms KVzip at both $r=0.75$ and $r=0.9$ ($+0.33/+0.76$ on Qwen3-8B; $+2.72/+0.15$ on Llama-3.1-8B), while at 32K and $r=0.9$ it trails by 2.15 points on Qwen3-8B (71.83 vs 73.99) and leads by 2.53 points on Llama-3.1-8B (76.65 vs 74.12). At the KVPress leaderboard ratio $r=0.875$, EchoPress scores 92.1 on Qwen3-8B and 92.9 on Llama-3.1-8B, matching the published KVzip scores (92.2 and 92.8).

**Table 2: Compression overhead and total prefill latency on one 80 GB A100 GPU at $r=0.5$ (seconds)**

| Model | Length | KVzip Overhead | EchoPress Overhead | Overhead Speedup | KVzip Total | EchoPress Total |
|-------|--------|----------------|--------------------|------------------|-------------|-----------------|
| Qwen3-8B | 4K | 0.77 | 0.46 | 1.7× | 1.13 | 0.81 |
| Qwen3-8B | 16K | 3.68 | 0.79 | 4.7× | 5.34 | 2.39 |
| Qwen3-8B | 32K | 9.03 | 1.23 | 7.3× | 13.14 | 5.15 |
| Qwen3-8B | 64K | 24.53 | 2.14 | 11.5× | 35.76 | 12.92 |
| Qwen3-8B | 128K | 77.02 | 3.94 | **19.6×** | 112.16 | **38.16** (2.94×) |
| Llama-3.1-8B | 4K | 0.68 | 0.41 | 1.7× | 1.01 | 0.74 |
| Llama-3.1-8B | 32K | 7.93 | 1.09 | 7.2× | 11.60 | 4.64 |
| Llama-3.1-8B | 64K | 21.65 | 1.87 | 11.6× | 31.61 | 11.57 |
| Llama-3.1-8B | 128K | 67.31 | 3.52 | **19.1×** | 98.26 | **34.02** (2.89×) |

Compared against trained methods on Qwen3-8B at 128K and $r=0.5$, training-free EchoPress achieves a total prefill time of 38.16 s, closely approaching KVzap-MLP (36.56 s; 0.34 s SDPA overhead) and Fast KVzip (37.30 s; 1.08 s overhead).

### Ablation Study

**Table 3: Step-by-step ablation of virtual scoring (mean over 8 LongBench contexts of median per-layer/KV-head Spearman correlation with exact KVzip scores)**

| Scorer Configuration | Qwen3-8B | Llama-3.1-8B | Note |
|----------------------|----------|--------------|------|
| Causal prefill attention | 0.208 | 0.237 | Raw prefill baseline |
| + Full chunk-key visibility | 0.305 | 0.288 | Modest gain from exposing later chunk keys |
| + RoPE position offset | 0.678 | 0.740 | **Largest gain**, strongly restores within-head ranking |
| + Causal virtual-copy branch (full virtual scorer) | **0.720** | **0.768** | Completes softmax denominator for best rank agreement |

**Table 4: First-chunk calibration ablation on Qwen3-8B (fixed 25% RULER-4K subset at $r=0.9$)**

| Scoring & Calibration | RULER Avg. (13) | NIAH (8) | Note |
|-----------------------|-----------------|----------|------|
| Exact first chunk, no calibration | 71.0 | 72.4 | Cross-head scale distortion breaks global eviction |
| Per-request, per-layer/head exact → virtual | 50.8 | 43.8 | Reversed map corrupts exact first-chunk scores |
| Per-request, global virtual → exact | 77.3 | 83.5 | Single global map misses layer/head variation |
| EchoPress (per-layer/head virtual → exact) | **87.6** | **95.7** | Recovers KVzip accuracy with strongest NIAH |
| KVzip (exact reconstruction on all chunks) | 87.5 | 92.5 | Full-reconstruction reference |

### Key Findings
- **RoPE offset correction drives virtual-score fidelity**: Exposing all cached keys in the target chunk improves Spearman correlation by only 0.05–0.10, whereas applying the exact RoPE shift $\Delta_t$ lifts it to 0.678 (Qwen3-8B) and 0.740 (Llama-3.1-8B), demonstrating that relative rotary positioning between repetition queries and cached keys is the primary factor behind KVzip's within-head ranking.
- **Per-head calibration is essential and directional**: Skipping calibration drops the 25% RULER-4K average to 71.0; a single global map reaches only 77.3; reversing the map ($\text{exact} \to \text{virtual}$) collapses accuracy to 50.8. Aligning later virtual scores onto the exact scale per layer and KV head fully restores accuracy to 87.6 (vs 87.5 for KVzip).
- **Strong aggregate accuracy at 90% eviction masks task-specific regressions**: At $r=0.9$, EchoPress beats KVzip substantially on LongBench passage retrieval (76.5 vs 54.2 on Qwen3-8B; 81.5 vs 61.5 on Llama-3.1-8B), lifting overall means, but trails on LongBench code completion (LCC) at $r \ge 0.75$ for both models and on Qwen3-8B RULER common-word extraction (CWE) at $r=0.9$ (59.4 vs 78.2).

## Highlights & Insights
- **First-principles decomposition of reconstruction scoring**: Rather than treating KVzip as a black box to distill, the paper cleanly isolates key visibility, RoPE shift, and context conditioning, showing that RoPE correction governs within-head order while per-head calibration governs global budget allocation.
- **Zero-copy virtual copy via rotation invariance**: Exploiting $\hat{\bm{q}}_j^g \cdot \hat{\bm{k}}_i = \bm{q}_j^g \cdot \bm{k}_i$ lets the causal virtual-copy branch reuse unshifted inner products directly, computing the joint softmax denominator without materializing a repeated cache and mapping cleanly onto a fused Triton kernel.
- **Reusable online self-calibration pattern**: Running one exact pass on the highest-mismatch prefix both fixes its scores and supplies request-specific quantile anchors for every layer and head without offline datasets or model training. This lightweight-proxy plus local-exact-anchor calibration recipe transfers naturally to other training-free sparse attention, token pruning, or quantization importance estimators that suffer from cross-head scale drift.

## Limitations & Future Work
- **Prefill-only compression with no decode-time eviction**: EchoPress compresses only the prefilled context, so the cache continues growing linearly during long autoregressive generation (e.g., long CoT reasoning). Extending virtual scoring to completed generation chunks would require buffering query states and tuning chunking frequency against memory and latency overhead.
- **Task-level regressions under aggressive pruning**: Both models lose ground to KVzip on LongBench code completion (LCC) at $r \ge 0.75$, and Qwen3-8B drops on RULER CWE at $r=0.9$, suggesting that causal prefill queries without full-context conditioning still miss fine-grained local syntax or global frequency cues under heavy eviction.
- **Scope of evaluated architectures and calibration-chunk design**: Experiments cover two 8B models at batch size 1 with standard RoPE/YaRN; scalability to larger models, non-RoPE/MLA architectures, and batched serving remains untested, and Appendix C notes that while first-chunk reconstruction targets peak query mismatch, optimal calibration-chunk sizing or placement is left open.

## Related Work & Insights
- **vs KVzip**: KVzip runs full-context repetition passes for every chunk at $O(LHdn^2)$ attention cost (67–77 s overhead at 128K). EchoPress replaces all but the first chunk with prefill-based virtual reconstruction, lowering compression attention complexity to $O(LHdnC)$ for a 19.1–19.6× overhead speedup at 128K while matching overall accuracy, at the cost of localized drops on code completion and CWE at high eviction.
- **vs KVzap / Fast KVzip**: Trained scorers achieve even lower compression overhead at 128K (0.34–1.08 s) but require model-specific training and stored parameters for every checkpoint. EchoPress is entirely training-free and data-free while achieving a very close total prefill time (38.16 s vs 36.56/37.30 s at 128K).
- **vs SnapKV / PyramidKV (query-aware pruning)**: Query-aware methods rely on prompt or local-window attention and degrade when a compressed cache is reused for new questions; EchoPress is query-agnostic and produces a single reusable compressed cache.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clean first-principles decomposition of KVzip into visibility, RoPE shift, and conditioning, yielding a sharp training-free virtual reconstruction and self-calibration algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers LongBench, RULER-4K/32K/64K accuracy, 4K–128K real A100 latency, and strong ablations; broader model scales and decode-time evaluation would further strengthen it.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp mathematical exposition, well-motivated diagnostics, and candid reporting of task-level regressions on LCC and CWE.
- Value: ⭐⭐⭐⭐⭐ Drop-in, training-free integration with KVPress/KVzip that cuts 128K compression overhead by nearly 20× with strong practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICML 2026\] OBCache: Optimal Brain KV Cache Pruning for Efficient Long-Context LLM Inference](../../ICML2026/llm_efficiency/obcache_optimal_brain_kv_cache_pruning_for_efficient_long-context_llm_inference.md)
- [\[ICLR 2027\] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)
- [\[ICLR 2027\] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl.md)
- [\[AAAI 2027\] QUILL: Query-Induced Readout Leverage for Long-Context Cache Eviction](../../AAAI2027/llm_efficiency/quill_query-induced_readout_leverage_for_long-context_cache_eviction.md)

</div>

<!-- RELATED:END -->
