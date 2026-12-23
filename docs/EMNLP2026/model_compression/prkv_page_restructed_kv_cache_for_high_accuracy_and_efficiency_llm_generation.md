---
title: >-
  [Paper Note] PRKV: Page Restructed KV Cache for High Accuracy and Efficiency LLM Generation
description: >-
  [EMNLP 2026][Model Compression][KV Cache] Addressing the core challenges of inaccurate page-level KV selection and high PCIe data transfer latency in CPU-offloaded KV retrieval for long-context LLMs, PRKV introduces an algorithm-system co-designed framework: an adaptive static ratio derived from the prefill observation window combines continuous static token reuse with dynamic page retrieval and periodic asynchronous CPU write-back; while HND contiguous tensor layout and pinned-buffer batched transfer maximize PCIe bandwidth utilization, achieving up to 6.75x decoding speedup with lossless accuracy on LongBench V2 and long-chain reasoning tasks.
tags:
  - "EMNLP 2026"
  - "Model Compression"
  - "KV Cache"
  - "Long-context Inference"
  - "KV Offloading"
  - "Sparse Attention"
date: 2026-11-08
content_hash: b3b251d471474aa3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/model_compression/prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/model_compression/prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation/) for clean math rendering, diagrams, and cross-venue search.

# PRKV: Page Restructed KV Cache for High Accuracy and Efficiency LLM Generation

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.100/)  
**Area**: Model Compression  
**Keywords**: KV Cache, Page Restructuring, Hybrid Retrieval, Long-context Inference, Offloading  
**Web**: [https://en.papernotes.org/EMNLP2026/model_compression/prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation/](https://en.papernotes.org/EMNLP2026/model_compression/prkv_page_restructed_kv_cache_for_high_accuracy_and_efficiency_llm_generation/)  

## TL;DR
To tackle inaccurate coarse-grained token selection and high data-transfer communication latency in offloaded KV cache retrieval for long-context LLM serving, PRKV introduces a co-designed page restructuring framework that couples an adaptive hybrid static-dynamic retrieval algorithm with HND contiguous memory indexing and pinned-buffer batched transfers, achieving up to 6.75x decoding speedup while preserving full-cache accuracy.

## Background & Motivation
As the context window of large language models (LLMs) scales to hundreds of thousands or even millions of tokens, the memory footprint required to store the Key-Value (KV) cache becomes the primary bottleneck hindering practical serving. During autoregressive decoding, maintaining massive KV caches not only exacerbates memory-bound access latency but also quickly exceeds the physical memory capacity of modern GPU hardware. To serve long-sequence models under constrained GPU memory budgets, the community has explored two prominent paradigms: KV eviction (e.g., StreamingLLM, H2O, SnapKV) and retrieval-based sparse attention with host offloading (e.g., InfiniGen, MagicPIG, Arkvale). While eviction permanently discards historical tokens—often causing irreversible performance collapse on tasks requiring long-range dependencies such as Needle In A Haystack and multi-step mathematical reasoning—offloading-based retrieval preserves the complete KV history in host CPU memory and dynamically fetches the most relevant KV pairs during decoding, offering the most promising trade-off between memory footprint and retrieval fidelity.

However, existing offloading-based KV retrieval methods are caught in a fundamental dilemma between estimation overhead and retrieval fidelity. Token-level retrieval methods (such as MagicPIG) must scan and estimate importance scores across the entire KV cache at every decoding step, resulting in prohibitive computational latency—up to 15x that of full-cache FlashAttention2 at a 64K context length. To mitigate this computational burden, group-level methods such as Quest and Arkvale partition sequences into coarse-grained pages and estimate importance via page-level summary metadata. Nonetheless, grouping consecutive tokens into fixed pages assumes intra-page importance homogeneity, ignoring the empirical reality that semantic neighbors can exhibit drastically disparate attention weights. Consequently, page-level pruning frequently skips critical isolated tokens, dropping attention recall in NIAH tasks to approximately 0.25 and inducing severe accumulated decoding errors. Furthermore, fetching sparse pages across the PCIe interface on a per-head basis suffers from non-contiguous CPU memory indexing and serial, fine-grained CUDA memory copies, resulting in severe data-transfer latency.

The key insight to resolving this dilemma lies in exploiting the temporal persistence of attention query vectors across consecutive decoding steps alongside physical memory alignment: consecutive tokens exhibit high query similarity and substantial top-k KV overlap, enabling the reuse of persistent tokens, while GPU-CPU memory transfer latency is largely dominated by driver launch overhead and strided access rather than raw link bandwidth. **Core idea: decouple fixed-budget KV retrieval into a page-restructured hybrid attention mechanism combining persistent static token reuse with dynamic page selection, determine the optimal static ratio online via a prefill observation window, and deploy HND contiguous tensor layout with pinned-buffer batched transfers to eliminate page-granularity recall errors and PCIe communication fragmentation.**

## Method

### Overall Architecture
The PRKV architecture encompasses an algorithmic hybrid retrieval pipeline and a hardware-aligned system execution engine. At the algorithmic level, the complete KV cache is preserved in CPU main memory, while the GPU retains only the static token set, lightweight page summary representations (per-page Key minimum and maximum vectors), and a small GPU KV buffer sized to a budget $k$. During prefill, PRKV analyzes the attention overlap between the first and last queries in a trailing observation window to calculate the optimal static token ratio $S$ adaptively. It then triggers page restructuring, relocating the selected top-$kS$ static tokens to the beginning of the KV cache to ensure physical memory contiguity, while grouping the remaining tokens into contiguous pages with refreshed page representations. In each decoding step, static and local tokens reside permanently on the GPU; the current query computes dot products against page summary vectors to dynamically select the highest-scoring pages from CPU memory. To prevent semantic drift during extended generation, PRKV periodically updates the static set every $T$ steps and writes the updated layout back to the CPU asynchronously via a background CUDA stream. At the system level, PRKV replaces traditional NHD tensor memory layouts with an HND organization to enable direct strided-free indexing per head and implements a pinned-buffer batched transfer mechanism that aggregates scattered pages into a single bulk PCIe burst.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt Prefilling"] --> B["Stage 1: Adaptive Static Selection<br/>Observation window attention + Online ratio S"]
    B --> C["Stage 2: Page Restructuring<br/>Static tokens moved to front + Page reps refreshed"]
    C --> D["Stage 3: Hybrid Sparse Attention Decoding<br/>Resident static/local tokens + Dynamic page scoring"]
    D --> E["Stage 4: Efficient Contiguous Retrieval<br/>HND indexing + Pinned-buffer batched transfer"]
    E --> F["Output Decoded Token & Stream Forward"]
    F -->|ds % T == 0| G["Stage 5: Periodic Static Update & Write-back<br/>GPU gather restructuring + Background async stream"]
    G -.Async completed.-> D
```

### Key Designs

**1. Hybrid Token-Page Retrieval with Online Ratio Adaptation: Reconciling fine-grained recall with low estimation cost**
To overcome the accuracy loss of coarse page selection and the prohibitive computation of token-level scanning, PRKV partitions the total KV budget $k$ into a static token set and a dynamic page set. Relying on the temporal locality and prefix bias of transformer attention, critical tokens identified early in generation maintain high relevance throughout subsequent steps. PRKV preserves a local window of size $n_l$ at the sequence boundary and computes attention between local queries and preceding keys. For Grouped-Query Attention (GQA), the key cache is repeated across query heads to allow per-head scoring before averaging across groups. The static ratio $S$ is computed dynamically at the end of prefill by measuring the top-$k$ key index overlap between the initial and final queries ($S^{(1)}$ and $S^{(T)}$) within the observation window across all heads $h$:
$$C_h = \text{topk}\left(S^{(1)}_h, k\right) \cap \text{topk}\left(S^{(T)}_h, k\right)$$
Given page size $P$, the static budget ratio is aligned to page boundaries across head expectations:
$$S = \frac{P \cdot \lfloor \mathbb{E}_h[C_h] / P \rfloor}{k}$$
The top-$kS$ static tokens are then gathered and relocated contiguously to the head of the KV cache, while the remaining tokens retain their relative sequential order and are re-chunked into pages of size $P$. Updating the min/max page representations allows the remaining $(1-S)k$ budget to be dynamically retrieved via fast page-level bounding-box approximations, matching ground-truth top-$k$ recall at negligible estimation cost.

**2. Periodic Static Token Update with Asynchronous Write-back: Zero-bubble prevention of long-context semantic drift**
In extended chain-of-thought (CoT) reasoning, the semantic focus shifts as derivation unfolds, causing initial static tokens to lose importance. PRKV mitigates this decay via a periodic update strategy executed every $T$ steps (default $T=128$). When $\text{ds} \pmod T = 0$, the system re-estimates token importance using the latest local window queries. To prevent CPU memory manipulation bottlenecks, the gather and restructuring operations are executed entirely within GPU memory using native CUDA kernels. To reflect these updates in CPU memory without stalling the critical decoding path, PRKV maintains a two-level address translation: $gc2cc$ maps GPU cache page IDs to CPU cache page IDs, and $c2p$ maps CPU cache page IDs to physical offsets in the CPU memory pool. Restructured static pages are dispatched back to host RAM on a dedicated background CUDA stream:
$$\text{ASYNCCOPY}\left(K_{\text{CPU}}[c2p[b, gc2cc[b, g, pg]]], K'_{\text{GPU}}[pg]\right)$$
Because subsequent transformer layers execute concurrently on the default stream, the asynchronous transfer latency is completely overlapped with forward computation, adding an amortized overhead of only 0.065 to 0.071 ms per token.

**3. HND Tensor Layout and Pinned-Buffer Batched Transfer: Saturating physical PCIe bandwidth**
To resolve memory fragmentation and driver launch bottlenecks during CPU-to-GPU page retrieval, PRKV redesigns the underlying tensor layout and transfer path. Conventional PagedAttention frameworks use an NHD layout with shape `(2, page_size, num_head, head_dim)`, requiring strided, non-contiguous indexing across all tokens within a page to extract data for an individual head. PRKV enforces an HND layout across both CPU and GPU pools, structuring tensors as `(num_head, 2, page_size, head_dim)`. Under HND, all page elements for a given head are stored contiguously in memory, enabling direct pointer-offset indexing and cutting Time Per Output Token (TPOT) by 1.5x. Furthermore, PRKV replaces naive page-by-page peer-to-peer copies with a batched transfer pipeline utilizing pre-allocated pinned host memory. When a set of non-resident pages is selected, CPU threads consolidate the sparse pages into the contiguous pinned buffer, initiating a single bulk DMA copy over PCIe into a GPU reception staging area, which is then mapped into the GPU KV pool via a lightweight kernel. This batching eliminates over 90% of CUDA driver launch overhead and achieves up to a 7.7x reduction in TPOT.

### Loss & Training
PRKV is a training-free inference-time framework that requires no parameter fine-tuning, knowledge distillation, quantization calibration, or architecture modifications. Evaluation was performed on an Nvidia A100 80GB GPU paired with an Intel Xeon Silver 4310 CPU across a PCIe Gen4 x16 interconnect using standard BF16 model checkpoints.

## Key Experimental Results

### Main Results
PRKV was benchmarked against leading dynamic sparse attention baselines (Quest, Arkvale, ShadowKV, and SnapKV) across LongBench V2, Needle In A Haystack (NIAH), and complex mathematical reasoning tasks (AIME24, MATH500) under a standard KV budget of $k=1024$. For reasoning benchmarks, generation lengths were extended up to 32K tokens and evaluated using pass@4 and avg@4.

| Dataset / Benchmark | Base Model | Metric | PRKV (Ours) | Second Best | Runner-up Baseline | Full Attention |
|---|---|---|---|---|---|---|
| AIME24 | Qwen3-4B | pass@4 | **86.67** | 83.33 | SnapKV | 86.67 |
| AIME24 | Qwen3-4B | avg@4 | **75.00** | 67.50 | SnapKV | 74.17 |
| MATH500 | Qwen3-4B | pass@4 | **95.00** | 93.60 | SnapKV | 95.40 |
| MATH500 | Qwen3-4B | avg@4 | **93.80** | 90.00 | SnapKV | 94.20 |
| AIME24 | Qwen3-8B | pass@4 | **83.33** | 83.33 | SnapKV | 83.33 |
| AIME24 | Qwen3-8B | avg@4 | **73.33** | 68.33 | Arkvale | 74.17 |
| MATH500 | Qwen3-8B | pass@4 | **95.40** | 93.60 | SnapKV | 96.20 |
| MATH500 | Qwen3-8B | avg@4 | **94.40** | 93.60 | SnapKV | 95.10 |
| LongBench V2 (Overall) | Llama-3.1-8B-Instruct | Overall Acc | **30.82** | 30.22 | ShadowKV | 30.80 |
| LongBench V2 (Overall) | Qwen-2.5-14B-Instruct | Overall Acc | **35.39** | 34.59 | Arkvale | 31.60 |

### Ablation Study
The ablation evaluations investigate the individual and combined contributions of Contiguous Indexing (CI) and Batched Transfer (BT) to TPOT reduction, alongside the sensitivity of attention recall to the static update interval $T$.

| Configuration / Experiment | Scenario / Model | Metric | Observation & Impact |
|---|---|---|---|
| No Optimization (No Opt.) | Llama-3.1-8B (Long Input, B=4) | TPOT Latency | Baseline latency exceeds 200 ms due to fine-grained PCIe packet overhead |
| Contiguous Indexing (CI) | Llama-3.1-8B (Long Input, B=4) | TPOT Latency | Delivers ~1.5x speedup by removing strided cross-head indexing |
| Contiguous + Batched (CI+BT) | Llama-3.1-8B (Long Input, B=4) | TPOT Latency | **Achieves 4.72x ~ 7.7x reduction** via pinned memory aggregation |
| Full System Opt. (CI+BT) | Qwen-2.5-14B (Long Input, B=4) | End-to-End Speedup | **Delivers up to 6.75x speedup** over Arkvale and ShadowKV |
| Update Interval $T=32$ | Qwen-2.5-14B (32K/64K/128K) | Attention Recall | Highest recall (0.947 / 0.933 / 0.919), but increases compute overhead |
| Update Interval $T=64$ | Qwen-2.5-14B (32K/64K/128K) | Attention Recall | Stable recall at 0.939 / 0.927 / 0.911 |
| Update Interval $T=128$ (Default) | Qwen-2.5-14B (32K/64K/128K) | Attention Recall | Balances recall (0.927 / 0.915 / 0.902) with negligible async cost |
| Update Interval $T=256$ | Qwen-2.5-14B (32K/64K/128K) | Attention Recall | Sharp drop to 0.819 / 0.773 / 0.721; semantic drift degrades quality |

### Key Findings
- Batched transfer (BT) is the primary driver of system-level throughput: While contiguous memory indexing yields a clean 1.5x improvement, bundling transfers into pinned buffers delivers up to a 7.7x TPOT reduction, proving that PCIe transaction launch overhead dominates transfer latency.
- Sparse attention can surpass full attention in long reasoning: On Qwen-2.5-14B evaluated on LongBench V2, PRKV scored 35.39, outperforming full attention (31.60). Selectively filtering out irrelevant historical context reduces attention noise, allowing the model to focus more cleanly on critical reasoning steps.
- Attention recall exhibits a steep inflection point around $T=128$: While intervals up to 128 maintain recall above 90%, increasing the interval to $T=256$ leads to steep recall drops under 128K contexts, confirming that periodic static refreshing is necessary to prevent long-term drift.

## Highlights & Insights
- Algorithmic-system co-design: Rather than proposing an isolated mathematical scoring heuristic or a hardware-agnostic memory manager, PRKV aligns algorithmic token clustering with the hardware realities of contiguous DMA burst transfers, demonstrating how physical layout constraints should guide algorithm design.
- Analytical derivation of static budget ratios: Avoiding brittle manual hyperparameter tuning, the online calculation of $S$ via observation-window query overlap provides a robust, self-adjusting mechanism that generalizes across diverse prompt lengths and model architectures.
- Extensibility to multimodal and video processing: The paradigm of consolidating static anchors while paging dynamic observations offers an attractive architecture for long video understanding and embodied agent memory systems, where static instruction anchors interact with continuous sensory streams.

## Limitations & Future Work
- Authors' acknowledged limitations: The system introduces hyperparameters such as the update interval $T$ and local window size $n_l$ that may require re-tuning across varying hardware interconnects (e.g., PCIe Gen4 vs Gen5 or NVLink); additionally, evaluation primarily targeted the autoregressive decoding phase rather than chunked prefill.
- Potential bottlenecks: Preserving the full KV history in host DRAM may face CPU memory bandwidth and bus saturation constraints under high-concurrency batching on single-node servers.
- Future improvements: Integrating PRKV with orthogonal low-bit KV quantization methods (e.g., KIVI, KVQuant) to compress offloaded CPU pages down to 2-4 bits, enabling even higher concurrency on edge and workstation hardware.

## Related Work & Insights
- **vs Arkvale**: Arkvale pioneered recallable KV offloading with page-level metadata estimation, but relies exclusively on coarse page bounds that miss scattered important tokens and incurs high overhead from fine-grained transfers. PRKV restores attention recall via contiguous static token restructuring and eliminates transfer bottlenecks with pinned-buffer batching.
- **vs SnapKV**: SnapKV compresses prompts at prefill time by retaining prominent tokens and discarding the rest, eliminating runtime retrieval overhead but permanently losing information necessary for multi-step reasoning. PRKV combines SnapKV's static prefix concept with recallable dynamic paging, preserving complete recovery capability.
- **vs MagicPIG**: MagicPIG relies on token-level Locality-Sensitive Hashing (LSH) for precise sampling, but its CPU-side hash projection and index scanning add substantial latency at scale. PRKV demonstrates that hybrid page-level retrieval achieves comparable recall at a fraction of the computational and transfer cost.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant algorithmic-system co-design unifying attention persistence with contiguous DMA memory batching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across LongBench V2, NIAH, and long CoT benchmarks (AIME24, MATH500), supported by detailed TPOT profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous motivation, lucid presentation of hardware bottlenecks, and clear mathematical formulations.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediately applicable blueprint for high-throughput, memory-frugal long-context LLM deployment on commodity workstations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] DASH-KV: Accelerating Long-Context LLM Inference via Asymmetric KV Cache Hashing](../../ACL2026/model_compression/dash-kv_accelerating_long-context_llm_inference_via_asymmetric_kv_cache_hashing.md)
- [\[ICLR 2026\] LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation](../../ICLR2026/model_compression/lookaheadkv_fast_and_accurate_kv_cache_eviction_by_glimpsing_into_the_future_wit.md)

</div>

<!-- RELATED:END -->
