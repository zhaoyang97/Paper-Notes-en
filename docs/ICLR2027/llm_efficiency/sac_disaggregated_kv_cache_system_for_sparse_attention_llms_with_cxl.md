---
title: >-
  [Paper Note] SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL
description: >-
  [ICLR 2027][LLM Efficiency][Sparse Attention] SAC is the first CXL-based disaggregated KV cache system for sparse attention LLMs, fetching per-layer top-k KV entries on demand via cache-line load/store semantics to achieve 2.1x higher throughput, 9.7x lower TTFT, and 1.8x lower TBT over RDMA baselines on DeepSeek-V3.2.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Sparse Attention
  - KV Cache
  - CXL
date: 2026-12-19
content_hash: ca1aab653dc1ca5a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/) for clean math rendering, diagrams, and cross-venue search.

# SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL

**Conference**: ICLR 2027  
**arXiv**: [2606.19746](https://arxiv.org/abs/2606.19746)  
**OpenReview**: [https://openreview.net/forum?id=KIsuZ4ObE5](https://openreview.net/forum?id=KIsuZ4ObE5)  
**Area**: LLM Efficiency  
**Keywords**: Sparse Attention, KV Cache, CXL Memory Pooling, Long-Context Inference, Disaggregated Architecture  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/](https://en.papernotes.org/ICLR2027/llm_efficiency/sac_disaggregated_kv_cache_system_for_sparse_attention_llms_with_cxl/)  

## TL;DR
This paper introduces SAC, the first CXL-based disaggregated KV cache system tailored for sparse attention LLMs, which exploits CXL's cache-line-granularity load/store semantics to fetch only the required per-layer top-$k$ KV entries on demand during decoding, delivering 2.1× higher throughput, 9.7× lower TTFT, and 1.8× lower TBT than RDMA-based baselines on DeepSeek-V3.2.

## Background & Motivation
As large language models scale to 128K-token contexts and beyond, memory capacity has replaced compute as the primary bottleneck in LLM serving. To accommodate terabyte-scale KV caches and enable cross-node prefix sharing, mainstream disaggregated serving systems such as Mooncake and LMCache rely on RDMA-based memory pools that prefetch a request's entire prefix KV cache into local host memory before decoding begins. While this full-fetching strategy works well for dense attention models, it is fundamentally mismatched with emerging native sparse attention architectures such as DeepSeek-V3.2, GLM-5.1, and DeepSeek-V4. At each decoding layer, these models attend only to a dynamically selected top-$k$ subset (e.g., $k=2048$); on a 128K-token context, only 21% of the prefix KV cache is actually accessed during generation, yet RDMA pools still transfer and pin the entire 9.2 GB per-request cache in local memory.

This mismatch creates two severe bottlenecks. First, full-fetching causes a transmission bottleneck: moving multi-gigabyte KV blocks under high concurrency—and converting remote page-first layouts into local layer-first layouts—saturates network bandwidth, induces tens of seconds of queuing delay, degrades TTFT, and caps serving batch size. Second, it causes severe local memory waste, forcing each compute node to provision TB-scale local DRAM just to sustain concurrency. Intuitively, one would transmit only the active top-$k$ KV entries on demand, but RDMA cannot support this pattern: top-$k$ indices are determined dynamically per layer at runtime, and RDMA's microsecond-scale protocol stack and message-based send/recv semantics degrade to millisecond-level latency (4.0–19.7× slower than local DRAM) when fetching discrete, fine-grained KV fragments.

Compute Express Link (CXL) changes this trade-off by offering hardware-managed, cache-line-granularity load/store semantics directly over the PCIe physical layer. Microbenchmarking shows that disaggregated CXL memory retrieves sparse KV entries within 1.04–1.64× of local DRAM latency without message framing or host bounce buffers. **Core idea: build SAC, a CXL-switched disaggregated KV cache system that keeps the full KV cache permanently resident in a globally shared CXL memory pool and fetches only per-layer top-$k$ KV entries on demand via native load/store semantics and vectorized CUDA kernels, eliminating both transmission congestion and local memory waste.**

## Method

### Overall Architecture
SAC shifts sparse attention KV cache management from RDMA-based full prefetching to a CXL-based disaggregated architecture composed of three components: Prefill Instances, Decode Instances, and a CXL-based Disaggregated KV Cache System. Compute-bound Prefill Instances keep full KV caches in local GPU HBM during prefilling and offload them layer-wise into the global CXL pool upon completion. Decode Instances extend SGLang's HiSparse hierarchical sparse inference framework: after each layer's Lightning Indexer dynamically selects the top-$k$ token indices, GPU kernels bypass local full-cache residency and fetch only the missing top-$k$ KV entries directly from CXL memory into a GPU hot buffer for MLA computation, writing newly generated token KV entries back to the pool. Physically, an XConn XC50256 CXL switch interconnects multiple compute servers and Type-3 CXL memory devices into a unified address space with device-aware interleaving.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Context Inference Request"] --> B["Prefill Instance Computes Full KV<br/>Layer-wise Vectorized Offload"]
    B --> C["Unified CXL Memory & Metadata<br/>Layer-first Layout + Shared Metadata"]
    C --> D["Device-Aware CXL Interleaving<br/>1 Request/Device + Round-Robin GPUs"]
    D --> E["Decode Instance & On-Demand Fetch<br/>DAX Mapping + HiSparse Swap-in"]
    E -->|Missing top-k via ld.global.b64| F["GPU Hot Buffer & MLA Attention"]
    F -->|Write back newly generated KV| C
    F --> G["Generated Output Token"]
```

### Key Designs

**1. Unified CXL Memory and Metadata Management: eliminating layout conversion and control-plane RPCs with memory semantics**

Conventional RDMA disaggregated systems store KV caches in a page-first layout remotely while local execution requires a layer-first layout, adding transformation latency and forcing complex cache-aware scheduling to hide the large local-vs-remote performance gap. Because CXL provides byte-addressable load/store semantics at near-DRAM latency, SAC adopts a locality-transparent, layer-first layout inside the global CXL pool identical to local GPU memory. This lets GPUs index remote KV entries with the same logic used for local memory, turning per-layer top-$k$ retrieval into lightweight memory loads without intermediate staging buffers.

On the control plane, SAC replaces centralized metadata servers accessed over RDMA or TCP/IP with a dedicated, globally accessible CXL shared-memory region. Cross-server metadata lookups and synchronization execute via native load/store instructions rather than heavyweight RPCs, kernel transitions, and context switches, keeping control-plane overhead minimal under high concurrency.

**2. Zero-Copy CXL Mapping and Vectorized Read/Write Paths: enabling real-time GPU fetching of discrete top-$k$ entries**

To allow GPUs to access disaggregated CXL memory directly without host CPU staging, SAC maps OS-exposed CXL DAX (Direct Access) devices into host virtual memory via `mmap` and registers them with `cudaHostRegister`. Once registered, GPUs address CXL memory using the same load/store instructions as local host DRAM (with DDIO disabled in the testbed to bypass the LLC and ensure cross-node coherency and direct memory access).

On the data path, SAC implements memory-coalesced CUDA kernels for both writes and reads. During prefill offloading, each warp handles a designated subset of KV indices and uses vectorized store instructions (`st.global.b64`) for single-pass, high-bandwidth layer-wise writes into the global CXL address space. During decoding, SAC integrates into HiSparse's swap-in workflow: the kernel identifies which runtime-selected top-$k$ entries are missing from the GPU hot buffer, evicts cold entries under an LRU policy, updates the page table, and issues vectorized loads (`ld.global.b64`) to fetch discrete fixed-length MLA KV vectors (each containing a 512-dim latent KV vector and a 64-dim RoPE vector in bfloat16 for DeepSeek-V3.2) directly from CXL memory in real time.

**3. Device-Aware CXL Interleaving: mitigating single-link contention across concurrent GPUs**

A CXL memory pool comprises multiple Type-3 memory devices, each attached via a PCIe 5.0 x8 link to an XConn XC50256 switch (512 GB/s aggregate bandwidth supporting up to 8 servers). In MLA-based sparse attention models configured with Data Parallel Attention (DP Attention) to avoid duplicating KV caches, each request's attention executes on a single GPU; if multiple GPUs concurrently fetch from the same CXL device, single-link congestion quickly degrades latency.

SAC addresses this by placing the entire KV cache of a single request onto one CXL device and coordinating request placement in the scheduler. Specifically, the scheduler assigns GPU ranks to CXL devices in a round-robin interleaved fashion so that concurrent GPUs pull sparse KV traffic across distinct physical PCIe links, balancing upstream bandwidth and reducing retrieval latency under high concurrency.

### A Worked Example
Consider DeepSeek-V3.2 serving a 128K-token prompt with a 1K-token output, whose full prefix KV cache occupies roughly 9.2 GB. On the Prefill Instance, the GPU computes the full prefix KV cache in local HBM and offloads it layer-by-layer using the coalesced `st.global.b64` kernel in layer-first layout to a scheduler-assigned CXL Type-3 device, updating pointers in the CXL shared metadata region. When the Decode Instance begins generation, it never copies the 9.2 GB prefix into local DRAM. Instead, at each layer, the GPU-resident Lightning Indexer scores historical keys and selects the top-$k$ ($k=2048$) indices; HiSparse's swap-in kernel checks the 6144-entry GPU hot buffer, evicts LRU entries if needed, and pulls only the missing KV vectors directly from the assigned CXL device via `ld.global.b64` at cache-line granularity (within 1.04–1.64× local DRAM latency). After MLA attention completes, the newly generated token's KV entry is written back to CXL. Across the entire 1K-token decode, only ~21% of the prefix KV is ever touched, avoiding both multi-second RDMA prefetch queues and TB-scale local DRAM provisioning.

## Key Experimental Results

### Main Results
Evaluation is conducted on an 8×NVIDIA H20 (96 GB) server connected to a 2 TB CXL memory pool (XConn XC50256 switch with two CXL Type-3 devices) and compared against an idealized RDMA baseline (8×ConnectX-7 100 Gbps NICs in loopback mode backed by local DRAM) and a local DRAM upper bound. Experiments run AWQ 4-bit DeepSeek-V3.2 on SGLang + HiSparse (TP=8, DP Attention=8, top-$k$=2048, device buffer=6144) using 512 ShareGPT requests (16K–128K context, 1K output; Round-1 at concurrency 8 for prefill cache population, Round-2 at concurrency 64 for decode cache hit; averaged over 3 runs with throughput CV < 2.1% and latency CV < 3.5%).

| Benchmark / Scenario | Baseline | SAC (CXL) Performance | Relative Gain | Note |
|---|---|---|---|---|
| Sparse KV retrieval microbenchmark (128K context) | Local DRAM | 1.04–1.64× DRAM latency | Far faster than RDMA (4.0–19.7× DRAM) | RDMA reaches ms-level latency, impractical for per-layer top-$k$ fetch |
| Round-2 mean decode throughput (16K–128K, conc. 64) | RDMA pool | Near local DRAM | **2.1× higher throughput** | Reaches **91%** of local DRAM upper bound (only 9% degradation) |
| Round-2 mean TTFT (16K–128K, conc. 64) | RDMA pool | Minimal queuing | **9.7× lower TTFT** | RDMA full prefetch saturates bandwidth and incurs layout transformation |
| Round-2 mean TBT (16K–128K, conc. 64) | RDMA pool | Close to local DRAM | **1.8× lower TBT** | Avoids PCIe contention between RDMA ingress and HiSparse swap-in |
| Peak decode scalability (32K / 64K / 128K context) | RDMA pool | Scales with concurrency | Up to **2.0× / 2.5× / 3.1×** | RDMA plateaus early once full-prefetch bandwidth saturates |
| Switch hardware cost per 64 GB/s | Mellanox RoCE | $218.75 / (64 GB/s) | Much lower than $800 (RDMA) | Host interface also drops from $1,745 (ConnectX-7) to $210 (CXL adapter) |

### Ablation Study
The authors ablate two key system knobs during decoding—device-aware CXL interleaving (1 device vs. 2 interleaved devices) and HiSparse's GPU hot buffer size (`device_buffer_size` = 4K vs. 6K)—and compare against non-disaggregated baselines.

| Config | Comparison | Metric Change | Note |
|---|---|---|---|
| CXL device interleaving | 2 interleaved devices vs. 1 device | Avg **+9.2%** throughput; **+14.2%** peak at 128K | Round-robin GPU-to-device mapping mitigates single PCIe 5.0 x8 link contention |
| GPU hot buffer capacity | `device_buffer_size` = 6K vs. 4K | Avg **+10.4%** throughput | Larger HBM buffer lowers KV miss rate and reduces CXL link traffic |
| Non-disaggregated baselines | SAC (CXL) vs. Local DRAM / HBM-only | **91%** of Local DRAM; surpasses HBM-only at high concurrency | HBM-only leads at low concurrency but hits capacity walls and stalls batch size |

### Key Findings
- **Gains widen with longer contexts and shorter outputs**: SAC's peak throughput advantage over RDMA grows from 2.0× at 32K to 3.1× at 128K context. Across 1K–8K output lengths (Appendix D.2), shorter outputs—typical of agentic 100:1 prompt-to-output workloads—amplify SAC's advantage because RDMA's fixed full-prefetch "transmission tax" dominates total request latency.
- **GPU HBM-only fails to scale concurrency**: While HBM-only delivers higher throughput at low concurrency, its capacity ceiling caps batch size early; CXL disaggregation unlocks high-concurrency scaling at nearly local-DRAM speed.
- **Tail latency widens under heavy CXL load**: Appendix D.3 shows that as concurrency grows, the gap between p99 and mean TTFT/TBT widens faster on CXL than on local DRAM, reflecting nonlinear memory-side arbitration and switch contention.
- **Multi-device scaling narrows the gap to DRAM**: Adding just a second CXL device yields up to 14.2% higher throughput at 128K context, suggesting that wider CXL device pools can further close the remaining 9% gap to local DRAM.

## Highlights & Insights
- **Pinpointing the structural mismatch between sparse attention and RDMA pools**: Rather than arguing generically that CXL is faster than RDMA, the paper grounds the problem in concrete DeepSeek-V3.2 profiling (only 21% KV utilization at 128K context, 9.2 GB/request) and sparse retrieval latency curves (1.04–1.64× vs. 4.0–19.7× DRAM), showing that CXL shifts from a nice-to-have optimizer to an architectural necessity for sparse attention.
- **Conservative evaluation via an idealized RDMA loopback baseline**: Emulating the RDMA memory pool through ConnectX-7 loopback on local DRAM omits real cross-node network hops and cable propagation delays, making SAC's reported 2.1× throughput and 9.7× TTFT gains a conservative lower bound on production benefits.
- **Minimalist, zero-copy software stack**: Combining DAX `mmap`, `cudaHostRegister`, a locality-transparent layer-first layout, and vectorized `ld.global.b64`/`st.global.b64` kernels collapses a complex network-staged caching pipeline into direct GPU memory operations plus lightweight round-robin scheduling.
- **Transferability to next-generation sparse and heterogeneous workloads**: This memory-semantic, on-demand sparse fetch pattern generalizes directly to 1M-context hybrid sparse models like DeepSeek-V4 and GLM-5.1, as well as non-LLM workloads with fine-grained random memory access such as large-scale recommendation embedding tables.

## Limitations & Future Work
- **Single-model empirical scope**: Evaluation covers only AWQ 4-bit DeepSeek-V3.2; verifying behavior on GLM-5.1, DeepSeek-V4, different sparsity budgets (beyond $k=2048$), and non-MLA sparse architectures (e.g., sparse GQA) remains future work.
- **Lack of multi-host contention benchmarks and tail-latency mitigation**: Although the hardware topology supports up to 8 servers per CXL switch, experiments run on a single 8×H20 server with 2 CXL devices, leaving multi-node switch contention, cross-host coherency overhead, and the observed p99 tail-latency inflation under heavy concurrency unaddressed.
- **Underutilized memory hierarchy**: SAC currently offloads the full KV cache straight to CXL without orchestrating a three-tier HBM–local DRAM–CXL hierarchy; leveraging idle local DRAM for hot cross-layer caching or adaptive promotion could further reduce both average and tail latency.

## Related Work & Insights
- **vs Mooncake / LMCache (RDMA disaggregated KV pools)**: Both rely on CPU-staged RDMA pools to expand KV capacity and share prefixes across nodes via full prefetching before decoding. SAC replaces RDMA with CXL and switches to on-demand per-layer top-$k$ fetching, eliminating bandwidth saturation and TB-scale local DRAM waste for sparse models, though CXL's physical reach is currently confined to rack-scale switches rather than cluster-wide RDMA fabrics.
- **vs Beluga / TraCT (CXL KV cache systems for dense models)**: Beluga and TraCT also use CXL 2.0 switches and direct GPU access to bypass RDMA bounce buffers, but they treat KV caches as monolithic contiguous blocks transferred in bulk for dense attention. SAC integrates directly with SGLang's HiSparse runtime to serve dynamic, non-contiguous per-layer top-$k$ lookups at cache-line granularity, turning CXL from a faster bulk-transfer tier into a direct extension of the GPU memory hierarchy.
- **vs SGLang HiSparse (single-node hierarchical sparse inference)**: HiSparse breaks the single-node GPU HBM capacity wall by offloading cold KV entries to local host DRAM and swapping in top-$k$ entries via CUDA kernels. SAC builds directly on HiSparse's swap-in mechanism while extending the capacity tier to a shared, disaggregated CXL pool with shared-memory metadata, vectorized CXL kernels, and device-aware interleaving.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First system to align CXL's cache-line load/store semantics with runtime per-layer top-$k$ fetching in native sparse attention LLMs, addressing a sharp systems bottleneck.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluated end-to-end on real CXL 2.0 switch hardware integrated into SGLang with microbenchmarks, varying output lengths, tail latency, and hardware cost analysis, though limited to one model and a single compute host.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, clear architectural exposition, and well-documented hardware/software implementation details.
- Value: ⭐⭐⭐⭐⭐ Highly impactful systems blueprint for serving emerging native sparse attention models such as DeepSeek-V3.2/V4 and GLM-5.1 at scale.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention](cisa_retrofitting_dense_attention_models_with_chunk-indexed_sparse_attention.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2027\] LazyFlash: Forward-Dense, Backward-Sparse Attention for Accelerated Long-Context Fine-Tuning](lazyflash_forward-dense_backward-sparse_attention_for_accelerated_long-context_f.md)
- [\[ICLR 2026\] Attention Is All You Need for KV Cache in Diffusion LLMs](../../ICLR2026/llm_efficiency/attention_is_all_you_need_for_kv_cache_in_diffusion_llms.md)
- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)

</div>

<!-- RELATED:END -->
