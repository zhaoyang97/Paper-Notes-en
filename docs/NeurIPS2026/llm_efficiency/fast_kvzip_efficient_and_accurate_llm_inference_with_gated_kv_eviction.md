---
title: >-
  [Paper Note] Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction
description: >-
  [NeurIPS 2026][LLM Efficiency][KV Cache Compression] Fast KVzip introduces lightweight sink-attention gating to predict KV importance from hidden states with frozen LLM weights, achieving near-lossless inference while evicting up to 70% of KV cache.
tags:
  - NeurIPS 2026
  - LLM Efficiency
  - KV Cache Compression
  - Gated Eviction
  - Long Context Inference
date: 2026-10-30
content_hash: 3c9b5e6780296040
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction/) for clean math rendering, diagrams, and cross-venue search.

# Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction

**Conference**: NeurIPS 2026  
**arXiv**: [2601.17668](https://arxiv.org/abs/2601.17668)  
**OpenReview**: [https://openreview.net/forum?id=hbemMJsy3u](https://openreview.net/forum?id=hbemMJsy3u)  
**Area**: LLM Efficiency  
**Keywords**: KV cache compression, gated eviction, attention sinks, long-context inference, linear attention gating  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/fast_kvzip_efficient_and_accurate_llm_inference_with_gated_kv_eviction/)  

## TL;DR
Addressing the severe trade-off between compression overhead and fidelity in existing KV cache eviction methods, Fast KVzip introduces lightweight sink-attention gating modules trained with frozen base LLM weights to directly predict KV importance from hidden states, enabling up to 70% KV cache eviction across prefill and decoding with near-lossless accuracy and minimal runtime overhead.

## Background & Motivation
Transformer-based large language models have achieved remarkable success across extended-context reasoning and retrieval, yet their practical serving remains constrained by the memory wall of autoregressive generation. Because caching key-value (KV) representations is essential to bypass quadratic recomputations during decoding, the aggregate memory allocated for the KV cache grows linearly with context length, emerging as the primary bottleneck in long-sequence applications. While training-free heuristic eviction techniques—such as SnapKV and H2O—attempt to alleviate this footprint by dropping low-activity pairs based on accumulated attention scores, they inherently overfit the observed local queries and fail to retain vital tokens necessary for multi-turn or cross-document reasoning. Conversely, query-agnostic eviction paradigms like KVzip preserve strong compression fidelity by evaluating global context reconstruction, but they double the computational workload during the prefill phase, incurring prohibitive time-to-first-token (TTFT) latency for real-time deployments.

The underlying tension lies in forecasting which KV pairs will remain critical for distant future queries without paying the exorbitant runtime cost of context reconstruction. Traditional sparse heuristics operate solely on post-hoc observations and cannot anticipate complex inter-layer token contextualization; at the same time, end-to-end backpropagation over hundreds of thousands of tokens requires unsustainable GPU memory and risks destabilizing the base model's general linguistic capabilities.

Fast KVzip resolves this conflict through a key insight: the future utility of KV pairs is an intrinsic semantic property that can be directly decoded from layer-input hidden states without online context reconstruction. **Core idea: shift the heavy reconstruction workload into a one-time offline distillation phase by introducing lightweight, low-rank sink-attention gating modules that predict layer-wise KV importance directly from hidden states, thereby achieving up to 70% KV cache eviction during both prefill and decoding with negligible online latency and zero degradation of frozen model weights.**

## Method

### Overall Architecture
Fast KVzip augments standard Transformer attention layers with an independent, low-overhead gating branch while keeping all backbone model weights frozen. The eviction pipeline seamlessly supports both long-sequence chunked prefill and autoregressive decoding. During prefill, input tokens are ingested in 16K chunks; the gating modules evaluate hidden states to produce retention scores for each KV head, immediately discarding low-ranked historical pairs while guaranteeing the retention of recent local tokens. During autoregressive decoding, a compact hidden-state buffer of size 128 accumulates step representations, batching gate inferences into parallel CUDA kernel executions to reduce function call overhead and restrict gating latency to below 1% of the total forward pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input sequence or newly generated tokens"] --> B["Hidden state input h in R^D"]
    B --> C["Gating branch computation<br/>Low-rank sink attention predicts importance"]
    B --> D["Standard self-attention forward pass<br/>Compute Q, K, V projections"]
    C --> E["Dual-stage dynamic KV eviction<br/>Chunked prefill eviction / Decoding buffered batching"]
    D --> E
    E --> F["Retain critical KV pairs and local window<br/>Emit next token state with minimized memory footprint"]
```

### Key Designs

**1. Low-rank sink-attention gating architecture: lightweight parameters accurately modeling attention concentration and sink behaviors**

Conventional compression attempts utilizing simple linear projections or shallow MLPs frequently fail to capture competitive token dynamics across long contexts. Fast KVzip introduces an attention-inspired gating module tailored with explicit attention sinks. Given a hidden state $\mathbf{h} \in \mathbb{R}^D$ at layer $l$, the gate projects it into low-rank representations $\mathbf{k} \in \mathbb{R}^{H \times D'}$ and $\mathbf{q} \in \mathbb{R}^{G \times H \times D'}$ using linear projections followed by weighted normalization, where $H$ denotes the number of KV heads, $G$ is the grouped-query group size, and $D'=16$ represents a fraction of the primary head dimension. To emulate how standard attention distributes weight towards persistent anchor tokens, the module incorporates a layer-specific bank of learnable sink keys $\{\mathbf{k}_{\text{sink}}^r\}_{r=1}^S$ with $S=16$:

$$\mathbf{s} = \frac{1}{G} \sum_{j=1}^{G} \frac{\exp(\mathbf{q}_j^\top \mathbf{k})}{\exp(\mathbf{q}_j^\top \mathbf{k}) + \sum_{r=1}^S \exp(\mathbf{q}_j^\top \mathbf{k}_{\text{sink}}^r) + b_j}$$

Here, scalar bias $b_j \ge 0$ modulates head-level baseline importance. This formulation accurately models competitive attention decay and sink saturation without maintaining additional KV caches during inference, requiring merely 0.11 to 0.30 GB of storage across 8B-30B scale models.

**2. Gradient-free layer-wise distillation from reconstruction targets: eliminating domain overfitting and training-time memory spikes**

To avoid catastrophic GPU out-of-memory errors and base model capability regression caused by end-to-end backpropagation across ultra-long sequences, Fast KVzip proposes a layer-independent distillation scheme relying exclusively on forward passes. Rather than training on task-specific question-answering pairs or next-token objectives, the system samples a minimal 1M token corpus from general pretraining text (FineWeb-Edu). It precomputes target scores corresponding to the maximum attention score each KV pair receives during full context reconstruction. Each layer's gate is optimized independently using stochastic gradient descent under a binary cross-entropy objective. Because reconstruction targets enforce the preservation of globally contextualized semantic anchors, the resulting gating modules generalize robustly across diverse downstream tasks while requiring under 1 GPU hour of training on a single NVIDIA H100 for a 14B model.

**3. Dual-stage execution with parallelized decoding buffers: mitigating I/O call overhead while preserving recency bias**

At deployment time, the method incorporates chunked prefill (16K chunk size) coupled with immediate KV eviction, retaining the most recent 4K tokens in a protected sliding window to respect natural recency bias while bounding peak memory. During autoregressive decoding, invoking gating computations at every sequential token step would induce massive kernel invocation and memory-bus overhead, yielding a 30% to 60% latency penalty. Fast KVzip resolves this implementation bottleneck by introducing a token buffer of length 128. Hidden states are logged until the buffer saturates, triggering batched gate calculations and parallel KV eviction alongside a preserved 128-token local attention window. This engineering amortizes eviction latency to roughly 1% of the model's decoding runtime.

## Key Experimental Results

### Main Results
Evaluation spans multi-query long-context benchmarks (SCBench with 9 tasks, OpenAI MRCR up to 170K context), synthetic key-value retrieval (RULER-4K), and decoding-intensive mathematical reasoning (AIME24 across 32K token budgets, MATH), benchmarked over Qwen2.5-1M, Qwen3, dynamic FP8 quantization, and Gemma3-12B.

| Model & Benchmark Setup | Evaluation Metric | Fast KVzip (30% Budget) | KVzip (30% Budget) | SnapKV (30% Budget) | Full Cache (100% Memory) | Relative Retained |
|-------------------------|-------------------|-------------------------|--------------------|---------------------|--------------------------|-------------------|
| Qwen2.5-7B-1M (SCBench Overall) | Normalized Benchmark Accuracy (%) | 99.4 | 99.8 | 84.2 | 100.0 | Near-lossless retention |
| Qwen3-8B (RULER-4K Benchmark) | Aggregate Retrieval Score (%) | 96.2 | 96.5 | 78.4 | 97.1 | -0.9% (Negligible delta) |
| Qwen3-14B (AIME24 Reasoning 32K) | Math Problem Accuracy (%) | 74.8 | 75.1 | 58.2 | 75.3 | Outperforms early-stopping by >20% |
| Qwen2.5-14B (170K Prefill Peak Memory) | Peak Prefill Memory (GB) | 26.4 | 54.2 | 28.1 | 68.7 | 61.6% peak memory reduction |

### Ablation Study
The ablation investigates the choice of distillation supervision, input feature representations, gating architectures, and local window components.

| Architectural Configuration | SCBench Key Retrieval (%) | SQuAD QA Accuracy (%) | Computational & Training Impact |
|-----------------------------|---------------------------|----------------------|---------------------------------|
| Fast KVzip Full Model (Sink-Attn + Reconstruction) | 98.6 | 88.4 | Baseline setup, converged in 0.59 H100 GPU hours |
| Target swapped to Next-Token Prediction | 81.2 | 82.5 | Scattered attention patterns, degrades global anchors |
| Target swapped to QA Instruction Fine-Tuning | 64.5 | 87.9 | Severe task overfitting, retrieval performance collapses |
| Gate input changed to Key States (with RoPE) | 73.1 | 81.0 | Positional encodings disrupt semantic importance signals |
| Gate network degraded to 2-layer SwiGLU MLP | 85.3 | 86.2 | Lacks sink denominator competition, retrieval suffers |
| Gate network degraded to Single-layer Linear | 71.4 | 82.1 | Insufficient capacity to model complex inter-head sparsity |

### Key Findings
- **Reconstruction targets provide task-agnostic generalization**: Gates supervised via 1M tokens of context reconstruction transfer effortlessly to complex mathematical reasoning and code understanding, whereas supervision from QA pairs or next-token loss exhibits catastrophic cross-domain degradation.
- **Hidden states strictly outperform Key states**: Key vectors carry position-encoded rotations (RoPE) that conflate relative token distance with semantic importance; hidden states preserve pure contextualized representations that decouple cleanly from position.
- **Natural head-wise sparsity stratification**: Across attention heads, earlier network layers exhibit extreme sparsity (up to 50% of heads retain under 5% of tokens, preserving almost exclusively punctuation anchors), whereas deeper layers require dense, uniform retention budgets to maintain reasoning synthesis.

## Highlights & Insights
- **Decoupling heavy reconstruction into offline feed-forward distillation**: By shifting the quadratic search for critical KV pairs from test-time execution to an offline regression task over hidden states, Fast KVzip maintains KVzip's accuracy while eliminating its double-prefill latency bottleneck.
- **Learnable sink keys unify attention competition and streaming windows**: Combining explicit sink vectors in the gate's denominator with a local sliding window successfully handles both persistent anchor tokens and local syntax flow without requiring complex heuristics.
- **Drop-in versatility across quantization and hybrid attention**: Requiring no manual hyperparameter searches ($S=16, D'=16$ universal across all models), Fast KVzip functions natively on Qwen3-8B dynamic FP8 quantization and compresses global heads within Gemma3-12B's sliding-window hybrid attention.

## Limitations & Future Work
- **Independent layer-wise optimization lacks inter-layer coordination**: The current training strategy independently optimizes gates per layer; formulating a dynamic, cross-layer memory allocation mechanism could yield higher global compression efficiency.
- **Hardware-kernel co-design for extreme throughput**: While the 128-token hidden buffer curtails sequential decoding overhead, deploying under enterprise multi-tenant serving requires native custom Triton or FlashDecoding kernel integration.
- **Pretraining-time gating co-design**: Extending gating modules into pretraining could facilitate hybrid computational schedules, uniting computation-skipping (MoD) and storage-eviction (Fast KVzip) in a unified paradigm.

## Related Work & Insights
- **vs KVzip**: KVzip achieves superior retention by executing full-sequence context reconstruction at runtime, doubling prefill time; Fast KVzip distills this mechanism into low-rank gates, removing all online reconstruction overhead.
- **vs SnapKV / H2O**: Heuristic methods rely on accumulated attention scores observed on past context, failing on multi-query and reasoning tasks; Fast KVzip leverages data-driven gate predictions that remain query-agnostic.
- **vs TrimKV / DMS**: TrimKV trains retention gates using task-specific datasets (e.g., math reasoning) with end-to-end objectives, deteriorating on general prefill tasks; Fast KVzip uses a single 1M general-token dataset and reconstruction distillation to guarantee task-agnostic robustness.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegantly adapts sink-attention principles to offline distillation of KV importance, bridging the gap between heuristic speed and reconstruction fidelity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated across 170K long-context benchmarks, FP8 quantization, hybrid attention, and 32K mathematical reasoning chains.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear design justifications with exhaustive ablations across inputs, targets, and gating architectures.
- Value: ⭐⭐⭐⭐⭐ Highly practical, drop-in KV cache eviction solution ready for large-scale production serving with minimal GPU training overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Reformulating KV Cache Eviction Problem for Long-Context LLM Inference](https://en.papernotes.org/NeurIPS2026/llm_efficiency/reformulating_kv_cache_eviction_problem_for_long-context_llm_inference/)
- [\[ICLR 2026\] DefensiveKV: Taming the Fragility of KV Cache Eviction in LLM Inference](../../ICLR2026/llm_efficiency/defensivekv_taming_the_fragility_of_kv_cache_eviction_in_llm_inference.md)
- [\[ICLR 2026\] FreeKV: Boosting KV Cache Retrieval for Efficient LLM Inference](../../ICLR2026/llm_efficiency/freekv_boosting_kv_cache_retrieval_for_efficient_llm_inference.md)
- [\[ICLR 2026\] QuoKA: Query-Oriented KV Selection for Efficient LLM Prefill](../../ICLR2026/llm_efficiency/quoka_query-oriented_kv_selection_for_efficient_llm_prefill.md)
- [\[NeurIPS 2026\] TokenRouter: Efficient Serving System for Token-Level LLM Routing](https://en.papernotes.org/NeurIPS2026/llm_efficiency/tokenrouter_efficient_serving_system_for_token-level_llm_routing/)

</div>

<!-- RELATED:END -->
