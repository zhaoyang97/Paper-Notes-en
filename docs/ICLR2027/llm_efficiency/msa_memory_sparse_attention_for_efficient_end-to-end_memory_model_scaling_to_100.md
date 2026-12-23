---
title: >-
  [Paper Note] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens
description: >-
  [ICLR 2027][LLM Efficiency][Memory Sparse Attention] MSA introduces upper-layer document-level sparse routing, chunk-wise KV compression, parallel document-wise RoPE, and Memory Parallel inference to scale end-to-end LLM memory to 100M tokens on 2xA800 GPUs with <9% degradation.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Memory Sparse Attention
  - Long-Context Scaling
  - KV Cache Compression
date: 2026-12-19
content_hash: 66978d96798d4729
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/) for clean math rendering, diagrams, and cross-venue search.

# MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens

**Conference**: ICLR 2027  
**arXiv**: [2603.23516](https://arxiv.org/abs/2603.23516)  
**Area**: LLM Efficiency  
**Keywords**: Memory Sparse Attention, Ultra-Long Context, KV Cache Compression, Document-Wise RoPE, Multi-Hop Reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/](https://en.papernotes.org/ICLR2027/llm_efficiency/msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100/)  

## TL;DR
This paper introduces Memory Sparse Attention (MSA), an end-to-end trainable latent memory framework combining upper-layer document-level sparse routing, chunk-wise KV compression, document-wise RoPE, and a tiered Memory Parallel inference engine to scale LLM memory linearly to 100M tokens on 2×A800 GPUs with under 9% degradation from 16K to 100M tokens.

## Background & Motivation
Cognitive science estimates the functional capacity of human long-term memory at roughly $10^9$ bits, which corresponds to 200M–300M tokens at 3–5 bits of semantic density per token. By contrast, even frontier long-context large language models (LLMs) rarely exceed an effective context window of 128K to 1M tokens due to quadratic attention costs and severe positional degradation. Existing long-term memory approaches fall into three paradigms, each hitting a distinct wall: parameter-based memory (such as LoRA, continual pretraining, or test-time training like Titans) achieves deep semantic integration but suffers from catastrophic forgetting and poor capacity scaling; external storage-based memory (such as RAG and MemAgent) scales naturally to massive corpora yet relies on model-agnostic text or vector retrieval that breaks end-to-end differentiability and misaligns retrieval with internal reasoning; and latent state-based memory faces a rigid capacity-versus-precision trade-off, where explicit KV methods (e.g., DSA, MemGen) cannot afford 100M-token compute/memory while fixed-state linear attention models (e.g., RWKV, DeltaNet) suffer lossy compression and forgetting at extreme lengths.

The underlying tension is that high-fidelity intrinsic memory remains trapped within bounded context windows or fixed-size recurrent states, whereas infinitely scalable external memory cannot be jointly optimized in the model's native representation space. Bridging the gap to human-scale memory without catastrophic forgetting—and while training only on practical 64K contexts—requires decoupling total memory capacity from active reasoning length and moving sparse retrieval directly into the attention layers.

This paper's angle is to embed differentiable, document-level sparse routing and chunk-compressed KV caching into the upper half of a standard Transformer decoder, unifying retrieval and generation during training while decoupling offline document encoding from online query serving. **Core idea: combine chunk-wise mean-pooled KV and routing-key compression, parallel document-wise RoPE with offset global RoPE, tiered GPU/CPU Memory Parallel serving, and adaptive Memory Interleave multi-hop retrieval to build an $\mathcal{O}(L)$-complexity end-to-end memory model that scales reliably to 100M tokens.**

## Method

### Overall Architecture
Built on a standard Transformer decoder backbone (`Qwen3-4B-Instruct-2507`), MSA transforms a massive document corpus into an intrinsic, retrievable latent memory bank. During offline pre-computation, each document is encoded independently with local positional indices and compressed via chunk-wise mean pooling into compact content KVs and specialized routing keys. At query time, upper-layer attention heads score the query's routing representation against cached routing keys to select the Top-$k$ documents, assemble a compact sparse context by prepending the selected compressed KVs to the local query cache, and autoregressively generate either document IDs (for iterative multi-hop expansion via Memory Interleave) or the final answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Massive Document Bank + User Query"] --> B["Parallel Document-Wise RoPE & Offset Global RoPE<br/>Docs reset at pos 0; query offset by k"]
    B --> C["Document-Level Sparse Routing & Chunk-Wise KV Compression<br/>Upper-layer Router Q/K cosine scoring for Top-k"]
    C --> D["Tiered Storage & Memory Parallel Inference Engine<br/>GPU-resident routing keys + CPU-offloaded content KVs"]
    D --> E["Adaptive Memory Interleave for Multi-Hop Reasoning<br/>Generate doc IDs → append raw text to query"]
    E -->|More evidence needed| C
    E -->|Evidence sufficient| F["Sparse Autoregressive Answer Generation"]
```

### Key Designs

**1. Document-Level Sparse Routing & Chunk-Wise KV Compression: linear-cost retrieval inside native attention space**

Dense self-attention over millions of tokens is computationally infeasible, while external dense retrievers optimize an embedding space disconnected from the generator. MSA retains the backbone's standard Key and Value projections while adding lightweight Router K and Router Q projectors to produce dedicated routing representations. To shrink both storage and lookup cost, every document is split into fixed-length chunks ($P = 64$ tokens) and mean-pooled into compressed matrices $\bar{K}$, $\bar{V}$, and $\bar{K}^R$. Given a query, MSA computes cosine similarity between each query token's routing vector and every compressed document-chunk routing key, averaging across attention heads and taking the maximum over query tokens to obtain the chunk relevance score:

$$S_{ij}=\max_{\text{token }t}\Big(\underset{\text{head }h}{\text{mean}}\big(\cos((Q^{R}_{q,h})_{t},\bar{K}^{R}_{ij,h})\big)\Big)$$

Each document's score is the maximum across its constituent chunks, $s_i = \max_j S_{ij}$, and the router selects the Top-$k$ documents ($k = 16$). Only those selected compressed KVs are prepended to the query's local KV cache for autoregressive attention. Crucially, empirical analysis shows that lower Transformer layers lack the high-level semantic abstraction needed for accurate routing; therefore, MSA activates sparse routing and memory integration exclusively in the **latter half** of the layers, while lower layers continue independent document processing for representation alignment and restrict generation to local context.

**2. Parallel Document-Wise RoPE & Offset Global RoPE: eliminating train-on-short, infer-on-long positional shift**

Standard global positional encodings assign monotonically increasing indices across concatenated documents, causing severe out-of-distribution position shifts when a model trained on 64K tokens is evaluated on tens of millions of tokens. MSA assigns independent RoPE position IDs starting from 0 to every document in the memory bank, completely decoupling intra-document positional semantics from the total corpus size.

To preserve causal ordering for the active context (the user query and generated response), MSA applies Global RoPE with a fixed offset starting at position $k$ (matching the Top-$k$ retrieved compressed memories). This hybrid positioning allows the model to treat the query as a logical continuation of the retrieved evidence while extrapolating smoothly from 64K training windows to 100M-token memory banks.

**3. Tiered Storage & Memory Parallel Inference Engine: fitting 100M-token serving onto 2×A800 GPUs**

Even with $P = 64$ chunk pooling, storing all compressed caches $(\bar{K}, \bar{V}, \bar{K}^R)$ for 100M tokens across 18 MSA layers (8 heads, head dimension 128, BF16) requires roughly 169 GB—exceeding the combined 160 GB VRAM of a 2×A800 node before even loading model weights. MSA exploits an operational asymmetry: retrieval only touches the routing keys $\bar{K}^R$ (~56 GB), whereas the bulk content matrices $(\bar{K}, \bar{V})$ are needed only for the Top-$k$ winners. The engine therefore shards $\bar{K}^R$ across GPU VRAM for low-latency scoring while offloading $(\bar{K}, \bar{V})$ to host CPU DRAM and asynchronously fetching only the selected Top-$k$ entries back to GPU.

Because the 4B backbone is compact, Memory Parallel replicates full model weights on each GPU to avoid decoding communication overhead. Query hidden states are broadcast across GPUs, each GPU runs tiled matrix multiplication against its local routing-key shard to prevent OOM spikes, and global reduction yields the Top-$k$ indices. Combined with one-time offline document encoding ($\mathcal{O}(LG)$, amortized across all queries), online per-query complexity is dominated by $\mathcal{O}(ML/P)$ routing plus length-independent sparse generation $\mathcal{O}(T \cdot (M + kG/P)^2)$, achieving strict linear $\mathcal{O}(L)$ inference complexity.

**4. Adaptive Memory Interleave for Multi-Hop Reasoning: iterative evidence chaining with raw-text grounding**

Single-shot retrieval struggles on compositional multi-hop questions where intermediate entities must be uncovered before searching for downstream facts, and mean-pooled KVs alone can blur fine-grained factual details. MSA introduces an adaptive Memory Interleave loop that alternates between Generative Retrieval and Context Expansion: after loading the memory bank cache, the model autoregressively generates an adaptive number of relevant document IDs terminated by a special delimiter, fetches the corresponding **original document texts**, and appends them to the query for the next routing round.

This cycle repeats adaptively until the model determines that accumulated evidence is sufficient, at which point it transitions seamlessly to generating the final answer. During training, multi-hop chains are decomposed into single-step samples conditioned on either the initial query or partially retrieved document context and sampled randomly, teaching the model both initial localization and iterative evidence refinement.

### Loss & Training
MSA is trained via continual pretraining (CPT) followed by two-stage curriculum SFT. In CPT, the model is trained on a deduplicated 158.95B-token corpus (17.9M queries across scientific, QA, news, and code domains) on a Generative Retrieval objective—autoregressively outputting relevant document IDs. Alongside the standard language modeling loss $\mathcal{L}_{\text{LLM}}$, each MSA layer receives a supervised contrastive auxiliary loss $\mathcal{L}_{\text{aux}}$ separating positive document scores $s_i^+$ from negative document scores $s_{i,j}^-$ with temperature $\tau$:

$$\mathcal{L}_{\text{aux}}=-\frac{1}{|\mathcal{P}|}\sum_{i=1}^{|\mathcal{P}|}\log\frac{\exp(s_{i}^{+}/\tau)}{\exp(s_{i}^{+}/\tau)+\sum_{j=1}^{|\mathcal{N}|}\exp(s_{i,j}^{-}/\tau)}$$

CPT uses a two-phase schedule to stabilize the randomly initialized routers: a warm-up phase emphasizing router alignment ($\mathcal{L} = 0.1\mathcal{L}_{\text{LLM}} + \mathcal{L}_{\text{aux}}$, learning rate $1\text{e-}4$), followed by the main phase annealed to $6\text{e-}6$ with $\mathcal{L} = \mathcal{L}_{\text{LLM}} + 0.1\mathcal{L}_{\text{aux}}$. Post-training applies two-stage curriculum SFT on QA tasks: Stage 1 (`MSA-S1`) trains on large-scale 8K-context data to build core reasoning and instruction following, while Stage 2 (`MSA-S2`) filters low-quality samples and extends the memory context from 8K to 64K tokens to strengthen extreme-length extrapolation.

## Key Experimental Results

### Main Results
Evaluated across nine QA benchmarks spanning single-hop, multi-hop, and long-document memory banks (277K to 10M tokens, scored 0–5 by an LLM judge), the 4B MSA model (`@adaptive` retrieval) is compared against same-backbone RAG baselines and frontier-scale SOTA RAG pipelines (reporting each baseline's strongest score across R@1/R@5/R@10):

| Dataset (Memory Size) | Qwen3-4B RAG (Best) | Qwen3-4B RR (Best) | HippoRAG2 (Best) | KaLMv2+Qwen3-235B RR (Best) | KaLMv2+Llama3.3 RR (Best) | MSA (Ours, 4B) |
|---|---|---|---|---|---|---|
| MS MARCO v1 (7.34M) | 3.011 | 3.032 | 3.019 | 3.020 | 2.955 | **4.141** |
| Natural Questions (1.47M) | 3.452 | 3.494 | 3.389 | 3.645 | **3.756** | 3.545 |
| DuReader (277K) | 3.726 | 3.848 | 3.485 | 3.973 | 3.967 | **4.155** |
| TriviaQA (10M) | 4.414 | 4.391 | 4.430 | 4.555 | **4.703** | 4.621 |
| NarrativeQA (538K) | 2.860 | **3.638** | 2.655 | 3.427 | 3.317 | 3.395 |
| PopQA (1.18M) | 3.299 | 3.315 | 3.249 | 3.380 | 3.384 | **3.433** |
| 2WikiMultiHopQA (722K) | 3.136 | 3.159 | 3.330 | 3.583 | 3.541 | **4.280** |
| HotpotQA (1.35M) | 3.787 | 4.022 | 3.970 | 4.194 | **4.203** | 4.061 |
| MuSiQue (1.41M) | 1.928 | 1.965 | 2.095 | 2.605 | **2.614** | 2.211 |
| **9-Benchmark Avg** | 3.242 | 3.372 | 3.275 | 3.580 | 3.568 | **3.760** |

On RULER Needle-In-A-Haystack (32K to 1M tokens), MSA drops only 3.93 percentage points from 98.77% (32K) to **94.84%** (1M). In contrast, the unmodified `Qwen3-4B-Instruct` backbone collapses to 48.16% at 256K and 24.69% at 1M; hybrid linear-attention `Qwen3-Next-80B-A3B` falls to 80.78% at 1M; and external-memory `RL-MemoryAgent-14B` drops 5.76 points from 98.42% to 92.66%. On the 16K-to-100M MS MARCO scaling test, MSA declines gently from 4.023 to 3.669—only **8.8%** degradation (<9%) across four orders of magnitude.

### Ablation Study
Ablating core components from `MSA-S1` and comparing against the two-stage 64K curriculum model `MSA-S2` across four QA benchmarks (0–5 LLM judge scale):

| Config | Average | MS MARCO v1 | Natural Questions | DuReader | HotpotQA | Note |
|---|---|---|---|---|---|---|
| MSA-S2 (Full) | **3.976** | **4.141** | **3.545** | **4.155** | **4.061** | Full 64K curriculum SFT; +7.6% avg and +29.5% on MS MARCO vs S1 |
| MSA-S1 (Full) | 3.694 | 3.197 | 3.493 | 4.064 | 4.020 | Stage-1 8K SFT baseline |
| w/o memory interleave | 3.497 | 3.175 | 3.485 | 4.076 | 3.250 | -5.3% avg; -19.2% on multi-hop HotpotQA |
| w/o continual pre-training | 2.537 | 2.267 | 2.448 | 3.144 | 2.289 | -31.3% avg; -43.1% on HotpotQA without CPT & router supervision |
| w/o original text | 2.325 | 2.625 | 2.190 | 2.186 | 2.297 | -37.1% avg; -46.2% on DuReader without raw-text grounding |

### Key Findings
- **Raw-text grounding and continual pretraining carry the largest weight**: Disabling original text loading after document ID generation causes the steepest drop (-37.1% overall, -46.2% on DuReader), showing that $P = 64$ pooled KVs excel at localization while fine-grained synthesis still needs verbatim text. Removing CPT and $\mathcal{L}_{\text{aux}}$ cuts average score by 31.3% (-43.1% on HotpotQA) as early routing errors compound across multi-hop steps.
- **Curriculum context expansion unlocks extreme-scale extrapolation**: Extending SFT memory length from 8K (`MSA-S1`) to 64K (`MSA-S2`) with data cleaning yields a 29.5% jump on the 7.34M-token MS MARCO benchmark versus only 2.2% on the smaller 277K DuReader, confirming that longer training memory windows directly improve massive-scale extrapolation.
- **A 4B native memory model beats 235B RAG on average, though backbone reasoning capacity still matters**: MSA (3.760) outperforms the best same-backbone RAG by 11.5%–16.0% and best-of-breed 235B/70B RAG by 5.0%–10.7%. However, it trails `KaLMv2+Qwen3-235B` by 16.5% on MuSiQue (2.211 vs 2.647), where deep compositional reasoning favors vastly larger generator parameters.

## Highlights & Insights
- **Asymmetric GPU/CPU tiering makes 100M-token inference practical**: Separating GPU-resident routing keys (56 GB) from CPU-offloaded content KVs turns a 169 GB cache into a system that runs on two A800 GPUs without sacrificing retrieval fidelity.
- **Compressed latent localization paired with on-demand raw text balances speed and fidelity**: Rather than forcing heavily mean-pooled KVs to preserve every fine detail, MSA uses them to route and generate document IDs before injecting raw text—a pattern directly transferable to long-video frame memory or repository-scale coding agents.
- **Selective upper-layer routing with document-reset RoPE is clean and effective**: Restricting sparse routing to the semantically mature upper half of layers while resetting per-document RoPE positions halves routing overhead and enables 64K-to-100M extrapolation with <9% decay.

## Limitations & Future Work
- **Tightly coupled cross-document dependencies**: As the authors acknowledge, independent document encoding struggles when evidence is tightly interlinked across multiple sources; Memory Interleave mitigates this partially, but more principled mechanisms for preserving cross-document structure are still needed.
- **Missing latency/throughput benchmarks and single-backbone scope**: Experiments only evaluate a 4B backbone (leaving larger-scale reasoning gaps like MuSiQue open) and rely solely on an LLM judge for QA without reporting exact-match/F1 metrics or measured wall-clock serving latency (TTFT and decode throughput) at 100M tokens.
- **Static corpus assumption**: Offline pre-encoding works well for fixed document banks, but handling streaming updates, conflicting facts, or single ultra-long documents spanning hundreds of thousands of tokens remains unexplored.

## Related Work & Insights
- **vs Standard RAG & HippoRAG2**: External RAG decouples model-agnostic retrievers/rerankers from the generator and relies on fixed top-$k$ heuristics; MSA integrates differentiable routing directly into attention layers with adaptive retrieval depth, beating both same-backbone and 235B RAG on average at the cost of 158.95B-token continual pretraining.
- **vs Linear Attention (RWKV / DeltaNet) & Test-Time Training (Titans)**: Recurrent fixed-size states compress history lossily and forget at extreme lengths; MSA preserves an expandable chunk-compressed KV bank with $\mathcal{O}(L)$ lookup, outperforming hybrid linear-attention `Qwen3-Next-80B-A3B` on 1M RULER NIAH (94.84% vs 80.78%) while requiring linear DRAM/VRAM storage.
- **vs Memory³ & MemAgent**: Memory³ caches KV pairs externally but still retrieves with model-agnostic embeddings, while RL-based MemAgent degrades faster on 1M NIAH (92.66% vs 94.84%); MSA aligns routing keys and generation inside one native latent space.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively combines upper-layer sparse routing, document-wise RoPE, tiered Memory Parallel serving, and interleaved raw-text retrieval into a 100M-token end-to-end memory architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 9 QA benchmarks, 1M RULER NIAH, 100M scaling curves, and ablations, though missing wall-clock latency numbers and larger backbone scaling.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, clean complexity analysis, and informative ablations, with only minor omissions in training hyperparameters (e.g., $\tau$ and exact layer split details).
- Value: ⭐⭐⭐⭐⭐ Offers a concrete algorithmic and systems blueprint for breaking the 1M-token barrier on commodity 2×A800 hardware, with high relevance to lifelong agents and large-corpus QA.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)
- [\[ICLR 2026\] The End of Manual Decoding: Towards Truly End-to-End Language Models](../../ICLR2026/llm_efficiency/the_end_of_manual_decoding_towards_truly_end-to-end_language_models.md)
- [\[ICLR 2027\] MELINOE: Fine-Tuning Enables Memory-Efficient Inference for Mixture-of-Experts Models](melinoe_fine-tuning_enables_memory-efficient_inference_for_mixture-of-experts_mo.md)
- [\[NeurIPS 2026\] SAS: Simple Attention Sparsification via End-to-End Optimization of Context Ranking](../../NeurIPS2026/llm_efficiency/sas_simple_attention_sparsification_via_end-to-end_optimization_of_context_ranki.md)

</div>

<!-- RELATED:END -->
