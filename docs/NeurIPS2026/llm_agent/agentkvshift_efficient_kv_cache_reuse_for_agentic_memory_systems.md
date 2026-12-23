---
date: 2026-10-29
content_hash: f94786e06cdeda7c
description: '[NeurIPS 2026][LLM Agent][Agentic Memory Systems] AgentKVShift introduces
  a training-free, probe-guided chunk-level residual mean-shift correction that repairs
  unrefreshed KV cache entries for structured agentic memory, reaching near full-recompute
  accuracy with only 10%–30% refresh budget and achieving 2–3.5× prefill speedups.'
tags:
- NeurIPS 2026
- LLM Agent
- Agentic Memory Systems
- KV Cache Reuse
- Residual Correction
- Prefill Acceleration
- Context Drift
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agentkvshift_efficient_kv_cache_reuse_for_agentic_memory_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agentkvshift_efficient_kv_cache_reuse_for_agentic_memory_systems/) for clean math rendering, diagrams, and cross-venue search.

# AgentKVShift: Efficient KV Cache Reuse for Agentic Memory Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2607.21604](https://arxiv.org/abs/2607.21604)  
**OpenReview**: [https://openreview.net/forum?id=5uRXWGrFvm](https://openreview.net/forum?id=5uRXWGrFvm)  
**Paper**: [https://arxiv.org/abs/2607.21604](https://arxiv.org/abs/2607.21604)  
**Code**: [https://github.com/agiresearch/a-mem](https://github.com/agiresearch/a-mem)  
**Area**: LLM Agent  
**Keywords**: Agentic Memory Systems, KV Cache Reuse, Residual Correction, Prefill Acceleration, Context Drift  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agentkvshift_efficient_kv_cache_reuse_for_agentic_memory_systems/](https://en.papernotes.org/NeurIPS2026/llm_agent/agentkvshift_efficient_kv_cache_reuse_for_agentic_memory_systems/)  

## TL;DR
AgentKVShift introduces a training-free, probe-guided chunk-level residual mean-shift correction that repairs unrefreshed KV cache entries for structured agentic memory, reaching near full-recompute accuracy with only 10%–30% refresh budget and achieving 2–3.5× prefill speedups.

## Background & Motivation
Memory-augmented LLM agents, ranging from interactive personal assistants to long-horizon software engineering agents, depend critically on memory systems that selectively retain, organize, and retrieve information across hundreds of conversational turns. While early systems adopted standard Retrieval-Augmented Generation (RAG) by fetching raw text passages, modern agentic memory systems (such as Zettelkasten-style A-Mem or graph-structured LiCoMemory) actively distill dialogue into structured memory units enriched with LLM-generated metadata, including summaries, keywords, entities, and relational tags. Crucially, downstream generation relies heavily on the model attending directly to this curated metadata rather than scattered raw tokens.

However, incorporating dynamic memory retrieval introduces an onerous prefill computation bottleneck during inference serving. Each retrieved memory chunk was initially encoded when first observed; when retrieved later under a modified conversational history, instruction prefix, or user query, its Key-Value (KV) contextual representations experience severe representation drift. Standard serving engines are therefore forced to fully re-encode all retrieved memory units, causing prefill latency to dominate execution time. Existing training-free KV reuse approaches like CacheBlend and ProphetKV attempt to alleviate this by selecting a small subset of divergent or query-relevant tokens for recomputation. While effective on raw RAG passages, these token-selection techniques degrade sharply when deployed on structured agentic memories across 3B to 32B model scales and diverse model families.

The root cause of this failure lies in the structural discrepancy of the reuse residual: rather than localized token-wise noise, the KV representation drift of structured memory units is dominated by a systematic, chunk-wide semantic shift. Existing methods recompute selected tokens while leaving the remaining 80%–90% of the cache stale, thereby retaining the common bias. **Core idea: decompose the per-memory KV reuse residual into a shared chunk-level offset plus small token-wise fluctuations, estimate this offset using a minimal probe token set across layers, and apply a weighted mean-shift correction to all unrefreshed tokens, turning the refresh budget into a global restorative signal.**

## Method

### Overall Architecture
AgentKVShift operates independently on each retrieved memory chunk without requiring model retraining or offline fine-tuning. At the first transformer checkpoint layer ($\ell_c = 1$), the framework computes the divergence between cached and fresh KV states for each token, selects a top-$b$ probe set for Key and Value, and assigns per-token clipping weights based on initial sensitivity. During subsequent forward layers, only the selected probe tokens are recomputed to obtain fresh KV activations. The probe residuals provide an unbiased sample estimate of the chunk-level mean shift, which is then broadcast to all unrefreshed tokens via a weighted vector addition, synthesizing updated KV states that faithfully mirror full recomputation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Retrieved Memory Chunks & Dynamic Context"] --> B["Check-Layer Probe Selection & Weight Initialization<br/>Evaluate layer-1 divergence to pick Top-b probe tokens"]
    B --> C["Layer-Wise Fresh Probe Recomputation & Residual Estimation<br/>Recompute probe tokens to capture chunk-level shared offset"]
    C --> D["Weighted Mean-Shift Broadcast Correction<br/>Direct pass for probes + weighted shift for unrefreshed tokens"]
    D --> E["Corrected Attention Outputs & Generated Response"]
```

### Key Designs

**1. Check-Layer Probe Selection & Weight Initialization: Identifying Salient Tokens Once**
To avoid incurring iterative token-selection overhead at every transformer layer, the system evaluates token-level divergence once at a single checkpoint layer $\ell_c = 1$. For a retrieved memory chunk $C$ containing $n$ tokens, the Euclidean divergence between cached states and fresh states is computed for both keys and values:
$$d_{K,j}^{\ell_c} = \|K_{j,\text{fresh}}^{\ell_c} - K_{j,\text{reuse}}^{\ell_c}\|_2, \quad d_{V,j}^{\ell_c} = \|V_{j,\text{fresh}}^{\ell_c} - V_{j,\text{reuse}}^{\ell_c}\|_2$$
Given a target recompute budget ratio $r$, the probe budget is set to $b = \lceil r \cdot n \rceil$. The indices corresponding to the largest $b$ deviations form the probe sets $S_C^K$ and $S_C^V$. Furthermore, sensitivity weights are initialized as $w_{K,j} = \min(d_{K,j}^{\ell_c}, 1)$ and $w_{V,j} = \min(d_{V,j}^{\ell_c}, 1)$. These probe sets and token weights remain fixed across all subsequent layers, preventing GPU-host synchronization bottlenecks during generation.

**2. Layer-Wise Fresh Probe Recomputation & Residual Estimation: Capturing Shared Offsets with Minimal Budget**
Per-memory singular value decomposition (SVD) reveals that the KV reuse residual matrix across layers is heavily concentrated along its principal singular mode; centering each row around its chunk mean removes the dominant mode. This confirms the modeling assumption $r_i = \mu + \xi_i$, where $\mu$ denotes a shared chunk-level offset and $\xi_i$ represents zero-mean sub-Gaussian fluctuations. At each layer $\ell \in [1, L]$, the forward pass recomputes fresh KV projections exclusively for the probe union $S_C^K \cup S_C^V$. The layer-specific shared mean offset is estimated directly from probe sample residuals:
$$\hat{\mu}_{K,C}^\ell = \frac{1}{|S_C^K|} \sum_{j \in S_C^K} (K_{j,\text{fresh}}^\ell - K_{j,\text{reuse}}^\ell), \quad \hat{\mu}_{V,C}^\ell = \frac{1}{|S_C^V|} \sum_{j \in S_C^V} (V_{j,\text{fresh}}^\ell - V_{j,\text{reuse}}^\ell)$$
Even though probe token coordinates are static, the estimated offsets $\hat{\mu}_{K,C}^\ell$ and $\hat{\mu}_{V,C}^\ell$ adapt dynamically to depth-dependent representation drift.

**3. Weighted Mean-Shift Broadcast Correction: Revitalizing Unrefreshed Tokens**
Rather than abandoning unrefreshed tokens in a stale state, AgentKVShift applies the estimated chunk-level offset vector to adjust their cached representations through an element-wise weighted update:
$$K_{j,\text{corr}}^\ell = \begin{cases} K_{j,\text{fresh}}^\ell, & j \in S_C^K \\ K_{j,\text{reuse}}^\ell + w_{K,j} \hat{\mu}_{K,C}^\ell, & j \notin S_C^K \end{cases}, \quad V_{j,\text{corr}}^\ell = \begin{cases} V_{j,\text{fresh}}^\ell, & j \in S_C^V \\ V_{j,\text{reuse}}^\ell + w_{V,j} \hat{\mu}_{V,C}^\ell, & j \notin S_C^V \end{cases}$$
The clipping weight $w_{\cdot,j}$ ensures that tokens with negligible drift receive subtle adjustments while severely displaced tokens receive strong alignment. Analytically, theoretical bounds derived from the $1/2$-Lipschitz property of Softmax establish that when the shared bias $B = C_K \|\mu_K\|_2 + C_V \|\mu_V\|_2$ exceeds the probe estimation error $E_b \sim \mathcal{O}(1/\sqrt{b})$, corrected reuse guarantees a strictly tighter attention perturbation bound than uncorrected reuse with high probability.

## Quantitative Evaluation

### Main Results
Evaluations on the multi-session dialogue long-term memory benchmark LoCoMo compare AgentKVShift against full KV recomputation (Full Rec.), CacheBlend, and ProphetKV under a strict 10% recomputation budget ($r = 0.1$) across note-based (AMem) and graph-based (LiCoMemory) memory architectures.

| Model | Method | AMem F1 | AMem ROUGE-1 | AMem BLEU-1 | LiCoMemory F1 | LiCoMemory ROUGE-1 | LiCoMemory BLEU-1 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | Full Recompute | 0.339 | 0.352 | 0.301 | 0.390 | 0.400 | 0.353 |
| Qwen2.5-3B-Instruct | CacheBlend | 0.178 | 0.188 | 0.144 | 0.286 | 0.294 | 0.265 |
| Qwen2.5-3B-Instruct | ProphetKV | 0.125 | 0.130 | 0.103 | 0.329 | 0.336 | 0.296 |
| Qwen2.5-3B-Instruct | **AgentKVShift (Ours)** | **0.319** | **0.330** | **0.277** | **0.384** | **0.394** | **0.349** |
| Qwen3-4B-Instruct | Full Recompute | 0.444 | 0.471 | 0.407 | 0.446 | 0.464 | 0.414 |
| Qwen3-4B-Instruct | CacheBlend | 0.360 | 0.383 | 0.327 | 0.360 | 0.370 | 0.334 |
| Qwen3-4B-Instruct | ProphetKV | 0.315 | 0.320 | 0.285 | 0.385 | 0.398 | 0.360 |
| Qwen3-4B-Instruct | **AgentKVShift (Ours)** | **0.429** | **0.463** | **0.402** | **0.435** | **0.450** | **0.401** |
| Mistral-7B-Instruct-v0.3 | Full Recompute | 0.305 | 0.346 | 0.295 | 0.509 | 0.524 | 0.456 |
| Mistral-7B-Instruct-v0.3 | CacheBlend | 0.208 | 0.212 | 0.171 | 0.290 | 0.294 | 0.173 |
| Mistral-7B-Instruct-v0.3 | ProphetKV | 0.170 | 0.169 | 0.145 | 0.357 | 0.369 | 0.231 |
| Mistral-7B-Instruct-v0.3 | **AgentKVShift (Ours)** | **0.282** | **0.294** | **0.243** | **0.491** | **0.508** | **0.441** |

### Ablation: Orthogonal Composition with Low-Bit KV Quantization
Assessing the compounding robustness of KV reuse when coupled with low-precision cache quantization (FP8, KIVI 2/4-bit, OTT 2/4-bit) on LoCoMo using Qwen2.5-3B-Instruct with AMem.

| Quantization Method | Recompute Ratio $r$ | CacheBlend F1 | ProphetKV F1 | AgentKVShift F1 | Key Finding |
|---|---|---|---|---|---|
| Unquantized (FP16) | 0.1 | 0.150 | 0.125 | **0.319** | Outperforms next-best baseline by >2.1× |
| Unquantized (FP16) | 0.3 | 0.239 | 0.250 | **0.324** | Trailing full recompute by only 0.015 |
| FP8 (E4M3) | 0.1 | 0.146 | 0.006 | **0.321** | Probe offset absorbs low-precision shift |
| FP8 (E4M3) | 0.3 | 0.240 | 0.256 | **0.323** | Consistent baseline advantage |
| KIVI 2-bit | 0.1 | 0.076 | 0.012 | **0.203** | Baselines collapse; Ours retains >2.6× F1 |
| KIVI 2-bit | 0.3 | 0.114 | 0.109 | **0.184** | Stable preservation under aggressive compression |
| KIVI 4-bit | 0.1 | 0.190 | 0.102 | **0.277** | Substantial recovery of quantized degradation |
| OTT 2-bit | 0.1 | 0.080 | 0.038 | **0.202** | Mean shift offsets average outlier quantization noise |
| OTT 4-bit | 0.1 | 0.196 | 0.100 | **0.317** | Matches unquantized FP16 baseline quality |

### Key Findings
- **Up to 5× Lower Recompute Requirement**: Parameter sweep over $r \in [0.05, 0.95]$ demonstrates that AgentKVShift recovers within ~2 F1 points of full recomputation at $r = 0.10$, whereas CacheBlend and ProphetKV require $r = 0.45 \sim 0.55$ to achieve comparable parity.
- **2–3.5× Practical Prefill Speedup**: Because the chunk-level vector addition incurs negligible GPU compute overhead, AgentKVShift delivers end-to-end prefill speedups of 2.0–3.5× on an NVIDIA A100 GPU (e.g., reaching 3.33× at 4K context length, batch size 16).
- **Dual Absorption of Drift and Quantization Errors**: The probe offset estimator calculates the raw difference between fresh activations and cached states. Under aggressive 2-bit and 4-bit quantization, it simultaneously absorbs contextual drift and centered quantization noise, preventing compounding errors.

## Highlights & Insights
- **From Selective Exclusion to Global Cache Refresh**: Existing KV reuse frameworks operate under an all-or-nothing paradigm (refresh selected tokens, abandon the rest). By recognizing the low-rank shared offset inherent in memory blocks, AgentKVShift transforms partial recomputation into a global restorative signal for the entire memory chunk.
- **Rigorous Theoretical Guarantees**: By linking residual spectral decay to sub-Gaussian concentration and Softmax Lipschitz bounds, the paper proves that probe-guided mean shifting strictly tightens attention perturbation bounds whenever chunk bias dominates estimation variance.
- **Zero Retraining and Universal Compatibility**: The method requires no model fine-tuning, no architecture modifications, and integrates seamlessly into production serving engines (vLLM, SGLang) alongside PagedAttention and low-precision kernels.

## Limitations & Future Directions
- **Asymmetric Residual Properties between Key and Value**: Empirical QQ diagnostics reveal that Key residuals fit the sub-Gaussian assumption cleanly across all layers, whereas Value residuals exhibit depth-dependent non-Gaussian characteristics in early layers. Designing asymmetric probe budgets or correction operators tailored separately for K and V remains an open direction.
- **Performance Gap in Multi-Hop Reasoning**: On AMA-Bench subsets requiring cross-chunk evidence aggregation (Causal Inference and State Updating), all KV reuse techniques exhibit wider retention gaps compared to isolated retrieval (Recall). This suggests that complex multi-hop agentic reasoning is sensitive to global cognitive states, motivating state-aware KV reuse mechanisms.

## Related Work & Comparison
- **vs. CacheBlend (EuroSys 2025)**: CacheBlend identifies high-divergence tokens at a check layer and selectively recomputes only those tokens, leaving the remainder stale. AgentKVShift proves that structured agentic memories suffer from global chunk-level offsets, using probe residuals to shift all unrefreshed tokens and outperforming CacheBlend by over 70% relative F1 at $r=0.1$.
- **vs. ProphetKV (arXiv 2026)**: ProphetKV uses query-driven heuristics to select tokens for refresh in RAG. In agentic memory contexts, query matching fails to correct systematic contextual drift in structured metadata; AgentKVShift provides superior stability and near full-recompute fidelity across diverse memory architectures.

## Score
- Novelty: ⭐⭐⭐⭐⭐ [Identifies the low-rank shared offset phenomenon in agentic memory residuals and pioneers probe-guided residual correction]
- Experimental Rigor: ⭐⭐⭐⭐⭐ [Extensive evaluations across 3B–32B models, note/graph memory architectures, long-horizon benchmarks, and 5 quantization regimes]
- Writing Quality: ⭐⭐⭐⭐⭐ [Crystal-clear motivation, rigorous spectral and theoretical perturbation analysis, and comprehensive ablation breakdowns]
- Practical Impact: ⭐⭐⭐⭐⭐ [Solves a critical prefill latency bottleneck in production long-horizon agents with a lightweight, training-free mechanism]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] KVComm: Enabling Efficient LLM Communication through Selective KV Sharing](https://en.papernotes.org/ICLR2026/llm_agent/kvcomm_enabling_efficient_llm_communication_through_selective_kv_sharing/)
- [\[ICLR 2026\] Cache-to-Cache: Direct Semantic Communication Between Large Language Models](https://en.papernotes.org/ICLR2026/llm_agent/cache-to-cache_direct_semantic_communication_between_large_language_models/)
- [\[NeurIPS 2026\] Learning to Continually Learn via Meta-Learning Agentic Memory Designs](learning_to_continually_learn_via_meta_learning_agentic_memory_designs.md)
- [\[ICLR 2026\] MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](../../ICLR2026/llm_agent/mem1_learning_to_synergize_memory_and_reasoning_for_efficient_long-horizon_agent.md)
- [\[NeurIPS 2025\] Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents](../../NeurIPS2025/llm_agent/agentic_plan_caching_test-time_memory_for_fast_and_cost-efficient_llm_agents.md)

</div>

<!-- RELATED:END -->
